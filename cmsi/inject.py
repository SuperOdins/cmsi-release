"""State encoder, zero-initialized modulators for every RMSNorm layer, and generation with monitor states (Section 3.4). Run "python -m cmsi.inject" for a self-check."""
from contextlib import nullcontext
from time import perf_counter

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.cache_utils import DynamicCache

from . import monitors as M
from .content import MARKERS, STOP, content_text
from .sampling import sample_next


class StateEncoder(nn.Module):

    def __init__(self, d=256, n_types=14, n_feat=10):
        super().__init__()
        self.kind = nn.Embedding(n_types, d)
        self.mon = nn.Sequential(nn.Linear(d + n_feat, d), nn.SiLU(), nn.Linear(d, d))
        self.cnt = nn.Sequential(nn.Linear(M.N_COUNTER, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, C, Fm, types, mmask):
        # C (B,T,5)  Fm (B,T,M,n_feat)  types (B,M)  mmask (B,M)
        e = self.kind(types)[:, None].expand(-1, Fm.shape[1], -1, -1)
        v = self.mon(torch.cat([e, Fm], -1)) * mmask[:, None, :, None]
        return self.cnt(C) + v.sum(2)


class Modulators(nn.Module):

    def __init__(self, model, d=256, n_types=14, n_feat=10):
        super().__init__()
        self.zero = False
        self.dims = (n_types, n_feat)
        self.enc = StateEncoder(d, n_types, n_feat)
        norms = [n for layer in model.model.layers for n in (layer.input_layernorm, layer.post_attention_layernorm)]
        self.proj = nn.ModuleList(nn.Linear(d, 2 * model.config.hidden_size) for _ in norms)
        for p in self.proj:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)
        self.s = self.pm = None
        for norm, proj in zip(norms, self.proj):
            norm.register_forward_hook(self._hook(proj))

    def _hook(self, proj):
        def f(module, inputs, out):
            if self.s is None:
                return out
            g, b = (proj(self.s) * self.pm).to(out.dtype).chunk(2, -1)
            return out * (1 + g) + b
        return f

    def set(self, C, Fm, types, mmask, pm):
        if self.zero and self.dims != (54, 8):
            raise AssertionError("ZERO_V3")
        if self.zero:
            C, Fm, mmask = torch.zeros_like(C), torch.zeros_like(Fm), torch.zeros_like(mmask)
        self.s = F.silu(self.enc(C, Fm, types, mmask))
        self.pm = pm[..., None].to(self.s.dtype)

    def clear(self):
        self.s = self.pm = None


def _monitor_slots(mons):
    width = max((len(mon.ids) for mon in mons), default=0)
    types = torch.zeros(len(mons), width, dtype=torch.long, device="cpu")
    mmask = torch.zeros(len(mons), width, dtype=torch.float32, device="cpu")
    for i, mon in enumerate(mons):
        n = len(mon.ids)
        types[i, :n] = torch.tensor(mon.types, dtype=torch.long, device="cpu")
        mmask[i, :n] = 1
    return types, mmask


def pack(mons, texts, device):
    types, mmask = _monitor_slots(mons)
    B, Mx = types.shape
    T = len(texts[0])
    C = torch.zeros(B, T, M.N_COUNTER, dtype=torch.float32, device="cpu")
    Fm = torch.zeros(B, T, Mx, M.N_FEAT, dtype=torch.float32, device="cpu")
    for i, (mon, row) in enumerate(zip(mons, texts)):
        for t, text in enumerate(row):
            if text is None:
                continue
            counters, features = mon(text)
            C[i, t] = torch.tensor(counters, dtype=torch.float32, device="cpu")
            if features:
                Fm[i, t, :len(features)] = torch.tensor(features, dtype=torch.float32, device="cpu")
    return [value.to(device) for value in (C, Fm, types, mmask)]


def chat(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def batches(lens, bs=64, budget=6e7):
    out, cur = [], []
    for i, n in enumerate(lens):
        if cur and (len(cur) == bs or (len(cur) + 1) * n * n > budget):
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


def _allocated_bytes(device):
    return torch.cuda.memory_allocated(device) if device.type == "cuda" else None


@torch.no_grad()
def generate(model, tok, prompts, *, source=None, mods=None, max_new_tokens=768, sampling=None,
             unit_seeds=None, states=None, timing=None):
    measure = timing is not None
    entered = perf_counter() if measure else None
    B = len(prompts)
    if unit_seeds is not None and (len(unit_seeds) != B or any(seed is None for seed in unit_seeds)):
        raise ValueError("unit_seeds must match the prompts and contain no None")

    from .statesrc import MonitorSource

    sampling = {} if sampling is None else sampling
    temperature = sampling.get("temperature", 0.0)
    top_k = sampling.get("top_k", 0)
    top_p = sampling.get("top_p", 1.0)
    if sampling.get("min_p", 0.0) != 0.0:
        raise ValueError("min_p is not supported")
    time_monitor = measure and isinstance(source, MonitorSource)
    live = list(range(B))
    out_ids = [[] for _ in prompts]
    marker_values = sorted(MARKERS)
    dec_sec = mon_sec = gpu_sec = 0.0
    live_counts, cuda_events = [], []
    cache = output = scores = next_tokens = hits = marker_ids = None
    cur = am = pos = next_mask = pm = device_types = device_mmask = None
    generators = live_generators = None
    try:
        types, mmask = source.types_mask() if source is not None else (None, None)
        active = types is not None or mmask is not None
        if active != (mods is not None):
            raise ValueError("source and mods must be supplied together")
        history = [[] for _ in prompts] if active and states is not None else None

        device = torch.device(model.device)
        time_cuda = measure and device.type == "cuda"
        alloc_before = _allocated_bytes(device)
        tok.padding_side = "left"
        tokens = tok([chat(tok, prompt) for prompt in prompts], padding=True,
                     return_tensors="pt", add_special_tokens=False)
        cur, am = tokens.input_ids.to(device), tokens.attention_mask.to(device)
        if active:
            encoder = getattr(mods, "enc", None)
            dtype = encoder.kind.weight.dtype if encoder is not None else mmask.dtype
            device_types = types.to(device=device, dtype=torch.long)
            device_mmask = mmask.to(device=device, dtype=dtype)
            if history is not None:
                slot_counts = mmask.sum(dim=1).int().tolist()

        cache = DynamicCache()
        stream = torch.cuda.current_stream(device) if time_cuda else None
        memo_scope = source._memo_scope() if isinstance(source, MonitorSource) else nullcontext()
        with memo_scope:
            for step in range(max_new_tokens):
                if measure:
                    live_counts.append(len(live))
                if active:
                    if time_monitor:
                        monitor_start = perf_counter()
                    C, Fm = source.step(live, out_ids)
                    if time_monitor:
                        mon_sec += perf_counter() - monitor_start
                        dec_sec += source._last_dec_sec
                    pm = torch.zeros(B, cur.shape[1], dtype=torch.bool, device=device)
                    pm[live, -1] = True
                    mods.set(C[:, None, :].to(device=device, dtype=dtype),
                             Fm[:, None, :, :].to(device=device, dtype=dtype),
                             device_types, device_mmask, pm)

                pos = (am.cumsum(-1) - 1).clamp(min=0)[:, -cur.shape[1]:]
                if time_cuda:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record(stream)
                elif measure:
                    forward_start = perf_counter()
                output = model(input_ids=cur, attention_mask=am, position_ids=pos, past_key_values=cache,
                               use_cache=True, logits_to_keep=1)
                if time_cuda:
                    end.record(stream)
                    cuda_events.append((start, end))
                elif measure:
                    gpu_sec += perf_counter() - forward_start
                cache = output.past_key_values
                scores = output.logits[live, -1]
                scores[:, marker_values] = -torch.inf
                if marker_ids is None:
                    marker_ids = torch.tensor(marker_values, device=scores.device)
                    if unit_seeds is not None:
                        generators = [torch.Generator(device=scores.device).manual_seed(int(seed))
                                      for seed in unit_seeds]
                live_generators = [generators[i] for i in live] if generators is not None else None
                next_tokens = sample_next(scores, live_generators, temperature, top_k, top_p)
                hits = torch.isin(next_tokens, marker_ids)
                sampled = next_tokens.tolist()
                if hits.any():
                    error = SystemExit("MARKER_SAMPLED")
                    error.sampled_rows = {i: out_ids[i] + [token]
                                          for i, token, hit in zip(live, sampled, hits.tolist(), strict=True) if hit}
                    raise error

                next_live = []
                for i, token in zip(live, sampled, strict=True):
                    if history is not None:
                        history[i].append((C[i].clone(), Fm[i, :slot_counts[i]].clone()))
                    out_ids[i].append(token)
                    if token not in STOP:
                        next_live.append(i)
                if not next_live or step + 1 == max_new_tokens:
                    break

                # Write the new input in original batch order. Finished rows stay inert.
                next_input_ids = [tok.pad_token_id] * B
                next_attention = [0] * B
                for i in next_live:
                    next_input_ids[i] = out_ids[i][-1]
                    next_attention[i] = 1
                cur = torch.tensor(next_input_ids, dtype=cur.dtype, device=device)[:, None]
                next_mask = torch.tensor(next_attention, dtype=am.dtype, device=device)[:, None]
                am = torch.cat((am, next_mask), dim=1)
                live = next_live

        texts = [content_text(tok, ids) for ids in out_ids]
        if cuda_events:
            cuda_events[-1][1].synchronize()
            gpu_sec = sum(start.elapsed_time(end) for start, end in cuda_events) / 1000
    finally:
        if mods is not None:
            mods.clear()
        # Release call-owned tensors even when the exception keeps this frame alive.
        cache = output = scores = next_tokens = hits = marker_ids = None
        cur = am = pos = next_mask = pm = device_types = device_mmask = None
        generators = live_generators = None
        start = end = stream = None
        cuda_events.clear()

    alloc_after = _allocated_bytes(device)
    if measure:
        timing.update(dec_sec=dec_sec, mon_sec=mon_sec,
                      gpu_sec=gpu_sec, n_steps=len(live_counts), live_counts=live_counts,
                      alloc_before=alloc_before, alloc_after=alloc_after)
    if alloc_before is not None and alloc_after is not None and alloc_after - alloc_before > 64_000_000:
        if measure:
            timing["gen_sec"] = perf_counter() - entered
        error = SystemExit("CACHE_LEAK")
        error.alloc_before, error.alloc_after = alloc_before, alloc_after
        raise error
    if history is not None:
        row_states = []
        for row in history:
            counters, features = zip(*row)
            row_states.append((torch.stack(counters), torch.stack(features)))
        states.extend(row_states)
    if measure:
        timing["gen_sec"] = perf_counter() - entered
    return texts, out_ids


class StateSource:

    def types_mask(self):
        raise NotImplementedError

    def step(self, live, out_ids):
        raise NotImplementedError


if __name__ == "__main__":
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    from cmsi import inject, statesrc

    assert batches([10] * 5, bs=2) == [[0, 1], [2, 3], [4]]
    assert batches([1000, 1000, 4000, 4000, 4000, 4000], budget=6e7) == [[0, 1, 2], [3, 4, 5]]
    assert batches([9000, 9000], budget=6e7) == [[0], [1]]

    torch.set_num_threads(1)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca")
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      tie_word_embeddings=True, attn_implementation="eager")
    model = Qwen3ForCausalLM(cfg).eval()
    prompts = ["Write about cats.", "Hi."]
    specs = [(["punctuation:no_comma"], [{}]), ([], [])]
    source = statesrc.MonitorSource(specs, tok)
    options = dict(max_new_tokens=8, unit_seeds=[0, 1])
    rng = torch.random.get_rng_state()
    _, base_ids = inject.generate(model, tok, prompts, **options)
    assert torch.equal(rng, torch.random.get_rng_state())
    mods = inject.Modulators(model, d=16).eval()
    _, zero_ids = inject.generate(model, tok, prompts, source=source, mods=mods, **options)
    assert zero_ids == base_ids

    for proj in mods.proj:
        nn.init.normal_(proj.weight, std=0.5)
    histories, generated_logits = [], []

    def capture_logits(_model, _args, output):
        generated_logits.append(output.logits[:, -1].detach().clone())

    handle = model.register_forward_hook(capture_logits)
    try:
        _, ids = inject.generate(model, tok, prompts, source=source, mods=mods, states=histories, **options)
    finally:
        handle.remove()

    tokens = tok([chat(tok, prompt) for prompt in prompts], padding=True, return_tensors="pt",
                 add_special_tokens=False)
    width = tokens.input_ids.shape[1]
    extra = max(map(len, ids))
    full_ids = torch.full((len(ids), width + extra), tok.pad_token_id)
    am = torch.zeros_like(full_ids)
    full_ids[:, :width], am[:, :width] = tokens.input_ids, tokens.attention_mask
    prefixes = []
    mons = [M.Monitors(*spec) for spec in specs]
    for i, response in enumerate(ids):
        length = len(response)
        full_ids[i, width:width + length] = torch.tensor(response)
        am[i, width:width + length] = 1
        prefixes.append([None] * (width - 1) + M.prefixes(tok, response)[:-1] + [None] * (extra - length + 1))
    C, Fm, types, mmask = inject.pack(mons, prefixes, "cpu")
    pos = (am.cumsum(dim=1) - 1).clamp(min=0)
    pm = torch.tensor([[text is not None for text in row] for row in prefixes])
    with torch.no_grad():
        mods.set(C, Fm, types, mmask, pm)
        try:
            replay = model(input_ids=full_ids, attention_mask=am, position_ids=pos, use_cache=False).logits
        finally:
            mods.clear()
    for i, (response, (c, f)) in enumerate(zip(ids, histories, strict=True)):
        positions = slice(width - 1, width - 1 + len(response))
        assert torch.equal(c, C[i, positions])
        assert torch.equal(f, Fm[i, positions, :len(specs[i][0])])
        for t, logits in enumerate(generated_logits[:len(response)]):
            assert torch.allclose(logits[i], replay[i, width - 1 + t], atol=1e-5, rtol=1e-4)

    parallel = []
    pool = statesrc._make_monitor_pool(2, tok)
    try:
        _, parallel_ids = inject.generate(model, tok, prompts, source=statesrc.MonitorSource(specs, tok, pool),
                                          mods=mods, states=parallel, **options)
    finally:
        pool.close()
        pool.join()
    assert parallel_ids == ids
    for (seq_c, seq_f), (par_c, par_f) in zip(histories, parallel, strict=True):
        assert torch.equal(seq_c, par_c) and torch.equal(seq_f, par_f)

    sampling = {"temperature": 1.0, "top_k": 20}
    _, sampled = inject.generate(model, tok, prompts, sampling=sampling, **options)
    _, repeated = inject.generate(model, tok, prompts, sampling=sampling, **options)
    assert sampled == repeated
    print("inject ok")
