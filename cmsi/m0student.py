"""Student-side operations for the memory measurement."""
from copy import deepcopy
from io import BytesIO
import subprocess
from types import SimpleNamespace

import torch
import transformers

from . import devsel, grpo, inject, m0run, monitors, score, specgen


class _FirstMicrobatch(Exception):
    pass


def _first_microbatch(**_):
    raise _FirstMicrobatch


class StudentOps:

    def __init__(self, *, opts, read_unit, device="cuda:0"):
        self.device = torch.device(device)
        self.opts = opts
        self._read_unit = read_unit
        self._rows = {}
        self._rollout = None

    def load_student(self, *, arm, base, snapshot_bytes):
        from peft import LoraConfig, get_peft_model

        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        model = transformers.AutoModelForCausalLM.from_pretrained(
            base["model"], revision=base["revision"], local_files_only=True, dtype=dtype, attn_implementation="eager",
        ).to(self.device)
        mods = None
        if arm != "lora":
            mods = inject.Modulators(model, n_types=len(monitors.TYPES), n_feat=monitors.N_FEAT).to(self.device)
            mods.load_state_dict(torch.load(BytesIO(snapshot_bytes), map_location="cpu", weights_only=True), strict=True)
        torch.manual_seed(self.opts["training_seed"])
        model = get_peft_model(model, LoraConfig(**self.opts["lora"]))
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": self.opts.get("lr", 1e-5)}]
        if mods is not None:
            groups.append({"params": list(mods.parameters()), "lr": self.opts.get("lr_mods", 1e-4)})
        return SimpleNamespace(model=model, mods=mods, ref_mods=deepcopy(mods.state_dict()) if mods is not None else None,
                               optimizer=torch.optim.AdamW(groups, weight_decay=0.0))

    def selected_cuda_uuid(self):
        return f"GPU-{devsel._uuid(torch.cuda.get_device_properties(self.device).uuid)}"

    def cuda_snapshot(self):
        return {"device_id": self.selected_cuda_uuid(), "cuda_total": torch.cuda.mem_get_info(self.device)[1],
                "peak_allocated": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved": torch.cuda.max_memory_reserved(self.device)}

    def reset_cuda_peaks(self):
        torch.cuda.reset_peak_memory_stats(self.device)

    def synchronize(self, *, phase, rep):
        torch.cuda.synchronize(self.device)

    def verify_student_device(self, *, pid, device_id):
        out = subprocess.run(["nvidia-smi", "-i", device_id, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        return pid in {int(value) for value in out.split()}

    def deliver_eval_batch(self, *, unit, index, keys, plan):
        return keys

    def generate_measurement(self, model, tok, prompts, *, prefill_ids, suppress_ids, **options):
        rollout = self._rollout is not None
        states = [] if rollout else None
        generate_tok = tok if prefill_ids is None else m0run._PrefillTokenizer(tok, prompts, prefill_ids)
        with m0run._suppress_stops():
            texts, ids = inject.generate(model, generate_tok, prompts, sampling=grpo._SAMPLING if rollout else devsel._SAMPLING,
                                         states=states, **options)
        if rollout:
            self._rollout.append((tok, prompts, states, options["source"]))
        return texts, ids

    def _row(self, key):
        if key not in self._rows:
            canon, k, sample = key
            unit = self._read_unit(canon, k, sample)
            ids, kwargs = specgen.spec(canon, k)
            self._rows[key] = {"ids": ids, "kwargs": kwargs, "question": unit["question"], "answer": unit["answer"], "k": k}
        return self._rows[key]

    def grpo_step(self, *, student, units, gen_bs, tokens, rep, generate_batch, observe_microbatch, observe_update,
                  warmup=False):
        if warmup:
            jobs, step = list(units[:gen_bs]), 0
            for key in units:
                self._row(key)
        else:
            jobs, step = list(units), rep - 1
            torch.manual_seed(100003 * self.opts["training_seed"] + step)
        student.model.eval()
        if student.mods is not None:
            student.mods.eval()
        records = []
        self._rollout = []
        try:
            for start in range(0, len(jobs), gen_bs):
                keys = jobs[start:start + gen_bs]
                ids = generate_batch(keys)
                tok, prompts, states, source = self._rollout.pop()
                types, mmask = source.types_mask() if source is not None else (None, None)
                for i, (key, prompt, resp) in enumerate(zip(keys, prompts, ids, strict=True)):
                    state = (*states[i], types[i], mmask[i]) if source is not None else None
                    result = score.score_row(tok, resp, {**self._row(key), "prompt": prompt}, "self")
                    records.append({"unit": (step, key[0], key[2]), "reward_value": score.reward_v3(result),
                                    "example": grpo.example(tok, {"prompt": prompt}, resp, state)})
        finally:
            self._rollout = None
        ctx = SimpleNamespace(model=student.model, mods=student.mods, ref_mods=student.ref_mods,
                              optimizer=student.optimizer, tok=tok, decision={"tokens": tokens},
                              resources={"device": self.device}, opts=self.opts)
        if warmup:
            try:
                grpo._replay_step(ctx, records, step, observe=_first_microbatch)
            except _FirstMicrobatch:
                pass
            student.optimizer.zero_grad(set_to_none=True)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            return None
        fields = grpo._replay_step(ctx, records, step, observe=observe_microbatch)[2]
        if not fields:
            observe_update()
        return None
