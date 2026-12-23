"""Memory and throughput measurement."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from errno import EINVAL, EPIPE
from fractions import Fraction
import hashlib
from importlib import import_module
from importlib.metadata import PackageNotFoundError
import json
import os
import signal
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import tempfile
from threading import RLock, Thread
from time import monotonic, sleep
from types import SimpleNamespace

import psutil
import torch
from cmsi import bank, barrier, batchplan, boot, inject, m0, monitors, seed, sft, statesrc

_ROOT = Path(__file__).resolve().parents[1]
_BASE = {"model": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca"}
_VERSIONS = {"markdown-it-py": "3.0.0", "langdetect": "1.0.9"}
_TECH_ERRORS = {"DRIVER_ERROR", "IO_ERROR", "DRIVE_IO", "UNKNOWN_EXIT", "MEASURE_ABSENT"}
_PREP_STOPS = {"EVAL_DEVICE_MISMATCH", "PROMPT_TOO_LONG", "EVAL_MEM_BUDGET",
               "ALLOC_CONF_MISMATCH", "FRACTION_MISMATCH", "GROUP_OVERLAP", "BOOT_AFTER_TEACHER",
               "SFT_PLAN_MISMATCH"}
_STOP_CODES = _PREP_STOPS | _TECH_ERRORS | {
    "EVAL_MEM_EXCEEDED", "CUDA_OOM", "MARKER_SAMPLED", "CACHE_LEAK", "M0_WORK_MISMATCH",
}
_INITIAL_REFS = ("snapshot", "sft_fixture", "sft_plan")
_SOURCE_REFS = {"manifest", "f0a", "renderer", "tokenizer", "model", "environment"}
_FIXTURE_FIELDS = {
    "schema_version", "canons", "artifacts", "sources", "reg", "base", "padding_id", "rollout_keys",
    "eval_keys", "eval_seeds", "prompt_sha256", "specs", "synthetic_states",
}
_POLL_S = 0.5
_RELEASE_S = 120
_REAP_S = 5
_SYNTHETIC_SEED = 20261215
_SAMPLER_LOCK = RLock()
_MAX_FRAME = 1 << 20
_STUDENT_FACTORY_ENV = "CMSI_M0_STUDENT_FACTORY"

def raw(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()

def sha(content):
    return hashlib.sha256(content).hexdigest()

def decode(content):
    def unique(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("duplicate")
        return value
    def nonfinite(_):
        raise ValueError("nonfinite JSON number")

    return json.loads(content, object_pairs_hook=unique, parse_constant=nonfinite)

def post(path, data):
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            written = out.write(data)
            if written != len(data):
                raise OSError("short write")
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def tag(candidate, retry, outcome, error, cuda, device, slot=(None,) * 5, oom=False):
    return dict(zip(("unit", "group", "arm", "phase", "rep"), slot), candidate=candidate,
                retry_index=retry, outcome=outcome, error_code=error, oom=oom,
                rule_version=m0.RULE_VERSION, cuda_total=cuda, device_total=device)

def runtime_check(ops, expected):
    if ops.current_runtime() != expected:
        raise SystemExit(1)

@dataclass(frozen=True)
class _VersionEvidence:
    component: str
    registered: str | None
    observed: str | None
    source: str | None


def _write_diagnostics(run_dir, *, evidence, versions):
    path = run_dir / "run.json"
    diagnostics = decode(path.read_bytes()) if path.exists() else {}
    diagnostics.update(evidence=evidence, version_evidence=[asdict(record) for record in versions])
    post(path, raw(diagnostics))


def _isolated_fraction(override):
    if override is not None and (type(override) is not float or repr(override) != "0.2"):
        raise SystemExit("M0_ORDER")
    return override


def _same_ref(left, right):
    return Path(left["path"]) == Path(right["path"]) and left["sha256"] == right["sha256"]


def _read_bound(ops, ref):
    path, expected = Path(ref["path"]), ref["sha256"]
    if not path.is_absolute() or not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("invalid approved artifact Ref")
    data = ops.read_artifact(path)
    if type(data) is not bytes or sha(data) != expected:
        raise ValueError("approved artifact SHA mismatch")
    return data


def _wire_ref(ref):
    return {"path": str(ref["path"]), "sha256": ref["sha256"]}


def _evidence_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class _R0RuntimeAdapter:

    def __init__(self, ops, *, run_dir, attempt_id, rev, rb1_sha256, teacher_done_sha256,
                 boot_baseline, runtime_id, device_id, fixture_ref, cuda_probe,
                 student_factory=None, student_env=None):
        self._ops = ops
        self._root = Path(run_dir)
        if not self._root.is_absolute() or not Path(fixture_ref["path"]).is_absolute():
            raise ValueError("R0 handoff paths must be approved absolute paths")
        revision = boot_baseline.get("revision")
        if (any(not isinstance(value, str) or not value for value in (attempt_id, runtime_id, device_id, revision))
                or type(rev) is not int or rev < 0):
            raise ValueError("invalid approved R0 identity")
        if any(type(value) is not str or barrier.HEX64.fullmatch(value) is None
               for value in (rb1_sha256, teacher_done_sha256, fixture_ref["sha256"])):
            raise ValueError("invalid approved R0 digest")
        self._boot_baseline = _evidence_json(boot_baseline)
        self._boot_device_total = boot_baseline["device_total"]
        self._runtime = runtime_id, device_id, revision
        self._attempt_id = attempt_id
        self._rev = rev
        self._rb1_sha256 = rb1_sha256
        self._done_sha256 = teacher_done_sha256
        self._fixture_ref = _wire_ref(fixture_ref)
        self._cuda_probe = cuda_probe
        self._transport = (_StudentProcessTransport(factory=student_factory, gpu_query=ops.gpu_query,
                                                    env=student_env) if student_factory is not None else None)

    def __getattr__(self, name):
        return getattr(self._ops, name)

    @property
    def attempt_id(self):
        return self._attempt_id

    @property
    def rev(self):
        return self._rev

    @property
    def fixture_ref(self):
        return self._fixture_ref.copy()

    def launch_group(self, request, run_arm, *, children):
        launch = self._ops.launch_group if self._transport is None else self._transport.launch_group
        return launch(request, run_arm, children=children)

    def _proof_path(self, name):
        path = self._root / name
        if path.resolve() != self._root.resolve() / name:
            raise ValueError("R0 proof does not belong to the approved run")
        return path

    def _check_runtime(self, runtime):
        expected_id, device_id, revision = self._runtime
        observed_id, observed_device, observed_revision = self._ops.current_runtime()
        if runtime["device_id"] != device_id or observed_device != device_id:
            raise SystemExit("EVAL_DEVICE_MISMATCH")
        if (runtime["runtime_id"] != expected_id or runtime["revision"] != revision
                or observed_id != expected_id or observed_revision != revision):
            raise ValueError("current R0 runtime or revision differs from approval")
        if runtime.get("attempt_id", self.attempt_id) != self.attempt_id:
            raise ValueError("current R0 attempt differs from approval")
        rev = runtime.get("rev", self.rev)
        if type(rev) is not int or rev != self.rev:
            raise ValueError("current R0 attempt revision differs from approval")

    def _check_totals(self, runtime):
        cuda, nvml = self._cuda_probe(), self._ops.gpu_query()
        for observed, field in ((cuda, "cuda_total"), (nvml, "device_total")):
            actual, expected = observed.get(field), runtime[field]
            if (observed.get("device_id") != self._runtime[1] or type(actual) is not int
                    or actual <= 0 or type(expected) is not int or actual != expected):
                raise SystemExit("EVAL_DEVICE_MISMATCH")
        if type(self._boot_device_total) is not int or nvml["device_total"] != self._boot_device_total:
            raise SystemExit("EVAL_DEVICE_MISMATCH")

    def verify_current_rb1(self, rb1, *, run_dir, runtime):
        if Path(run_dir) != self._root:
            raise ValueError("unapproved M0 run directory")
        self._check_runtime(runtime)
        rb1_raw = self._proof_path("r0_barrier.json").read_bytes()
        if sha(rb1_raw) != self._rb1_sha256:
            raise ValueError("RB1 bytes differ from approval")
        stored = decode(rb1_raw.decode("utf-8"))
        if not isinstance(stored, dict) or _evidence_json(stored) != _evidence_json(rb1):
            raise ValueError("RB1 bytes differ from the current barrier return")
        if stored.get("m0_allowed") is not True or stored.get("reject") is not None:
            return False
        if _evidence_json(stored["boot"]) != self._boot_baseline:
            raise ValueError("RB1 boot baseline differs from approval")
        done, digest = barrier._read_done(self._proof_path("teacher_done.json"))
        if digest != self._done_sha256:
            raise ValueError("teacher completion bytes differ from approval")
        if done.get("attempt_id") != self.attempt_id or type(done.get("rev")) is not int or done["rev"] != self.rev:
            raise ValueError("teacher completion belongs to another attempt or revision")
        teacher = {"done_sha256": digest, "exit_code": done["exit_code"],
                   "reason": done.get("reason"), "f2_sha256": done.get("f2_sha256")}
        if (_evidence_json(stored["teacher"]) != _evidence_json(teacher)
                or stored.get("r1_teacher_ok") is not (done["exit_code"] == 0)):
            raise ValueError("RB1 does not bind the approved teacher completion")
        self._check_totals(runtime)
        return True


def _prefill_id(tok, filler):
    denied = set(getattr(tok, "all_special_ids", ())) | set(inject.STOP) | set(inject.MARKERS)
    vocabulary_size = len(tok) if hasattr(type(tok), "__len__") else tok.vocab_size
    if type(filler) is not int or not 0 <= filler < vocabulary_size or filler in denied:
        raise ValueError("unapproved prefill token")


class _PrefillTokenizer:
    """Feed already tokenized CPU rows at the common generator's input boundary."""

    def __init__(self, tok, prompts, ids):
        self.tok = tok
        self.chats = [inject.chat(tok, prompt) for prompt in prompts]
        self.ids = torch.tensor(ids, dtype=torch.long, device="cpu")

    def __getattr__(self, name):
        return getattr(self.tok, name)

    def __call__(self, chats, *, padding, return_tensors, add_special_tokens):
        if chats != self.chats or padding is not True or return_tensors != "pt" or add_special_tokens is not False:
            raise ValueError("prefill input does not match the approved batch")
        return SimpleNamespace(input_ids=self.ids, attention_mask=torch.ones_like(self.ids))


@contextmanager
def _suppress_stops():
    with _SAMPLER_LOCK:
        sample_next = inject.sample_next

        def sample(scores, *args, **kwargs):
            scores[:, sorted(inject.STOP)] = -torch.inf
            return sample_next(scores, *args, **kwargs)

        inject.sample_next = sample
        try:
            yield
        finally:
            inject.sample_next = sample_next


@contextmanager
def _observe_prefill(model, rows):
    register = getattr(model, "register_forward_pre_hook", None)
    if not callable(register):
        raise SystemExit("M0_WORK_MISMATCH")
    approved = torch.tensor(rows, dtype=torch.long, device="cpu")
    observed = False

    def verify(_model, args, kwargs):
        nonlocal observed
        if observed:
            return
        ids = kwargs.get("input_ids", args[0] if args else None)
        mask = kwargs.get("attention_mask")
        if (not isinstance(ids, torch.Tensor) or not isinstance(mask, torch.Tensor)
                or ids.shape != approved.shape or mask.shape != approved.shape
                or not torch.equal(ids.detach().cpu(), approved)
                or not torch.all(mask.detach().cpu() == 1).item()):
            raise SystemExit("M0_WORK_MISMATCH")
        observed = True

    handle = register(verify, with_kwargs=True)
    try:
        yield
        if not observed:
            raise SystemExit("M0_WORK_MISMATCH")
    finally:
        handle.remove()


class _Attempt:
    def __init__(self, ops, rb1, root, runtime, registration, reg):
        self.ops, self.rb1, self.root = ops, rb1, root
        self.reg, self.registration, self.runtime = reg, registration, runtime
        self.expected = runtime["runtime_id"], runtime["device_id"], runtime["revision"]
        self.cuda, self.device = runtime["cuda_total"], runtime["device_total"]
        self.release_ok = True
        self.stopped_before_last = False
        self.rows, self.diag = [], []
        self.versions = []
        self.prompts, self.states, self.artifacts = {}, {}, {}
        self.cands = m0.cands(reg["max_prompt"])
        self.peak_plans = {}
        self.base = dict(registration.get("base", _BASE))
        self.ledger = self.root / "m0_log.jsonl"

    def save(self):
        post(self.ledger, b"".join(raw(row) + b"\n" for row in self.rows))
        _write_diagnostics(self.root, evidence=self.diag, versions=self.versions)

    def check_versions(self, *, child):
        for package, registered in _VERSIONS.items():
            source = "child.metadata" if child else "parent.metadata"
            try:
                actual = self.ops.version(package, child=child)
            except PackageNotFoundError:
                self.versions.append(_VersionEvidence(package, registered, None, source))
                raise
            self.versions.append(_VersionEvidence(package, registered, actual, source))
            if actual != registered:
                raise ValueError(f"unapproved {package} version")

    def prepare(self):
        ops, r = self.ops, self.registration
        if not ops.verify_current_rb1(self.rb1, run_dir=self.root, runtime=self.runtime):
            raise SystemExit(1)
        if (self.rb1.get("m0_allowed") is not True or "device_used" not in self.rb1.get("boot", {})
                or self.rb1.get("synthetic_state_contract") != barrier.CONTRACT):
            raise SystemExit(1)
        runtime_check(ops, self.expected)
        if any(type(total) is not int or total <= 0 for total in (self.cuda, self.device)):
            raise ValueError("invalid CUDA/NVML totals")
        m0._check_reg(self.reg)
        if self.ledger.exists():
            for line in self.ledger.read_bytes().splitlines():
                if not isinstance(decode(line), dict):
                    raise ValueError("invalid M0 ledger row")
        run_json = self.root / "run.json"
        if run_json.exists() and not isinstance(decode(run_json.read_bytes()), dict):
            raise ValueError("invalid M0 run.json")
        ref = r["m0_measurement"]
        if not _same_ref(ref, ops.fixture_ref):
            raise ValueError("unapproved measurement Ref")
        fixture = decode(_read_bound(ops, ref))
        if (not isinstance(fixture, dict) or not _FIXTURE_FIELDS <= fixture.keys()
                or type(fixture["schema_version"]) is not int or fixture["schema_version"] != 1):
            raise ValueError("unapproved fixture schema")
        if set(fixture["artifacts"]) != set(_INITIAL_REFS) or set(fixture["sources"]) != _SOURCE_REFS:
            raise ValueError("unapproved fixture roles")
        if set(r.get("sources", {})) != _SOURCE_REFS:
            raise ValueError("missing registered source references")
        for approved, registered in ((fixture["artifacts"], {name: r[name] for name in _INITIAL_REFS}),
                                     (fixture["sources"], r["sources"])):
            if not all(_same_ref(ref, registered[name]) for name, ref in approved.items()):
                raise ValueError("unapproved fixture reference")
        for name, value in (("reg", self.reg), ("base", self.base), ("padding_id", r["padding_id"]),
                            ("synthetic_states", r["synthetic_states"])):
            if _evidence_json(fixture[name]) != _evidence_json(value):
                raise ValueError(f"unapproved registered {name}")
        order = sorted(r["sft_cand"], key=lambda canon: (sha(("20261213|" + canon).encode()), canon))
        if len(set(order)) != len(order) or len(order) < 80 or fixture["canons"] != order[:80]:
            raise ValueError("fixture order")
        for canon in order[:80]:
            if not m0._canon(canon) or r["split"].get(canon) != "sft_cand":
                raise ValueError("unapproved fixture unit")
            if type(r["k_grpo"][canon]) is not int or not 0 <= r["k_grpo"][canon] <= 5:
                raise ValueError("invalid k_grpo")
        roll = [(canon, r["k_grpo"][canon], sample) for canon in order[:16] for sample in range(8)]
        evaluate = [(canon, r["k_grpo"][canon], 0) for canon in order[16:80]]
        for registered, expected in ((r["rollout_keys"], roll), (r["eval_keys"], evaluate)):
            if (any(len(key) != 3 or type(key[1]) is not int or type(key[2]) is not int for key in registered)
                    or list(map(tuple, registered)) != expected):
                raise ValueError("unit registration")
        if r["eval_seeds"] != {key: seed.H(20261205, "m0_eval", *key) for key in evaluate}:
            raise ValueError("eval seed")
        for name, value in (("rollout_keys", roll), ("eval_keys", evaluate),
                            ("eval_seeds", [r["eval_seeds"][key] for key in evaluate]),
                            ("prompt_sha256", [r["prompt_sha256"][key] for key in roll + evaluate])):
            if _evidence_json(fixture[name]) != _evidence_json(value):
                raise ValueError(f"unapproved registered {name}")
        tokenizer_bytes = _read_bound(ops, fixture["sources"]["tokenizer"])
        for role, ref in fixture["sources"].items():
            if role != "tokenizer":
                _read_bound(ops, ref)
        load_tokenizer = getattr(ops, "load_tokenizer", None)
        if not callable(load_tokenizer):
            raise ValueError("M0 requires a tokenizer loader for approved bytes")
        self.tokenizer = load_tokenizer(tokenizer_bytes)
        if not callable(self.tokenizer) or r.get("tokenizer", self.tokenizer) is not self.tokenizer:
            raise ValueError("tokenizer differs from the approved source")
        for name in _INITIAL_REFS:
            self.artifacts[name] = _read_bound(ops, fixture["artifacts"][name])
        self.check_versions(child=False)
        if "audit_version" in r:
            try:
                observed, source = ops.audit_version()
            except (OSError, ValueError):
                observed, source = None, None
            if not isinstance(observed, str) or not observed or not isinstance(source, str) or not source:
                observed, source = None, None
            self.versions.append(_VersionEvidence("audit_version", r["audit_version"], observed, source))
        self.rollout, self.eval = roll, evaluate
        for key, approved_spec in zip(roll + evaluate, fixture["specs"], strict=True):
            item = ops.read_unit(*key)
            question, spec = item["question"], item["spec"]
            if _evidence_json(spec) != _evidence_json(approved_spec):
                raise ValueError("unit specification differs from approval")
            p = ops.render(question=question, spec=spec, canon=key[0], k=key[1], sample=key[2])
            if sha(p.encode()) != r["prompt_sha256"][key]:
                raise ValueError("prompt SHA")
            ids = list(self.tokenizer(inject.chat(self.tokenizer, p), add_special_tokens=False).input_ids)
            self.prompts[key] = (p, spec, ids)
        if any(len(self.prompts[key][2]) > self.reg["max_prompt"] for key in evaluate):
            raise SystemExit("PROMPT_TOO_LONG")
        for prompt, key in zip(self.reg["eval_prompts"], evaluate, strict=True):
            if (prompt["canon"], prompt["k"], prompt["sample"], prompt["n_tok"]) != (*key, len(self.prompts[key][2])):
                raise ValueError("eval prompt binding")
        self.diag.append({"input_lengths": {
            "max_prompt": self.reg["max_prompt"],
            "rollout": dict(Counter(map(str, (len(self.prompts[key][2]) for key in roll)))),
            "eval": dict(Counter(map(str, (len(self.prompts[key][2]) for key in evaluate)))),
        }})
        for k in {0} | {len(spec[0]) for _, spec, _ in self.prompts.values()}:
            record = r["synthetic_states"][k]
            if type(record["seed"]) is not int or record["seed"] != _SYNTHETIC_SEED or record["torch"] != torch.__version__:
                raise ValueError("state environment")
            c, fm = bank.synthetic_states(k, seed=_SYNTHETIC_SEED)
            if list(c.shape) != record["C_shape"] or list(fm.shape) != record["Fm_shape"]:
                raise ValueError("state shape")
            if (c.dtype != torch.float32 or fm.dtype != torch.float32
                    or record["C_dtype"] != "float32" or record["Fm_dtype"] != "float32"):
                raise ValueError("state dtype")
            if tuple(c.shape) != (768, 5) or tuple(fm.shape) != (768, k, 10):
                raise ValueError("unapproved synthetic state shape")
            c_array, fm_array = c.numpy(), fm.numpy()
            raw_state = c_array.astype("<f4", copy=False).tobytes(order="C") + fm_array.astype("<f4", copy=False).tobytes(order="C")
            if sha(raw_state) != record["sha256"]:
                raise ValueError("state SHA")
            self.states[k] = c_array, fm_array

    def schedule(self, name, decision):
        if name != "EVALPEAK":
            if name in self.cands:
                cfg = self.cands[name]
                if not cfg["feasible"]:
                    return []
                batchplan.plan_eval(self.reg["eval_prompts"], cfg["f_plan"], self.cuda, m0.R_TRAIN,
                                    cfg["B_eval"], self.reg["max_prompt"], 768)
            return [("sft" if name.startswith("SFT") else "train", tuple(group))
                    for group in m0.CANDS[name]["groups"]]
        if not isinstance(decision, dict) or decision.get("evalpeak") != "pending":
            raise SystemExit("M0_ORDER")
        config = m0.phases(decision["form"], decision["sft"])
        if config != decision["phases"]:
            raise SystemExit("M0_ORDER")
        _prefill_id(self.tokenizer, self.registration["padding_id"])
        peaks = {}
        padded = [dict(row, n_tok=self.reg["max_prompt"]) for row in self.reg["eval_prompts"]]
        total = self.cuda
        for phase in m0._EVAL_PHASES:
            p = config[phase]
            inputs = (p["f_plan"], total, 0, decision["B_eval"], self.reg["max_prompt"])
            plan, _ = batchplan.plan_eval(padded, *inputs, 768)
            for group in p["groups"]:
                k = "eval_only", tuple(group)
                if k not in peaks or len(peaks[k][0][0]) < len(plan[0]):
                    peaks[k] = plan, inputs
        inputs = (config["grpo"]["f_plan"], total, m0.R_TRAIN, decision["B_eval"], self.reg["max_prompt"])
        plan, _ = batchplan.plan_eval(padded, *inputs, 768)
        for group in config["grpo"]["groups"]:
            peaks["train", tuple(group)] = plan, inputs
        self.peak_plans = peaks
        return list(peaks)

    def release(self):
        start = self.ops.monotonic()
        while self.ops.monotonic() - start < _RELEASE_S:
            sample = self.gpu_snapshot(self.ops.gpu_query())
            overlap = self.ops.foreign_compute()
            end = self.ops.monotonic()
            self.diag.append(dict(release=sample, elapsed=end - start, overlap=overlap))
            if (end - start <= _RELEASE_S and not overlap
                    and sample["device_used"] <= self.rb1["boot"]["device_used"] + barrier.MARGIN):
                return True
            if end - start >= _RELEASE_S:
                break
            self.ops.sleep(min(_POLL_S, _RELEASE_S - (end - start)))
        return False

    def gpu_snapshot(self, sample):
        used = sample.get("device_used")
        if (sample.get("device_id") != self.expected[1] or sample.get("device_total") != self.device
                or type(used) is not int or used < 0):
            raise SystemExit("EVAL_DEVICE_MISMATCH")
        return sample

    def cuda_snapshot(self):
        sample = self.ops.cuda_snapshot()
        if sample.get("device_id") != self.expected[1] or sample.get("cuda_total") != self.cuda:
            raise SystemExit("EVAL_DEVICE_MISMATCH")
        return sample

    def source(self, arm, keys, model_state):
        specs = [self.prompts[key][1] for key in keys]
        if arm == "lora":
            return None
        if arm == "monitor":
            return statesrc.MonitorSource(specs, self.tokenizer,
                                          pool=model_state.monitor_pool)
        records = {}
        for key, spec in zip(keys, specs, strict=True):
            c, fm = self.states[len(spec[0])]
            types = torch.tensor([monitors.TYPES.index(i) for i in spec[0]], dtype=torch.int64).numpy()
            mask = torch.ones(len(types), dtype=torch.float32).numpy()
            records[key] = (c, fm, types, mask)
        return bank.DonorSource(records, keys)

    def generate(self, arm, student, keys, limit, *, evaluation=False, peak=False, timing=None):
        prompts = [self.prompts[key][0] for key in keys]
        seeds = [self.registration["eval_seeds"][key] for key in keys] if evaluation else None
        source = self.source(arm, keys, student)
        tok = self.tokenizer
        prefill = None
        if peak:
            width, filler = self.reg["max_prompt"], self.registration["padding_id"]
            prefill = [ids + [filler] * (width - len(ids)) for _, _, ids in (self.prompts[key] for key in keys)]
        options = dict(source=source, mods=student.mods if source is not None else None,
                       max_new_tokens=limit, unit_seeds=seeds, timing=timing)
        generation = getattr(self.ops, "generate_measurement", None)
        if generation is not None:
            if prefill is None:
                _, ids = generation(student.model, tok, prompts, prefill_ids=None,
                                    suppress_ids=inject.STOP, **options)
            else:
                with _observe_prefill(student.model, prefill):
                    _, ids = generation(student.model, tok, prompts, prefill_ids=prefill,
                                        suppress_ids=inject.STOP, **options)
        else:
            # The staged adapter feeds CPU IDs into the existing common generation loop.
            if prefill is not None:
                tok = _PrefillTokenizer(tok, prompts, prefill)
            with _suppress_stops():
                _, ids = inject.generate(student.model, tok, prompts, **options)
        return ids

    def step(self, arm, student, config, rep, *, warmup=False):
        counts, consumed, applied, generate_times = [], [], [], []
        updates = []
        def generate_batch(keys):
            now = self.ops.monotonic()
            times = {}
            ids = self.generate(arm, student, keys, 8 if warmup else 768, timing=times)
            generate_times.append((self.ops.monotonic() - now, times))
            counts.append((len(keys), sum(map(len, ids))))
            return ids

        def microbatch(*, lengths, tokens_applied):
            consumed.append(lengths)
            applied.append(tokens_applied)

        now = self.ops.monotonic()
        self.ops.grpo_step(student=student, units=self.rollout, gen_bs=config["gen_bs"],
                           tokens=config["tokens"], rep=rep, generate_batch=generate_batch,
                           observe_microbatch=microbatch, observe_update=lambda: updates.append(True),
                           warmup=warmup)
        if warmup:
            if updates:
                raise ValueError("optimizer update during M0 warmup")
            return
        if len(updates) != 1 or not counts or not consumed:
            raise ValueError("incomplete M0 step observation")
        elapsed = self.ops.monotonic() - now
        gen_sec = sum(item[0] for item in generate_times)
        return dict(n_rollout=sum(item[0] for item in counts), n_gen_tokens_roll=sum(item[1] for item in counts),
                    n_rollout_batches=len(counts), B_roll_actual=max(item[0] for item in counts),
                    tokens_applied=applied[-1], n_train_examples=sum(map(len, consumed)),
                    n_train_tokens=sum(map(sum, consumed)), max_micro_tokens=max(len(item) * max(item) for item in consumed),
                    wall_sec=elapsed, train_sec=elapsed-gen_sec, gen_sec=gen_sec,
                    mon_sec=sum(item[1].get("mon_sec", 0) for item in generate_times))

    def evaluate(self, name, unit, arm, group, student, fraction, config):
        peak = name == "EVALPEAK"
        if peak:
            plan, inputs = self.peak_plan(unit, group)
        else:
            inputs = (config["f_plan"], self.cuda, m0.R_TRAIN, config["B_eval"], self.reg["max_prompt"])
            plan, _ = batchplan.plan_eval(self.reg["eval_prompts"], *inputs, 768)
        all_keys, all_ids = [], []
        elapsed = self.ops.monotonic()
        if peak and arm == "donor":
            # Verified k=0 C with empty Fm/types/mmask, consumed on CPU without a k=0 evaluation unit.
            c, fm = self.states[0]
            empty = torch.zeros(0, dtype=torch.int64).numpy(), torch.zeros(0, dtype=torch.float32).numpy()
            bank.DonorSource({0: (c, fm, *empty)}, [0]).step([0], [[]])
        for index, batch in enumerate(plan[:1] if peak else plan):
            keys = self.ops.deliver_eval_batch(unit=unit, index=index, keys=batch, plan=plan)
            if peak and _evidence_json(keys) != _evidence_json(batch):
                raise SystemExit("M0_WORK_MISMATCH")
            all_keys.append(keys)
            generated = self.generate(arm, student, list(map(tuple, keys)), 768, evaluation=True, peak=peak, timing={})
            if peak and (len(generated) != len(batch) or any(len(ids) != 768 for ids in generated)):
                raise SystemExit("M0_WORK_MISMATCH")
            all_ids.extend(generated)
            cuda = self.cuda_snapshot()
            gpu = self.gpu_snapshot(self.ops.gpu_query())
            reserved, used = cuda["peak_reserved"], gpu["device_used"]
            try:
                batchplan.check_reserved(reserved, fraction, self.cuda, used, device_total=self.device)
            except SystemExit as error:
                if error.code == "EVAL_MEM_EXCEEDED":
                    error.reserved, error.device_used = reserved, used
                    error.f_actual, error.cuda_total, error.device_total = fraction, self.cuda, self.device
                raise
        executed = sha(raw(all_keys))
        self.diag.append(dict(candidate=name, unit=unit, group=list(group), arm=arm, plan_inputs=inputs,
                              plan_sha256=sha(raw(plan[:1] if peak else plan)), execution_sha256=executed))
        elapsed = self.ops.monotonic() - elapsed
        return dict(wall_sec=elapsed, eval_sec=elapsed, n_eval_rows=len(all_ids),
                    n_gen_tokens_eval=sum(map(len, all_ids)), n_eval_batches=len(all_keys),
                    B_eval_actual=max(map(len, all_keys)), eval_plan_sha256=executed)

    def peak_plan(self, unit, group):
        plan, inputs = self.peak_plans[unit, group]
        if "donor" in group and not any(len(self.prompts[tuple(key)][1][0]) == 5 for key in plan[0]):
            key = next((key for key in sorted(self.eval) if len(self.prompts[key][1][0]) == 5), None)
            if key is None:
                raise ValueError("approved EVALPEAK has no active donor")
            plan = [sorted([*plan[0][:-1], list(key)]), *plan[1:]]
        return plan, inputs

    def worker(self, name, retry, unit, group, arm, decision, override, *,
               pid, request_sha256, wait_for_go, emit_eval_started, observe_phase=None):
        torch.set_num_threads(2)
        self.check_versions(child=True)
        registered = float(os.environ["CMSI_F"])
        boot.assert_fraction(os.environ["CMSI_GROUP"], int(os.environ["CMSI_N_ALIVE"]), registered)
        boot.assert_alloc_conf()
        fraction = override if name == "EVALPEAK" and override is not None else registered
        # The live adapter can select and identify CUDA before any allocation.
        selected_uuid = getattr(self.ops, "selected_cuda_uuid", None)
        if selected_uuid is not None and selected_uuid() != self.expected[1]:
            raise SystemExit("EVAL_DEVICE_MISMATCH")
        torch.cuda.set_per_process_memory_fraction(fraction)
        self.diag.append(dict(candidate=name, retry=retry, unit=unit, group=list(group), arm=arm,
                              f=fraction, alloc=boot.ALLOC_CONF))
        self.cuda_snapshot()
        verify_pid = getattr(self.ops, "verify_student_device", None)

        def check_student_device():
            if verify_pid is not None and not verify_pid(pid=pid, device_id=self.expected[1]):
                raise SystemExit("EVAL_DEVICE_MISMATCH")

        def begin(phase, rep):
            if observe_phase is not None:
                observe_phase(phase, rep)
            reset = getattr(self.ops, "reset_cuda_peaks", None)
            if reset is not None:
                reset()

        def record(phase, rep, metrics):
            nonlocal wall_start
            self.ops.synchronize(phase=phase, rep=rep)
            wall_end = self.ops.monotonic()
            metrics = {**metrics, "wall_sec": wall_end - wall_start}
            wall_start = wall_end
            current = self.cuda_snapshot()
            return dict(tag(name, retry, "exit0", None, self.cuda, self.device,
                            (unit, "+".join(group), arm, phase, rep)), **metrics,
                        peak_allocated=current["peak_allocated"], peak_reserved=current["peak_reserved"])
        if unit == "sft":
            check_student_device()
            wall_start = wait_for_go()
            begin("sft", 0)
            r = self.registration
            result = sft._measure_sft(arm, self.base, dict(r.get("sft_settings", {}),
                                      fraction=fraction, alloc_conf=boot.ALLOC_CONF),
                                      rb1={**self.rb1, "released": True}, fixture=r["sft_fixture"],
                                      plan=r["sft_plan"], snapshot=r["snapshot"])
            yield record("sft", 0, result)
            return
        configuration = self.cands[decision["form"]] if name == "EVALPEAK" else self.cands[name]
        student = self.ops.load_student(arm=arm, base=self.base, snapshot_bytes=self.artifacts["snapshot"])
        check_student_device()
        pool = None
        completed = False
        try:
            if arm == "monitor":
                os.environ["OMP_NUM_THREADS"] = "1"
                nproc = self.runtime.get("nproc", self.rb1["boot"].get("nproc"))
                n_gpu = self.runtime.get("n_gpu", 1)
                pool = statesrc._make_monitor_pool(min(nproc - n_gpu - 1, 8),
                                                  self.tokenizer)
                student.monitor_pool = pool
            if unit == "train":
                self.step(arm, student, configuration, 0, warmup=True)
                if observe_phase is not None:
                    self.ops.synchronize(phase="warmup", rep=0)
            wall_start = wait_for_go()
            if unit == "train":
                begin("step", 1)
                metrics = self.step(arm, student, configuration, 1)
                step = record("step", 1, metrics)
                if name != "EVALPEAK":
                    yield step
            begin("evalpeak" if name == "EVALPEAK" else "eval", 0)
            if name == "EVALPEAK":
                event = dict(schema_version=1, event="eval_started", pid=pid,
                             request_sha256=request_sha256, slot=[unit, "+".join(group), arm, "evalpeak", 0])
                emit_eval_started(raw(event))
            evaluation = self.evaluate(name, unit, arm, group, student, fraction, configuration)
            yield record("evalpeak" if name == "EVALPEAK" else "eval", 0, evaluation)
            if name != "EVALPEAK":
                begin("step", 2)
                yield record("step", 2, self.step(arm, student, configuration, 2))
            completed = True
        finally:
            if pool is not None:
                if completed:
                    pool.close()
                else:
                    pool.terminate()
                pool.join()

    def group(self, name, retry, unit, group, decision, override):
        runtime_check(self.ops, self.expected)
        if self.ops.foreign_compute():
            raise SystemExit("GROUP_OVERLAP")
        children, expected = {}, {}
        prefix = f"{name}-{retry}-{unit}-{'_'.join(group)}"
        for arm in group:
            path = self.root / f"{prefix}-{arm}-request.json"
            phases = [("sft", 0)] if unit == "sft" else (
                [("evalpeak", 0)] if name == "EVALPEAK" else [("step", 1), ("eval", 0), ("step", 2)])
            expected[arm] = {(unit, "+".join(group), arm, phase, rep) for phase, rep in phases}
            request = dict(schema_version=1, candidate=name, retry_index=retry, unit=unit,
                           group=list(group), arm=arm, slots=sorted(expected[arm]),
                           fixture_sha256=self.registration["m0_measurement"]["sha256"],
                           fixture_ref=_wire_ref(self.registration["m0_measurement"]),
                           artifacts={key: _wire_ref(self.registration[key]) for key in self.artifacts},
                           attempt_id=getattr(self.ops, "attempt_id", self.runtime.get("attempt_id")),
                           rev=getattr(self.ops, "rev", self.runtime.get("rev")), boot_id=self.expected[0],
                           device_id=self.expected[1], revision=self.expected[2], fraction_override=override,
                           decision=decision, result_path=str(self.root / f"{prefix}-{arm}-result.json"))
            data = raw(request)
            post(path, data)
            python = self.runtime.get("student_python", getattr(self.ops, "student_python", sys.executable))
            argv = [str(python), "-m", "cmsi.m0run", "--child-request",
                    str(path), "--request-sha256", sha(data)]
            children[arm] = {"argv": argv, "cwd": _ROOT}
        def collect_samples(go_at, finishes, sample_at):
            limit = max(finishes, default=go_at)
            return [sample_at(go_at + i * _POLL_S) for i in range(int((limit - go_at) / _POLL_S) + 1)]
        request = dict(candidate=name, retry_index=retry, unit=unit, arms=group,
                       sample_period=_POLL_S, collect_samples=collect_samples)
        def run_arm(arm, **channel):
            return self.worker(name, retry, unit, group, arm, decision, override,
                               request_sha256=children[arm]["argv"][6], **channel)
        try:
            launched = self.ops.launch_group(request, run_arm, children=children)
        finally:
            runtime_check(self.ops, self.expected)
            released = self.release()
        peak = max((self.gpu_snapshot(sample)["device_used"] for sample in launched["nvml_samples"]), default=None)
        if set(launched["arms"]) != set(expected):
            raise SystemExit("M0_SCHEMA")
        rows, failures = [], []
        rc0 = True
        for arm, evidence in launched["arms"].items():
            data, rc = evidence["result_bytes"], evidence["returncode"]
            if type(rc) is not int or type(evidence["pid"]) is not int or evidence["pid"] <= 0:
                raise SystemExit("M0_SCHEMA")
            if data is not None and type(data) is not bytes:
                raise SystemExit("M0_SCHEMA")
            self.diag.append(dict(candidate=name, retry=retry, arm=arm, wait=rc, pid=evidence["pid"],
                                  sha=sha(data) if data is not None else None))
            diagnostic = evidence.get("diagnostics")
            if diagnostic is not None:
                if (not isinstance(diagnostic.get("evidence"), list)
                        or not isinstance(diagnostic.get("versions"), list)
                        or any(not isinstance(item, dict) for item in diagnostic["evidence"])):
                    raise SystemExit("M0_SCHEMA")
                try:
                    versions = [_VersionEvidence(**item) for item in diagnostic["versions"]]
                except TypeError:
                    raise SystemExit("M0_SCHEMA")
                self.versions.extend(versions)
                self.diag.extend(diagnostic["evidence"])
            rc0 &= rc == 0
            events = evidence["eval_events"]
            entered = False
            if events:
                try:
                    [event_bytes] = events
                    event = decode(event_bytes)
                    valid = (name == "EVALPEAK" and type(event_bytes) is bytes
                             and type(event["schema_version"]) is int and event["schema_version"] == 1
                             and event["event"] == "eval_started"
                             and type(event["pid"]) is int and event["pid"] == evidence["pid"]
                             and event["request_sha256"] == children[arm]["argv"][6]
                             and type(event["slot"][-1]) is int
                             and tuple(event["slot"]) in expected[arm])
                    if not valid:
                        raise ValueError("bad evaluation entry")
                    entered = True
                    self.diag.append(dict(eval_entry_sha=sha(event_bytes), pid=evidence["pid"]))
                except (ValueError, KeyError, TypeError, IndexError):
                    raise SystemExit("M0_SCHEMA")
            failure = None
            if data is not None:
                try:
                    value = decode(data)
                    if set(value) != {"schema_version", "request_sha256", "pid", "rows", "failure"}:
                        raise ValueError("result fields")
                    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
                        raise ValueError("schema")
                    if type(value["pid"]) is not int or value["pid"] != evidence["pid"]:
                        raise ValueError("pid")
                    if value["request_sha256"] != children[arm]["argv"][6]:
                        raise ValueError("sha")
                    if not isinstance(value["rows"], list):
                        raise ValueError("child rows")
                    seen = set()
                    for row in value["rows"]:
                        slot = tuple(row[key] for key in m0._SLOT)
                        if (slot not in expected[arm] or slot in seen or row["candidate"] != name
                                or row["retry_index"] != retry or row["outcome"] != "exit0"):
                            raise ValueError("row slot")
                        if (row["device_total"], row["cuda_total"]) != (self.device, self.cuda):
                            raise ValueError("row totals")
                        seen.add(slot)
                        measured = dict(row, release_ok=released, device_used_peak=peak)
                        m0._check_row(measured, len(rows), m0.RULE_VERSION, {name: expected[arm]})
                        rows.append(measured)
                    failure = value["failure"]
                    if failure is not None:
                        code, oom = failure["code"], failure["oom"]
                        slot = failure["slot"]
                        if (rc == 0 or code not in _STOP_CODES or type(oom) is not bool
                                or (oom and code not in {"EVAL_MEM_EXCEEDED", "CUDA_OOM"})
                                or (code == "CUDA_OOM" and not oom) or failure["boundary"] not in {"child", "eval"}
                                or not isinstance(slot, list) or len(slot) != 5 or type(slot[-1]) is not int
                                or tuple(slot) not in expected[arm] - seen
                                or not isinstance(failure["details"], dict)):
                            raise ValueError("child failure")
                except (ValueError, KeyError, TypeError):
                    raise SystemExit("M0_SCHEMA")
            if failure:
                if failure["code"] == "CACHE_LEAK":
                    failure["details"]["device_used"] = peak
                self.diag.append(failure)
                token, oom = failure["code"], failure["oom"]
                if name == "EVALPEAK":
                    if failure["boundary"] == "eval" and entered and token != "M0_WORK_MISMATCH":
                        failures.append("M0_FAIL")
                    else:
                        failures.append(token)
                else:
                    rows.append(tag(name, retry, "fail", token, self.cuda, self.device, failure["slot"], oom))
            elif rc != 0:
                if evidence.get("boundary") == "not-started":
                    continue
                if evidence.get("boundary") == "prepare":
                    failures.append(1)
                elif name == "EVALPEAK" and entered:
                    failures.append("M0_FAIL")
                elif name != "EVALPEAK":
                    remaining = expected[arm] - {m0._slot(row) for row in rows}
                    if not remaining:
                        raise SystemExit("M0_SCHEMA")
                    rows.append(tag(name, retry, "fail", "UNKNOWN_EXIT", self.cuda, self.device,
                                    min(remaining)))
                else:
                    failures.append(1)
        if not rows and not failures and not rc0:
            if name == "EVALPEAK":
                failures.append(1)
            else:
                slot = min(slot for slots in expected.values() for slot in slots)
                rows.append(tag(name, retry, "fail", "UNKNOWN_EXIT", self.cuda, self.device, slot))
        if name == "EVALPEAK":
            if failures:
                raise SystemExit("M0_FAIL" if "M0_FAIL" in failures else failures[0])
            first = self.peak_plan(unit, group)[0][:1]
            width = len(first[0])
            if any((row.get("n_eval_rows"), row.get("B_eval_actual"), row.get("n_eval_batches"),
                    row.get("n_gen_tokens_eval"), row.get("eval_plan_sha256"))
                   != (width, width, 1, width * 768, sha(raw(first))) for row in rows):
                raise SystemExit("M0_WORK_MISMATCH")
            actual_f = override if override is not None else boot.FRACTION_TABLE[len(group)]
            fraction = Fraction(str(actual_f))
            violations = [row for row in rows if 100 * row["device_used_peak"] > 92 * self.device
                          or Fraction(str(row["peak_reserved"])) > fraction * self.cuda]
            if violations:
                for row in violations:
                    self.diag.append(dict(slot=m0._slot(row), boundary="parent", code="EVAL_MEM_EXCEEDED", oom=False,
                                          details=dict(f_actual=actual_f, cuda_total=self.cuda, device_total=self.device,
                                                       reserved=row["peak_reserved"], device_used=row["device_used_peak"])))
                raise SystemExit("M0_FAIL")
            if len(rows) != sum(map(len, expected.values())):
                raise SystemExit("M0_ORDER")
        elif failures:
            raise SystemExit(failures[0])
        return rows, released, rc0

    def measure(self, name, retry, decision=None, override=None):
        if (type(retry) is not int or retry not in (0, 1)
                or (name == "EVALPEAK" and retry != 0)
                or (name != "EVALPEAK" and name not in m0.CANDS)):
            raise SystemExit("M0_ORDER")
        groups = self.schedule(name, decision)
        if not groups:
            return [tag(name, retry, "infeasible", "TOKENS_LT_EXAMPLE", self.cuda, self.device)]
        result = []
        exited = True
        for i, (unit, group) in enumerate(groups):
            rows, self.release_ok, rc0 = self.group(name, retry, unit, group, decision, override)
            result.extend(rows)
            exited &= rc0
            if name != "EVALPEAK" and any(row["outcome"] == "fail" for row in rows):
                explicit = any(not row["oom"] and row["error_code"] not in _TECH_ERRORS
                               for row in rows if row["outcome"] == "fail")
                if explicit or self.release_ok:
                    return result
            if not self.release_ok and i + 1 < len(groups):
                self.stopped_before_last = True
                return result
        if not result and exited:
            return [tag(name, retry, "fail", "MEASURE_ABSENT", self.cuda, self.device)]
        return result


def measure(candidate, **kw) -> list:
    """Measure one candidate/retry using the current approved R0 context."""
    override = _isolated_fraction(kw.get("f_override"))
    attempt = kw.get("_attempt")
    standalone = attempt is None
    if standalone:
        attempt = _setup(kw)
    try:
        rows = attempt.measure(candidate, kw.get("retry_index", 0), kw.get("decision"), override)
        if standalone:
            attempt.rows.extend(rows)
            stop = [(m0._slot(row), row["error_code"]) for row in rows if row["outcome"] == "fail"
                    and row["error_code"] not in _TECH_ERRORS and not row["oom"] and row["error_code"] != "EVAL_MEM_EXCEEDED"]
            if stop:
                raise SystemExit(min(stop)[1])
        return rows
    finally:
        if standalone:
            attempt.save()


def _setup(kw):
    attempt = _Attempt(kw["_ops"], kw["rb1"], Path(kw["run_dir"]), kw["runtime"], kw["registration"], kw["reg"])
    if not attempt.root.is_absolute():
        raise ValueError("M0 run directory must be absolute")
    attempt.prepare()
    return attempt


def _run_m0(*, _ops, rb1, run_dir, runtime, registration, reg, f_override=None) -> bytes:
    override = _isolated_fraction(f_override)
    if override is not None and (Path(run_dir) / "m0_decision.json").exists():
        raise SystemExit("M0_ORDER")
    kw = dict(_ops=_ops, rb1=rb1, run_dir=run_dir, runtime=runtime, registration=registration, reg=reg,
              f_override=override)
    attempt = _setup(kw)
    visited = set()
    try:
        while todo := m0.next_candidate(attempt.rows):
            if todo in visited:
                raise SystemExit("M0_ORDER")
            visited.add(todo)
            name, retry = todo
            if name in attempt.cands and not attempt.cands[name]["feasible"]:
                attempt.rows.append(tag(name, retry, "infeasible", "TOKENS_LT_EXAMPLE", attempt.cuda, attempt.device))
            else:
                attempt.rows.extend(measure(name, **kw, retry_index=retry, _attempt=attempt))
            if attempt.stopped_before_last:
                raise SystemExit("M0_RESIDUAL")
            m0.check_work(attempt.rows, attempt.reg)
            if not attempt.release_ok:
                raise SystemExit("M0_RESIDUAL")
        pending = decode(m0.select_m0(attempt.rows, m0.RULE_VERSION))
        attempt.rows.extend(measure("EVALPEAK", **kw, retry_index=0, decision=pending, _attempt=attempt))
        if attempt.stopped_before_last:
            raise SystemExit("M0_RESIDUAL")
        m0.check_work(attempt.rows, attempt.reg)
        decision = m0.select_m0(attempt.rows, m0.RULE_VERSION)
        final = decode(decision)
        if final["evalpeak"] != "pass":
            raise SystemExit("M0_ORDER")
        if not attempt.release_ok:
            raise SystemExit("M0_RESIDUAL")
        attempt.diag.append({"verdicts": final["verdicts"]})
    except SystemExit as error:
        token = error.code.partition(":")[0] if isinstance(error.code, str) else error.code
        attempt.diag.append({"stop": token})
        raise
    finally:
        attempt.save()
    if override is None:
        runtime_check(attempt.ops, attempt.expected)
        if not attempt.ops.verify_current_rb1(attempt.rb1, run_dir=attempt.root, runtime=attempt.runtime):
            raise SystemExit(1)
        post(attempt.root / "m0_decision.json", decision)
    return decision


def _student_request(path, digest):
    if not path.is_absolute() or path.resolve() != path or not path.name.endswith("-request.json"):
        raise ValueError("invalid M0 request path")
    if barrier.HEX64.fullmatch(digest) is None:
        raise ValueError("invalid M0 request digest")
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError("M0 request digest mismatch")
    request = decode(data.decode("utf-8"))
    result = path.with_name(path.name.removesuffix("-request.json") + "-result.json")
    if (not isinstance(request, dict) or type(request.get("schema_version")) is not int
            or request["schema_version"] != 1 or Path(request["result_path"]) != result
            or request["fixture_sha256"] != request["fixture_ref"]["sha256"]):
        raise ValueError("invalid M0 child request")
    return request, result


def _read_control(arm, stream, messages):
    try:
        while data := stream.readline(_MAX_FRAME):
            messages.put((arm, data))
            if not data.endswith(b"\n"):
                return
    finally:
        messages.put((arm, None))


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    def _win32(name, result, *arguments):
        function = getattr(_kernel, name)
        function.restype = result
        function.argtypes = arguments
        return function

    _create_job = _win32("CreateJobObjectW", wintypes.HANDLE, wintypes.LPVOID, wintypes.LPCWSTR)
    _open_process = _win32("OpenProcess", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _open_thread = _win32("OpenThread", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _close = _win32("CloseHandle", wintypes.BOOL, wintypes.HANDLE)
    _assign = _win32("AssignProcessToJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.HANDLE)
    _resume = _win32("ResumeThread", wintypes.DWORD, wintypes.HANDLE)
    _terminate = _win32("TerminateJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.UINT)
    _query = _win32("QueryInformationJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.INT,
                    wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID)

    _CREATE_SUSPENDED = 0x00000004
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SET_QUOTA = 0x0100
    _THREAD_SUSPEND_RESUME = 0x0002
    _BASIC_ACCOUNTING = 1

    class _JobAccounting(ctypes.Structure):
        _fields_ = [(name, ctypes.c_int64) for name in ("total_user", "total_kernel", "period_user", "period_kernel")]
        _fields_ += [(name, wintypes.DWORD) for name in ("page_faults", "total", "active", "terminated")]

    class _WindowsJob:
        def __init__(self):
            self.handle = _create_job(None, None)
            if not self.handle:
                raise ctypes.WinError(ctypes.get_last_error())

        def attach(self, pid):
            process = _open_process(_PROCESS_TERMINATE | _PROCESS_SET_QUOTA, False, pid)
            if not process:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not _assign(self.handle, process):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                _close(process)
            # CREATE_SUSPENDED keeps the sole initial thread from running before assignment.
            [initial_thread] = psutil.Process(pid).threads()
            thread = _open_thread(_THREAD_SUSPEND_RESUME, False, initial_thread.id)
            if not thread:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if _resume(thread) == 0xFFFFFFFF:
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                _close(thread)

        def active(self):
            accounting = _JobAccounting()
            if not _query(self.handle, _BASIC_ACCOUNTING, ctypes.byref(accounting), ctypes.sizeof(accounting), None):
                raise ctypes.WinError(ctypes.get_last_error())
            return accounting.active

        def terminate(self):
            if self.active() and not _terminate(self.handle, 1):
                raise ctypes.WinError(ctypes.get_last_error())

        def close(self):
            _close(self.handle)


def _live_in_group(group):
    for pid in psutil.pids():
        try:
            if os.getpgid(pid) == group and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                return True
        except (ProcessLookupError, psutil.NoSuchProcess):
            continue
    return False


class _StudentProcess:
    """Own the group independently of the original child's wait status."""

    def __init__(self, argv, *, cwd, env):
        self._job = _WindowsJob() if os.name == "nt" else None
        options = ({"creationflags": _CREATE_SUSPENDED | subprocess.CREATE_NO_WINDOW} if self._job
                   else {"start_new_session": True})
        self.process = None
        self._closed = False
        try:
            self.process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **options)
            if self._job:
                self._job.attach(self.process.pid)
        except BaseException:
            try:
                if self.process is not None:
                    self.process.kill()
                    self.process.wait(timeout=_REAP_S)
                    self.process.stdin.close()
                    self.process.stdout.close()
            finally:
                if self._job:
                    self._job.close()
            raise

    def reap(self):
        if self._closed:
            return
        self._closed = True
        deadline = monotonic() + _REAP_S
        try:
            if self._job:
                self._job.terminate()
            else:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.process.wait(timeout=max(0, deadline - monotonic()))
            while self._job.active() if self._job else _live_in_group(self.process.pid):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired("M0 student process tree", _REAP_S)
                sleep(min(0.02, remaining))
        finally:
            if self._job:
                self._job.close()


def _wait_for_student_exit(process):
    try:
        process.wait(timeout=.5)
    except subprocess.TimeoutExpired:
        return False
    return True


def _student_pipe_closed(process, error):
    # Windows can report EINVAL on a buffered pipe whose reader has already exited.
    return (error.errno == EPIPE or os.name == "nt" and error.errno == EINVAL) and _wait_for_student_exit(process)


def _finish_student(scope, reader):
    try:
        scope.reap()
    finally:
        if reader.ident is not None:
            reader.join(timeout=1)
        try:
            scope.process.stdin.close()
        except OSError as error:
            if not _student_pipe_closed(scope.process, error):
                raise
        finally:
            if not reader.is_alive():
                scope.process.stdout.close()


class _StudentProcessTransport:
    """Run approved argv with one PID/SHA-bound control stream per student."""

    def __init__(self, *, factory, gpu_query, env=None, timeout_s=3600):
        self.factory = factory
        self.gpu_query = gpu_query
        self.env = dict(os.environ if env is None else env)
        self.timeout_s = timeout_s

    def launch_group(self, request, run_arm, *, children):
        # run_arm is the in-process simulation hook, unused by a real child.
        arms = tuple(request["arms"])
        label = "+".join(arms)
        env = {**self.env, _STUDENT_FACTORY_ENV: self.factory, "CMSI_GROUP": label,
               "CMSI_N_ALIVE": str(len(arms)), "CMSI_F": str(boot.FRACTION_TABLE[len(arms)]),
               "PYTORCH_CUDA_ALLOC_CONF": boot.ALLOC_CONF}
        messages = Queue()
        scopes, processes, results, digests, student_pids = {}, {}, {}, {}, {}
        ready, eof, cancelled, completed = set(), set(), set(), set()
        hello_exits = set()
        startup_failed = False
        events, diagnostics = {arm: [] for arm in arms}, {}
        go_at, next_sample, samples = None, None, []
        deadline = monotonic() + self.timeout_s
        with ExitStack() as cleanup:
            for arm in arms:
                argv = children[arm]["argv"]
                _, target = _student_request(Path(argv[4]), argv[6])
                if target.exists():
                    raise ValueError("M0 subprocess result path already exists")
                scope = _StudentProcess(argv, cwd=children[arm]["cwd"], env=env)
                process = scope.process
                scopes[arm] = scope
                processes[arm], results[arm], digests[arm] = process, target, argv[6]
                reader = Thread(target=_read_control, args=(arm, process.stdout, messages), daemon=True)
                cleanup.callback(_finish_student, scope, reader)
                reader.start()

            def stop_startup(failed):
                nonlocal startup_failed
                startup_failed = True
                for arm, process in processes.items():
                    if arm not in failed and process.poll() is None:
                        cancelled.add(arm)
                        scopes[arm].reap()

            def record_hello_exit(arm):
                hello_exits.add(arm)
                if not startup_failed:
                    stop_startup({arm})

            until = request["sample_period"]
            while len(eof) < len(arms):
                # An exited student can leave descendants holding its pipe open.
                exited = {arm for arm, process in processes.items() if process.poll() is not None}
                for arm in exited:
                    scopes[arm].reap()
                if exited and go_at is None and not startup_failed:
                    stop_startup(exited)
                now = monotonic()
                if now >= deadline:
                    raise subprocess.TimeoutExpired("M0 student group", self.timeout_s)
                if next_sample is not None and now >= next_sample:
                    if any(process.poll() is None for process in processes.values()):
                        samples.append(self.gpu_query())
                    next_sample = monotonic() + until
                wait = min(0.1, deadline - now)
                if next_sample is not None:
                    wait = max(0, min(wait, next_sample - monotonic()))
                try:
                    arm, data = messages.get(timeout=wait)
                except Empty:
                    continue
                if data is None:
                    eof.add(arm)
                    if go_at is None and not startup_failed:
                        stop_startup({arm})
                    continue
                if arm in cancelled:
                    continue
                try:
                    frame = decode(data.decode("utf-8"))
                    if (not data.endswith(b"\n") or type(frame["schema_version"]) is not int
                            or frame["schema_version"] != 1 or type(frame["pid"]) is not int
                            or frame["pid"] <= 0 or frame["request_sha256"] != digests[arm]):
                        raise ValueError("M0 control frame identity")
                    event, pid = frame["event"], frame["pid"]
                    process = processes[arm]
                    if event == "hello" and arm not in student_pids and go_at is None:
                        if pid in student_pids.values():
                            raise ValueError("M0 student PID is already assigned")
                        # Windows venvs launch the interpreter through a forwarding process.
                        try:
                            unassigned = pid != process.pid and (os.name != "nt" or psutil.Process(pid).ppid() != process.pid)
                        except psutil.NoSuchProcess:
                            if not _wait_for_student_exit(process):
                                raise
                            record_hello_exit(arm)
                            continue
                        if unassigned:
                            raise ValueError("M0 student is not the assigned process")
                        student_pids[arm] = pid
                        if process.poll() is not None:
                            record_hello_exit(arm)
                            continue
                        try:
                            process.stdin.write(raw({"accepted": True}) + b"\n")
                            process.stdin.flush()
                        except OSError as error:
                            if not _student_pipe_closed(process, error):
                                raise
                            record_hello_exit(arm)
                        continue
                    if pid != student_pids.get(arm):
                        raise ValueError("M0 control frame PID changed")
                    if event == "ready" and go_at is None and arm not in ready:
                        ready.add(arm)
                    elif event == "eval_started" and go_at is not None and arm in ready and not events[arm]:
                        events[arm].append(data.rstrip(b"\n"))
                    elif event == "diagnostics" and arm not in diagnostics:
                        diagnostics[arm] = frame
                    elif (event == "finished" and go_at is not None and arm in ready
                          and arm in diagnostics and arm not in completed):
                        samples.append(self.gpu_query())
                        completed.add(arm)
                        try:
                            process.stdin.write(raw({"sampled": True}) + b"\n")
                            process.stdin.close()
                        except BrokenPipeError:
                            pass  # The OS receipt still accounts for this child's exit.
                    else:
                        raise ValueError("unordered or unknown M0 control frame")
                except (ValueError, KeyError, TypeError, psutil.NoSuchProcess):
                    raise SystemExit("M0_SCHEMA")
                if len(ready) == len(arms) and not startup_failed and go_at is None:
                    exited = {arm for arm, process in processes.items() if process.poll() is not None}
                    if exited:
                        stop_startup(exited)
                        continue
                    go_at = monotonic()
                    samples.append(self.gpu_query())
                    next_sample = go_at + until
                    command = raw({"go_at": go_at, "sample_at_completion": True}) + b"\n"
                    for process in processes.values():
                        try:
                            process.stdin.write(command)
                            process.stdin.flush()
                        except BrokenPipeError:
                            pass  # Preserve the independent OS exit of the failed arm.
            receipts = {}
            for arm, process in processes.items():
                rc = process.wait(timeout=max(0.1, deadline - monotonic()))
                path = results[arm]
                data = path.read_bytes() if path.exists() else None
                if go_at is not None and rc == 0 and data is not None and arm not in completed:
                    raise SystemExit("M0_SCHEMA")
                boundary = None
                if go_at is None:
                    if arm in cancelled:
                        boundary = "not-started"
                    else:
                        boundary = "pre-go-exit" if arm in ready or arm in hello_exits else "prepare"
                receipts[arm] = {"returncode": rc, "pid": student_pids.get(arm, process.pid), "result_bytes": data,
                                 "eval_events": tuple(events[arm]), "boundary": boundary,
                                 "diagnostics": diagnostics.get(arm)}
            return {"arms": receipts, "nvml_samples": samples, "go_at": go_at}


def _student_factory(qualified):
    module, sep, attribute = qualified.partition(":")
    if not sep or not all(part.isidentifier() for part in module.split(".")) or not attribute.isidentifier():
        raise ValueError("invalid approved M0 student factory")
    return getattr(import_module(module), attribute)


def _bind_student_request(attempt, request):
    name, retry, unit, group, arm = (request[key] for key in ("candidate", "retry_index", "unit", "group", "arm"))
    group = tuple(group)
    if ((request["boot_id"], request["device_id"], request["revision"]) != attempt.expected
            or request["attempt_id"] != getattr(attempt.ops, "attempt_id", attempt.runtime.get("attempt_id"))
            or request["rev"] != getattr(attempt.ops, "rev", attempt.runtime.get("rev"))
            or not _same_ref(request["fixture_ref"], attempt.registration["m0_measurement"])
            or not all(_same_ref(request["artifacts"][key], attempt.registration[key]) for key in _INITIAL_REFS)):
        raise ValueError("M0 child request differs from approved context")
    decision = request["decision"]
    if (type(retry) is not int or retry not in (0, 1) or (name == "EVALPEAK" and retry != 0)
            or arm not in group or (unit, group) not in attempt.schedule(name, decision)):
        raise ValueError("M0 child request does not select an approved group")
    slots = {(unit, "+".join(group), arm, "evalpeak", 0)} if name == "EVALPEAK" else {
        slot for slot in m0._scheduled(name) if slot[:3] == (unit, "+".join(group), arm)
    }
    if _evidence_json(request["slots"]) != _evidence_json(sorted(slots)):
        raise ValueError("M0 child request has unapproved slots")
    return name, retry, unit, group, arm


def _child_failure(error, *, phase, slots, rows):
    eval_phase = phase[0] in ("eval", "evalpeak")
    cause = error
    seen = set()
    while cause is not None and id(cause) not in seen and not isinstance(cause, torch.cuda.OutOfMemoryError):
        seen.add(id(cause))
        cause = cause.__cause__
    oom = isinstance(cause, torch.cuda.OutOfMemoryError)
    if oom:
        code = "EVAL_MEM_EXCEEDED" if eval_phase else "CUDA_OOM"
    elif isinstance(error, SystemExit) and isinstance(error.code, str):
        code = error.code.partition(":")[0]
    else:
        return None
    if code not in _STOP_CODES:
        return None
    slots = sorted(set(map(tuple, slots)) - {m0._slot(row) for row in rows})
    if not slots:
        return None
    slot = next((slot for slot in slots if slot[-2:] == phase), slots[0])
    detail_names = ("alloc_before", "alloc_after", "sampled_rows", "sampled_units", "reserved",
                    "f_actual", "cuda_total", "device_total", "device_used")
    details = {key: getattr(error, key) for key in detail_names if hasattr(error, key)}
    return {"slot": slot, "boundary": "eval" if eval_phase else "child", "code": code, "oom": oom, "details": details}


def _run_student(request, digest, result_path, *, factory, channel, go_stream):
    pid = os.getpid()
    identity = {"schema_version": 1, "pid": pid, "request_sha256": digest}
    phase = None, None
    attempt, rows, failure, rc = None, [], None, 0
    evidence_start = 0
    sample_at_completion = False

    def send(data):
        if not data or len(data) >= _MAX_FRAME or b"\n" in data:
            raise ValueError("invalid M0 control frame")
        channel.write(data + b"\n")
        channel.flush()

    def wait_for_go():
        nonlocal sample_at_completion
        send(raw(dict(identity, event="ready")))
        data = go_stream.readline(_MAX_FRAME)
        if not data.endswith(b"\n"):
            raise ValueError("missing M0 group GO")
        command = decode(data.decode("utf-8"))
        go = command["go_at"]
        if type(go) not in (int, float) or not 0 < go <= monotonic():
            raise ValueError("invalid M0 group GO")
        sample_at_completion = command.get("sample_at_completion") is True
        return go

    def started(name, rep):
        nonlocal phase
        phase = name, rep

    send(raw(dict(identity, event="hello")))
    if decode(go_stream.readline(_MAX_FRAME)).get("accepted") is not True:
        raise ValueError("M0 student identity was not accepted")
    try:
        context = factory(request)
        attempt = _setup(context)
        evidence_start = len(attempt.diag)
        if attempt.root != result_path.parent:
            raise ValueError("M0 child run directory differs from approval")
        identity_args = _bind_student_request(attempt, request)
        for operation in ("selected_cuda_uuid", "verify_student_device"):
            if not callable(getattr(attempt.ops, operation, None)):
                raise SystemExit("EVAL_DEVICE_MISMATCH")
        if not callable(getattr(attempt.ops, "reset_cuda_peaks", None)):
            raise ValueError("M0 student requires CUDA peak reset")
        for row in attempt.worker(*identity_args, request["decision"], _isolated_fraction(request["fraction_override"]),
                                  pid=pid, request_sha256=digest, wait_for_go=wait_for_go, emit_eval_started=send,
                                  observe_phase=started):
            rows.append(row)
    except (SystemExit, RuntimeError, OSError, ValueError, KeyError, TypeError, PackageNotFoundError) as error:
        rc = 1
        failure = _child_failure(error, phase=phase, slots=request["slots"], rows=rows)
    post(result_path, raw(dict(identity, rows=rows, failure=failure)))
    if attempt is not None:
        send(raw(dict(identity, event="diagnostics", versions=[asdict(item) for item in attempt.versions
                                                               if item.source == "child.metadata"],
                      evidence=attempt.diag[evidence_start:])))
    if sample_at_completion:
        send(raw(dict(identity, event="finished")))
        if decode(go_stream.readline(_MAX_FRAME)).get("sampled") is not True:
            raise ValueError("missing final M0 NVML sample acknowledgement")
    return rc


def _student_main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--child-request", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    args = parser.parse_args(argv)
    request, output = _student_request(args.child_request, args.request_sha256)
    # Keep library stdout away from the protocol descriptor, including native extensions.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as control:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        factory = _student_factory(os.environ.get(_STUDENT_FACTORY_ENV, ""))
        return _run_student(request, args.request_sha256, output, factory=factory, channel=control,
                            go_stream=sys.stdin.buffer)


if __name__ == "__main__":
    raise SystemExit(_student_main())
