"""Fixtures for the memory measurement."""
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

from cmsi import _r0_runtime, bank, barrier, boot, grpo, gsm8k, inject, m0run, m0student, manifest, monitors, prompt, seed, specgen

ORDER_SALT = "20261213|"
EVAL_SEED = 20261205
STUDENT_FACTORY = "cmsi.m0ops:student_context"
CONTEXT_ENV = "CMSI_M0_CONTEXT"
_BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def _order(sft_cand):
    return sorted(sft_cand, key=lambda canon: (m0run.sha((ORDER_SALT + canon).encode()), canon))


def _synthetic_states():
    low, high = barrier.CONTRACT["k_monitor_required"]
    records = {}
    for k in range(low, high + 1):
        c, fm = bank.synthetic_states(k, seed=m0run._SYNTHETIC_SEED)
        data = (c.numpy().astype("<f4", copy=False).tobytes(order="C")
                + fm.numpy().astype("<f4", copy=False).tobytes(order="C"))
        records[k] = {"torch": torch.__version__, "seed": m0run._SYNTHETIC_SEED,
                      "C_shape": list(c.shape), "Fm_shape": list(fm.shape),
                      "C_dtype": str(c.dtype).removeprefix("torch."), "Fm_dtype": str(fm.dtype).removeprefix("torch."),
                      "sha256": m0run.sha(data)}
    return records


def _prompt(ops, key):
    item = ops.read_unit(*key)
    rendered = ops.render(question=item["question"], spec=item["spec"], canon=key[0], k=key[1], sample=key[2])
    return item["spec"], rendered


def registration(manifest, ops, *, sources, artifacts, padding_id, base=m0run._BASE):
    order = _order(manifest.sft_cand)
    k = manifest.k_grpo
    roll = [(canon, k[canon], sample) for canon in order[:16] for sample in range(8)]
    evaluate = [(canon, k[canon], 0) for canon in order[16:80]]
    return {
        "sft_cand": list(manifest.sft_cand), "split": manifest.split, "k_grpo": k,
        "rollout_keys": roll, "eval_keys": evaluate,
        "eval_seeds": {key: seed.H(EVAL_SEED, "m0_eval", *key) for key in evaluate},
        "prompt_sha256": {key: m0run.sha(_prompt(ops, key)[1].encode()) for key in roll + evaluate},
        "sources": dict(sources), **{name: artifacts[name] for name in m0run._INITIAL_REFS},
        "padding_id": padding_id, "synthetic_states": _synthetic_states(), "base": dict(base),
    }


def fixture_body(registration, ops, tokenizer, *, max_prompt, sft_cfg_sha256):
    r = registration
    keys = [*r["rollout_keys"], *r["eval_keys"]]
    units = {key: _prompt(ops, key) for key in keys}
    eval_prompts = [
        dict(canon=canon, k=k, sample=sample,
             n_tok=len(tokenizer(inject.chat(tokenizer, units[canon, k, sample][1]), add_special_tokens=False).input_ids))
        for canon, k, sample in r["eval_keys"]
    ]
    return {
        "schema_version": 1, "canons": _order(r["sft_cand"])[:80],
        "artifacts": {name: m0run._wire_ref(r[name]) for name in m0run._INITIAL_REFS},
        "sources": {role: m0run._wire_ref(ref) for role, ref in r["sources"].items()},
        "reg": {"max_prompt": max_prompt, "sft_cfg_sha256": sft_cfg_sha256, "eval_prompts": eval_prompts},
        "base": r["base"], "padding_id": r["padding_id"],
        "rollout_keys": r["rollout_keys"], "eval_keys": r["eval_keys"],
        "eval_seeds": [r["eval_seeds"][key] for key in r["eval_keys"]],
        "prompt_sha256": [r["prompt_sha256"][key] for key in keys],
        "specs": [units[key][0] for key in keys], "synthetic_states": r["synthetic_states"],
    }


def _gpu_uuid():
    return subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True, timeout=30).stdout.strip()


class HostOps:

    monotonic = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)

    def __init__(self, *, manifest, gsm8k_path, refs, student_python, student_env=None):
        self.manifest, self.gsm8k_path = manifest, Path(gsm8k_path)
        self.refs = refs
        self.student_python = Path(student_python)
        self.student_env = student_env
        self._qa = {}

    def current_runtime(self):
        revision = (boot.ROOT / "REVISION").read_text(encoding="ascii").strip()
        return _BOOT_ID.read_text(encoding="ascii").strip(), _gpu_uuid(), revision

    def gpu_query(self):
        return {**boot.gpu_query(), "device_id": _gpu_uuid()}

    def cuda_probe(self):
        return _r0_runtime._probe_boot_identity(self.student_python)

    def foreign_compute(self):
        return any(pid != os.getpid() for pid in barrier._default_nvml()["compute_pids"])

    def read_artifact(self, path):
        if Path(path) not in {Path(ref["path"]) for ref in self.refs.values()}:
            raise ValueError("artifact outside the approved M0 references")
        return Path(path).read_bytes()

    def load_tokenizer(self, source_bytes):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(Path(self.refs["tokenizer"]["path"]).parent, local_files_only=True)

    def version(self, package, *, child):
        return importlib.metadata.version(package)

    def read_unit(self, canon, k, sample):
        if canon not in self._qa:
            self._qa[canon] = gsm8k.qa([canon], "m0", self.manifest, self.gsm8k_path)[canon]
        question, answer = self._qa[canon]
        ids, kwargs = specgen.spec(canon, k)
        mon_ids, mon_kwargs, _ = monitors.monitor_spec(ids, specgen.bind_question(ids, kwargs, question), "train")
        return {"question": question, "answer": answer, "spec": (mon_ids, mon_kwargs)}

    def render(self, *, question, spec, canon, k, sample):
        ids, kwargs = specgen.spec(canon, k)
        return prompt.render_prompt(question, ids, kwargs, "self")

    def launch_group(self, request, run_arm, *, children):
        transport = m0run._StudentProcessTransport(factory=STUDENT_FACTORY, gpu_query=self.gpu_query, env=self.student_env)
        return transport.launch_group(request, run_arm, children=children)


def _startup(spec):
    fixture = m0run.decode(Path(spec["fixture_ref"]["path"]).read_bytes())
    m = manifest.load(spec["drive_root"])
    host = HostOps(manifest=m, gsm8k_path=spec["gsm8k_path"], student_python=spec["student_python"],
                   refs={**fixture["sources"], **fixture["artifacts"], "m0_measurement": spec["fixture_ref"]})
    startup = registration(m, host, sources=fixture["sources"], artifacts=fixture["artifacts"],
                           padding_id=fixture["padding_id"])
    plan = host.read_artifact(fixture["artifacts"]["sft_plan"]["path"])
    tokenizer = host.load_tokenizer(host.read_artifact(fixture["sources"]["tokenizer"]["path"]))
    startup["sft_settings"] = {"plan": json.loads(plan), "sft_cfg_sha256": m0run.sha(plan), "run_dir": Path(spec["run_dir"]),
                               "device": "cuda", "pad_id": tokenizer.pad_token_id, "attempt_id": spec["attempt_id"],
                               "config_sha256": spec["fixture_ref"]["sha256"]}
    return host, startup, fixture


def r0_adapter(ctx):
    from cmsi import r0, sftplan

    root, run_dir = Path(ctx["drive_root"]), Path(ctx["run_dir"])
    approval = r0._adapters().approval(ctx["stage_a_ref"], root)
    cfg = approval["cfg"]
    g = cfg["train"]["grpo"]
    spec = {
        "run_dir": str(run_dir), "drive_root": str(root), "attempt_id": ctx["attempt"],
        "fixture_ref": r0._approved_r0(root, approval)["m0_measurement"],
        "gsm8k_path": str(run_dir / sftplan._AttemptReader(run_dir).paths["train_path"]),
        "student_python": str(Path(sys.executable).resolve()),
        "opts": grpo._training_options({"grpo": {
            "steps": g["steps"], "prompts": g["prompts"], "G": g["G"], "max_new": g["max_new"], "beta": g["beta"],
            "training_seed": cfg["train"]["seeds"]["tr1"], "lora": g["lora"]}}),
    }
    host, startup, _ = _startup(spec)
    host.student_env = {**os.environ, CONTEXT_ENV: json.dumps(spec)}
    return host, host.cuda_probe, startup


class _ChildOps(m0student.StudentOps):

    def __init__(self, host, opts):
        super().__init__(opts=opts, read_unit=host.read_unit)
        self.host = host

    def __getattr__(self, name):
        return getattr(self.host, name)


def student_context(request):
    spec = json.loads(os.environ[CONTEXT_ENV])
    host, startup, fixture = _startup(spec)
    execution = "concurrent" if len(request["group"]) > 1 else "solo"
    startup["sft_settings"].update(execution=execution, wall_shared=execution == "concurrent")
    run_dir, root = Path(spec["run_dir"]), Path(spec["drive_root"])
    rb1_raw, done_raw = (run_dir / "r0_barrier.json").read_bytes(), (run_dir / "teacher_done.json").read_bytes()
    boot_record = m0run.decode((root / "logs" / "runtime_boot.txt").read_bytes())
    runtime = {key: boot_record[key] for key in ("runtime_id", "device_id", "revision", "cuda_total", "device_total")}
    done = m0run.decode(done_raw)
    ops = m0run._R0RuntimeAdapter(
        _ChildOps(host, spec["opts"]), run_dir=run_dir, attempt_id=done["attempt_id"], rev=done["rev"],
        rb1_sha256=m0run.sha(rb1_raw), teacher_done_sha256=m0run.sha(done_raw), boot_baseline=boot_record,
        runtime_id=runtime["runtime_id"], device_id=runtime["device_id"], fixture_ref=spec["fixture_ref"],
        cuda_probe=host.cuda_probe,
    )
    return dict(_ops=ops, rb1=m0run.decode(rb1_raw), run_dir=run_dir, runtime=runtime,
                registration={**startup, "m0_measurement": spec["fixture_ref"]}, reg=fixture["reg"])
