"""GRPO training with the partial-credit reward (Section 3.5)."""
import argparse
from collections import Counter
from contextlib import nullcontext, suppress
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import pickle
import platform
import random
import re
import sys
import tempfile
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import torch

from . import bank as bank_io
from . import batchplan, boot, devsel, donor, fz, gsm8k, inject, localguard
from . import m0, manifest, mif, pilot2, rules, runio, score, specgen, statesrc, w1
from . import monitors as M
from .content import MARKERS, content_text
from .seed import H, SEED1

_SAMPLING = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
_OUTCOMES = {"completed", "scientific_stop", "paused"}


def example(tok, r, resp, state):
    prompt_ids = tok(inject.chat(tok, r["prompt"]), add_special_tokens=False).input_ids
    P, n = len(prompt_ids), len(resp)
    N = P + n
    if state is None:
        slots = 0
        types = torch.empty(0, dtype=torch.long, device="cpu")
    else:
        counters, features, types, mmask = state
        if (not isinstance(types, torch.Tensor) or not isinstance(mmask, torch.Tensor)
                or types.ndim != 1 or types.shape != mmask.shape):
            raise ValueError("example types and mmask must have the same slot axis")
        active = mmask == 1
        slots = int(active.sum().item())
        if not (active[:slots].all() and (mmask[slots:] == 0).all()):
            raise ValueError("active monitor slots must form a prefix")
        for history, shape in ((counters, (n, M.N_COUNTER)), (features, (n, slots, M.N_FEAT))):
            if (not isinstance(history, torch.Tensor) or history.shape != shape
                    or history.device.type != "cpu" or history.dtype != torch.float32):
                raise ValueError("replay history must match response length and active slots in CPU float32")
        types = types[:slots].to(device="cpu", dtype=torch.long)

    C = torch.zeros(N, M.N_COUNTER, dtype=torch.float32, device="cpu")
    Fm = torch.zeros(N, slots, M.N_FEAT, dtype=torch.float32, device="cpu")
    if state is not None:
        C[P - 1:N - 1], Fm[P - 1:N - 1] = counters, features
    return {"ids": prompt_ids + resp, "P": P, "C": C, "Fm": Fm, "types": types}


def _rollout_int(value):
    if isinstance(value, np.generic) and value.dtype.kind in ("i", "u"):
        return value.item()
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        scalar = value.item()
        if type(scalar) is int:
            return scalar
    return value


def rollout_batch(model, tok, arm, mods, jobs, *, step, m=None, bank=None, donor_seed=None, pool=None, max_new_tokens=768):
    if arm not in rules.ARMS:
        raise ValueError(f"unsupported GRPO arm: {arm!r}")
    conditional = arm != "lora"
    if conditional != (mods is not None):
        raise ValueError("monitor and donor require modulators; lora requires none")
    if conditional and mods.zero:
        raise AssertionError("ZERO_V3")
    if not jobs:
        raise ValueError("rollout requires at least one job")

    jobs = [(row, _rollout_int(sample)) for row, sample in jobs]
    prompts = [row["prompt"] for row, _ in jobs]
    if arm == "monitor":
        specs = []
        for row, _ in jobs:
            ids = row["ids"]
            bound = specgen.bind_question(ids, row["kwargs"], row["question"])
            mon_ids, mon_kwargs, _ = M.monitor_spec(ids, bound, "train")
            specs.append((mon_ids, mon_kwargs))
        source = statesrc.MonitorSource(specs, tok, pool=pool)
    elif arm == "donor":
        index, trajectories = bank
        profiles = donor.bank_profiles(trajectories)
        step = _rollout_int(step)
        table = []
        for row, sample in jobs:
            k = _rollout_int(row["k"])
            canon = donor.canon(row["key"])
            cands = donor.balance(donor.candidates(index, k, m.cluster[canon], "grpo", m),
                                  donor.slot_profile(row["ids"], row["kwargs"]), profiles)
            table.append(donor.pick(donor_seed, "grpo", canon, sample, step, k, cands))
        source = bank_io.DonorSource(trajectories, table)
    else:
        source = statesrc.NoState()

    histories = [] if conditional else None
    timing = {}
    texts, out_ids = inject.generate(model, tok, prompts, source=source, mods=mods,
                                     max_new_tokens=max_new_tokens,
                                     sampling={"temperature": 1.0, "top_k": 0, "top_p": 1.0},
                                     unit_seeds=None, states=histories, timing=timing)
    B = len(jobs)
    if len(texts) != B or len(out_ids) != B:
        raise ValueError("generation output row count does not match jobs")
    if conditional:
        if len(histories) != B:
            raise ValueError("generation history row count does not match jobs")
        types, mmask = source.types_mask()
        if (not isinstance(types, torch.Tensor) or not isinstance(mmask, torch.Tensor)
                or types.ndim != 2 or types.shape != mmask.shape or types.shape[0] != B):
            raise ValueError("source types and mmask must share the job and slot axes")

    records = []
    for i, ((row, sample), text, resp) in enumerate(zip(jobs, texts, out_ids, strict=True)):
        state = (*histories[i], types[i], mmask[i]) if conditional else None
        record = {"row": row, "sample": sample, "text": text, "resp_ids": resp,
                  "example": example(tok, row, resp, state)}
        if arm == "donor":
            record.update(donor_canon=table[i], fixed_count=source.fixed_counts[i],
                          live_count=source.live_counts[i])
        records.append(record)
    return records, timing


def collate_replay(exs, pad_id, dev, mods):
    ids, am, labels, C, Fm, types, mmask, pm = pilot2.collate(exs, pad_id, dev)
    next_valid = torch.zeros_like(am, dtype=torch.bool)
    next_valid[:, :-1] = am[:, 1:].bool()
    pm = pm.bool() & next_valid
    if mods is not None:
        dtype = mods.enc.kind.weight.dtype
        C, Fm, mmask = C.to(dtype=dtype), Fm.to(dtype=dtype), mmask.to(dtype=dtype)
    return [ids, am, labels, C, Fm, types, mmask, pm]


def _code(exc):
    return str(exc.code).split(":", 1)[0]


def _stop(code, detail=None):
    raise SystemExit(code if detail is None else f"{code}: {detail}")


def _sha(path):
    with Path(path).open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value):
    return devsel._json_bytes(value)


def _read_json(raw):
    def invalid_constant(value):
        raise ValueError(f"nonfinite JSON constant {value}")

    def checked_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON field")
        return result

    return json.loads(raw, parse_constant=invalid_constant, object_pairs_hook=checked_object)


def _read_record(path, code, detail):
    try:
        result = _read_json(Path(path).read_bytes())
        if type(result) is dict:
            return result
    except (FileNotFoundError, IsADirectoryError, ValueError):
        pass
    _stop(code, detail)


def _atomic(path, value, *, exit_record=False):
    raw = _json_bytes(value)
    temporary = None
    stage = "mkdir"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        stage = "mkstemp"
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        with os.fdopen(fd, "wb") as stream:
            stage = "write"
            if stream.write(raw) != len(raw):
                raise OSError("short write")
            stage = "flush"
            stream.flush()
            stage = "fsync"
            os.fsync(stream.fileno())
        stage = "replace"
        os.replace(temporary, path)
    except OSError as exc:
        if not exit_record:
            raise
        print(f"{value['code']}: {path.parent.name} exit.json {stage}: {exc}", file=sys.stderr)
        raise SystemExit(78) from exc
    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError as exc:
                if not exit_record:
                    raise
                print(f"{value['code']}: exit.json temporary cleanup: {exc}", file=sys.stderr)


def _guard_request(cfg, arm, rows):
    if arm not in rules.ARMS:
        raise ValueError("unknown GRPO arm")
    m = manifest.load(cfg["drive_root"])
    keys = [row["key"] for row in rows]
    audit = cfg.get("audit")
    phase = cfg.get("phase", "grpo")
    if audit is not None or phase == "confirm":
        localguard.guard_local(arm=arm, protocol="self", phase=phase, items={"manifest": m, "keys": keys})
    elif phase != "grpo":
        raise ValueError("unknown GRPO phase")
    else:
        m.guard(keys, "grpo")
    return m


def _bound_config(cfg):
    path = Path(cfg["run_dir"]) / "config.json"
    code = "GRPO_CONFIG_MISMATCH"
    if Path(cfg["config_path"]).resolve() != path.resolve():
        _stop(code, "config path")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != cfg["config_sha256"]:
        _stop(code, "config digest")
    try:
        config = _read_json(raw)
        attempt, drive_root, commit = (config[key] for key in ("attempt_id", "drive_root", "prereg_commit"))
        if (type(attempt) is not str or not attempt or cfg.get("attempt_id", attempt) != attempt
                or not Path(drive_root).is_absolute()
                or Path(drive_root).resolve() != Path(cfg["drive_root"]).resolve()
                or type(commit) is not str or re.fullmatch(r"[0-9a-f]{40}", commit) is None):
            _stop(code, "attempt, drive_root or prereg_commit")
    except (ValueError, TypeError, KeyError):
        _stop(code, "config format")
    return config


def _bound_bytes(path, reference, code):
    path = Path(path)
    try:
        if not isinstance(reference, dict):
            raise ValueError
        ref = Path(reference.get("ref", reference.get("path")))
        digest = reference.get("sha", reference.get("sha256"))
        if ".." in ref.parts or not ref.parts:
            raise ValueError
        if ref.is_absolute():
            matched = path.resolve() == ref.resolve()
        else:
            matched = path.parts[-len(ref.parts):] == ref.parts
        raw = path.read_bytes() if matched else None
        if raw is not None and sha256(raw).hexdigest() == digest:
            return raw
    except (TypeError, ValueError, FileNotFoundError, IsADirectoryError):
        pass
    _stop(code, path.name)


def _input_ref(config, key):
    return config.get("inputs", {}).get(key, config.get(key))


def _shared_f0a(run_dir, config):
    source, ref = config["inputs"]["f0a"], config.get("f0a")
    if not isinstance(ref, dict) or not isinstance(ref.get("path", ref.get("ref")), str):
        _stop("F0_STALE", "missing approved F0a reference")
    approved = _resolve_input(run_dir, ref, code="F0_STALE").resolve()
    if _resolve_input(run_dir, source, code="F0_STALE").resolve() != approved:
        _stop("F0_STALE", "F0a paths disagree")
    return approved, ref


def _verify_m0(cfg, config, decision):
    try:
        raw = Path(cfg["decision_path"]).read_bytes()
        original = _read_json(raw)
        binding = {key: original[key] for key in ("form", "sft", "gen_bs", "tokens", "B_eval")}
        applied = cfg.get("actual", decision)
        if (config["m0"] != {**binding, "decision_sha256": sha256(raw).hexdigest()}
                or original != decision
                or any(applied[key] != binding[key] for key in ("gen_bs", "tokens", "B_eval"))):
            _stop("M0_BINDING_MISMATCH")
    except (KeyError, TypeError, ValueError, FileNotFoundError):
        _stop("M0_BINDING_MISMATCH")


def _check_config(ctx):
    config, cfg, m = ctx.config, ctx.cfg, ctx.manifest
    expected = {"model": ctx.base["model"], "revision": ctx.base["revision"]}
    if (config.get("base") != ctx.base or config.get("tokenizer") != expected
            or config.get("manifest_sha256") != m.hashes["manifest"]):
        _stop("GRPO_CONFIG_MISMATCH", "registered model, tokenizer or manifest reference")
    _verify_m0(cfg, config, ctx.decision)


def _f0_context(ctx):
    cfg, config, m = ctx.cfg, ctx.config, ctx.manifest
    try:
        f0a_path, f0a_ref = Path(cfg["f0a_path"]), _input_ref(config, "f0a")
        if isinstance(config.get("inputs", {}).get("f0a"), str):
            approved, f0a_ref = _shared_f0a(ctx.run_dir, config)
            if f0a_path.resolve() != approved:
                _stop("F0_STALE", "F0a context path differs from approval")
            f0a_path = approved
        f0a_raw = _bound_bytes(f0a_path, f0a_ref, "F0_STALE")
        ctx.f0b = _read_json(_bound_bytes(cfg["f0b_path"], _input_ref(config, "f0b"), "F0_STALE"))
        if ctx.audit is not None:
            from cmsi import mathif_eval
            mathif_eval._fresh_audited(ctx.f0b, cfg["root"], cfg["tok_dir"], ctx.audit)
        else:
            fz.assert_fresh(ctx.f0b, cfg["root"], cfg["tok_dir"])
        f0a, f0a_sha = _read_json(f0a_raw), sha256(f0a_raw).hexdigest()
        if f0a_sha != ctx.f0b.get("f0a_sha"):
            _stop("F0_STALE", "F0b F0a digest")
        ref = ctx.f0b["passes"]["local"]
        relative = Path(ref["ref"])
        if relative.is_absolute() or ".." in relative.parts:
            _stop("F0_STALE", "local W1 reference")
        raw = _bound_bytes(Path(cfg["f0b_path"]).parent / relative, ref, "F0_STALE")
        entries = [(c, int(k), d) for c, k, d in (line.split("\t") for line in raw.decode("utf-8").splitlines())]
        if (entries != sorted(set(entries))
                or f0a["hashes"]["dev_select_k0"] != m.hashes["dev_select_k0"]):
            _stop("F0_STALE", "local W1 or dev_select k0")
        ctx.local_pass_sha = sha256(raw).hexdigest()
        ctx.tab = {"f0a": f0a, "f0a_sha": f0a_sha, "scope": "local", "pass_ref": ref,
                   "passed": frozenset(entries), "k0_keys": m.dev_select_k0}
        ctx.max_prompt = w1._ws2_f0a(ctx.tab, ctx.f0b)["max_prompt"]
    except (KeyError, TypeError, ValueError):
        _stop("F0_STALE", "F0 or W1 format")


def _f2_partition(ctx):
    cfg, m = ctx.cfg, ctx.manifest
    path = Path(cfg["f2_path"])
    code = "F2_MISMATCH"
    try:
        f2_raw = _bound_bytes(path, _input_ref(ctx.config, "f2"), code)
        f2 = _read_json(f2_raw)
        def child(key):
            record = f2[key]
            ref = Path(record.get("ref", record.get("path")))
            if ref.is_absolute() or ".." in ref.parts:
                _stop(code, key)
            return _bound_bytes(path.parent / ref, record, code)

        used = _read_json(child("used_keys"))
        rows_raw = child("grpo_rows")
        committed = [_read_json(line) for line in rows_raw.splitlines()]
        keys = [row["key"] for row in committed]
        m.guard(keys, "grpo")
        used_keys, grpo_keys = set(used), set(keys)
        if (len(used) != len(used_keys) or len(used) not in {900, 1200} or len(keys) != len(grpo_keys)
                or used_keys & grpo_keys or used_keys | grpo_keys != set(m.sft_cand)
                or [key for key in m.sft_cand if key in grpo_keys] != keys):
            _stop(code, "declared partition")
        by_k = Counter()
        for row in committed:
            key, k = row["key"], row["k_grpo"]
            if type(k) is not int or k != m.k_grpo[key]:
                _stop(code, "declared k")
            if row["spec_hash"] != specgen.spec_hash(*specgen.spec(key, k)):
                _stop(code, "declared spec")
            by_k[str(k)] += 1
        registered_counts = f2.get("k_counts", f2.get("n_grpo_by_k"))
        if (not isinstance(registered_counts, dict) or registered_counts.keys() != by_k.keys()
                or any(type(count) is not int or count != by_k[k] for k, count in registered_counts.items())
                or "n_grpo_by_k" in f2 and f2["n_grpo_by_k"] != registered_counts):
            _stop(code, "declared strata")
        ctx.counts = {"adopted": len(used), "grpo": len(committed), "by_k": dict(by_k)}
        ctx.f2_sha256 = sha256(f2_raw).hexdigest()
        ctx.grpo_rows_sha256 = sha256(rows_raw).hexdigest()
        return committed
    except (AttributeError, KeyError, TypeError, ValueError):
        _stop(code, "F2 format")


def _prepare_train_rows(ctx, rows, committed):
    keys = [row["key"] for row in rows]
    evidence = {row["key"]: row for row in committed}
    fields = ("key", "k_grpo", "spec_hash")
    if ((ctx.audit is None and keys != list(evidence))
            or any(key not in evidence or any(row[field] != evidence[key][field] for field in fields)
                   for key, row in zip(keys, rows, strict=True))):
        _stop("F2_MISMATCH", "provided rows do not match the bound partition")
    questions = gsm8k.qa(keys, "grpo", ctx.manifest, ctx.cfg["gsm8k_path"]) if ctx.audit is None else None
    prepared = []
    for row in rows:
        key, k = row["key"], row["k_grpo"]
        q, a = questions[key] if questions is not None else (row["question"], row["answer"])
        item = {**row, "row_key": key, "canon": key, "k": k, "question": q, "answer": a,
                "protocol": row.get("prompt_protocol", row.get("protocol", "self"))}
        if "ids" not in item:
            item["ids"], item["kwargs"] = specgen.spec(key, k)
        if "prompt" in item:
            out = {}
            w1.ws_check(item, "grpo", ctx.arm, ctx.f0b, {**ctx.tab, "tok": ctx.tok, "prompt_ids_out": out})
            item["n_tok"] = len(out["prompt_ids"])
        else:
            item = w1.prepare_self_row(item, "grpo", ctx.arm, ctx.f0b, ctx.tab, ctx.tok)
        prepared.append(item)
    return prepared


def _check_eval_registration(config):
    if (not devsel.eval_sampling_ok(config.get("dev_select", {}).get("sampling"))
            or config.get("judge_version") != mif.JUDGE_VERSION
            or config.get("reward_version") not in score.REWARD_RULES):
        _stop("DEV_PLAN_MISMATCH", "evaluation registration")


def _reward_version(ctx):
    return ctx.config.get("reward_version", score.REWARD_VERSION)


def _training_options(config):
    opts = config["grpo"]
    if (not all(type(opts[key]) is int for key in ("steps", "prompts", "G", "training_seed", "max_new"))
            or not 0 < opts["steps"] <= 40 or not 0 < opts["prompts"] <= 16 or not 1 < opts["G"] <= 8
            or not 0 < opts["max_new"] <= 2048 or not math.isfinite(opts["beta"]) or opts["beta"] < 0):
        _stop("GRPO_CONFIG_MISMATCH", "registered training options")
    lora = opts.get("lora")
    dropout = lora.get("lora_dropout") if isinstance(lora, dict) else None
    if type(dropout) not in (int, float) or dropout != 0.0:
        _stop("GRPO_CONFIG_MISMATCH", "lora_dropout must be 0.0")
    return opts


def _git_revision(root):
    git_dir = root / ".git"
    if git_dir.is_file():
        prefix, _, directory = git_dir.read_text(encoding="utf-8").strip().partition(": ")
        if prefix != "gitdir" or not directory:
            raise ValueError("invalid Git worktree directory")
        git_dir = (root / directory).resolve()
    revision = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    ref = revision.removeprefix("ref: ")
    if ref == revision:
        return revision

    common_file = git_dir / "commondir"
    common = (git_dir / common_file.read_text(encoding="utf-8").strip()).resolve() if common_file.is_file() else git_dir
    for base in (git_dir, common):
        loose = base / ref
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip()
    packed = common / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            sha, _, name = line.partition(" ")
            if name == ref:
                return sha
    raise ValueError("missing Git HEAD reference")


def _runtime_revision():
    stamp = boot.ROOT / "REVISION"
    if stamp.is_file():
        revision = stamp.read_text(encoding="utf-8").strip()
    else:
        revision = _git_revision(boot.ROOT)
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("invalid runtime revision")
    return revision


def _cuda_driver_version(device, properties):
    cuda_uuid = nvml_uuid = None
    try:
        import pynvml

        cuda_uuid = devsel._uuid(properties.uuid)
        try:
            pynvml.nvmlInit()
            try:
                handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{cuda_uuid}".encode("ascii"))
                nvml_uuid = devsel._uuid(pynvml.nvmlDeviceGetUUID(handle))
                if nvml_uuid != cuda_uuid:
                    raise ValueError("CUDA and NVML driver device UUID differ")
                driver = pynvml.nvmlSystemGetDriverVersion()
            finally:
                try:
                    pynvml.nvmlShutdown()
                except pynvml.NVMLError:
                    pass  # Keep the device or driver error already in flight.
        except pynvml.NVMLError as exc:
            raise RuntimeError(str(exc)) from exc
        if isinstance(driver, bytes):
            driver = driver.decode("ascii")
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", driver) is None:
            raise ValueError("invalid NVIDIA driver version")
        return driver
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError, AssertionError) as exc:
        raise devsel._device_error(device, cuda_uuid, nvml_uuid, str(exc)) from exc


def _apply_resources(cfg, arm, decision):
    fraction = float(os.environ["CMSI_F"])
    boot.assert_fraction(os.environ["CMSI_GROUP"], int(os.environ["CMSI_N_ALIVE"]), fraction)
    boot.assert_alloc_conf()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(2)
    total = torch.cuda.mem_get_info(device)[1]
    properties = torch.cuda.get_device_properties(device)
    result = {
        "device": device, "cuda_total": total, "f_arm": fraction,
        "alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
        "gpu": properties.name,
        "software": {
            "revision": _runtime_revision(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "transformers": version("transformers"),
            "tokenizers": version("tokenizers"),
            "peft": version("peft"),
            "cuda": torch.version.cuda,
            "driver": _cuda_driver_version(device, properties),
            "dtype": "bfloat16",
            "backend": "eager",
        },
    }
    if "device_total" in decision:
        with devsel._bound_nvml(device) as (identity, measure):
            reading = measure()
        same = (reading["total"], total) == (decision["device_total"], decision.get("cuda_total"))
        if not same and _bound_config(cfg).get("device_rule") == "fit":
            current = {"gpu": properties.name, "device_total": reading["total"], "cuda_total": total,
                       "device_used": reading["used"]}
            result.update(device_fit=m0.device_fit(decision, cfg["decision_path"], current),
                          plan_cuda_total=decision["cuda_total"])
        elif reading["total"] != decision["device_total"]:
            _stop("M0_DEVICE_MISMATCH")
        result.update(device_total=reading["total"], nvml_device=identity)
    return result


def _file_inventory(directory):
    directory = Path(directory)
    paths = sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file())
    return [{"path": name, "sha256": _sha(directory / name)} for name in paths]


def _file_map(files):
    if not isinstance(files, list) or any(not isinstance(file, dict) or set(file) != {"path", "sha256"}
                                          for file in files):
        raise ValueError("file inventory format")
    contents = {file["path"]: file["sha256"] for file in files}
    if len(contents) != len(files):
        raise ValueError("duplicate inventory path")
    return contents


def _initialize_arm(cfg, arm, base):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    root, config = Path(cfg["run_dir"]), cfg["config"]
    final = root / arm / "sft" / "final"
    code = "SFT_CHECKPOINT_STALE"
    done = _read_record(root / arm / "sft_done.json", code, "completion marker")
    files = _file_inventory(final)
    required = {"binding.json", "adapter_config.json", "adapter_model.safetensors"}
    if arm != "lora":
        required.add("modulators.pt")
    names = {file["path"] for file in files}
    expected = {"attempt_id": config["attempt_id"], "arm": arm, "config_sha256": cfg["config_sha256"],
                "checkpoint": final.relative_to(root).as_posix()}
    try:
        complete_files = _file_map(done.get("files")) == _file_map(files)
    except (TypeError, ValueError):
        complete_files = False
    if (not required <= names or arm == "lora" and "modulators.pt" in names or not complete_files
            or {key: value for key, value in done.items() if key != "files"} != expected):
        _stop(code, "completion binding")
    binding = _read_record(final / "binding.json", code, "export binding")
    for key in ("arm", "attempt_id", "config_sha256"):
        if binding.get(key) != done[key]:
            _stop(code, "export attempt or config")
    try:
        embedded = _file_map(binding.get("files"))
    except (TypeError, ValueError):
        _stop(code, "export file binding")
    if binding.get("base") != base or embedded != {f["path"]: f["sha256"] for f in files if f["path"] != "binding.json"}:
        _stop(code, "export model or file set")
    sft_plan = binding.get("sft_cfg_sha256")
    if type(sft_plan) is not str or re.fullmatch(r"[0-9a-f]{64}", sft_plan) is None:
        _stop(code, "export SFT plan digest")

    device = torch.device(cfg["device"])
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base["model"], revision=base["revision"], dtype=dtype, attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(model, final).merge_and_unload().to(device)
    model.requires_grad_(False)
    mods = None
    if arm != "lora":
        mods = inject.Modulators(model, n_types=14, n_feat=10).to(device=device)
        mods.load_state_dict(torch.load(final / "modulators.pt", map_location="cpu", weights_only=True), strict=True)

    opts = config["grpo"]
    torch.manual_seed(opts["training_seed"])
    model = get_peft_model(model, LoraConfig(**opts["lora"]))
    groups = [{"params": [param for param in model.parameters() if param.requires_grad],
               "lr": opts.get("lr", 1e-5)}]
    if mods is not None:
        groups.append({"params": list(mods.parameters()), "lr": opts.get("lr_mods", 1e-4)})
    return {"model": model, "mods": mods,
            "ref_mods": deepcopy(mods.state_dict()) if mods is not None else None,
            "kl_checkpoint_sha256": devsel._digest(files), "sft_cfg_sha256": sft_plan,
            "optimizer": torch.optim.AdamW(groups, weight_decay=0.0)}


class _MonitorPool:
    """One live worker set, bound to the exact tokenizer used by the sources."""

    def __init__(self, procs):
        self.procs = procs
        self.tok = self.pool = None

    def get(self, tok):
        if self.tok is not tok:
            self.close()
            self.pool = statesrc._make_monitor_pool(self.procs, tok)
            self.tok = tok
        return self.pool

    def close(self, *, failed=False):
        if self.pool is not None:
            pool, self.pool, self.tok = self.pool, None, None
            try:
                (getattr(pool, "terminate", pool.close) if failed else pool.close)()
            finally:
                pool.join()


def _audit_worker_decoder(_):
    return os.getpid(), statesrc._WORKER_CERTIFIED


def _managed_monitor_pool(audit, procs, *, initializer, initargs):
    if not hasattr(audit, "pool"):
        return audit.open_monitor_pool(procs, initializer=initializer, initargs=initargs)
    tok, = initargs
    pool = audit.pool(processes=procs, initializer=initializer, initargs=initargs)
    proof = statesrc._certified_decoder(tok)
    statesrc._record_decoder("parent", tok, proof)
    certified = False
    if proof[0]:
        # The supervisor assigns the first single-item chunk to each worker.
        workers = pool.map(_audit_worker_decoder, range(procs), chunksize=1)
        certified = len({pid for pid, _ in workers}) == procs and all(ok is True for _, ok in workers)
    pool._cmsi_monitor_binding = (tok, certified)
    return pool


def _close_audit_pool(ctx, *, failed=False):
    if ctx is None or ctx.audit_pool is None:
        return
    pool, ctx.audit_pool = ctx.audit_pool, None
    try:
        (getattr(pool, "terminate", pool.close) if failed else pool.close)()
    finally:
        pool.join()


def _registered_bank_path(run_dir, role):
    if not isinstance(role, str) or not role:
        _stop("BANK_STALE", "student bank role path")
    return _resolve_input(run_dir, role, code="BANK_STALE")


def _supply_bank(ctx):
    inputs = ctx.config.get("inputs", {})
    if "student_bank" in inputs:
        path = _registered_bank_path(ctx.run_dir, inputs["student_bank"])
        supplied = ctx.cfg.get("student_bank_path", path)
        if not isinstance(supplied, (str, os.PathLike)) or Path(supplied).resolve() != path.resolve():
            _stop("BANK_STALE", "student bank context path differs from approval")
        completion_path = path.with_name("complete.json")
        complete = bank_io._record(completion_path)
        bindings = complete.get("bindings")
        if not isinstance(bindings, dict) or bindings.get("config_sha256") != ctx.cfg["config_sha256"]:
            _stop("BANK_STALE", "student bank completion belongs to another config")
        producer = bank_io._student_config(ctx.config)
        sft_raw = bank_io._read_bytes(ctx.run_dir / producer["sft_done"])
        sft_done = bank_io._object(sft_raw, "student SFT completion")
        if (bindings.get("sft_done_sha256") != sha256(sft_raw).hexdigest()
                or sft_done.get("attempt_id") != ctx.config["attempt_id"]
                or sft_done.get("arm") != bank_io.PRODUCER or sft_done.get("config_sha256") != ctx.cfg["config_sha256"]):
            _stop("BANK_STALE", "student bank SFT completion binding")
        index, trajectories = bank_io.load_bank(path)
        if bank_io._record(completion_path) != complete:
            _stop("BANK_STALE", "student bank completion changed during load")
        if index["kind"] != "student":
            _stop("BANK_STALE", "expected a student bank")
        return index, trajectories

    ref = ctx.config.get("student_bank")
    if isinstance(ref, dict) and "arm" in ref:
        _stop("BANK_STALE", "missing registered student bank role")
    path = Path(ctx.cfg["student_bank_path"])
    if ref and ("path" in ref or "ref" in ref):
        _bound_bytes(path, ref, "BANK_STALE")
    return bank_io.load_bank(path)


def _checkpoint_payload(root, role):
    root = Path(root)
    if role == "optimizer":
        return root / "optimizer.pt"
    if role == "mods":
        return root / "modulators.pt"
    if role == "weights":
        return next((p for p in sorted(root.rglob("*")) if p.is_file()
                     and p.suffix in {".safetensors", ".pt", ".bin"}
                     and p.name not in {"optimizer.pt", "modulators.pt"}), None)
    raise ValueError("unknown checkpoint payload role")


def _checkpoint_inventory(root):
    return {"files": _file_inventory(root)}


def _checkpoint_path(ctx, arm, step):
    return ctx.run_dir / arm / f"ckpt-{step}"


def _identity(ctx, arm):
    return {"attempt_id": ctx.config["attempt_id"], "config_sha256": ctx.cfg["config_sha256"], "arm": arm}


def _stale(reason):
    _stop("GRPO_CHECKPOINT_STALE", reason)


def _export_grpo_adapter(model, directory):
    model.save_pretrained(directory)


def _reload_grpo_adapter(model, directory):
    from peft.utils.save_and_load import (
        get_peft_model_state_dict, load_peft_weights, set_peft_model_state_dict,
    )

    incoming = load_peft_weights(directory, device="cpu")
    current = get_peft_model_state_dict(model)
    if set(incoming) != set(current) or any(incoming[key].shape != value.shape for key, value in current.items()):
        _stale("weights")
    set_peft_model_state_dict(model, incoming)


def _save_checkpoint(ctx, state):
    directory = _checkpoint_path(ctx, ctx.arm, state["step"])
    relative = directory.relative_to(ctx.run_dir).as_posix()
    if state.get("checkpoint") == relative:
        _check_pointer(ctx, ctx.arm, state)
    else:
        with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".ckpt-") as temporary:
            staged = Path(temporary) / "payload"
            staged.mkdir()
            _export_grpo_adapter(ctx.model, staged)
            if ctx.mods is not None:
                torch.save(ctx.mods.state_dict(), _checkpoint_payload(staged, "mods"))
            torch.save({**_identity(ctx, ctx.arm), "step": state["step"], "state_dict": ctx.optimizer.state_dict()},
                       _checkpoint_payload(staged, "optimizer"))
            for file in staged.rglob("*"):
                if file.is_file():
                    with file.open("r+b") as stream:
                        os.fsync(stream.fileno())
            if directory.exists():
                # The previous valid pointer stayed authoritative if the process
                # died after moving this payload but before publishing its state.
                if not state.get("checkpoint") or str(state["step"]) in state["evals"]:
                    _stale("pointer")
                _optimizer_state(ctx, directory, state["step"])
                os.replace(directory, Path(temporary) / "unpublished")
            os.replace(staged, directory)
        state.update(_checkpoint_inventory(directory), checkpoint=relative)
    path = ctx.arm_dir / "state.json"
    if not path.exists() or path.read_bytes() != _json_bytes(state):
        _atomic(path, state)


def _file_reason(arm, name):
    if name == "optimizer.pt":
        return "optimizer"
    if name == "modulators.pt":
        return "mods" if arm != "lora" else "binding"
    return "weights"


def _check_pointer(ctx, arm, state):
    try:
        step = state["step"]
        if type(step) is not int or not 0 <= step <= ctx.opts["steps"]:
            _stale("pointer")
        directory = _checkpoint_path(ctx, arm, step)
        if (not all(state[k] == v for k, v in _identity(ctx, arm).items())
                or state["checkpoint"] != directory.relative_to(ctx.run_dir).as_posix()):
            _stale("binding")
        if len(state["steps"]) != step or type(state["evals"]) is not dict:
            _stale("binding")
        registered = _file_map(state["files"])
    except (AttributeError, KeyError, TypeError, ValueError):
        _stale("pointer")

    current = {item["path"]: item["sha256"] for item in _checkpoint_inventory(directory)["files"]}
    for name in sorted(set(registered) | set(current)):
        if registered.get(name) != current.get(name):
            _stale(_file_reason(arm, name))
    if not _checkpoint_payload(directory, "weights"):
        _stale("weights")
    if arm != "lora" and "modulators.pt" not in current:
        _stale("mods")
    if "optimizer.pt" not in current:
        _stale("optimizer")
    return directory


def _optimizer_state(ctx, directory, step):
    try:
        saved = torch.load(_checkpoint_payload(directory, "optimizer"), map_location="cpu", weights_only=True)
        if saved["step"] != step or any(saved[k] != v for k, v in _identity(ctx, ctx.arm).items()):
            _stale("optimizer")
        state = saved["state_dict"]
        params = {}
        for registered, group in zip(state["param_groups"], ctx.optimizer.param_groups, strict=True):
            for idx, param in zip(registered["params"], group["params"], strict=True):
                if idx in params:
                    _stale("optimizer")
                params[idx] = param
        for idx, slot in state["state"].items():
            param = params[idx]
            for name, value in slot.items():
                if not torch.is_tensor(value):
                    _stale("optimizer")
                if value.shape != (() if name == "step" else param.shape):
                    _stale("optimizer")
        return state
    except (EOFError, RuntimeError, KeyError, TypeError, ValueError, pickle.UnpicklingError):
        _stale("optimizer")


def _published_final(state):
    return state.get("outcome") in ("completed", "scientific_stop")


def _published_pause(ctx, state):
    pause = ctx.cfg.get("pause_at")
    step = state["step"]
    return (state.get("outcome") == "paused" and pause is not None and step >= pause
            and (step not in rules.CANDS or str(step) in state["evals"]))


def _recover_checkpoint(ctx):
    pointer = ctx.arm_dir / "state.json"
    if not pointer.exists():
        if any(p.is_dir() and p.name.removeprefix("ckpt-").isdigit() for p in ctx.arm_dir.glob("ckpt-*")):
            _stale("pointer")
        return {**_identity(ctx, ctx.arm), "step": 0, "steps": [], "evals": {}, "stop": None, "stop_step": None}
    if not ctx.cfg.get("resume"):
        _stale("binding")
    state = _read_record(pointer, "GRPO_CHECKPOINT_STALE", "pointer")
    directory = _check_pointer(ctx, ctx.arm, state)
    if not _published_final(state) and ("d6" in state or "checkpoint_eval_sec_sha256" in state):
        _stale("missing final outcome")
    optim = _optimizer_state(ctx, directory, state["step"])
    if _published_final(state) or _published_pause(ctx, state):
        return state  # Only evidence is needed on an already published boundary.
    try:
        _reload_grpo_adapter(ctx.model, directory)
    except (EOFError, RuntimeError, KeyError, TypeError, ValueError, pickle.UnpicklingError):
        _stale("weights")
    if ctx.mods is not None:
        try:
            ctx.mods.load_state_dict(torch.load(_checkpoint_payload(directory, "mods"), map_location="cpu",
                                                weights_only=True), strict=True)
        except (EOFError, RuntimeError, KeyError, TypeError, ValueError, pickle.UnpicklingError):
            _stale("mods")
    ctx.optimizer.load_state_dict(optim)
    ctx.restored_step = state["step"]
    ctx.restored_ledger = _ledger_mark(ctx.arm_dir / "steps.jsonl")
    return state


def _ledger_mark(path):
    try:
        lines = path.read_bytes().split(b"\n")[:-1]
    except FileNotFoundError:
        lines = []
    steps = []
    for line in lines:
        try:
            steps.append(json.loads(line)["step"])
        except (ValueError, KeyError, TypeError):
            break
    return {"last_step": steps[-1] if steps else None, "ledger_rows": len(steps)}


def _dev_inputs(ctx):
    cfg = ctx.cfg
    return {
        "tok": ctx.tok, "root": cfg["root"], "tok_dir": cfg["tok_dir"], "f0b": ctx.f0b,
        "gsm8k_path": cfg["gsm8k_path"], "run_dir": ctx.run_dir, "tab": ctx.tab,
        "decision": ctx.decision, "max_prompt": ctx.max_prompt, "max_new": ctx.opts["max_new"],
    }


def _dev_units(prepared, arm=None, ckpt=None):
    prompts, seeds, unit_plan = [], {}, []
    for (canon, k), row in prepared.items():
        for sample in range(8):
            prompts.append({"canon": canon, "k": k, "sample": sample, "n_tok": row["n_tok"]})
            if arm is not None:
                unit = (arm, ckpt, canon, k, sample)
                expected = H(SEED1["dev_select"], "dev_select", canon, k, sample)
                seeds[unit] = expected
                unit_plan.append({"unit": list(unit), "seed": expected})
    return prompts, seeds, unit_plan


def _plan_record(ctx, cuda_total):
    if not hasattr(ctx, "prepared_dev"):
        ctx.prepared_dev = devsel._prepare_rows(ctx.arm, ctx.manifest, _dev_inputs(ctx))
    prompts, _, _ = _dev_units(ctx.prepared_dev)
    params = {"f_plan": ctx.decision["phases"]["grpo"]["f_plan"], "cuda_total": cuda_total,
              "R_train": m0.R_TRAIN, "B_eval": ctx.decision["B_eval"], "max_prompt": ctx.max_prompt,
              "max_new": ctx.opts["max_new"]}
    batches, digest = batchplan.plan_eval(prompts, *params.values())
    return {"phase": "dev_select", "batch_plan": batches, "eval_plan_sha256": digest, **params,
            **devsel.plan_sampling(ctx.config["dev_select"]["sampling"])}


def _plan_path(ctx):
    return ctx.run_dir / "dev_select" / "eval_plan.json"


def _plan_total(ctx):
    return ctx.resources.get("plan_cuda_total", ctx.resources["cuda_total"])


def _consume_plan(ctx, cuda_total):
    path = _plan_path(ctx)
    code = "DEV_PLAN_MISMATCH"
    approved = _read_record(path, code, "shared plan")
    try:
        history, _ = devsel._phase_history(approved, approved.get("batch_change", []))
    except (AttributeError, KeyError, TypeError, ValueError):
        _stop(code, "shared plan history")
    if approved.get("max_prompt") != ctx.max_prompt or history[-1].get("cuda_total") != cuda_total:
        _stop(code, "shared plan limits")
    current = _plan_record(ctx, cuda_total)
    if (_json_bytes(history[-1]) != _json_bytes({key: current[key] for key in devsel._PLAN_FIELDS})
            or _json_bytes(approved.get("sampling")) != _json_bytes(current.get("sampling"))):
        _stop(code, "shared plan no longer matches actual inputs")
    ctx.plan = current
    ctx.plan_history = history
    ctx.initial_plan = history[0]
    ctx.plan_changes = approved.get("batch_change", [])


def _plan_inputs_sha(ctx):
    if not hasattr(ctx, "eval_input_binding"):
        cfg = ctx.cfg
        sig = ctx.f0b.get("fz")
        if sig is None:
            sig = fz.frozen_signature(cfg["root"], cfg["tok_dir"])
        tokenizer = {key: digest for key, digest in sig.items() if key.startswith("tok:")}
        input_shas = {"config": cfg["config_sha256"], "manifest": ctx.manifest.hashes["manifest"],
                      "f0a": ctx.tab["f0a_sha"], "f0b": _sha(cfg["f0b_path"]),
                      "local_w1": ctx.local_pass_sha, "gsm8k_train": gsm8k.TRAIN_SHA}
        ctx.eval_input_binding = {"tokenizer_sha256": devsel._digest(tokenizer),
                                  "inputs_sha256": devsel._digest(input_shas), "sampling": ctx.config["dev_select"]["sampling"]}
    return ctx.eval_input_binding


def _checkpoint_eval_plan(ctx, arm, ckpt, *, publish):
    directory = _checkpoint_path(ctx, arm, ckpt)
    if not _checkpoint_payload(directory, "weights"):
        _stale("weights")
    digest = devsel._digest(_checkpoint_inventory(directory)["files"])
    run_path = ctx.run_dir / arm / "run.json"
    record = _read_record(run_path, "DEV_PLAN_MISMATCH", "evaluation run.json")
    bound = {"arm": arm, "ckpt": ckpt, "checkpoint_sha256": digest, **_plan_inputs_sha(ctx)}
    try:
        matches = [item for item in record.get("dev_select_bindings", []) if item["arm"] == arm and item["ckpt"] == ckpt]
        if len(matches) > 1:
            _stop("DEV_PLAN_MISMATCH", "duplicate checkpoint binding")
        if matches:
            prior = {k: v for k, v in matches[0].items() if k != "time"}
            if prior.get("checkpoint_sha256") != digest:
                _stale("weights")
            if _json_bytes(prior) != _json_bytes(bound):
                _stop("DEV_PLAN_MISMATCH", "checkpoint inputs")
        elif not publish or _response_path(ctx, arm, ckpt).exists():
            _stop("DEV_PLAN_MISMATCH", "missing checkpoint binding")
        else:
            runio.record_run(run_path, "dev_select_bindings", bound)
    except (KeyError, TypeError, ValueError):
        _stop("DEV_PLAN_MISMATCH", "malformed checkpoint binding")
    return {**_dev_inputs(ctx), "run_json": run_path, "eval_plan_path": _plan_path(ctx), "config_body": ctx.config,
            "device": ctx.resources["device"], "f_arm": ctx.resources["f_arm"],
            "software": ctx.resources["software"], "binding": bound,
            "batch_plan": ctx.plan["batch_plan"], "eval_plan_sha256": ctx.plan["eval_plan_sha256"],
            **({"plan_cuda_total": ctx.resources["plan_cuda_total"]} if "plan_cuda_total" in ctx.resources else {})}


def _response_path(ctx, arm, ckpt):
    return ctx.run_dir / "dev_select" / arm / f"ckpt-{ckpt}.jsonl"


def _verify_checkpoint_eval(ctx, arm, ckpt, expected):
    """Reconcile a posted E using shared preparation, proof and scoring readers."""
    plan = _checkpoint_eval_plan(ctx, arm, ckpt, publish=False)
    prepared = ctx.prepared_dev
    prompts, seeds, units = _dev_units(prepared, arm, ckpt)
    _, _, history, state, binding_sha = devsel._verify_plan(arm, ckpt, plan, prompts, _plan_total(ctx))
    path = _response_path(ctx, arm, ckpt)
    # The shared resume scanner can truncate a trailing fragment. A published
    # evaluation is an immutable read: reject that case before using the scanner.
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        _stop("UNITS_MISSING")
    if not raw.endswith(b"\n"):
        _stop("UNITS_MISSING")
    try:
        _read_json(raw[:-1].rsplit(b"\n", 1)[-1])
    except ValueError:
        _stop("UNITS_MISSING")
    done = devsel._scan_saved(path, plan["run_json"], state, arm, ckpt, binding_sha, history, seeds, prepared,
                              reward_version=devsel._score_version(plan))
    rows = [done[unit] for unit in seeds if unit in done]
    rules.units_complete(units, rows)
    actual = devsel._aggregate(rows)
    if _json_bytes(actual) != _json_bytes(expected):
        _stop("DEV_PLAN_MISMATCH", "saved E does not match saved scores")
    return actual


def _verified_eval(ctx, arm, ckpt, expected):
    key = (arm, ckpt)
    if key not in ctx.verified:
        ctx.verified[key] = _verify_checkpoint_eval(ctx, arm, ckpt, expected)
    if _json_bytes(ctx.verified[key]) != _json_bytes(expected):
        _stop("DEV_PLAN_MISMATCH", "changed E within the invocation")
    return ctx.verified[key]


def _source_factory(ctx):
    if ctx.arm == "lora":
        return None

    if ctx.arm == "monitor":
        def monitor_source(rows):
            specs = [M.monitor_spec(row["ids"], row["kwargs"], "train")[:2] for row in rows]
            return statesrc.MonitorSource(specs, ctx.tok, pool=ctx.pool.get(ctx.tok))
        return monitor_source

    def donor_source(rows):
        index, trajectories = ctx.bank
        profiles = donor.bank_profiles(trajectories)
        table = []
        for row in rows:
            k, sample, cluster = row["k"], row["sample"], row["cluster"]
            candidates = donor.balance(donor.candidates(index, k, cluster, "eval", ctx.manifest),
                                       donor.slot_profile(row["ids"], row["kwargs"]), profiles)
            table.append(donor.pick(SEED1["donor_seed"], "eval", row["canon"], sample, "eval", k, candidates))
        return bank_io.DonorSource(trajectories, table)
    return donor_source


def _grpo_budget(ctx, prior):
    plan = {key: ctx.opts[key] for key in ("steps", "prompts", "G", "training_seed", "max_new", "beta", "lora")}
    plan.update(reward_version=_reward_version(ctx), sft_cfg_sha256=ctx.sft_cfg_sha256,
                f2_sha256=ctx.f2_sha256, grpo_rows_sha256=ctx.grpo_rows_sha256)
    if prior and (prior.get("plan") != plan or prior.get("kl_checkpoint_sha256") != ctx.kl_checkpoint_sha256):
        _stop("GRPO_CONFIG_MISMATCH", "GRPO budget inputs changed")
    resume = prior.get("resume", [])
    if not isinstance(resume, list):
        _stop("GRPO_CONFIG_MISMATCH", "GRPO budget resume history")
    if ctx.restored_step is not None:
        resume = [*resume, {"step": ctx.restored_step, **ctx.restored_ledger, "time": datetime.now(timezone.utc).isoformat()}]
    return {
        "plan": plan, "kl_checkpoint_sha256": ctx.kl_checkpoint_sha256,
        "allocator": ctx.resources["alloc_conf"], "fraction": ctx.resources["f_arm"],
        "execution": "concurrent" if ctx.wall_shared else "solo", "wall_shared": ctx.wall_shared,
        "prompt_protocol": "self", "resume": resume, "gpu_scope": "generation_forward",
    }


def _write_run(ctx):
    path = ctx.arm_dir / "run.json"
    current = _read_record(path, "GRPO_CONFIG_MISMATCH", "run.json") if path.exists() else {}
    identity = _identity(ctx, ctx.arm)
    if any(key in current and current[key] != value for key, value in identity.items()):
        _stop("GRPO_CONFIG_MISMATCH", "run.json belongs to another attempt")
    updated = {**current, **identity, "grpo_counts": ctx.counts}
    for key in ("gpu", "alloc_conf", "cuda_total", "device_total", "nvml_device", "device_fit", "software", "f_arm"):
        if key in ctx.resources:
            updated.setdefault(key, ctx.resources[key])
    if ctx.audit is None:
        eval_plan = [ctx.initial_plan]
        if "eval_plan" in current and current["eval_plan"] != eval_plan:
            _stop("DEV_PLAN_MISMATCH", "initial approval changed")
        prior = current.get("grpo_budget", {})
        if not isinstance(prior, dict):
            _stop("GRPO_CONFIG_MISMATCH", "GRPO budget record")
        updated.update(eval_plan=eval_plan, grpo_budget=_grpo_budget(ctx, prior))
        updated.setdefault("prompt_protocol", "self")
        if ctx.plan_changes:
            updated["batch_change"] = ctx.plan_changes
    if updated != current:
        _atomic(path, updated)


def _evaluation_timings(ctx):
    path = ctx.arm_dir / "run.json"
    entries = _read_record(path, "GRPO_CHECKPOINT_STALE", "checkpoint evaluation timing").get("checkpoint_eval_sec", [])
    if not isinstance(entries, list) or any(
        not isinstance(row, dict) or not {"ckpt", "sec", "time"} <= row.keys()
        or type(row["ckpt"]) is not int or row["ckpt"] not in rules.CANDS
        or type(row["sec"]) not in (int, float) or not math.isfinite(row["sec"]) or row["sec"] < 0
        or type(row["time"]) is not str or not row["time"]
        for row in entries
    ) or len({row["ckpt"] for row in entries}) != len(entries):
        _stale("checkpoint evaluation timing")
    return entries


def _checkpoint_eval_evidence(ctx, state, *, verify=False):
    entries = _evaluation_timings(ctx)
    if {str(row["ckpt"]) for row in entries} != state["evals"].keys():
        _stale("checkpoint evaluation coverage")
    digest = devsel._digest(entries)
    if verify and state.get("checkpoint_eval_sec_sha256") != digest:
        _stale("checkpoint evaluation timing digest")
    return {"checkpoint_eval_sec": entries, "checkpoint_eval_sec_sha256": digest}


def _evaluate_current(ctx, state):
    ckpt = state["step"]
    plan = _checkpoint_eval_plan(ctx, ctx.arm, ckpt, publish=True)
    model, mods = ctx.model, ctx.mods
    model_mode = model.training
    mods_mode = mods.training if mods is not None else None
    entered = perf_counter()
    model.eval()
    if mods is not None:
        mods.eval()
    try:
        ev = devsel.dev_select(ctx.arm, ckpt, model, mods, _source_factory(ctx), ctx.manifest, plan)
    except SystemExit as exc:
        if _code(exc) in {"CACHE_LEAK", "MARKER_SAMPLED"}:
            key = "cache_leak" if _code(exc) == "CACHE_LEAK" else "marker_sampled"
            entries = _read_record(plan["run_json"], "DEV_PLAN_MISMATCH", "eval diagnostics").get(key, [])
            if entries:
                details = {k: v for k, v in entries[-1].items() if k != "time"}
                if key == "marker_sampled":
                    details = {"sampled_rows": details.get("units", [])}
                exc.diagnostics = {**getattr(exc, "diagnostics", {}), **details}
        raise
    finally:
        model.train(model_mode)
        if mods is not None:
            mods.train(mods_mode)
            mods.clear()
    state["evals"][str(ckpt)] = ev
    ctx.verified[ctx.arm, ckpt] = ev
    elapsed = perf_counter() - entered
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid checkpoint evaluation timing")
    if all(row["ckpt"] != ckpt for row in _evaluation_timings(ctx)):
        runio.record_run(plan["run_json"], "checkpoint_eval_sec", {"ckpt": ckpt, "sec": elapsed})


def _history(state, *, recompute=False):
    steps = list(state["steps"])
    if recompute and state.get("failed_step") is not None:
        failed = state["failed_step"]
        kl = failed["kl"]
        if kl is None:
            kl = float(failed["kl_status"])
        steps.append({"kl": kl, "tok": failed["tok"], "finite": False})
    return {"steps": steps, "evals": {int(ckpt): ev for ckpt, ev in state["evals"].items()},
            "stop": None if recompute else state["stop"]}


def _gate_snapshots(ctx):
    snapshots = {}
    for arm in rules.ARMS:
        path = ctx.run_dir / arm / "state.json"
        snapshots[arm] = _read_record(path, "GRPO_CHECKPOINT_STALE", "gate pointer") if path.exists() else {}
    return snapshots


def _gate_states(ctx, snapshots, epochs):
    all_arms = {}
    for arm, state in snapshots.items():
        ev = {int(key): _verified_eval(ctx, arm, int(key), result)
              for key, result in state.get("evals", {}).items() if int(key) in epochs}
        all_arms[arm] = {"evals": ev, "stop": state.get("stop"), "stop_step": state.get("stop_step")}
    return all_arms


def _read_g3_approval(cfg):
    path = Path(cfg["drive_root"]) / "G3_APPROVED"
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    match = re.fullmatch(rb"([0-9a-f]{40})(?:\r?\n)?", raw)
    return match.group(1).decode("ascii") if match else None


def _check_g3_recovery(ctx):
    try:
        raw = (Path(ctx.cfg["drive_root"]) / "G3_RECOVERY_REQUIRED").read_bytes()
    except FileNotFoundError:
        return
    match = re.fullmatch(rb"([0-9a-f]{40})(?:\r?\n)?", raw)
    if match is None or match.group(1).decode("ascii") != ctx.config["prereg_commit"]:
        _stop("G3_RECOVERY", "marker is not the approved prereg commit")
    try:
        status = json.loads((ctx.run_dir / "launch_status.json").read_bytes())
        groups = [name for name, recs in status.items()
                  if (name == "G_grpo40" or name.startswith("G_grpo40-")) and isinstance(recs, dict) and "donor" in recs]
        if len(groups) != 1:
            _stop("G3_RECOVERY", "no single donor G_grpo40 record")
        rec = status[groups[0]]["donor"]
        if rec.get("exits") != [-9, 0] or rec.get("restarts") != 1 or rec.get("exit") != 0 or groups[0] not in status.get("done", []):
            _stop("G3_RECOVERY", f"donor {groups[0]} exits {rec.get('exits')} restarts {rec.get('restarts')}")
        records = json.loads((ctx.run_dir / "donor" / "run.json").read_bytes())["grpo_budget"]["resume"]
        resume = [item["step"] for item in records]
        if resume[-2:] != [10, 10] or resume.count(10) != 2:
            _stop("G3_RECOVERY", f"donor resume steps {resume}")
        if (records[-1].get("last_step"), records[-1].get("ledger_rows")) != (9, 10):
            _stop("G3_RECOVERY", f"donor forced stop not in the first unfinished update: last completed step "
                                 f"{records[-1].get('last_step')}, {records[-1].get('ledger_rows')} rows before the restore")
        donor = json.loads((ctx.run_dir / "donor" / "state.json").read_bytes())
        if donor.get("outcome") != "completed" or donor.get("stop") is not None or donor.get("stop_step") is not None:
            _stop("G3_RECOVERY", f"donor outcome {donor.get('outcome')} stop {donor.get('stop')}")
        steps = [json.loads(line)["step"] for line in (ctx.run_dir / "donor" / "steps.jsonl").read_bytes().splitlines() if line.strip()]
        if steps != list(range(len(steps))) or len(steps) <= 10:
            _stop("G3_RECOVERY", "donor steps.jsonl not 0.. without repeats past step 10")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        _stop("G3_RECOVERY", f"evidence unreadable: {type(exc).__name__}")


def _gate(ctx, full):
    gate = rules.gate_arms(ctx.config)
    select = rules.boxed_gate(ctx.config) != "e0"
    # BOXED consumes only E0. A later bad E10 must not mask a BOXED failure.
    snapshots = _gate_snapshots(ctx)
    evidence = _gate_states(ctx, snapshots, (0,))
    checks = {arm: {"boxed": record["evals"][0].get("boxed")}
              for arm, record in evidence.items() if 0 in record["evals"]}
    ok, failures = rules.boxed_precheck(checks, gate)
    if not ok and not select:
        exc = SystemExit("BOXED_FAIL")
        exc.failures = failures
        raise exc
    explore = {"boxed": [item for item in failures if item[0] == ctx.arm]}
    if select:
        explore["boxed_e0_report"] = rules.boxed_report(ctx.run_dir, ctx.config.get("attempt_id"), 0, checks, gate)
    if full:
        states = _gate_states(ctx, snapshots, (0, 10))
        ok, failures = rules.pilot_ok(states, gate)
        if select:
            explore["boxed_e10_report"] = rules.boxed_report(
                ctx.run_dir, ctx.config.get("attempt_id"), 10,
                {arm: {"boxed": record["evals"][10].get("boxed")} for arm, record in states.items() if 10 in record["evals"]}, gate)
        alarm = rules.alarm_policy(ctx.config)
        if alarm == "report":
            explore["pilot_e10_report"] = rules.pilot_report(ctx.run_dir, ctx.config.get("attempt_id"), (ok, failures), gate)
        if not rules.pilot_pass((ok, failures), gate, alarm):
            exc = SystemExit("PILOT_FAIL")
            exc.failures = failures
            raise exc
        explore["pilot"] = [item for item in failures if item["arm"] == ctx.arm]
        if _read_g3_approval(ctx.cfg) != ctx.config["prereg_commit"]:
            _stop("G3_NOT_APPROVED")
        if ctx.arm == "lora":
            _check_g3_recovery(ctx)
    return explore


def _record_exploratory(state, explore):
    for key, items in explore.items():
        if items:
            state.setdefault("exploratory", {})[key] = _json_safe(items)


def _stop_check(ctx, state):
    """rules.stop_check_v3 under the approved config kl_stop (absent: "kl4") and alarm_policy (absent: "stop"). An arm outside the
    approved gate arms (plan B1 donor) records its KL4, EVAL_ANOMALY or DIV0_SAME_K stop and step as exploratory and keeps training.
    NONFINITE still stops it: the same step would repeat. With alarm_policy "report" EVAL_ANOMALY and DIV0_SAME_K are not stop
    reasons; their first occurrence (rules.alarm_events: step, values, reason) is recorded as exploratory alarms."""
    history, alarm = _history(state), rules.alarm_policy(ctx.config)
    stop = rules.stop_check_v3(history, ctx.config.get("kl_stop", "kl4"), alarm)
    if alarm == "report":
        events = rules.alarm_events(history["evals"])
        if events:
            state.setdefault("exploratory", {})["alarms"] = events
    if stop is not None and ctx.arm not in rules.gate_arms(ctx.config) and "NONFINITE" not in stop.split("; "):
        state.setdefault("exploratory", {}).setdefault("stop", {"stop": stop, "stop_step": state["step"]})
        return None
    return stop


def token_logprobs(model, batch):
    """Shifted response logprobs and mask in the common two-forward replay."""
    ids, am, labels = batch[:3]
    logits = model(input_ids=ids, attention_mask=am).logits[:, :-1].float()
    markers = sorted(MARKERS)
    logits[..., markers] = -torch.inf
    targets = labels[:, 1:]
    mask = (targets != -100) & ~torch.isin(targets, targets.new_tensor(markers))
    lp = torch.log_softmax(logits, dim=-1).gather(-1, targets.masked_fill(~mask, 0).unsqueeze(-1))
    return lp.squeeze(-1), mask


def _advantages(records):
    rewards = torch.tensor([item["reward_value"] for item in records], dtype=torch.float64)
    advantages = torch.empty_like(rewards)
    groups = {}
    for index, item in enumerate(records):
        groups.setdefault(item["unit"][1], []).append(index)
    for indices in groups.values():
        values = rewards[indices]
        std = values.std(correction=1) if len(indices) > 1 else 0.0
        advantages[indices] = (values - values.mean()) / (std + 1e-4)
    return advantages


def _mod_forward(model, mods, batch):
    if mods is not None:
        mods.set(*batch[3:])
    try:
        return token_logprobs(model, batch)
    finally:
        if mods is not None:
            mods.clear()


def _reference_forward(ctx, batch):
    mods = ctx.mods
    original = deepcopy(mods.state_dict()) if mods is not None else None
    try:
        if mods is not None:
            mods.load_state_dict(ctx.ref_mods)
        with torch.no_grad(), ctx.model.disable_adapter():
            return _mod_forward(ctx.model, mods, batch)
    finally:
        if mods is not None:
            mods.load_state_dict(original)


def _replay_step(ctx, records, step, observe=None):
    examples = [row["example"] for row in records]
    limit = ctx.decision["tokens"]
    if any(len(ex["ids"]) > limit for ex in examples):
        _stop("TOKENS_LT_EXAMPLE")
    chunks = pilot2.token_batches(examples, limit, step)
    for chunk in chunks:
        if len(chunk) * max(len(examples[i]["ids"]) for i in chunk) > limit:
            _stop("TOKENS_BATCH_EXCEEDED")

    ctx.model.train()
    if ctx.mods is not None:
        ctx.mods.train()
    adv = _advantages(records)
    ctx.optimizer.zero_grad()
    loss_sum = kl_sum = 0.0
    tok_count = 0
    device = ctx.resources["device"]
    cuda = torch.device(device).type == "cuda"
    maximum_micro = 0
    for chunk in chunks:
        batch = collate_replay([examples[i] for i in chunk], ctx.tok.pad_token_id, device, ctx.mods)
        maximum_micro = max(maximum_micro, batch[0].numel())
        # A reference modulator swap follows the policy forward. Keep autograd's
        # saved tensors intact when restoring the trainable parameters in place.
        saved = torch.autograd.graph.allow_mutation_on_saved_tensors() if ctx.mods is not None else nullcontext()
        with saved:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                lp, mask = _mod_forward(ctx.model, ctx.mods, batch)
            # The reference temporarily copies SFT values into the same Parameters.
            # A new cast scope must not reuse the policy's cached BF16 weights.
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda, cache_enabled=False):
                ref_lp, ref_mask = _reference_forward(ctx, batch)
            valid = mask.bool()
            if not torch.equal(valid, ref_mask.bool()):
                _stop("RULES_COUNTS")
            tokens = int(valid.sum())
            if not tokens:
                continue
            offset = (ref_lp - lp).masked_fill(~valid, 0)
            kl = torch.expm1(offset) - offset
            loss = ((-adv[chunk, None].to(lp.device) * lp + ctx.opts["beta"] * kl).masked_fill(~valid, 0)
                    .sum() / (len(examples) * ctx.opts["max_new"]))
            loss_sum += loss.item()
            kl_sum += kl.sum().item()
            tok_count += tokens
            if torch.isfinite(loss):
                loss.backward()
        if observe is not None:
            observe(lengths=[len(examples[i]["ids"]) for i in chunk], tokens_applied=limit)
    if tok_count == 0:
        _stop("RULES_COUNTS")
    fields = [name for name, value in (("loss", loss_sum), ("kl", kl_sum)) if not math.isfinite(value)]
    if not fields:
        parameters = [param for group in ctx.optimizer.param_groups for param in group["params"]]
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(norm):
            fields.append("gradient")
    if not fields:
        ctx.optimizer.step()
    return {"kl": kl_sum, "tok": tok_count, "finite": not fields}, loss_sum, fields, adv.tolist(), maximum_micro, len(chunks)


def _units(step, jobs):
    return [(step, row["key"], sample) for row, sample in jobs]


def _check_units(ctx, step, jobs, actual, seed):
    expected = _units(step, jobs)
    arm = ctx.arm
    plans = [{"unit": (arm, step, canon, 0, sample), "seed": seed} for _, canon, sample in expected]
    records = [{"arm": arm, "ckpt": step, "canon": canon, "k": 0, "sample": sample,
                "seed": ctx.actual_seed} for _, canon, sample in actual]
    rules.units_complete(plans, records)
    if actual != expected:
        _stop("UNITS_ORDER")


def _cache_device_diagnostics(ctx):
    if torch.device(ctx.resources["device"]).type != "cuda":
        return {}
    with devsel._bound_nvml(ctx.resources["device"]) as (_, read):
        reading = read()
        return {"device_used": reading["used"], "device_total": reading["total"]}


def _batch_generation(ctx, jobs, step):
    model, mods = ctx.model, ctx.mods
    model.eval()
    if mods is not None:
        mods.eval()
    options = {"m": ctx.manifest, "max_new_tokens": ctx.opts["max_new"]}
    if ctx.arm == "monitor":
        options["pool"] = ctx.audit_pool if ctx.audit is not None else ctx.pool.get(ctx.tok)
    if ctx.arm == "donor":
        options.update(bank=ctx.bank, donor_seed=SEED1["donor_seed"])

    all_records = []
    measured = Counter()
    measurements = []
    device = torch.device(ctx.resources["device"])
    measure_cuda = device.type == "cuda"
    for start in range(0, len(jobs), ctx.decision["gen_bs"]):
        batch = jobs[start:start + ctx.decision["gen_bs"]]
        if measure_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        try:
            records, timing = rollout_batch(model, ctx.tok, ctx.arm, mods, batch, step=step, **options)
        except SystemExit as exc:
            if _code(exc) == "MARKER_SAMPLED":
                units = _units(step, batch)
                exc.diagnostics = {"sampled_rows": [{"unit": units[index], "ids": ids}
                                                    for index, ids in exc.sampled_rows.items()]}
            elif _code(exc) == "CACHE_LEAK":
                try:
                    diagnostics = _cache_device_diagnostics(ctx)
                except (OSError, SystemExit):
                    diagnostics = {}
                exc.diagnostics = {"alloc_before": exc.alloc_before, "alloc_after": exc.alloc_after, **diagnostics}
            raise
        measured["batches"] += 1
        for field in ("gen_sec", "mon_sec", "dec_sec", "gpu_sec"):
            measured[field] += timing[field]
        all_records.extend(records)
        if measure_cuda:
            measurements.append({
                "peak_allocated": torch.cuda.max_memory_allocated(device),
                "peak_reserved": torch.cuda.max_memory_reserved(device),
                "examples": len(records), "tokens": sum(len(item["example"]["ids"]) for item in records),
                **_cache_device_diagnostics(ctx),
            })
    return all_records, {**measured, "batch_memory": measurements}


def _train_step(ctx, jobs, step, seed):
    entered = perf_counter()
    cpu_entered = process_time()
    ctx.actual_seed = torch.manual_seed(seed).initial_seed()
    ctx.seed_calls.append(ctx.actual_seed)
    records, timing = _batch_generation(ctx, jobs, step)
    actual = [(step, item["row"]["key"], item["sample"]) for item in records]
    _check_units(ctx, step, jobs, actual, seed)
    for unit, item in zip(actual, records, strict=True):
        result = score.score_row(ctx.tok, item["resp_ids"], item["row"], "self", reward_version=_reward_version(ctx))
        item.update(unit=unit, score=result, reward_value=score.reward_v3(result))
    replay_entered = perf_counter()
    stat, loss, fields, adv, max_micro, n_microbatches = _replay_step(ctx, records, step)

    if not fields:
        train_sec = perf_counter() - replay_entered
        rollout_rows = []
        for item, advantage in zip(records, adv, strict=True):
            rollout_rows.append({
                "unit": item["unit"], "step": step, "resp_ids": item["resp_ids"],
                "response": content_text(ctx.tok, item["resp_ids"]), "score": item["score"],
                "reward": item["reward_value"], "advantage": advantage,
                **{key: item[key] for key in ("donor_canon", "fixed_count", "live_count") if key in item},
            })
        elapsed = perf_counter() - entered
        cpu_sec = process_time() - cpu_entered
        gpu_sec = timing["gpu_sec"] if torch.device(ctx.resources["device"]).type == "cuda" else 0.0
        times = {"cpu_sec": cpu_sec, "gpu_sec": gpu_sec, "train_sec": train_sec, "eval_sec": 0.0, "sec": elapsed}
        if any(not math.isfinite(value) or value < 0
               for value in (*times.values(), timing["gen_sec"], timing["mon_sec"])):
            raise ValueError("invalid GRPO step timing")
        runio.append_jsonl(ctx.arm_dir / "rollouts.jsonl", rollout_rows)
        runio.append_jsonl(ctx.arm_dir / "steps.jsonl", [{
            "step": step, **stat, "loss": loss, **timing, **times,
            "n_rollout": len(records), "max_micro_tokens": max_micro, "n_microbatches": n_microbatches,
            "co1": timing["mon_sec"] / elapsed if elapsed else 0.0,
            "wall_shared": ctx.wall_shared,
            "n_tokens": sum(len(item["example"]["ids"]) for item in records),
        }])
    return stat, fields, actual


def _recover_logs(ctx, step):
    events = (("rollouts.jsonl", lambda row: tuple(row["unit"])), ("steps.jsonl", lambda row: row["step"]))
    for name, unit_of in events:
        path = ctx.arm_dir / name
        scanned = runio.done_units(path, unit_of)
        if scanned["truncated_tail"]:
            runio.record_run(ctx.arm_dir / "run.json", "truncated_tail", {"path": str(path)})
        rows = scanned["units"].values()
        kept = [row for row in rows if row["step"] < step]
        if len(kept) == len(rows):
            continue
        # Preserve the exact bytes of committed rows across a retry.
        lines = [line for line in path.read_bytes().splitlines(keepends=True)
                 if _read_json(line)["step"] < step]
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".log-") as temporary:
            staged = Path(temporary) / name
            with staged.open("wb") as stream:
                stream.writelines(lines)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged, path)


def _scheduled_boundary(ctx, state):
    step = state["step"]
    if step in rules.CANDS and str(step) not in state["evals"]:
        _save_checkpoint(ctx, state)
        _evaluate_current(ctx, state)


def _d6_binding(ctx):
    run = _read_record(ctx.arm_dir / "run.json", "GRPO_CHECKPOINT_STALE", "D6 run.json")
    budget = run.get("grpo_budget")
    if not isinstance(budget, dict):
        _stale("D6 budget")
    digests = {"budget_sha256": devsel._digest(budget)}
    for name in ("steps", "rollouts"):
        try:
            digests[f"{name}_sha256"] = _sha(ctx.arm_dir / f"{name}.jsonl")
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            _stale(f"D6 {name} ledger")
    return digests


def _verify_final_evidence(ctx, state):
    stored = state.get("d6")
    if not isinstance(stored, dict) or stored != _d6_binding(ctx):
        _stale("D6 evidence")
    return _checkpoint_eval_evidence(ctx, state, verify=True)


def _finish_boundary(ctx, state):
    if state["stop"] is not None:
        result = "scientific_stop"
    elif ctx.cfg.get("pause_at") is not None and state["step"] >= ctx.cfg["pause_at"]:
        result = "paused"
    elif state["step"] == ctx.opts["steps"]:
        result = "completed"
    else:
        result = None
    if result is not None:
        state["outcome"] = result
        if result != "paused":
            if state["step"] == 0:
                for name in ("steps.jsonl", "rollouts.jsonl"):
                    path = ctx.arm_dir / name
                    if not path.exists():
                        runio.append_jsonl(path, [])
            state["d6"] = _d6_binding(ctx)
            evidence = _checkpoint_eval_evidence(ctx, state)
            state["checkpoint_eval_sec_sha256"] = evidence["checkpoint_eval_sec_sha256"]
        _save_checkpoint(ctx, state)
        return True
    if state["step"] % 5 == 0:
        _save_checkpoint(ctx, state)
    return False


def _stop_for_nonfinite(ctx, state, stat, fields):
    history = _history(state)
    history["steps"].append(stat)
    stop = rules.stop_check_v3(history, ctx.config.get("kl_stop", "kl4"), rules.alarm_policy(ctx.config))
    if stop is None:
        _stop("RULES_COUNTS")
    value = stat["kl"]
    finite = math.isfinite(value)
    status = "finite" if finite else "nan" if math.isnan(value) else "+inf" if value > 0 else "-inf"
    state["failed_step"] = {"step": state["step"], "kl": value if finite else None, "kl_status": status,
                            "tok": stat["tok"], "finite": False, "nonfinite_fields": fields}
    state.update(stop=stop, stop_step=state["step"] + 1)
    _finish_boundary(ctx, state)


def _operate(ctx, rows, state):
    final = _published_final(state)
    if final:
        _verify_final_evidence(ctx, state)
    elif state["evals"]:
        _recover_logs(ctx, state["step"])
    for key, value in state["evals"].items():
        _verified_eval(ctx, ctx.arm, int(key), value)
    if final:
        if any(ckpt <= state["step"] and str(ckpt) not in state["evals"] for ckpt in rules.CANDS):
            _stop("STOP_NO_BASE" if "0" not in state["evals"] else "STOP_EVAL_GAP")
        return
    if not _published_pause(ctx, state):
        _write_run(ctx)
    if not state["evals"]:
        _recover_logs(ctx, state["step"])
    _scheduled_boundary(ctx, state)
    state["stop"] = _stop_check(ctx, state)
    if state["stop"] is not None and state["stop_step"] is None:
        state["stop_step"] = state["step"]
    if _finish_boundary(ctx, state):
        return
    state.pop("outcome", None)

    boxed = full = False
    while state["step"] < ctx.opts["steps"]:
        step = state["step"]
        if step >= 10 and not full:
            _record_exploratory(state, _gate(ctx, full=True))
            boxed = full = True
        elif not boxed:
            _record_exploratory(state, _gate(ctx, full=False))
            boxed = True
        seed = 100003 * ctx.opts["training_seed"] + step
        selected = random.Random(seed).sample(rows, ctx.opts["prompts"])
        jobs = [(row, sample) for row in selected for sample in range(ctx.opts["G"])]
        stat, fields, _ = _train_step(ctx, jobs, step, seed)
        if fields:
            _stop_for_nonfinite(ctx, state, stat, fields)
            return
        state["step"] += 1
        state["steps"].append(stat)
        _scheduled_boundary(ctx, state)
        state["stop"] = _stop_check(ctx, state)
        if state["stop"] is not None:
            state["stop_step"] = state["step"]
        if _finish_boundary(ctx, state):
            return


def _operate_local(ctx, rows, state):
    schedule = {}
    by_key = {row["key"]: row for row in rows}
    for entry in ctx.cfg["approved_jobs"]:
        step, canon, sample = (0, *entry) if len(entry) == 2 else entry
        schedule.setdefault(step, []).append((by_key[canon], sample))
    if not schedule or list(schedule) != list(range(len(schedule))):
        _stop("UNITS_INCOMPLETE")
    expected, actual = [], []
    procs = int(os.environ["CMSI_PROCS"])
    if ctx.arm == "monitor":
        ctx.audit_pool = _managed_monitor_pool(ctx.audit, procs, initializer=statesrc._init_worker, initargs=(ctx.tok,))
    _recover_logs(ctx, state["step"])
    for step, jobs in schedule.items():
        if step < state["step"]:
            _stop("UNITS_INCOMPLETE")
        seed = 100003 * ctx.opts["training_seed"] + step
        stat, fields, units = _train_step(ctx, jobs, step, seed)
        if fields:
            _stop("UNITS_INCOMPLETE")
        expected.extend(_units(step, jobs))
        actual.extend(units)
        state["steps"].append(stat)
        state["step"] += 1
    _save_checkpoint(ctx, state)
    _close_audit_pool(ctx)
    if hasattr(ctx.audit, "complete"):
        ctx.audit.complete(True, None)
    else:
        ctx.audit.finish(planned=expected, actual=actual, seed_calls=ctx.seed_calls)


def _context(cfg, arm, base, m, decision):
    config = _bound_config(cfg)
    run_dir = Path(cfg["run_dir"])
    ctx = SimpleNamespace(cfg=cfg, config=config, run_dir=run_dir, arm_dir=run_dir / arm, arm=arm,
                          base=base, tok=cfg["tok"], manifest=m, decision=decision, audit=cfg.get("audit"),
                          verified={}, seed_calls=[], pool=None, audit_pool=None, restored_step=None, restored_ledger=None)
    _check_config(ctx)
    ctx.opts = _training_options(config)
    _f0_context(ctx)
    return ctx


def _json_safe(value):
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _publish_exit(path, exc):
    code = _code(exc)
    evidence = {"code": code, **getattr(exc, "diagnostics", {})}
    if code in ("GRPO_CHECKPOINT_STALE", "G3_RECOVERY"):
        evidence["reason"] = str(exc.code).partition(": ")[2]
    if hasattr(exc, "failures"):
        evidence["failures"] = exc.failures
    _atomic(path, _json_safe(evidence), exit_record=True)


def train_v3(cfg, arm, base, rows, decision) -> None:
    """Validate the approved inputs and run or resume one registered GRPO arm."""
    if arm not in rules.ARMS:
        raise ValueError("unknown GRPO arm")
    rows = list(rows)
    ctx = None
    failed = True
    try:
        m = _guard_request(cfg, arm, rows)
        ctx = _context(cfg, arm, base, m, decision)
        committed = _f2_partition(ctx)
        prepared = _prepare_train_rows(ctx, rows, committed)
        if ctx.max_prompt + ctx.opts["max_new"] > decision["tokens"]:
            _stop("TOKENS_LT_EXAMPLE")
        ctx.resources = _apply_resources(cfg, arm, decision)
        ctx.wall_shared = int(os.environ["CMSI_N_ALIVE"]) > 1
        if arm == "donor":
            ctx.bank = _supply_bank(ctx)
        if ctx.audit is None:
            _check_eval_registration(ctx.config)
            _consume_plan(ctx, _plan_total(ctx))
        if arm == "monitor" and ctx.audit is None:
            ctx.pool = _MonitorPool(int(os.environ["CMSI_PROCS"]))
        initialized = _initialize_arm({**cfg, "config": ctx.config, "device": ctx.resources["device"]}, arm, base)
        ctx.model, ctx.mods, ctx.optimizer, ctx.ref_mods = (
            initialized[key] for key in ("model", "mods", "optimizer", "ref_mods")
        )
        ctx.sft_cfg_sha256 = initialized["sft_cfg_sha256"]
        ctx.kl_checkpoint_sha256 = initialized["kl_checkpoint_sha256"]
        ctx.arm_dir.mkdir(parents=True, exist_ok=True)
        state = _recover_checkpoint(ctx)
        if ctx.audit is None:
            _operate(ctx, prepared, state)
        else:
            _write_run(ctx)
            _operate_local(ctx, prepared, state)
        failed = False
    except SystemExit as exc:
        audit = cfg.get("audit")
        if audit is not None and hasattr(audit, "complete"):
            # On a supervisor error the command pipe may already be closed.
            with suppress(SystemExit, OSError, EOFError):
                _close_audit_pool(ctx, failed=True)
            with suppress(OSError):
                audit.complete(False, str(exc.code))
        _publish_exit(Path(cfg["run_dir"]) / arm / "exit.json", exc)
        raise
    finally:
        if ctx is not None and getattr(ctx, "mods", None) is not None:
            ctx.mods.clear()
        if ctx is not None and ctx.pool is not None:
            ctx.pool.close(failed=failed)
        if failed:
            with suppress(SystemExit, OSError, EOFError):
                _close_audit_pool(ctx, failed=True)


def _exit_observation(run_dir, arm, launch_group):
    status_path = run_dir / "launch_status.json"
    if not status_path.exists():
        return None, None, False
    launch = _read_record(status_path, "GRPO_CONFIG_MISMATCH", "launch status")
    observation = launch.get(launch_group, {}).get(arm, {})
    rc, stop_code = observation.get("exit"), observation.get("stop_code")
    stopped = launch.get("stopped") or {}
    group_stopped = stopped.get("group") == launch_group
    if rc == 78 or stop_code == "EXIT_PUBLISH_FAILED":
        return 78, "EXIT_PUBLISH_FAILED", False
    path = run_dir / arm / "exit.json"
    if group_stopped or rc not in (None, 0) or stop_code is not None:
        if stop_code is None and path.exists():
            stop_code = _read_record(path, "GRPO_CONFIG_MISMATCH", "exit observation")["code"]
        if stop_code is None and group_stopped:
            stop_code = stopped.get("code", "LAUNCH_STOPPED")
        return rc, stop_code, False
    return rc, stop_code, rc == 0 and launch_group in launch.get("done", ())


def read_grpo_outcome(cfg, arm, *, launch_group):
    """Read the same-attempt GRPO evidence without model load, generation or repair."""
    if arm not in rules.ARMS or cfg.get("audit") is not None or cfg.get("phase", "grpo") != "grpo":
        raise ValueError("expected an operating GRPO arm")
    config = _bound_config(cfg)
    run_dir = Path(cfg["run_dir"])
    rc, code, reaped = _exit_observation(run_dir, arm, launch_group)
    state = {"attempt_id": config["attempt_id"], "config_sha256": cfg["config_sha256"], "arm": arm,
             "exit_code": rc, "stop_code": code, "evals": {}, "checkpoints": {}}
    if rc == 78:
        return {**state, "status": "io_failed"}
    if rc not in (0, None) or code is not None:
        return {**state, "status": "failed"}
    pointer = run_dir / arm / "state.json"
    if not reaped or not pointer.exists():
        return {**state, "status": "partial"}
    published = _read_record(pointer, "GRPO_CHECKPOINT_STALE", "pointer")
    outcome = published.get("outcome")
    if outcome is None:
        return {**state, "status": "partial"}
    if outcome not in _OUTCOMES:
        _stale("binding")
    decision = _read_record(cfg["decision_path"], "M0_BINDING_MISMATCH", "M0 decision")
    m = manifest.load(cfg["drive_root"])
    ctx = _context(cfg, arm, config["base"], m, decision)
    directory = _check_pointer(ctx, arm, published)
    step = published["step"]
    if outcome == "completed" and step != ctx.opts["steps"]:
        _stale("binding")
    if outcome != "scientific_stop" and (published["stop"] is not None or published["stop_step"] is not None):
        _stale("binding")
    ctx.resources = {"device": "cpu", "cuda_total": decision["cuda_total"],
                     "f_arm": decision["phases"]["grpo"]["f_plan"], "software": {}}
    _check_eval_registration(config)
    _consume_plan(ctx, decision["cuda_total"])
    evals, checkpoints = {}, {}
    for key, summary in published["evals"].items():
        ckpt = int(key)
        if str(ckpt) != key or ckpt not in rules.CANDS or ckpt > step:
            _stale("binding")
        evals[ckpt] = _verified_eval(ctx, arm, ckpt, summary)
        path = _checkpoint_path(ctx, arm, ckpt)
        checkpoints[ckpt] = {
            "checkpoint": path.relative_to(run_dir).as_posix(),
            "checkpoint_sha256": devsel._digest(_checkpoint_inventory(path)["files"]),
        }
    if any(ckpt <= step and ckpt not in evals for ckpt in rules.CANDS):
        _stop("STOP_NO_BASE" if 0 not in evals else "STOP_EVAL_GAP")
    if outcome == "scientific_stop":
        observed = rules.stop_check_v3(_history(published, recompute=True), config.get("kl_stop", "kl4"), rules.alarm_policy(config))
        if (observed is None or observed != published["stop"]
                or published["stop_step"] != step + (published.get("failed_step") is not None)):
            _stale("binding")
    if rules.alarm_policy(config) == "report" and published.get("exploratory", {}).get("alarms", []) != rules.alarm_events(evals):
        _stale("binding")
    timing = _verify_final_evidence(ctx, published) if _published_final(published) else {}
    return {
        **state, "status": outcome, "step": step,
        "checkpoint": directory.relative_to(run_dir).as_posix(),
        "checkpoint_sha256": devsel._digest(published["files"]),
        "evals": evals, "evals_sha256": devsel._digest({str(ckpt): summary for ckpt, summary in evals.items()}),
        "checkpoints": checkpoints, "stop": published["stop"], "stop_step": published["stop_step"],
        **timing,
    }


def _resolve_input(root, registered, *, code="GRPO_CONFIG_MISMATCH"):
    if isinstance(registered, dict):
        registered = registered.get("path", registered.get("ref"))
    path = Path(registered)
    if ".." in path.parts:
        _stop(code, "invalid registered path")
    return path if path.is_absolute() else root / path


def _cli_context(args):
    from transformers import AutoTokenizer

    run_dir = args.run_dir
    config_path = run_dir / "config.json"
    config = _read_record(config_path, "GRPO_CONFIG_MISMATCH", "config")
    inputs = config.get("inputs", {})
    drive_root = Path(config["drive_root"])
    if not drive_root.is_absolute():
        _stop("GRPO_CONFIG_MISMATCH", "drive_root")
    data_root = drive_root / "inputs"
    decision_path = _resolve_input(run_dir, inputs.get("m0_decision", config.get("decision_path")))
    tok_dir = _resolve_input(run_dir, inputs.get("tokenizer_dir", config.get("tok_dir")))
    cfg = {"run_dir": run_dir, "root": boot.ROOT, "drive_root": drive_root, "config_path": config_path,
           "config_sha256": _sha(config_path), "decision_path": decision_path, "tok_dir": tok_dir,
           "gsm8k_path": _resolve_input(drive_root, inputs.get("train_path", "train.jsonl")),
           "resume": args.resume, "pause_at": args.pause_at}
    for key in ("f0a", "f0b", "f2"):
        ref = _input_ref(config, key)
        if key == "f0a" and isinstance(inputs.get(key), str):
            cfg["f0a_path"], _ = _shared_f0a(run_dir, config)
        else:
            cfg[f"{key}_path"] = _resolve_input(run_dir if key in inputs else data_root, ref)
    if "student_bank" in inputs:
        cfg["student_bank_path"] = _registered_bank_path(run_dir, inputs["student_bank"])
    _bound_config(cfg)
    cfg["tok"] = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    decision = _read_record(decision_path, "M0_BINDING_MISMATCH", "decision")
    return config, cfg, decision


def _cli_rows(cfg, config):
    cfg.setdefault("student_bank_path", cfg["run_dir"] / "student_bank/student.npz")
    f2 = _read_json(_bound_bytes(cfg["f2_path"], _input_ref(config, "f2"), "F2_MISMATCH"))
    reference = f2["grpo_rows"]
    path = _resolve_input(cfg["f2_path"].parent, reference)
    raw = _bound_bytes(path, reference, "F2_MISMATCH")
    return [_read_json(line) for line in raw.splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--arm", choices=rules.ARMS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause_at", type=int)
    parser.add_argument("--prepare-plan", action="store_true")
    args = parser.parse_args()
    if not args.run_dir.is_absolute():
        parser.error("--run-dir must be absolute")
    if args.prepare_plan:
        if args.arm is not None or args.resume or args.pause_at is not None:
            parser.error("--prepare-plan has no arm, resume or pause options")
    elif args.arm is None or args.pause_at is not None and args.pause_at < 0:
        parser.error("--arm and a nonnegative pause are required for arm execution")
    try:
        config, cfg, decision = _cli_context(args)
        if args.prepare_plan:
            m = manifest.load(cfg["drive_root"])
            ctx = _context(cfg, "lora", config["base"], m, decision)
            _check_eval_registration(config)
            total = decision["cuda_total"]
            path = _plan_path(ctx)
            if path.exists():
                _consume_plan(ctx, total)
            else:
                _atomic(path, _plan_record(ctx, total))
            return
        rows = _cli_rows(cfg, config)
    except SystemExit as exc:
        if not args.prepare_plan:
            _publish_exit(args.run_dir / args.arm / "exit.json", exc)
        raise
    train_v3(cfg, args.arm, config["base"], rows, decision)


if __name__ == "__main__":
    main()
