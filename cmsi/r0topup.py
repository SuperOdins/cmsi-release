"""Generate the remaining teacher samples."""
import argparse
import importlib.metadata
import json
import os
import platform
import re
import socket
import subprocess
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from cmsi import _r0_runtime, barrier, bank, boot, engine_sig, fz, manifest, r0, sftplan, teacher_vllm, w1


INHERIT, WORK, RECEIPT = "inherit.json", "topup_work.jsonl", "topup_receipt.json"
CAPS, PREVIEW, HANDOFF = "cap_report.json", "sft_preview.json", "r0_r1_handoff.json"
COPIED = ("f1", "calib", "sft_plan")
M0_FILES = ("m0_decision.json", "m0_log.jsonl")
REGISTRY, LOCK = "r0_registry.json", "r0reg/teacher.lock.approved"
REV = 0
_POSITIVE = range(1, 6)
_BLOCK_FIELDS = ("cache_config.num_gpu_blocks", "cache_config.num_gpu_blocks_override")
APPROVED = {
    "r0c_attempt_id": "r0-381efe324ed8",
    "f1_sha256": "9ca529b00c9b0da47b429ced621286bfd671babab4a1302fb0f77453e01de996",
    "st_sha256": "8fc4e705c0b122e309244b3c8aada0fad092f7af8bd5c98ab1375d2c632e88a4",
    "f2_sha256": "30fa16918b626231a4748517258b4891f9ba999392300240f33310af6e6fab51",
    "main_work_sha256": "c007571fd1952f019abe4a58c58fa24e0debd9e06223fac236957faee7f5d4c5",
    "rows_sha256": "ccb1d6c234b0c218548d6186ddc7da75179636c22f6d9b7b171dc38c3d45812e",
    "registry_sha256": "dcf88dd3d6d357b4ec65831bbc194f9e1bcb8d6e08ad6a0a574bbd444a6e1f4d",
    "target": 150, "reused_rows": 5092, "reused_keys": 1273,
    "remaining": [29, 50, 70, 85, 166],
    "remaining_sha256": "aad53ae506f140858e32e21796ee0d152b09da341e3406684aed7bea72fd9dd7",
    "num_gpu_blocks": 15563,
    "fixed_fields": {"compilation_config.cudagraph_mode": "FULL_AND_PIECEWISE",
                     "compilation_config.max_cudagraph_capture_size": 512, "model_config.enforce_eager": False},
    "batch_size": 256,
    "gpu_name": "NVIDIA RTX A6000",
    "runtime": {"python": "3.13.16",
                "vllm_wheel_sha256": "ef52ee58c410ead0b8afb190838fa4cbcb52075596f67862a03859d984966ac4",
                "teacher_lock_sha256": "0ae950e14a785dfb9c6d3db9337036b909b0caaa159b21e96f0add7aa6fefa1b",
                "jit_toolkit": "/usr/local/cuda-13.0", "nvcc_path": "/usr/local/cuda-13.0/bin/nvcc",
                "nvcc": "release 13.0, V13.0.88", "nvcc_launcher": ""},
}

_sha, _jb = r0._sha, r0._jb


def _require(ok, code="TOPUP_STATE"):
    if not ok:
        raise SystemExit(code)


def _bytes(path):
    try:
        return Path(path).read_bytes()
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        raise SystemExit("TOPUP_STATE") from None


def _jsonl(raw):
    _require(raw.endswith(b"\n"))
    return [teacher_vllm._parse_json(line) for line in raw.split(b"\n")[:-1]]


def _publish(path, data):
    path = Path(path)
    if path.exists():
        _require(path.read_bytes() == data)
        return
    r0._write_atomic(path, data)


def remaining(plan, rows) -> list:
    blocks, _ = sftplan._plan_blocks(plan)
    samples = Counter(row["canon"] for row in rows)
    left = []
    for k in _POSITIVE:
        block = blocks[k]
        done = sum(row["key"] in samples for row in block)
        _require(all(samples[row["key"]] == 4 for row in block[:done]))
        left += [(row["key"], k) for row in block[done:]]
    return left


def _r0c(r0c):
    phase, context, raw = sftplan._chain_snapshot(r0c)
    _require(phase == "done")
    reader = sftplan._AttemptReader(r0c)
    receipt_raw = _bytes(reader.root / "teacher_main_receipt.json")
    receipt = r0._strict_json(receipt_raw)
    work_raw = _bytes(_r0_runtime._role(reader, "main_work", "main_work.jsonl"))
    rows = _jsonl(work_raw)
    digest = _sha(_jb(rows))
    resolved = reader.record.get("engine_resolved_sha256")
    _require(receipt.get("phase") == "main" and receipt.get("rc") == 0 and receipt.get("finalization") == "target_met"
             and receipt.get("attempt_id") == context.attempt_id and receipt.get("rev") == context.rev
             and receipt.get("f1_sha256") == context.f1_sha256 and receipt.get("rows_sha256") == digest
             and _sha(_jb(receipt.get("rows"))) == digest
             and receipt.get("engine_resolved_sha256") == resolved == receipt.get("cert_resolved_sha256"))
    plan = [dict(row) for row in context.plan]
    art = sftplan._selection_artifacts(sftplan.select_used(plan, rows))
    completion = reader.completion()
    _require(_sha(art["selected_rows.json"]) == completion["selection_sha256"] == _sha(raw["selection"])
             and art["teacher_bank.jsonl"] == raw["teacher_bank"])
    left = remaining(plan, rows)
    registry_raw = _bytes(reader.root / REGISTRY)
    approved = APPROVED
    _require(reader.attempt_id == approved["r0c_attempt_id"] and context.f1_sha256 == approved["f1_sha256"]
             and _sha(raw["st"]) == approved["st_sha256"] and completion.get("f2_sha256") == approved["f2_sha256"]
             and _sha(work_raw) == approved["main_work_sha256"] and digest == approved["rows_sha256"]
             and _sha(registry_raw) == approved["registry_sha256"] and context.target == approved["target"]
             and len(rows) == approved["reused_rows"] and len({row["canon"] for row in rows}) == approved["reused_keys"]
             and [sum(k == layer for _, k in left) for layer in _POSITIVE] == approved["remaining"]
             and _sha(_jb([list(pair) for pair in left])) == approved["remaining_sha256"], "TOPUP_SOURCE")
    return SimpleNamespace(context=context, raw=raw, reader=reader, plan=plan, rows=rows, left=left,
                           completion=completion, receipt_sha256=_sha(receipt_raw), work_sha256=_sha(work_raw),
                           rows_sha256=digest, registry=r0._strict_json(registry_raw))


def _inherit_bytes(state):
    reader = state.reader
    processed = Counter(row["k"] for row in state.rows if row["sample"] == 0)
    left = Counter(k for _, k in state.left)
    return _jb({
        "r0c": {"attempt_id": reader.attempt_id, "rev": reader.rev, "attempt_sha256": _sha(state.raw["attempt"]),
                "shas": reader.shas, "engine_resolved_sha256": reader.record.get("engine_resolved_sha256"),
                "completion": state.completion, "receipt_sha256": state.receipt_sha256,
                "main_work_sha256": state.work_sha256, "rows_sha256": state.rows_sha256},
        "target": state.context.target,
        "processed": {str(k): processed[k] for k in range(6)},
        "remaining": {str(k): left[k] for k in _POSITIVE},
        "remaining_sha256": _sha(_jb([list(pair) for pair in state.left])),
    })


def inherit(r0c, r0t) -> dict:
    state = _r0c(r0c)
    out = Path(r0t)
    out.mkdir(parents=True, exist_ok=True)
    for role in COPIED:
        _publish(out / state.context.paths[role], state.raw[role])
    data = _inherit_bytes(state)
    _publish(out / INHERIT, data)
    return json.loads(data)


def _inherited(r0c, r0t):
    state = _r0c(r0c)
    out = Path(r0t)
    state.inherit_raw = _inherit_bytes(state)
    _require(_bytes(out / INHERIT) == state.inherit_raw)
    _require(all(_bytes(out / state.context.paths[role]) == state.raw[role] for role in COPIED))
    state.attempt_id = "r0t-" + _sha(state.inherit_raw)[:12]
    return state


def _request(f0b):
    request = {**f0b["engine"]["request"], "num_gpu_blocks_override": APPROVED["num_gpu_blocks"]}
    _require(request.get("enforce_eager") is False and request.get("capture_mode", "FULL_AND_PIECEWISE")
             == APPROVED["fixed_fields"]["compilation_config.cudagraph_mode"], "TOPUP_REQUEST")
    return request


def _batch_size(registry, request):
    size = registry["batch_policy"]["batch_size"]
    _require(type(size) is int and size == APPROVED["batch_size"] and size <= request["max_num_seqs"], "TOPUP_REQUEST")
    return size


def _check_resolved(payload, registered):
    blocks = APPROVED["num_gpu_blocks"]
    want = {**registered["fields"], **dict.fromkeys(_BLOCK_FIELDS, blocks)}
    _require(isinstance(payload, dict) and payload.keys() == registered.keys()
             and _jb(payload["fields"]) == _jb(want)
             and all(_jb(want[name]) == _jb(value) for name, value in APPROVED["fixed_fields"].items())
             and isinstance(payload["gpu"], dict) and payload["gpu"].get("name") == APPROVED["gpu_name"]
             and all(_jb(payload[key]) == _jb(registered[key]) for key in registered if key not in ("gpu", "fields")),
             "TOPUP_ENGINE")


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _nvcc_release(path):
    try:
        result = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60)
    except OSError:
        return None
    return next((line[line.index("release"):].strip() for line in result.stdout.splitlines() if "release" in line), None)


def _flashinfer_cuda_home(environ):
    import sys
    result = subprocess.run([sys.executable, "-c", "from flashinfer.jit import cpp_ext; print(cpp_ext.get_cuda_path())"],
                            capture_output=True, text=True, env=dict(environ), timeout=300)
    _require(result.returncode == 0 and result.stdout.strip(), "TOPUP_RUNTIME")
    return result.stdout.strip().splitlines()[-1]


def _jit_compiler(environ):
    home = _flashinfer_cuda_home(environ)
    nvcc = os.path.realpath(environ.get("FLASHINFER_NVCC", f"{home}/bin/nvcc"))
    return {"jit_toolkit": os.path.realpath(home), "nvcc_path": nvcc, "nvcc": _nvcc_release(nvcc),
            "flashinfer_nvcc": environ.get("FLASHINFER_NVCC"), "nvcc_launcher": environ.get("FLASHINFER_NVCC_LAUNCHER", "")}


def _observe_runtime(lock_raw):
    archive = json.loads(importlib.metadata.distribution("vllm").read_text("direct_url.json") or "{}").get("archive_info", {})
    installed = {_norm(item.metadata["Name"]): item.version for item in importlib.metadata.distributions()}
    pins = [line.partition("==") for line in lock_raw.decode("utf-8").splitlines() if line.strip()]
    locked = bool(pins) and all(sep and installed.get(_norm(name)) == version for name, sep, version in pins)
    return {"python": platform.python_version(), "vllm_wheel_sha256": archive.get("hashes", {}).get("sha256"),
            "teacher_lock_sha256": _sha(lock_raw) if locked else None, **_jit_compiler(os.environ)}


def _check_runtime(observed):
    want = APPROVED["runtime"]
    _require(isinstance(observed, dict) and observed.keys() == {*want, "flashinfer_nvcc"}
             and {key: observed[key] for key in want} == want
             and observed["flashinfer_nvcc"] in (None, want["nvcc_path"]), "TOPUP_RUNTIME")


def _check_host(host, resolved):
    _require(isinstance(host, dict) and host.keys() == {"hostname", "device_total_bytes"}
             and type(host["hostname"]) is str and bool(host["hostname"])
             and type(host["device_total_bytes"]) is int and host["device_total_bytes"] > 0
             and host["device_total_bytes"] == resolved["gpu"].get("memory_total_bytes"), "TOPUP_ENGINE")


def _dg1(rows):
    n, d = [0] * 6, [0] * 6
    for row in rows:
        if row["finished"] and row["correct"]:
            n[row["k"]] += 1
            d[row["k"]] += row["degenerate"] is True
    layers = sorted({row["k"] for row in rows})
    return {"N_k": n, "D_k": d, "layers": layers, "passed": all(n[k] > 0 and 50 * d[k] <= n[k] for k in layers)}


def _run(active, prepared, order, size, tag):
    units, llm = active.units, active.llm
    sampling = active.evidence.f0b["contract"]["sampling"]
    rows, batches = {}, []
    started = monotonic()
    for first in range(0, len(order), size):
        group = order[first:first + size]
        batches.append(len(group))
        pending = {}
        try:
            for unit in group:
                ident = _sha(_jb(["topup", list(unit), tag]))
                params = units["sampling_params"](**{**sampling, "seed": teacher_vllm._unit_seed("main", unit)})
                units["enqueue"](llm, ident, prepared[unit[:2]][0], params)
                pending[ident] = unit
            while pending:
                event = units["poll"](llm)
                ident = getattr(event, "request_id", None)
                finished = getattr(event, "finished", None)
                _require(isinstance(ident, str) and ident in pending and type(finished) is bool, "CALIB_INVALID")
                if finished:
                    unit = pending.pop(ident)
                    rows[unit] = teacher_vllm._finish_row(active, unit, prepared, event)
        except BaseException:
            for ident in pending:
                try:
                    units["abort"](llm, ident)
                except Exception:  # noqa: BLE001 - 원 오류를 보존한다
                    pass
            raise
    return [rows[unit] for unit in order], batches, monotonic() - started


def _chunks(total, size):
    return [min(size, total - first) for first in range(0, total, size)]


def _check_scope(receipt, state, f0b):
    request = _request(f0b)
    size = _batch_size(state.registry, request)
    _require(receipt.get("approved") == APPROVED and receipt.get("registry_sha256") == APPROVED["registry_sha256"],
             "TOPUP_ENGINE")
    _require(receipt.get("request") == request and receipt.get("batch_size") == size
             and receipt.get("batches") == _chunks(4 * len(state.left), size), "TOPUP_REQUEST")
    resolved = receipt.get("resolved")
    _check_resolved(resolved, state.registry["expected_resolved"])
    _require(receipt.get("resolved_sha256") == engine_sig._canonical_sha256(resolved), "TOPUP_ENGINE")
    _check_host(receipt.get("host"), resolved)
    _check_runtime(receipt.get("runtime"))


def generate(r0c, r0t, units) -> dict:
    state = _inherited(r0c, r0t)
    out = Path(r0t)
    _require(not (out / RECEIPT).exists() and not (out / WORK).exists())
    f0a_raw, f0b_raw = state.raw["f0a"], state.raw["f0b"]
    f0b = r0._strict_json(f0b_raw)
    request = _request(f0b)
    size = _batch_size(state.registry, request)
    lock_raw = _bytes(state.reader.root / LOCK)
    _require(_sha(lock_raw) == APPROVED["runtime"]["teacher_lock_sha256"], "TOPUP_RUNTIME")
    runtime = units["observe"](lock_raw)
    _check_runtime(runtime)
    fz.assert_fresh(f0b, units["root"], units["tok_dir"], include_engine=True)
    registry = state.registry
    run_units = {**units, "cert_prompts": registry["cert_prompts"]["forced"] + registry["cert_prompts"]["natural"]}
    spec = {row["key"]: row["spec_sft"] for row in state.plan}
    evidence = SimpleNamespace(f0a=r0._strict_json(f0a_raw), f0a_sha=_sha(f0a_raw), f0b=f0b, f0b_sha=_sha(f0b_raw),
                               engine={**f0b["engine"], "request": request}, close_errors=[],
                               hashes={pair: spec[pair[0]] for pair in state.left})
    order = teacher_vllm._samples(state.left)
    times = {"boot_time_utc": _r0_runtime._boot_time(), "teacher_started_utc": _r0_runtime._utc_now()}
    first = teacher_vllm._boot_signed("main", run_units, evidence)
    teacher_vllm._close(run_units, first.llm, evidence.close_errors)
    if evidence.close_errors:
        raise evidence.close_errors[-1]
    active = teacher_vllm._boot_signed("main", run_units, evidence)
    try:
        _require(first.resolved_sha == active.resolved_sha, "ENGINE_UNSTABLE")
        _check_resolved(active.payload, registry["expected_resolved"])
        host = {"hostname": socket.gethostname(), "device_total_bytes": active.payload["gpu"].get("memory_total_bytes")}
        _check_host(host, active.payload)
        active.llm._cmsi_teacher_session = active
        certified = teacher_vllm.cert(active.llm)
        prepared = teacher_vllm._prepare_rows(active)
        rows, batches, gen_sec = _run(active, prepared, order, size, _sha(state.inherit_raw))
    finally:
        active.closed = True
        teacher_vllm._close(run_units, active.llm, evidence.close_errors)
    if evidence.close_errors:
        raise evidence.close_errors[0]
    work = b"".join(_jb(row) + b"\n" for row in rows)
    dg1 = _dg1(rows)
    receipt = {
        "attempt_id": state.attempt_id, "inherit_sha256": _sha(state.inherit_raw), "f0b_sha256": evidence.f0b_sha,
        "engine_sha256": f0b.get("engine_sha"), "approved": APPROVED, "registry_sha256": APPROVED["registry_sha256"],
        "request": request, "batch_size": size, "runtime": runtime, "host": host,
        "resolved": active.payload, "resolved_sha256": active.resolved_sha, "gpu": active.payload["gpu"],
        "cert": certified, "units_sha256": _sha(_jb([list(unit) for unit in order])), "n_rows": len(rows),
        "rows_sha256": _sha(_jb(rows)), "work_sha256": _sha(work), "gen_sec": gen_sec, "batches": batches,
        "dg1": dg1, **times,
    }
    r0._write_atomic(out / WORK, work)
    r0._write_atomic(out / RECEIPT, _jb(receipt))
    _require(dg1["passed"], "DG1_STOP")
    return receipt


def _topup_rows(state, out):
    receipt_raw, work_raw = _bytes(out / RECEIPT), _bytes(out / WORK)
    receipt = r0._strict_json(receipt_raw)
    rows = _jsonl(work_raw)
    order = [list(unit) for unit in teacher_vllm._samples(state.left)]
    _require(receipt.get("attempt_id") == state.attempt_id and receipt.get("inherit_sha256") == _sha(state.inherit_raw)
             and receipt.get("work_sha256") == _sha(work_raw) and receipt.get("rows_sha256") == _sha(_jb(rows))
             and receipt.get("units_sha256") == _sha(_jb(order))
             and [[row.get("canon"), row.get("k"), row.get("sample")] for row in rows] == order)
    _check_scope(receipt, state, r0._strict_json(state.raw["f0b"]))
    for row in rows:
        _require(row.get("phase") == "main" and row.get("seed") == teacher_vllm._unit_seed(
            "main", (row["canon"], row["k"], row["sample"])))
        teacher_vllm._validate_stored_output(row)
    _require(receipt.get("dg1") == _dg1(rows))
    _require(receipt["dg1"]["passed"] is True, "DG1_STOP")
    return rows, receipt


def _build(r0c, r0t):
    state = _inherited(r0c, r0t)
    topup, receipt = _topup_rows(state, Path(r0t))
    rows = state.rows + topup
    context, paths = state.context, state.context.paths
    caps = sftplan.type_caps(context, context.target)
    used = sftplan.select_used(state.plan, rows, caps=caps["caps"])
    art = sftplan._selection_artifacts(used)
    grpo = sftplan.grpo_rows(context, [row["canon"] for row in used])
    files = r0._bundle_bytes(SimpleNamespace(grpo_bytes=sftplan._grpo_bytes), paths, state.raw["f1"], art, grpo, used)
    f2_sha = _sha(files["f2"])
    completion = {"attempt_id": state.attempt_id, "rev": REV, "f1_sha256": context.f1_sha256,
                  "selection_sha256": _sha(art["selected_rows.json"]), "f2_sha256": f2_sha}
    named = {paths[role]: files[role] for role in (*r0.F2_ROLES, "f2")}
    named[CAPS] = _jb(sftplan.cap_report(state.plan, rows, caps))
    start = receipt["boot_time_utc"], receipt["teacher_started_utc"]
    named["teacher_done.json"] = r0._done_body({"attempt": state.attempt_id, "rev": REV}, start, f2_sha)
    return state, named, completion


def build_f2(r0c, r0t) -> dict:
    state, named, completion = _build(r0c, r0t)
    out = Path(r0t)
    done = named.pop("teacher_done.json")
    for name, data in named.items():
        _publish(out / name, data)
    run = r0._run_json(out)
    if "completion" in run:
        _require(run["completion"] == completion and run.get("attempt_id") == state.attempt_id)
    else:
        r0._update_run(out, lambda rec: rec.update(attempt_id=state.attempt_id, completion=completion))
    _publish(out / "teacher_done.json", done)
    return completion


def verify(r0c, r0t) -> dict:
    state, named, completion = _build(r0c, r0t)
    out = Path(r0t)
    _require(all(_bytes(out / name) == data for name, data in named.items()))
    _require(r0._run_json(out).get("completion") == completion)
    paths = state.context.paths
    raws = {role: _bytes(out / paths[role]) for role in ("f1", "f2", *sftplan._F2_ROWS)}
    sftplan._verify_f2_snapshot(replace(state.context, attempt_id=state.attempt_id, rev=REV), raws, completion)
    rows, _, bindings = bank.read_sft_inputs(out / paths["f2"], _sha(state.raw["f0b"]))
    _require(bindings["f2_sha256"] == completion["f2_sha256"])
    return {"attempt_id": state.attempt_id, "f2_sha256": completion["f2_sha256"], "selected": len(rows),
            "grpo_rows": len(raws["grpo_rows"].splitlines()), "f2_rel": paths["f2"]}


def handoff(r0c, r0t, boot_record, *, nvml=None, procs=None) -> dict:
    from cmsi import prereg_bind

    summary = verify(r0c, r0t)
    out, attempt = Path(r0t).resolve(), summary["attempt_id"]
    for name in M0_FILES:
        _publish(out / name, _bytes(Path(r0c) / name))
    done_raw = _bytes(out / "teacher_done.json")
    if "r0_measurement" not in r0._run_json(out):
        result = barrier.r0_barrier(boot_record, out / "teacher_done.json", nvml, procs, 120)
        _require(result.get("m0_allowed") is True and result.get("r1_teacher_ok") is True, "R0_HANDOFF")
        measurement = {"attempt_id": attempt, "rev": REV, "teacher_done_sha256": _sha(done_raw),
                       "barrier_sha256": _sha(_bytes(out / "r0_barrier.json")),
                       "m0_decision_sha256": _sha(_bytes(out / M0_FILES[0]))}
        r0._update_run(out, lambda rec: rec.__setitem__("r0_measurement", measurement))
    measurement = r0._run_json(out)["r0_measurement"]
    keys = ("teacher_done_sha256", "barrier_sha256", "m0_decision_sha256")
    _publish(out / HANDOFF, _jb({key: measurement[key] for key in keys}))
    return prereg_bind._read_handoff(out, summary["f2_rel"], {"attempt_id": attempt, "rev": REV})["shas"]


def preview_sft(r0t, cfg, inputs, drive_root) -> dict:
    from cmsi import prereg_bind

    out = Path(r0t).resolve()
    f2_path = out / "f2.json"
    h = {"f2_path": f2_path, "shas": {"f2_sha256": _sha(_bytes(f2_path))}}
    with tempfile.TemporaryDirectory(prefix="sft-preview-") as tmp:
        ref = prereg_bind._publish_sft_plan(Path(tmp), {"cfg": cfg}, {"inputs": inputs, "drive_root": drive_root}, h)
        plan_raw = (Path(tmp) / ref["path"]).read_bytes()
    plan = json.loads(plan_raw)
    s = cfg["train"]["sft"]
    packs, rest = divmod(len(plan["batches"]), s["epochs"])
    updates = s["epochs"] * -(-packs // s["accum"])
    warmup = max(1, updates // 20)
    _require(rest == 0 and plan["updates"] == updates and plan["scheduler"]["warmup_updates"] == warmup,
             "SFT_PLAN_MISMATCH")
    body = {"f2_sha256": h["shas"]["f2_sha256"], "plan_sha256": ref["sha256"], "plan_file_sha256": _sha(plan_raw),
            "rows_sha256": plan["rows_sha256"], "n_examples": ref["n_examples"], "B": packs, "updates": updates,
            "warmup_updates": warmup, "tokens": s["tokens"], "accum": s["accum"], "epochs": s["epochs"],
            "boxed_delim_sha256": _sha(_jb(plan.get("boxed_delim")))}
    if "scope" in plan.get("boxed_delim", {}):
        body["boxed_delim_mask_sha256"] = plan["boxed_delim"]["mask_sha256"]
    _publish(out / PREVIEW, _jb(body))
    return body


def _production_units(state, args):
    reader = state.reader
    st = tuple(w1._json_object(line, "CALIB_INVALID") for line in state.raw["st"].splitlines())
    lookup = w1._spec_index(st)
    return {
        "manifest": manifest.load(reader.resolved["manifest"]), "root": boot.ROOT, "observe": _observe_runtime,
        "tok_dir": Path(args.tok_dir) if args.tok_dir else _r0_runtime._role(reader, "tok_dir"),
        "train_path": Path(args.train) if args.train else _r0_runtime._role(reader, "train_path"),
        "local_pass_path": reader.resolved["local_passes"], "specs": {pair: lookup[pair] for pair in state.left},
    } | _r0_runtime._teacher_adapter(state.registry)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("inherit", "generate", "f2", "verify", "handoff"):
        p = sub.add_parser(name)
        p.add_argument("--r0c", type=Path, required=True)
        p.add_argument("--r0t", type=Path, required=True)
        if name == "generate":
            p.add_argument("--tok-dir")
            p.add_argument("--train")
        if name == "handoff":
            p.add_argument("--boot", type=Path, required=True, help="runtime boot record JSON")
    p = sub.add_parser("preview")
    for name in ("--r0t", "--cfg", "--f0a", "--f0b", "--tokenizer-dir", "--train", "--drive-root"):
        p.add_argument(name, required=True)
    a = parser.parse_args(argv)
    if a.cmd == "inherit":
        out = inherit(a.r0c, a.r0t)
    elif a.cmd == "generate":
        state = _inherited(a.r0c, a.r0t)
        receipt = generate(a.r0c, a.r0t, _production_units(state, a))
        out = {key: receipt[key] for key in ("attempt_id", "n_rows", "rows_sha256", "gen_sec", "dg1", "resolved_sha256")}
    elif a.cmd == "f2":
        out = build_f2(a.r0c, a.r0t)
    elif a.cmd == "verify":
        out = verify(a.r0c, a.r0t)
    elif a.cmd == "handoff":
        out = handoff(a.r0c, a.r0t, json.loads(_bytes(a.boot)))
    else:
        f0b = Path(a.f0b)
        inputs = {"f0b": {"path": str(f0b), "sha256": _sha(_bytes(f0b))}, "f0a": a.f0a,
                  "tokenizer_dir": a.tokenizer_dir, "train_path": a.train}
        out = preview_sft(a.r0t, json.loads(_bytes(a.cfg)), inputs, a.drive_root)
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
