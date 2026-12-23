"""Hand-over checks between teacher generation and training."""
import copy
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import tempfile
import time

import psutil

from cmsi import boot as _boot

MARGIN = 512 * 2**20
POLL_S = 1.0
ALLOWED_FAIL = {"CALIB_INVALID", "ENGINE_FORMAT_UNSUPPORTED", "ENGINE_CERT_MISSING", "W1_FAIL", "PROMPT_TOO_LONG",
                "ENGINE_FIELD_MISSING", "ENGINE_UNSTABLE", "DG1_STOP", "TG_STOP", "SFT_TARGET_SHORT", "DONOR_EMPTY"}
PRE_START_OK = {"W1_FAIL", "PROMPT_TOO_LONG"}
HEX64 = re.compile(r"[0-9a-f]{64}")
TIME_RE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
CONTRACT = {"seed": 20261215, "dtype": "float32", "byte_order": "little", "memory_order": "C", "generator": "cpu",
            "draw_order": ["C", "Fm"], "distribution": "standard_normal", "C_shape": [768, 5],
            "Fm_shape": [768, "k_monitor", 10], "k_monitor_required": [0, 5], "sha256_input": "C_bytes+Fm_bytes"}


def _no_dup(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key: {key}")
        out[key] = value
    return out


def _no_constant(name):
    raise json.JSONDecodeError(f"non-standard JSON constant: {name}", name, 0)


def _time(x):
    if type(x) is not str or not TIME_RE.fullmatch(x):
        raise ValueError(f"bad time: {x!r}")
    return datetime.datetime.strptime(x, _boot.TIME_FMT)


def _nonneg_int(x):
    return type(x) is int and x >= 0


def _read_done(done):
    raw = done.read_bytes()
    rec = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup, parse_constant=_no_constant)
    if not isinstance(rec, dict):
        raise ValueError("done record is not an object")
    code = rec.get("exit_code")
    if type(code) is not int:
        raise ValueError("exit_code")
    if "boot_time_utc" not in rec or "teacher_started_utc" not in rec:
        raise ValueError("missing time keys")
    _time(rec["boot_time_utc"])
    if rec["teacher_started_utc"] is not None:
        _time(rec["teacher_started_utc"])
    reason, f2 = rec.get("reason"), rec.get("f2_sha256")
    if code == 0:
        if type(f2) is not str or not HEX64.fullmatch(f2) or reason is not None:
            raise ValueError("success evidence")
    elif type(reason) is not str or reason not in ALLOWED_FAIL or f2 is not None:
        raise ValueError("failure evidence")
    if rec["teacher_started_utc"] is None and (code == 0 or reason not in PRE_START_OK):
        raise ValueError("teacher_started_utc null")
    return rec, hashlib.sha256(raw).hexdigest()


def _default_nvml():
    query = _boot.gpu_query()
    if query["device_used"] is None:
        raise FileNotFoundError("nvidia-smi")
    out = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return {"device_used": query["device_used"], "compute_pids": [int(x.strip()) for x in out.splitlines() if x.strip()]}


def _default_procs():
    rows = []
    for proc in psutil.process_iter():
        try:
            pid, cmd = proc.pid, proc.cmdline()
        except psutil.ZombieProcess:
            raise
        except psutil.NoSuchProcess:
            continue
        rows.append({"pid": pid, "cmdline": cmd})
    return rows


def _check_nvml(obs):
    if (not isinstance(obs, dict) or not _nonneg_int(obs.get("device_used")) or not isinstance(obs.get("compute_pids"), list)
            or any(type(p) is not int for p in obs["compute_pids"])):
        raise ValueError("nvml record")


def _check_procs(rows):
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("pid")) is not int or not isinstance(row.get("cmdline"), list)
                or any(type(a) is not str for a in row["cmdline"])):
            raise ValueError("process record")


def _publish(path, rec):
    data = json.dumps(rec, indent=2, sort_keys=True).encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix="r0_barrier.json.", suffix=".tmp", dir=path.parent)
    fd_open = True
    try:
        if os.write(fd, data) != len(data):
            raise OSError("short write")
        os.fsync(fd)
        fd_open = False
        os.close(fd)
        os.replace(tmp, path)
    except OSError:
        if fd_open:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def r0_barrier(boot, done_path, nvml, procs, timeout=120) -> dict:
    done = pathlib.Path(done_path)
    rec, done_sha = _read_done(done)
    if type(timeout) not in (int, float):
        raise ValueError("timeout")
    try:
        limit_s = float(timeout)
    except OverflowError as exc:
        raise ValueError("timeout") from exc
    if not math.isfinite(limit_s) or limit_s <= 0:
        raise ValueError("timeout")
    if not isinstance(boot, dict) or "device_used" not in boot:
        raise ValueError("boot record")
    used = boot["device_used"]
    if used is not None and not _nonneg_int(used):
        raise ValueError("boot device_used")
    out_path = done.parent / "r0_barrier.json"
    teacher = {"exit_code": rec["exit_code"], "reason": rec.get("reason"), "f2_sha256": rec.get("f2_sha256"),
               "done_sha256": done_sha}
    checks = {}
    measure = None

    def reject(code):
        body = {"m0_allowed": False, "r1_teacher_ok": False, "boot": copy.deepcopy(boot), "teacher": teacher,
                "checks": dict(checks), "reject": code}
        if measure is not None and code == "GPU_NOT_RELEASED":
            body["measure"] = measure
        first = SystemExit(code)
        try:
            _publish(out_path, body)
        except OSError as werr:
            raise first from werr
        raise first

    if used is None:
        checks["boot_gpu"] = False
        reject("BOOT_NO_GPU")
    checks["boot_gpu"] = True
    boot_time, _ = _time(boot.get("time_utc")), _time(boot.get("boot_time_utc"))
    same = _boot.same_runtime(boot["boot_time_utc"], rec["boot_time_utc"])
    checks["same_runtime"] = same
    if same and rec["teacher_started_utc"] is not None:
        in_order = boot_time <= _time(rec["teacher_started_utc"])
        checks["boot_order"] = in_order
        if not in_order:
            reject("BOOT_AFTER_TEACHER")
    nvml = _default_nvml if nvml is None else nvml
    procs = _default_procs if procs is None else procs
    limit = used + MARGIN
    t0 = time.monotonic()
    while True:
        obs = nvml()
        _check_nvml(obs)
        if [p for p in obs["compute_pids"] if p != os.getpid()]:
            checks["compute_pids"] = False
            reject("TEACHER_ALIVE")
        checks["compute_pids"] = True
        rows = list(procs())
        _check_procs(rows)
        if any("vllm" in arg for row in rows for arg in row["cmdline"]):
            checks["vllm"] = False
            reject("TEACHER_ALIVE")
        checks["vllm"] = True
        elapsed = time.monotonic() - t0
        live = obs["device_used"]
        measure = {"boot_device_used": used, "limit": limit, "margin": MARGIN, "device_used": live, "elapsed_s": elapsed}
        if elapsed <= limit_s and live <= limit:
            checks["memory"] = True
            break
        remaining = limit_s - elapsed
        if remaining <= 0:
            checks["memory"] = False
            reject("GPU_NOT_RELEASED")
        time.sleep(min(POLL_S, remaining))
        late = time.monotonic() - t0
        if late > limit_s:
            checks["memory"] = False
            measure = dict(measure, elapsed_s=late)
            reject("GPU_NOT_RELEASED")
    result = {"m0_allowed": True, "r1_teacher_ok": rec["exit_code"] == 0, "boot": copy.deepcopy(boot), "teacher": teacher,
              "checks": checks, "measure": measure, "reject": None, "synthetic_state_contract": copy.deepcopy(CONTRACT)}
    _publish(out_path, result)
    return result
