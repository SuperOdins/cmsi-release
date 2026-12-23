"""Run a launch plan of training and evaluation processes."""
import errno
import importlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import psutil

from cmsi import boot, m0, manifest


def _write_json(path, text):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _dump(status):
    return json.dumps(status, indent=2, ensure_ascii=False, default=str)


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _spawn(argv, env, log_path):
    with open(log_path, "ab") as log:
        return subprocess.Popen(argv, cwd=boot.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)


def _alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _running(r, boot_time_utc):
    if "boot_time_utc" in r and not boot.same_runtime(r["boot_time_utc"], boot_time_utc):
        return False
    return _alive(r["pid"])


def _reap(run_dir, name, live, status, envs, logs, status_path, poll_sec, finished):
    while live:
        time.sleep(poll_sec)
        for arm in list(live):
            p, proc = live[arm]
            rc = p.poll()
            if rc is None:
                continue
            r = status[name][arm]
            r["exits"].append(rc)
            if rc == 78:
                r.update(exit=rc, stop_code="EXIT_PUBLISH_FAILED")
                del live[arm]
            elif rc != 0 and not (run_dir / arm / "exit.json").exists() and r["restarts"] == 0:
                q = _spawn(proc["resume_argv"], envs[arm], logs[arm])
                r["restarts"], r["pid"] = 1, q.pid
                live[arm] = (q, proc)
            else:
                r["exit"] = rc
                del live[arm]
            _write_json(status_path, _dump(status))
    finished.append(True)


def _acquire(lock, boot_time_utc):
    if lock.exists():
        if _running(json.loads(lock.read_text(encoding="utf-8")), boot_time_utc):
            raise SystemExit("LAUNCH_ALIVE")
        lock.unlink()
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("LAUNCH_ALIVE") from None
    written = False
    try:
        data = json.dumps({"pid": os.getpid(), "boot_time_utc": boot_time_utc}).encode("utf-8")
        n = os.write(fd, data)
        if n != len(data):
            raise OSError(errno.EIO, f"launch.pid short write {n}/{len(data)}")
        written = True
    finally:
        os.close(fd)
        if not written:
            lock.unlink(missing_ok=True)


def _cuda_total():
    p = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.mem_get_info()[1])"],
                       capture_output=True, text=True, timeout=300)
    return int(p.stdout) if p.returncode == 0 and p.stdout.strip().isdigit() else None


def launch(plan) -> dict:
    run_dir, groups, poll = pathlib.Path(plan["run_dir"]), plan["groups"], plan.get("poll_sec", 30)
    assert run_dir.is_absolute(), f"PLAN: run_dir는 절대 경로여야 한다: {run_dir}"
    names = [g["name"] for g in groups]
    assert len(set(names)) == len(names) and not {"done", "stopped"} & set(names), f"PLAN: 그룹 이름: {names}"
    for g in groups:
        assert g["kind"] in ("train", "eval"), f"PLAN: kind: {g['name']} {g['kind']!r}"
        assert g["gate"] is None or (isinstance(g["gate"], str) and ":" in g["gate"]), f"PLAN: gate: {g['name']} {g['gate']!r}"
        arms = [p["arm"] for p in g["procs"]]
        assert len(set(arms)) == len(arms), f"PLAN: 갈래 중복: {g['name']} {arms}"
        for p in g["procs"]:
            assert all(isinstance(p.get(k), list) and p[k] for k in ("argv", "resume_argv")), f"PLAN: argv: {g['name']} {p['arm']}"
            assert isinstance(p.get("pool"), bool), f"PLAN: pool: {g['name']} {p['arm']}"
        boot.assert_fraction(g["name"], len(g["procs"]), g["f"])
    fns = {}
    for g in groups:
        if g["gate"] is not None:
            mod, _, fn = g["gate"].partition(":")
            fns[g["name"]] = getattr(importlib.import_module(mod), fn)

    run_dir.mkdir(parents=True, exist_ok=True)
    rec = boot.boot_record(run_dir / "boot.json")
    bt = rec["boot_time_utc"]
    lock = run_dir / "launch.pid"
    _acquire(lock, bt)
    try:
        return _locked(plan, run_dir, groups, poll, fns, rec, bt)
    finally:
        lock.unlink(missing_ok=True)


def _locked(plan, run_dir, groups, poll, fns, rec, bt):
    if "drive_root" in plan:
        rec["manifest_sha256"] = manifest.load(plan["drive_root"]).hashes["manifest"]
        _write_json(run_dir / "boot.json", json.dumps(rec, indent=2))
    (run_dir / "boot").mkdir(exist_ok=True)
    _write_json(run_dir / "boot" / f"{rec['time_utc'].replace(':', '')}-{time.time_ns()}.json", json.dumps(rec, indent=2))

    if "m0" in plan and plan["m0"].get("rule") == "fit":
        current = {**rec, "cuda_total": _cuda_total()}
        fit = m0.device_fit(plan["m0"]["decision"], plan["m0"]["decision_path"], current)
        if fit is not None:
            rec["device_fit"] = fit
            _write_json(run_dir / "boot.json", json.dumps(rec, indent=2))
    elif "m0" in plan and rec["device_total"] != plan["m0"]["device_total"]:
        raise SystemExit("M0_DEVICE_MISMATCH")
    if "blob_manifest" in plan and plan["blob_manifest"] != boot.blob_manifest(boot.ROOT):
        raise SystemExit("BLOB_MISMATCH")
    nproc = plan["nproc"] if "nproc" in plan else rec["nproc"]
    for g in groups:
        if any(p["pool"] for p in g["procs"]):
            assert nproc - len(g["procs"]) - 1 >= 1, f"POOL_PROCS: {g['name']} nproc {nproc}"

    status_path = run_dir / "launch_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {"done": [], "stopped": None}
    if status.get("stopped") is not None:
        raise SystemExit("LAUNCH_STOPPED")
    status.setdefault("done", [])
    status.setdefault("stopped", None)
    for gname, recs in status.items():
        if gname in ("done", "stopped") or gname in status["done"]:
            continue
        if any(r["exit"] is None and r["stop_code"] is None and _running(r, bt) for r in recs.values()):
            raise SystemExit("LAUNCH_ALIVE")

    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        if _canon(json.loads(cfg_path.read_text(encoding="utf-8"))) != _canon(plan["config"]):
            raise SystemExit("CONFIG_MISMATCH")
    else:
        _write_json(cfg_path, json.dumps(plan["config"], indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))

    for i, g in enumerate(groups):
        name, procs = g["name"], g["procs"]
        if name in status["done"]:
            continue
        if g["kind"] == "eval" and any(_running(r, bt) for h in groups[:i] if h["kind"] == "train"
                                       for r in status.get(h["name"], {}).values()):
            raise SystemExit("GROUP_OVERLAP")
        n_gpu = len(procs)
        pool_n = min(nproc - n_gpu - 1, 8)
        base = {**os.environ, "CMSI_GROUP": name, "CMSI_N_ALIVE": str(n_gpu), "CMSI_F": str(g["f"]),
                "PYTORCH_CUDA_ALLOC_CONF": boot.ALLOC_CONF}
        envs, logs = {}, {}
        for p in procs:
            arm = p["arm"]
            (run_dir / arm).mkdir(parents=True, exist_ok=True)
            envs[arm] = {**base, "CMSI_PROCS": str(pool_n) if p["pool"] else "0"}
            if p["pool"]:
                envs[arm]["OMP_NUM_THREADS"] = "1"
            logs[arm] = run_dir / arm / f"{name}.log"

        fresh = name not in status
        recs = status.setdefault(name, {})
        live = {}
        for p in procs:
            arm = p["arm"]
            ej = run_dir / arm / "exit.json"
            r = recs.get(arm)
            if r is None:
                if ej.exists():
                    os.replace(ej, run_dir / arm / "exit.prev.json")
                q = _spawn(p["argv"] if fresh else p["resume_argv"], envs[arm], logs[arm])
                recs[arm] = {"exit": None, "exits": [], "restarts": 0, "relaunches": 0, "stop_code": None,
                             "pid": q.pid, "boot_time_utc": bt}
            elif r["exit"] is not None or r["stop_code"] is not None:
                continue
            elif ej.exists():
                r["stop_code"] = json.loads(ej.read_text(encoding="utf-8"))["code"]
                _write_json(status_path, _dump(status))
                continue
            else:
                q = _spawn(p["resume_argv"], envs[arm], logs[arm])
                r["relaunches"] += 1
                r["pid"], r["boot_time_utc"] = q.pid, bt
            live[arm] = (q, p)
            _write_json(status_path, _dump(status))

        if live:
            finished = []
            t = threading.Thread(target=_reap, args=(run_dir, name, live, status, envs, logs, status_path, poll, finished),
                                 daemon=True)
            t.start()
            t.join()
            if not finished:
                raise SystemExit("LAUNCH_REAPER")
        for arm, r in recs.items():
            ej = run_dir / arm / "exit.json"
            if r["exit"] == 78:
                r["stop_code"] = "EXIT_PUBLISH_FAILED"
            elif r["exit"] not in (0, None) and r["stop_code"] is None and ej.exists():
                r["stop_code"] = json.loads(ej.read_text(encoding="utf-8"))["code"]

        failed = [arm for arm, r in recs.items() if r["exit"] != 0]
        if failed:
            status["stopped"] = {"group": name, "failed": failed}
            _write_json(status_path, _dump(status))
            return status
        if name in fns:
            try:
                ok, failures = fns[name](run_dir)
            except SystemExit as e:
                status["stopped"] = {"group": name, "gate": g["gate"], "code": str(e.code)}
                _write_json(status_path, _dump(status))
                return status
            if not ok:
                status["stopped"] = {"group": name, "gate": g["gate"], "failures": failures}
                _write_json(status_path, _dump(status))
                return status
        status["done"].append(name)
        _write_json(status_path, _dump(status))
    return status


if __name__ == "__main__":
    launch(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")))
