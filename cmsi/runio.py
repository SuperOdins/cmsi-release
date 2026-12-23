"""Resumable JSONL ledgers."""
import json
import os
from datetime import datetime, timezone


def append_jsonl(path, recs) -> None:
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs).encode("utf-8")
    with open(path, "ab") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def done_units(path, unit_of) -> dict:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return {"units": {}, "truncated_tail": 0}
    with open(path, "rb") as f:
        buf = f.read()
    segs = buf.split(b"\n")
    body, tail = segs[:-1], segs[-1]
    recs, broken = [], set()
    for i, seg in enumerate(body):
        try:
            rec = json.loads(seg.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            rec = None
            broken.add(i)
        recs.append(rec)
    n = len(body) - 1 if not tail and len(body) - 1 in broken else len(body)
    mid = sorted(i for i in broken if i < n)
    if mid:
        raise SystemExit(f"TRUNCATED_MID: {os.fspath(path)}:{mid[0] + 1}")
    units = {}
    for i in range(n):
        u = unit_of(recs[i])
        if u in units:
            raise SystemExit(f"DUP_UNIT: {os.fspath(path)}:{i + 1} {u!r}")
        units[u] = recs[i]
    if n == len(body) and not tail:
        return {"units": units, "truncated_tail": 0}
    tmp = os.fspath(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(buf[:sum(len(s) + 1 for s in body[:n])])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return {"units": units, "truncated_tail": 1}


def check_seed(row, expected) -> None:
    if row.get("seed") != expected:
        raise SystemExit(f"SEED_MISMATCH: 저장 {row.get('seed')!r} != 재계산 {expected!r}")


def record_batch_change(run_json, reason, before, after) -> None:
    record_run(run_json, "batch_change", {"reason": reason, "before": before, "after": after})


def verify_batch(stored, regenerated, same_signature) -> list:
    diff = [u for u in stored if list(stored[u]) != list(regenerated[u])]
    if diff and same_signature:
        raise SystemExit(f"TOKEN_MISMATCH: 같은 실행 signature에서 {len(diff)}단위 토큰 다름, 첫 단위 {diff[0]!r}")
    return diff


def record_run(run_json, field, entry) -> None:
    with open(run_json, "rb") as f:
        d = json.loads(f.read().decode("utf-8"))
    log = d.setdefault(field, [])
    if not isinstance(log, list):
        raise TypeError(f"{os.fspath(run_json)}: {field!r} 값이 list가 아님({type(log).__name__})")
    log.append({**entry, "time": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    data = json.dumps(d, ensure_ascii=False, indent=1).encode("utf-8")
    tmp = os.fspath(run_json) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, run_json)
