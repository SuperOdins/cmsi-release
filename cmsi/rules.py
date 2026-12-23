"""Checkpoint selection, stopping rules, and completeness checks."""
import hashlib
import json
import math
import os
from fractions import Fraction
from pathlib import Path

RULES_VERSION = "rules_v3"
BANK_PRODUCER = "monitor"
ARMS = ("monitor", "donor", "lora")
CANDS = (0, 10, 20, 40)
SEL_ACC, SEL_SP = Fraction(5, 100), Fraction(1, 100)
ANOM_ACC, ANOM_SP = Fraction(5, 100), Fraction(2, 100)
DIV_MIN = Fraction(1, 5)
KL_MAX = Fraction(3, 100)
BOXED_MIN = Fraction(19, 20)
BOXED_N = (800, 160, 160, 160, 160, 160)
SELECT_RULES = ("v3", "acc0_jmax")


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _js(x):
    return [x.numerator, x.denominator] if isinstance(x, Fraction) else x


def _pair(E, key):
    v = E.get(key) if isinstance(E, dict) else None
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and _int(v[0]) and _int(v[1]) and 0 <= v[0] <= v[1] and v[1] >= 1):
        raise SystemExit("RULES_COUNTS")
    return Fraction(v[0], v[1])


def boxed_cells(bx) -> dict:
    if not isinstance(bx, dict) or any(str(k) not in bx for k in range(6)):
        raise SystemExit("BOXED_INCOMPLETE")
    for k in range(6):
        _pair(bx, str(k))
        if bx[str(k)][1] != BOXED_N[k]:
            raise SystemExit("BOXED_INCOMPLETE")
    return {str(k): list(bx[str(k)]) for k in range(6)}


def select_table(evals, boxed=False, rule="v3") -> list:
    if rule not in SELECT_RULES:
        raise SystemExit("RULES_SELECT_RULE")
    if 0 not in evals:
        raise SystemExit("SELECT_NO_BASE")
    base, rows = evals[0], []
    for c in sorted(set(CANDS) & set(evals)):
        E = evals[c]
        _pair(E, "J")
        drops = {k: _pair(base, k) - _pair(E, k) for k in ("acc0", "acc_cons", "strict", "P")}
        limits = (("acc0", SEL_ACC),) if rule == "acc0_jmax" else (("acc0", SEL_ACC), ("acc_cons", SEL_ACC), ("strict", SEL_SP), ("P", SEL_SP))
        reasons = [k + "_drop" for k, limit in limits if drops[k] > limit]
        row = {"ckpt": c, "J": list(E["J"]), "quality": not reasons}
        if rule == "acc0_jmax":
            row["drops"] = {k: _js(d) for k, d in drops.items()}
        if boxed:
            row["boxed"] = boxed_cells(E.get("boxed"))
            if boxed != "report":
                reasons += [f"boxed_k{k}" for k, (b, n) in row["boxed"].items() if Fraction(b, n) < BOXED_MIN]
        row["eligible"], row["reasons"] = not reasons, reasons
        rows.append(row)
    return rows


def pick(rows, key="eligible"):
    best = None
    for r in rows:
        if r[key] and (best is None or Fraction(*r["J"]) > Fraction(*best["J"])):
            best = r
    return None if best is None else best["ckpt"]


def select_ckpt(evals, boxed=False, rule="v3"):
    return pick(select_table(evals, boxed, rule))


def boxed_gate(config) -> str:
    if "boxed_gate" not in config:
        return "e0"
    if config["boxed_gate"] not in ("select", "report"):
        raise SystemExit("RULES_BOXED_GATE")
    return config["boxed_gate"]


def alarm_policy(config) -> str:
    policy = config.get("alarm_policy", "stop")
    if type(policy) is not str or policy not in ("stop", "report"):
        raise SystemExit("RULES_ALARM_POLICY")
    return policy


def select_rule(config) -> str:
    rule = config.get("select_rule", "v3")
    if type(rule) is not str or rule not in SELECT_RULES:
        raise SystemExit("RULES_SELECT_RULE")
    return rule


def gate_arms(config) -> tuple:
    gate = config.get("gate_arms", ARMS)
    if not (isinstance(gate, (list, tuple)) and gate and len(set(gate)) == len(gate) and set(gate) <= set(ARMS)):
        raise SystemExit("RULES_GATE_ARMS")
    return tuple(gate)


def pilot_ok(evals_by_arm, gate=ARMS) -> tuple:
    if set(evals_by_arm) != set(ARMS):
        raise SystemExit("PILOT_ARMS")
    for arm in ARMS:
        rec = evals_by_arm[arm]
        ev, stop = rec["evals"], rec.get("stop")
        if stop is not None and not _int(rec.get("stop_step")):
            raise SystemExit("RULES_COUNTS")
        early = stop is not None and rec["stop_step"] <= 10
        if (10 not in ev and not early) or (10 in ev and 0 not in ev):
            raise SystemExit("PILOT_INCOMPLETE")
    failures = []
    for arm in ARMS:
        rec = evals_by_arm[arm]
        ev, stop = rec["evals"], rec.get("stop")
        if stop is not None and rec["stop_step"] <= 10:
            failures.append({"arm": arm, "step": rec["stop_step"], "item": "stop", "threshold": None, "observed": stop})
        if 10 in ev:
            b, c = ev[0], ev[10]
            for key, limit in (("acc0", SEL_ACC), ("acc_cons", SEL_ACC), ("strict", SEL_SP), ("P", SEL_SP)):
                d = _pair(b, key) - _pair(c, key)
                if d > limit:
                    failures.append({"arm": arm, "step": 10, "item": key + "_drop", "threshold": limit, "observed": d})
            div = _pair(c, "div")
            if div < DIV_MIN:
                failures.append({"arm": arm, "step": 10, "item": "div", "threshold": DIV_MIN, "observed": div})
    return (not any(f["arm"] in gate for f in failures), failures)


def stop_check_v3(history, kl_stop='kl4', alarm='stop'):
    if kl_stop not in ("kl4", "record"):
        raise SystemExit("RULES_KL_STOP")
    if alarm not in ("stop", "report"):
        raise SystemExit("RULES_ALARM_POLICY")
    stop = history.get("stop")
    if stop is not None:
        return stop
    st, ev = history["steps"], history["evals"]
    for s in st:
        kl = s["kl"]
        if not (isinstance(kl, (int, float)) and not isinstance(kl, bool) and _int(s["tok"]) and s["tok"] >= 1 and isinstance(s["finite"], bool)):
            raise SystemExit("RULES_COUNTS")
    if 0 not in ev:
        raise SystemExit("STOP_NO_BASE")
    if any(c not in ev for c in CANDS[1:] if c < max(len(st), max(ev))):
        raise SystemExit("STOP_EVAL_GAP")
    reasons = []
    if any(not s["finite"] or not math.isfinite(s["kl"]) for s in st):
        reasons.append("NONFINITE")
    run = 0
    kl_end = len(st) if kl_stop == "kl4" else 0
    for s in range(7, kl_end):
        w = st[s - 3:s + 1]
        hit = all(math.isfinite(x["kl"]) for x in w) and sum(Fraction(x["kl"]) for x in w) / sum(x["tok"] for x in w) >= KL_MAX
        run = run + 1 if hit else 0
        if run >= 2:
            reasons.append("KL4")
            break
    events = _alarms(ev)
    if alarm == "stop":
        reasons += [e["reason"] for e in events]
    return "; ".join(reasons) if reasons else None


def _alarms(ev):
    ck = [c for c in CANDS[1:] if c in ev]
    events, prev = [], None
    for c in ck:
        d0, dc, ds, dp = (_pair(ev[0], k) - _pair(ev[c], k) for k in ("acc0", "acc_cons", "strict", "P"))
        div = _pair(ev[c], "div")
        items = [{"item": k + "_drop", "observed": _js(d), "threshold": _js(limit)}
                 for k, d, limit in (("acc0", d0, ANOM_ACC), ("acc_cons", dc, ANOM_ACC), ("strict", ds, ANOM_SP), ("P", dp, ANOM_SP))
                 if d >= limit]
        if div < DIV_MIN:
            items.append({"item": "div", "observed": _js(div), "threshold": _js(DIV_MIN)})
        cur = {"ckpt": c, "items": items} if items else None
        if cur and prev:
            events.append({"reason": "EVAL_ANOMALY", "step": c, "evals": [prev, cur]})
            break
        prev = cur
    prev = None
    for c in ck:
        zero = {k for k in "12345" if _pair(ev[c].get("div_by_k"), k) == 0}
        if prev is not None and prev[1] & zero:
            events.append({"reason": "DIV0_SAME_K", "step": c, "pair": [prev[0], c], "k": sorted(int(k) for k in prev[1] & zero)})
            break
        prev = (c, zero)
    return events


def alarm_events(evals) -> list:
    if 0 not in evals:
        raise SystemExit("STOP_NO_BASE")
    if any(c not in evals for c in CANDS[1:] if c < max(evals)):
        raise SystemExit("STOP_EVAL_GAP")
    return _alarms(evals)


def units_complete(plan, rows) -> None:
    want = {tuple(p["unit"]): p["seed"] for p in plan}
    if len(want) != len(plan):
        raise SystemExit("UNITS_DUP")
    got = [(r["arm"], r["ckpt"], r["canon"], r["k"], r["sample"]) for r in rows]
    if len(set(got)) != len(got):
        raise SystemExit("UNITS_DUP")
    if set(want) - set(got):
        raise SystemExit("UNITS_MISSING")
    if set(got) - set(want):
        raise SystemExit("UNITS_EXTRA")
    if any(want[u] != r["seed"] for u, r in zip(got, rows)):
        raise SystemExit("UNITS_SEED")


def boxed_precheck(summary, gate=ARMS) -> tuple:
    if set(summary) != set(ARMS):
        raise SystemExit("BOXED_INCOMPLETE")
    failures = []
    for arm in ARMS:
        bx = summary[arm].get("boxed")
        for k in range(6):
            if not isinstance(bx, dict) or str(k) not in bx:
                raise SystemExit("BOXED_INCOMPLETE")
            r = _pair(bx, str(k))
            if r < BOXED_MIN:
                failures.append((arm, k, r))
    return (not any(f[0] in gate for f in failures), failures)


def boxed_report(run_dir, attempt_id, ckpt, summary, gate) -> dict:
    arms = {}
    for arm in sorted(summary):
        cells = boxed_cells(summary[arm]["boxed"])
        need = {k: -(-BOXED_MIN.numerator * n // BOXED_MIN.denominator) for k, (_, n) in cells.items()}
        arms[arm] = {"boxed": cells, "short": {k: need[k] - b for k, (b, _) in cells.items() if b < need[k]}}
    data = json.dumps({"attempt_id": attempt_id, "ckpt": ckpt, "threshold": [BOXED_MIN.numerator, BOXED_MIN.denominator],
                       "gate_arms": list(gate), "arms": arms}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    name = f"boxed_e{ckpt}.json"
    path = Path(run_dir) / name
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit("BOXED_REPORT_MISMATCH")
    else:
        tmp = path.with_name(f"{name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return {"path": name, "sha256": hashlib.sha256(data).hexdigest()}


def pilot_pass(result, gate, alarm) -> bool:
    ok, failures = result
    if alarm == "stop":
        return ok
    return not any(f["arm"] in gate and f["item"] == "stop" for f in failures)


def pilot_report(run_dir, attempt_id, result, gate) -> dict:
    ok, failures = result
    data = json.dumps({"attempt_id": attempt_id, "ckpt": 10, "gate_arms": list(gate), "ok": ok,
                       "failures": [{k: _js(v) for k, v in f.items()} for f in failures]},
                      sort_keys=True, separators=(",", ":")).encode("utf-8")
    path = Path(run_dir) / "pilot_e10.json"
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit("PILOT_REPORT_MISMATCH")
    else:
        tmp = path.with_name(f"pilot_e10.json.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return {"path": path.name, "sha256": hashlib.sha256(data).hexdigest()}


def _states(run_dir):
    recs = {}
    for arm in ARMS:
        p = Path(run_dir) / arm / "state.json"
        st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        recs[arm] = {"evals": {int(k): v for k, v in st.get("evals", {}).items()}, "stop": st.get("stop"), "stop_step": st.get("stop_step")}
    return recs


def _run_config(run_dir):
    p = Path(run_dir) / "config.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def gate_boxed(run_dir) -> tuple:
    config = _run_config(run_dir)
    gate = gate_arms(config)
    summary = {a: {"boxed": r["evals"][0].get("boxed")} for a, r in _states(run_dir).items() if 0 in r["evals"]}
    ok, failures = boxed_precheck(summary, gate)
    if boxed_gate(config) != "e0":
        boxed_report(run_dir, config.get("attempt_id"), 0, summary, gate)
        return True, failures
    return ok, failures


def gate_pilot(run_dir) -> tuple:
    config = _run_config(run_dir)
    gate = gate_arms(config)
    recs = _states(run_dir)
    result = pilot_ok(recs, gate)
    if boxed_gate(config) != "e0":
        boxed_report(run_dir, config.get("attempt_id"), 10,
                     {a: {"boxed": r["evals"][10].get("boxed")} for a, r in recs.items() if 10 in r["evals"]}, gate)
    if alarm_policy(config) == "report":
        pilot_report(run_dir, config.get("attempt_id"), result, gate)
        return pilot_pass(result, gate, "report"), result[1]
    return result
