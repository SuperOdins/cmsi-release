"""Summarize the three training seeds."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

from cmsi import confirmrun, devsel, evalrun, rules, w1
from tools import seed_confirm as sc

PHASE, CODE = "confirm", "SEED_SUMMARY_INPUT"
METRICS = {"J": lambda s: s["J"] is True, "P": lambda s: s["P"] is True, "A": lambda s: s["A"] is True,
           "truncated": lambda s: s["finished"] is False}
DELTAS = {"dJ": ("lora", "J"), "dP": ("lora", "P"), "dJ_bank": ("donor", "J"), "dP_bank": ("donor", "P")}


def _fail(why):
    return SystemExit(f"{CODE}: {why}")


def _read_json(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as exc:
        raise _fail(f"{path}") from exc


def _selected(run_dir, arm):
    item = _read_json(Path(run_dir) / "post_select.json")["arms"][arm]
    return item["ckpt"], item["checkpoint_sha256"]


def identity(run_dir, s):
    try:
        raw = (Path(run_dir) / "config.json").read_bytes()
        cfg, sel = json.loads(raw), _read_json(Path(run_dir) / "post_select.json")
        if type(cfg["grpo"]["training_seed"]) is not int or cfg["grpo"]["training_seed"] != s:
            raise ValueError("training seed")
        if sel["attempt_id"] != cfg["attempt_id"] or sel["config_sha256"] != evalrun._sha(raw):
            raise ValueError("post_select binding")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise _fail(f"seed {s} identity {run_dir}") from exc
    return cfg["attempt_id"], evalrun._sha(raw)


def _rows(raw, name):
    rows, tail = confirmrun._o8_rows(raw, name)
    return rows, bool(tail)


def seed0_rows(r3_dir, arm, ident):
    ckpt, selected_sha = _selected(r3_dir, arm)
    path = Path(r3_dir) / PHASE / arm / f"ckpt-{ckpt}.jsonl"
    raw = path.read_bytes()
    receipt = _read_json(path.with_suffix("") / "run.json")["eval_completion"]
    if (receipt["ledger"]["sha256"] != evalrun._sha(raw) or receipt["arm"] != arm or receipt["ckpt"] != ckpt
            or (receipt["attempt_id"], receipt["config_sha256"]) != ident
            or receipt["checkpoint_sha256"] != selected_sha):
        raise _fail(f"R3 ledger receipt {arm}")
    rows, tail = _rows(raw, path.name)
    if tail:
        raise _fail(f"R3 ledger tail {arm}")
    return [r for r in rows if r.get("sample") == 0], ckpt


def _proofs(state, arm, ckpt):
    binding_sha, proofs = devsel._digest({key: state[key] for key in sc.BOUND_KEYS}), set()
    for entry in state.get("batch_execution", []):
        try:
            if (entry["phase"] != PHASE or entry["arm"] != arm or entry["ckpt"] != ckpt or entry["run_env"] != "colab"
                    or entry["checkpoint_binding_sha256"] != binding_sha or entry["eval_plan_sha256"] != state["seed_plan_sha256"]
                    or devsel._digest({key: entry[key] for key in devsel._SIGNATURE_FIELDS}) != entry["signature_sha256"]):
                continue
            proofs |= {(entry["signature_sha256"], tuple(a["unit"]), a["row_sha256"]) for a in entry["appended_rows"]}
        except (KeyError, TypeError):
            continue
    return proofs


def seed_rows(run_dir, arm, ident):
    ckpt, sha = _selected(run_dir, arm)
    out = Path(run_dir) / "confirm_seed"
    path, run_json = out / f"{arm}.jsonl", out / f"{arm}.run.json"
    raw = path.read_bytes() if path.exists() else None
    if not run_json.exists():
        if raw is not None:
            raise _fail(f"ledger without execution record {run_dir} {arm}")
        return [], ckpt, "not_started"
    state = _read_json(run_json)
    if (state["arm"] != arm or state["ckpt"] != ckpt or state["checkpoint_sha256"] != sha
            or (state["attempt_id"], state["config_sha256"]) != ident):
        raise _fail(f"seed binding {run_dir} {arm}")
    rows = _rows(raw, path.name)[0] if raw is not None else []
    proofs = _proofs(state, arm, ckpt)
    for r in rows:
        if r.get("run_env") != "colab" or (r["signature_sha256"], devsel._unit_of(r), devsel._row_digest(r)) not in proofs:
            raise _fail(f"row without execution record {run_dir} {arm} {r.get('canon')}")
    return rows, ckpt, "started"


def check_rows(rows, arm, ckpt):
    items = {}
    for r in rows:
        s = r["score"]
        if (r["arm"] != arm or r["ckpt"] != ckpt or r["sample"] != 0 or r["phase"] != PHASE or r["canon"] in items
                or r["seed"] != evalrun._unit_seed(PHASE, r["canon"], r["k"], 0) or s["J"] != (s["V"] and s["A"] and s["P"])):
            raise _fail(f"row {arm} {r.get('canon')}")
        items[r["canon"]] = r["k"]
    counts = {k: sum(v == k for v in items.values()) for k in range(1, 6)}
    return counts == evalrun._PHASES[PHASE]["counts"], items


def rates(rows):
    per_k = {}
    for k in range(1, 6):
        scores = [r["score"] for r in rows if r["k"] == k]
        per_k[k] = {"n": len(scores), **{name: Fraction(sum(f(s) for s in scores), len(scores)) if scores else None
                                         for name, f in METRICS.items()}}
    full = all(per_k[k]["n"] for k in per_k)
    overall = {name: sum(per_k[k][name] for k in per_k) / 5 if full else None for name in METRICS}
    return per_k, overall


def spread(values):
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    signs = ["+" if v > 0 else "0" if v == 0 else "-" for v in values]
    return {"mean": mean, "sd": math.sqrt(var), "min": min(values), "signs": signs, "all_positive": all(v > 0 for v in values)}


def aggregate(sources):
    seeds, item_sets = {}, []
    for s, arms in sources.items():
        entry, complete = {"arms": {}}, True
        for arm in rules.ARMS:
            rows, ckpt, *status = arms[arm]
            ok, items = check_rows(rows, arm, ckpt)
            per_k, overall = rates(rows)
            state = "complete" if ok else (status[0] if status == ["not_started"] else "incomplete")
            entry["arms"][arm] = {"ckpt": ckpt, "n_rows": len(rows), "complete": ok, "status": state,
                                  "per_k": per_k, "overall": overall}
            complete &= ok
            if ok:
                item_sets.append(items)
        entry["complete"] = complete
        if complete:
            o = {arm: entry["arms"][arm]["overall"] for arm in rules.ARMS}
            entry["deltas"] = {name: o["monitor"][metric] - o[ctl][metric] for name, (ctl, metric) in DELTAS.items()}
        seeds[s] = entry
    if any(items != item_sets[0] for items in item_sets):
        raise _fail("item sets differ across seeds or arms")
    done = len(seeds) == 3 and all(e["complete"] for e in seeds.values())
    summary = {name: spread([seeds[s]["deltas"][name] for s in sorted(seeds)]) for name in DELTAS} if done else None
    return {"status": "explore", "weight": "k 1/5", "seeds": seeds, "summary": summary,
            "summary_withheld": None if done else "a seed or arm is incomplete"}


def _plain(value):
    if isinstance(value, Fraction):
        return {"value": float(value), "exact": f"{value.numerator}/{value.denominator}"}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _pp(value, signed=False):
    return "—" if value is None else (f"{100 * float(value):+.2f}" if signed else f"{100 * float(value):.2f}")


def markdown(result):
    lines = ["# 학습 seed별 확증 sample 0 지표(탐색)", "",
             "값은 %(Δ는 %p). k 1/5 가중. 확증 3,259문항 × sample 0. seed 0은 R3 장부의 sample 0 행.", "",
             "| seed | 갈래 | ckpt | 상태 | 행 | J | P | A | 잘림 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s, e in sorted(result["seeds"].items()):
        for arm in rules.ARMS:
            a = e["arms"][arm]
            o = a["overall"]
            lines.append(f"| {s} | {arm} | {a['ckpt']} | {a['status']} | {a['n_rows']} | {_pp(o['J'])} | {_pp(o['P'])} | {_pp(o['A'])} | {_pp(o['truncated'])} |")
    lines += ["", "| seed | ΔJ | ΔP | ΔJ_bank | ΔP_bank |", "| --- | --- | --- | --- | --- |"]
    for s, e in sorted(result["seeds"].items()):
        d = e.get("deltas") or {}
        lines.append(f"| {s} | " + " | ".join(_pp(d.get(n), True) for n in DELTAS) + " |")
    lines += ["", "k별(%): seed·갈래·k마다 J/P/A/잘림", "", "| seed | 갈래 | k | n | J | P | A | 잘림 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s, e in sorted(result["seeds"].items()):
        for arm in rules.ARMS:
            for k, v in e["arms"][arm]["per_k"].items():
                lines.append(f"| {s} | {arm} | {k} | {v['n']} | {_pp(v['J'])} | {_pp(v['P'])} | {_pp(v['A'])} | {_pp(v['truncated'])} |")
    lines.append("")
    if result["summary"] is None:
        lines.append(f"세 seed 요약 보류: {result['summary_withheld']}")
    else:
        lines += ["| 지표 | 평균 | 표본 SD(자유도 2) | 최솟값 | 부호 | 모두 양수 |", "| --- | --- | --- | --- | --- | --- |"]
        for name, v in result["summary"].items():
            lines.append(f"| {name} | {_pp(v['mean'], True)} | {100 * v['sd']:.2f} | {_pp(v['min'], True)} | "
                         f"{' '.join(v['signs'])} | {'예' if v['all_positive'] else '아니오'} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", required=True, type=Path, help="R3 run_dir(runs/r1m)")
    ap.add_argument("--seeds", required=True, nargs=2, type=Path, help="seed 1, seed 2 run_dir")
    ap.add_argument("--out", required=True, type=Path, help="출력 경로 앞부분(.json, .md를 붙인다)")
    a = ap.parse_args(argv)
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")
    dirs = [a.seed0, *a.seeds]
    idents = [identity(run_dir, s) for s, run_dir in enumerate(dirs)]
    if len({i[0] for i in idents}) != 3 or len({i[1] for i in idents}) != 3:
        raise _fail("the same attempt appears at two seed positions")
    sources = {0: {arm: seed0_rows(a.seed0, arm, idents[0]) for arm in rules.ARMS}}
    for s in (1, 2):
        sources[s] = {arm: seed_rows(dirs[s], arm, idents[s]) for arm in rules.ARMS}
    result = aggregate(sources)
    for s, (attempt, config_sha) in enumerate(idents):
        result["seeds"][s].update(attempt_id=attempt, config_sha256=config_sha, run_dir=str(dirs[s]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(_plain(result), indent=1, ensure_ascii=False), encoding="utf-8")
    a.out.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps(_plain(result["summary"]), ensure_ascii=False))
    return 0 if result["summary"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
