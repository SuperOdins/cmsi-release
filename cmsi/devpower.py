"""Planning-split report for the selected checkpoints."""
import hashlib
import json
import math
import os
import re
import tempfile
from fractions import Fraction

import numpy

from cmsi import devsel, mif, rules, runio, score, seed, w1

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
KS = (1, 2, 3, 4, 5)
WINDOWS = {"main": 4, "aux": 8}
TESTS = (("J_bank", "monitor", "donor", "J"), ("P_bank", "monitor", "donor", "P"),
         ("J_base", "monitor", "lora", "J"), ("P_base", "monitor", "lora", "P"))
EXPLORE = {"windows": {"main": 4, "aux": 8}, "resample": "singleton", "weights": "equal_k", "bit_generator": "PCG64", "seed": 0,
           "n_boot": 20000, "index_dtype": "int64", "percentile_method": "linear", "level": [19, 20],
           "order": "canon_input_then_cluster_id"}
POWER = {"bit_generator": "PCG64", "seed": 20261126, "n_boot": 20000, "inflation": [3, 2], "quantile": [79, 80],
         "z": 1.959964, "n": [652, 652, 652, 652, 651], "r": [3, 1, 2, 0, 3],
         "deltas": [[1, 200], [1, 100], [3, 200], [1, 50], [3, 100]], "ddof": 1, "index": "shared_across_tests",
         "quantile_method": "linear"}
TEXTS = {
    "no_gate": "이 보고에는 통과·탈락 표시를 붙이지 않으며 확증 진행은 사용자가 판단한다.",
    "sparse": "희소하거나 경험분산이 0인 층은 관측 수와 계산 한계를 표시하며, 미관측 변동이 없다는 증거로 해석하지 않는다.",
    "not_computable": "계산 불가는 자동 중단 조건이 아니다.",
    "reference": "정규 근사와 bootstrap 분산 추정에 조건부인 참고값이며 보장된 검정력 하한이 아니다.",
    "variance_transfer": "singleton dev의 분산을 옮기며 확증 2문항 군집 안 상관을 1로 두는 계획 가정",
    "g8_not_plugged": "G=8 분산을 G=4 검정력에 대입하지 않는다.",
}
_APPROVED = {"attempt_id", "config_sha256", "judge_version", "reward_version", "numpy_version", "stage_a", "post_select", "plan", "ledgers"}


def _die(code, detail=""):
    raise SystemExit(f"{code}: {detail}" if detail else code)


def _ref(x, what):
    if type(x) is not dict or set(x) != {"path", "sha256"}:
        raise ValueError(f"{what}: Ref")
    p, s = x["path"], x["sha256"]
    if type(p) is not str or type(s) is not str or not _HEX.match(s):
        raise ValueError(f"{what}: Ref 형식")
    parts = p.split("/")
    if "\\" in p or ":" in p or p.startswith("/") or any(t in ("", ".", "..") for t in parts):
        raise ValueError(f"{what}: Ref 경로")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _compact(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _resolve(root, path, code, what):
    real, base = os.path.realpath(path), os.path.realpath(root)
    try:
        inside = os.path.commonpath([real, base]) == base
    except ValueError:
        inside = False
    if not inside:
        _die("DEVPOWER_SOURCE", f"{what}: 경로 이탈")
    return os.path.relpath(real, base).replace(os.sep, "/")


def _guard(root, relpath, what):
    if any("confirm" in t.lower() for t in relpath.split("/")):
        _die("DEVPOWER_SOURCE", f"{what}: 보호 역할 경로")
    path = os.path.join(root, *relpath.split("/"))
    rel = _resolve(root, path, "DEVPOWER_SOURCE", what)
    if os.path.normcase(rel) != os.path.normcase(relpath) or any("confirm" in t.lower() for t in rel.split("/")):
        _die("DEVPOWER_SOURCE", f"{what}: 해석 경로의 역할 불일치")
    return path


def _read(root, ref, what):
    path = _guard(root, ref["path"], what)
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        _die("DEVPOWER_SOURCE", f"{what}: 읽기 실패")
    if _sha(data) != ref["sha256"]:
        _die("DEVPOWER_SOURCE", f"{what}: sha256")
    return data


def _pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("dup")
        d[k] = v
    return d


def _bad_const(s):
    raise ValueError(s)


def _bad_float(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(s)
    return v


def _json(data, what):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_bad_const, parse_float=_bad_float)
    except (UnicodeDecodeError, ValueError):
        _die("DEVPOWER_SOURCE", f"{what}: JSON")


def _dict(x, keys, what):
    if type(x) is not dict or set(x) != set(keys):
        _die("DEVPOWER_SOURCE", f"{what}: 스키마")
    return x


def _root(x, keys, what):
    if type(x) is not dict or not set(keys) <= set(x):
        _die("DEVPOWER_SOURCE", f"{what}: 스키마")
    return x


def report_dev_power(run_dir, m, approved) -> dict:
    if not w1._colab():
        _die("CONFIRM_LOCAL")
    if type(run_dir) is not str:
        raise TypeError("run_dir")
    if not os.path.isabs(run_dir):
        raise ValueError("run_dir")
    if type(approved) is not dict:
        raise TypeError("approved")
    if set(approved) != _APPROVED:
        raise ValueError("approved keys")
    for k in ("attempt_id", "judge_version", "reward_version", "numpy_version"):
        if type(approved[k]) is not str or not approved[k]:
            raise ValueError(k)
    if type(approved["config_sha256"]) is not str or not _HEX.match(approved["config_sha256"]):
        raise ValueError("config_sha256")
    for k in ("stage_a", "post_select", "plan"):
        _ref(approved[k], k)
    led = approved["ledgers"]
    if type(led) is not dict or set(led) != set(rules.ARMS):
        raise ValueError("ledgers arms")
    for arm in rules.ARMS:
        if type(led[arm]) is not dict or set(led[arm]) != {"ledger", "run_json"}:
            raise ValueError("ledgers")
        _ref(led[arm]["ledger"], "ledger")
        _ref(led[arm]["run_json"], "run_json")

    gate = _dict(_json(_read(run_dir, approved["stage_a"], "stage_a"), "stage_a"),
                 ("attempt_id", "doc_ref", "cfg_ref", "stage_a_sha256", "prereg_commit", "approved_utc"), "stage_a")
    for k in ("doc_ref", "cfg_ref"):
        try:
            _ref(gate[k], k)
        except ValueError:
            _die("DEVPOWER_SOURCE", k)
    _read(run_dir, gate["doc_ref"], "stage_a.doc")
    sa = _json(_read(run_dir, gate["cfg_ref"], "stage_a.cfg"), "stage_a.cfg")
    _root(sa, ("reward", "o7", "dev_power"), "stage_a.cfg")
    try:
        sa_v = {"judge": sa["reward"]["judge_version"], "reward": sa["reward"]["name"], "numpy": sa["o7"]["bs1"]["numpy_version"]}
    except (KeyError, TypeError):
        _die("DEVPOWER_SOURCE", "stage_a.cfg: 판")
    dp = _dict(sa["dev_power"], ("population", "explore_ci", "power"), "stage_a.dev_power")
    try:
        _ref(dp["population"], "population")
    except ValueError:
        _die("DEVPOWER_SOURCE", "population ref")
    cfg_ref = {"path": "config.json", "sha256": approved["config_sha256"]}
    cfg_path = _guard(run_dir, cfg_ref["path"], "config")
    try:
        with open(cfg_path, "rb") as f:
            cfg_raw = f.read()
    except OSError:
        _die("DEVPOWER_SOURCE", "config 읽기")
    if _sha(cfg_raw) != approved["config_sha256"]:
        _die("DEVPOWER_ATTEMPT", "config sha256")
    cfg = _root(_json(cfg_raw, "config"), ("attempt_id", "prereg_commit", "stage_a_sha256"), "config")
    if cfg["attempt_id"] != approved["attempt_id"] or gate["attempt_id"] != approved["attempt_id"]:
        _die("DEVPOWER_ATTEMPT", "attempt_id")
    if (gate["stage_a_sha256"] != _sha(_compact(sa)) or cfg["stage_a_sha256"] != gate["stage_a_sha256"]
            or cfg["prereg_commit"] != gate["prereg_commit"] or type(gate["prereg_commit"]) is not str
            or not _COMMIT.match(gate["prereg_commit"])):
        _die("DEVPOWER_CONFIG", "stage_a 결속")
    want_v = {"judge": mif.JUDGE_VERSION, "reward": approved["reward_version"], "numpy": numpy.__version__}
    got_v = {"judge": approved["judge_version"], "reward": approved["reward_version"], "numpy": approved["numpy_version"]}
    if got_v != want_v or sa_v != want_v or approved["reward_version"] not in score.REWARD_RULES:
        _die("DEVPOWER_CONFIG", "versions")
    if dp["explore_ci"] != EXPLORE or dp["power"] != POWER:
        _die("DEVPOWER_CONFIG", "analysis")

    # population
    pop_raw = _read(run_dir, dp["population"], "population")
    canons = sorted(c for c, s in m.split.items() if s == "dev_power")
    rows_m = [(c, m.k[c], m.cluster[c]) for c in canons]
    want_pop = "\n".join(f"{c}\t{k}\t{cl}" for c, k, cl in rows_m).encode("utf-8")
    if pop_raw != want_pop:
        _die("EVAL_PLAN_MISMATCH", "population")
    layer = {k: [c for c, kk, _ in rows_m if kk == k] for k in KS}
    if (len(canons) != 200 or any(len(layer[k]) != 40 for k in KS) or len({cl for _, _, cl in rows_m}) != 200):
        _die("EVAL_PLAN_MISMATCH", "모집단")

    # selection
    sel = _json(_read(run_dir, approved["post_select"], "post_select"), "post_select")
    _dict(sel, ("attempt_id", "config_sha256", "arms"), "post_select")
    if sel["attempt_id"] != approved["attempt_id"] or sel["config_sha256"] != approved["config_sha256"]:
        _die("DEVPOWER_ATTEMPT", "post_select")
    if type(sel["arms"]) is not dict or set(sel["arms"]) != set(rules.ARMS):
        _die("DEVPOWER_SELECTION", "arms")
    ck = {}
    for arm in rules.ARMS:
        a = sel["arms"][arm]
        _dict(a, ("ckpt", "checkpoint_sha256", "evals_sha256"), "post_select.arm")
        if type(a["ckpt"]) is not int or a["ckpt"] not in rules.CANDS:
            _die("DEVPOWER_SELECTION", "ckpt")
        for key in ("checkpoint_sha256", "evals_sha256"):
            if type(a[key]) is not str or not _HEX.match(a[key]):
                _die("DEVPOWER_SELECTION", key)
        ck[arm] = a["ckpt"]
        rjp = led[arm]["run_json"]["path"]
        if led[arm]["ledger"]["path"] != f"dev_power/{arm}/ckpt-{a['ckpt']}.jsonl" \
                or not (rjp.startswith(f"dev_power/{arm}/") and rjp.endswith(".json")):
            _die("DEVPOWER_SELECTION", "ledger path")
        for key in ("ledger", "run_json"):
            p = led[arm][key]["path"]
            if any("confirm" in t.lower() for t in p.split("/")):
                _die("DEVPOWER_SOURCE", f"{key}: 보호 역할 경로")
            rel = _resolve(run_dir, os.path.join(run_dir, *p.split("/")), "DEVPOWER_SOURCE", key)
            if any("confirm" in t.lower() for t in rel.split("/")):
                _die("DEVPOWER_SOURCE", f"{key}: 해석 경로의 역할 불일치")
            if os.path.normcase(rel) != os.path.normcase(p):
                _die("DEVPOWER_SELECTION", "역할 경로 해석")

    plan = _json(_read(run_dir, approved["plan"], "plan"), "plan")
    _root(plan, ("phase", "batch_plan", "eval_plan_sha256", "config_sha256"), "plan")
    if plan["config_sha256"] != approved["config_sha256"]:
        _die("DEVPOWER_ATTEMPT", "plan")
    sampling = devsel.registered_sampling(sa)
    if _compact(plan.get("sampling", devsel._SAMPLING)) != _compact(sampling):
        _die("EVAL_PLAN_MISMATCH", "sampling")
    triples = {(c, k, s) for k in KS for c in layer[k] for s in range(8)}
    try:
        history, _ = devsel._phase_history(plan, plan.get("batch_change", []), phase="dev_power")
    except (KeyError, TypeError, ValueError, AttributeError):
        _die("EVAL_PLAN_MISMATCH", "plan 이력")
    if plan["phase"] != "dev_power" or any(not _batches_ok(h["batch_plan"]) or h["eval_plan_sha256"] != _sha(_compact(h["batch_plan"]))
                                           for h in history):
        _die("EVAL_PLAN_MISMATCH", "plan")
    flat = [tuple(t) for b in history[-1]["batch_plan"] for t in b]
    if len(flat) != len(set(flat)) or set(flat) != triples:
        _die("EVAL_PLAN_MISMATCH", "plan")
    for h in history[:-1]:
        if any((c, k, s) not in triples for b in h["batch_plan"] for c, k, s in b):
            _die("EVAL_PLAN_MISMATCH", "history 미등록 단위")
    plan = {"plans": {h["eval_plan_sha256"]: h["batch_plan"] for h in history}, "n_tok": {}, "sampling": sampling}

    data = {}
    sources_arms = {}
    seeds = {(c, k, s): seed.H(seed.SEED1["dev_power"], "dev_power", c, k, s) for (c, k, s) in triples}
    for arm in rules.ARMS:
        ckpt = ck[arm]
        lraw = _read(run_dir, led[arm]["ledger"], "ledger")
        rj = _json(_read(run_dir, led[arm]["run_json"], "run_json"), "run_json")
        if type(rj) is not dict or "batch_execution" not in rj or type(rj["batch_execution"]) is not list:
            _die("DEVPOWER_SOURCE", "run_json 스키마")
        if rj.get("attempt_id") != approved["attempt_id"] or rj.get("config_sha256") != approved["config_sha256"]:
            _die("DEVPOWER_ATTEMPT", "run_json")
        with tempfile.TemporaryDirectory() as td:
            cp = os.path.join(td, "ledger.jsonl")
            with open(cp, "wb") as f:
                f.write(lraw)
            try:
                done = runio.done_units(cp, lambda r: _unit_key(r))
            except SystemExit as e:
                _die(str(e).split(":")[0], arm)
        recs = list(done["units"].values())
        for r in recs:
            if not _row_ok(r, arm, ckpt):
                _die("DEVPOWER_ROW", "행 구조")
        plan_rows = [{"unit": [arm, ckpt, c, k, s], "seed": (done["units"][(arm, ckpt, c, k, s)]["seed"]
                                                              if (arm, ckpt, c, k, s) in done["units"] else 0)}
                     for (c, k, s) in sorted(triples)]
        rules.units_complete(plan_rows, recs)
        for r in recs:
            if not _score_ok(r, approved["reward_version"]):
                _die("DEVPOWER_ROW", "점수")
        _provenance(arm, ckpt, recs, rj, plan, sel["arms"][arm])
        for r in recs:
            if r["seed"] != seeds[(r["canon"], r["k"], r["sample"])]:
                _die("UNITS_SEED")
        data[arm] = {(r["canon"], r["sample"]): (r["score"]["J"], r["score"]["P"]) for r in recs}
        sources_arms[arm] = {"ckpt": ckpt, "checkpoint_sha256": sel["arms"][arm]["checkpoint_sha256"],
                             "evals_sha256": sel["arms"][arm]["evals_sha256"], "ledger": led[arm]["ledger"],
                             "run_json": led[arm]["run_json"], "truncated_tail": done["truncated_tail"], "rows": len(recs)}

    tables = _tables(data, rows_m)
    report = {"version": "dev_power_report_v1", "attempt_id": approved["attempt_id"], "config_sha256": approved["config_sha256"],
              "versions": want_v, "analysis": {"explore_ci": EXPLORE, "power": POWER},
              "sources": {"stage_a": approved["stage_a"], "stage_a_doc": gate["doc_ref"], "stage_a_cfg": gate["cfg_ref"], "post_select": approved["post_select"], "plan": approved["plan"],
                          "population": dp["population"], "arms": sources_arms},
              "tables": tables}
    blob = json.dumps(report, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    out_dir = os.path.join(run_dir, "dev_power")
    out = _guard(run_dir, "dev_power/report.json", "report")
    if os.path.exists(out):
        with open(out, "rb") as f:
            if f.read() != blob:
                _die("DEVPOWER_REPORT_CONFLICT")
        return json.loads(blob.decode("utf-8"))
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix="report.", suffix=".tmp")
    done = False
    try:
        try:
            if os.write(fd, blob) != len(blob):
                raise OSError("short write")
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, out)
        done = True
    finally:
        if not done and os.path.exists(tmp):
            os.remove(tmp)
    return json.loads(blob.decode("utf-8"))


def _batches_ok(bs):
    return type(bs) is list and all(
        type(b) is list and all(type(t) is list and len(t) == 3 and type(t[0]) is str and type(t[1]) is int and type(t[2]) is int
                                for t in b) for b in bs)


def _unit_key(r):
    if type(r) is dict:
        u = tuple(r.get(f) for f in ("arm", "ckpt", "canon", "k", "sample"))
        if tuple(map(type, u)) == (str, int, str, int, int):
            return u
        r = u
    return ("malformed", json.dumps(r, sort_keys=True, ensure_ascii=False, default=repr))


def _row_ok(r, arm, ckpt):
    return (type(r) is dict and _unit_key(r)[0] != "malformed" and r["arm"] == arm and r["ckpt"] == ckpt and r["k"] in KS
            and 0 <= r["sample"] < 8 and type(r.get("seed")) is int and type(r.get("score")) is dict
            and r.get("prompt_protocol") == "self" and type(r.get("signature_sha256")) is str)


def _score_ok(r, reward_version):
    s = r["score"]
    if not devsel._valid_score(s, r["k"], reward_version):
        return False
    v = s["finished"] and not s["degenerate"] and s["lang_ok"]
    p = all(s["strict"])
    return s["V"] == v and s["P"] == p and s["VP"] == (v and p) and s["J"] == (v and s["A"] and p)


def _binding_sha(arm, ckpt, rj, sel_arm, sampling):
    from cmsi import evalrun
    try:
        rec, = (r for r in rj["eval_bindings"] if r["arm"] == arm and type(r["ckpt"]) is int and r["ckpt"] == ckpt)
        binding = {k: v for k, v in rec.items() if k != "time"}
        sha = evalrun._checkpoint_binding(rj, binding, arm, ckpt)
    except (KeyError, TypeError, ValueError, AttributeError):
        _die("DEVPOWER_PROVENANCE", "binding")
    if binding["checkpoint_sha256"] != sel_arm["checkpoint_sha256"] or _compact(binding["sampling"]) != _compact(sampling):
        _die("DEVPOWER_PROVENANCE", "결속")
    return sha


def _provenance(arm, ckpt, recs, rj, plan, sel_arm):
    be = rj["batch_execution"]
    for rec in be:
        if type(rec) is dict and (rec.get("phase") == "L" or rec.get("run_env") == "local"):
            _die("CONFIRM_LOCAL")
    binding_sha = _binding_sha(arm, ckpt, rj, sel_arm, plan["sampling"])
    need = {"phase", "arm", "ckpt", "checkpoint_binding_sha256", "batch_index", "eval_plan_sha256", "n_rows", "units", "device", "software",
            "batch", "engine", "run_env", "signature_sha256", "appended_rows"}
    plans = plan["plans"]
    ev = {}
    for rec in be:
        if type(rec) is not dict or not need <= set(rec):
            _die("DEVPOWER_PROVENANCE", "필드")
        if (rec["phase"] != "dev_power" or rec["arm"] != arm or type(rec["ckpt"]) is not int or rec["ckpt"] != ckpt
                or rec["run_env"] != "colab"
                or rec["engine"] != "hf_eager" or rec["checkpoint_binding_sha256"] != binding_sha):
            _die("DEVPOWER_PROVENANCE", "결속")
        if type(rec["eval_plan_sha256"]) is not str or rec["eval_plan_sha256"] not in plans:
            _die("DEVPOWER_PROVENANCE", "계획 이력")
        batches, i, units = plans[rec["eval_plan_sha256"]], rec["batch_index"], rec["units"]
        if (type(i) is not int or not 0 <= i < len(batches) or _compact(units) != _compact([[arm, ckpt, *t] for t in batches[i]])
                or type(rec["n_rows"]) is not int or rec["n_rows"] != len(units)):
            _die("DEVPOWER_PROVENANCE", "묶음 단위")
        _n_tok(rec["batch"], plan["n_tok"])
        if _compact(rec["batch"]) != _compact([{"unit": u, "n_tok": plan["n_tok"].get(f"{u[2]}|{u[3]}")} for u in units]):
            _die("DEVPOWER_PROVENANCE", "batch 블록")
        sig = devsel._digest({"device": rec["device"], "software": rec["software"], "batch": rec["batch"], "engine": rec["engine"]})
        if sig != rec["signature_sha256"]:
            _die("DEVPOWER_PROVENANCE", "서명")
        uset = {_compact(u) for u in units}
        if type(rec["appended_rows"]) is not list:
            _die("DEVPOWER_PROVENANCE", "행 단위")
        for ar in rec["appended_rows"]:
            if type(ar) is not dict or type(ar.get("unit")) is not list or _compact(ar["unit"]) not in uset:
                _die("DEVPOWER_PROVENANCE", "행 단위")
            if type(ar.get("row_sha256")) is not str or not _HEX.match(ar["row_sha256"]):
                _die("DEVPOWER_PROVENANCE", "row_sha256 형식")
            ev.setdefault(tuple(ar["unit"]), []).append((ar["row_sha256"], sig))
    for r in recs:
        u = (r["arm"], r["ckpt"], r["canon"], r["k"], r["sample"])
        if (devsel._row_digest(r), r["signature_sha256"]) not in ev.get(u, []):
            _die("DEVPOWER_PROVENANCE", "행 출처")


def _n_tok(batch, seen):
    try:
        for s in batch:
            key = f"{s['unit'][2]}|{s['unit'][3]}"
            n = s["n_tok"]
            if type(n) is not int or n <= 0:
                _die("EVAL_PLAN_MISMATCH", "n_tok")
            if seen.setdefault(key, n) != n:
                _die("DEVPOWER_PROVENANCE", "n_tok 불일치")
    except (KeyError, TypeError, IndexError):
        _die("DEVPOWER_PROVENANCE", "batch 블록")


def _frp(x):
    return [x.numerator, x.denominator]


def _svar(xs):
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _tables(data, rows_m):
    layers = {k: sorted((cl, c) for c, kk, cl in rows_m if kk == k) for k in KS}
    mi = {"J": 0, "P": 1}

    def y(arm, c, n, metric):
        return Fraction(sum(data[arm][(c, s)][mi[metric]] for s in range(n)), n)
    out = {"observed": {}, "support": {}}
    dd = {}
    from cmsi import final
    explore_idx = final._bs1_index(EXPLORE["n_boot"], EXPLORE["seed"], {k: len(layers[k]) for k in KS})
    for win, n in WINDOWS.items():
        arms = {arm: {mt: _frp(Fraction(1, 5) * sum(sum(y(arm, c, n, mt) for _, c in layers[k]) / 40 for k in KS))
                      for mt in ("J", "P")} for arm in rules.ARMS}
        dk = {}
        for t, a, b, mt in TESTS:
            dk[t] = {k: [y(a, c, n, mt) - y(b, c, n, mt) for _, c in layers[k]] for k in KS}
        dd[win] = dk
        out["observed"][win] = {"arms": arms, "diff": {}}
        out["support"][win] = {t: {str(k): {"n": len(dk[t][k]), "nonzero": sum(x != 0 for x in dk[t][k]),
                                           "distinct": len(set(dk[t][k])), "var": _frp(_svar(dk[t][k]))} for k in KS}
                               for t, *_ in TESTS}
        for t, a, b, mt in TESTS:
            xs = {k: dk[t][k] for k in KS}
            scale = math.lcm(1, *(x.denominator for k in KS for x in xs[k]))
            S_int = {k: [int(x * scale) for x in xs[k]] for k in KS}
            _, lo, hi = final._bs1_stat(S_int, {k: [1] * len(xs[k]) for k in KS}, scale, explore_idx.items(), EXPLORE["n_boot"])
            delta = Fraction(*out["observed"][win]["arms"][a][mt]) - Fraction(*out["observed"][win]["arms"][b][mt])
            out["observed"][win]["diff"][t] = {"delta": _frp(delta), "lo": float(lo), "hi": float(hi)}
    dk = dd["main"]
    n_k, r_k = POWER["n"], POWER["r"]
    vhat = {t: sum(_svar(dk[t][k]) * Fraction(n_k[k - 1] + 2 * r_k[k - 1], 25 * n_k[k - 1] ** 2) for k in KS) for t, *_ in TESTS}
    g = numpy.random.Generator(numpy.random.PCG64(POWER["seed"]))
    vs = {t: numpy.zeros(POWER["n_boot"]) for t, *_ in TESTS}
    for k in KS:
        M = len(layers[k])
        idx = g.integers(0, M, size=(POWER["n_boot"], M), dtype=numpy.int64)
        w = (n_k[k - 1] + 2 * r_k[k - 1]) / (25 * n_k[k - 1] ** 2)
        for t, *_ in TESTS:
            vs[t] += numpy.asarray([float(x) for x in dk[t][k]])[idx].var(axis=1, ddof=1) * w
    U, status = {}, {}
    for t, *_ in TESTS:
        u = 1.5 * float(numpy.quantile(vs[t], POWER["quantile"][0] / POWER["quantile"][1], method="linear"))
        if not math.isfinite(u):
            U[t], status[t] = None, "nonfinite"
        else:
            U[t], status[t] = u, ("zero" if u == 0 else "ok")
    rows = []
    for dn, ddn in POWER["deltas"]:
        delta = dn / ddn
        pi = {t: (0.5 * (1 + math.erf((delta / math.sqrt(U[t]) - POWER["z"]) / math.sqrt(2))) if status[t] == "ok" else None)
              for t, *_ in TESTS}

        def L(names, c):
            return None if any(pi[x] is None for x in names) else max(0.0, sum(pi[x] for x in names) - c)
        rows.append({"delta": [dn, ddn], "pi": pi, "L_bank": L(["J_bank", "P_bank"], 1), "L_base": L(["J_base", "P_base"], 1),
                     "L_A+": L([t for t, *_ in TESTS], 3)})
    nc = [n for n in ("L_bank", "L_base", "L_A+") if rows[0][n] is None]
    limits = {"main": {"zero_var": {t: [k for k in KS if _svar(dk[t][k]) == 0] for t, *_ in TESTS},
                       "nonzero": {t: {str(k): sum(x != 0 for x in dk[t][k]) for k in KS} for t, *_ in TESTS},
                       "U_status": status, "not_computable": nc},
              "aux": {"zero_var": {t: [k for k in KS if _svar(dd["aux"][t][k]) == 0] for t, *_ in TESTS},
                      "nonzero": {t: {str(k): sum(x != 0 for x in dd["aux"][t][k]) for k in KS} for t, *_ in TESTS}},
              "texts": TEXTS}
    out["power"] = {"V_hat": {t: _frp(vhat[t]) for t, *_ in TESTS}, "U": U, "rows": rows}
    out["limits"] = limits
    return out
