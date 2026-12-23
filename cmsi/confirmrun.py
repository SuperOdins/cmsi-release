"""Primary comparison on the evaluation split: joint pass rate J and all-constraint rate P, monitor minus control (Section 4.5)."""
import ast
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
from fractions import Fraction

import numpy

from cmsi import audit, boot, devsel, diag, final, mif, rules, score, specgen, w1
from cmsi.seed import H, SEED1

SIX = ("attempt_id", "config_sha256", "judge_version", "reward_version", "numpy_version", "bs1_version")
BS1_CONTRACT = {"G": 4, "sample": [0, 1, 2, 3], "weight": "1/5", "order": ["canon", "k", "cluster_id"],
                "rng": {"generator": "PCG64", "seed": 0, "call": "integers(0, M_k, size=(20000, M_k), dtype=int64)",
                        "calls_per_stratum": 1},
                "n": 20000, "dtype": "int64", "quantile": [2.5, 97.5], "method": "linear", "common_index": True,
                "denominator": "n_items", "paired_unit": "canon_pair_of_4_means", "g5_abs_tol": "1e-9"}
TIMEPOINTS = ("post_sft", "post_select")
CALLS = (("J_bank", "donor", "J"), ("P_bank", "donor", "P"), ("J_base", "lora", "J"), ("P_base", "lora", "P"))
ROW_FIELDS = ("phase", "run_env", "arm", "ckpt", "canon", "k", "sample", "seed", "prompt", "ids", "kwargs", "response",
              "signature_sha256", "score")
METRICS = ("P_aud", "J_aud", "P_cf", "J_cf", "VP", "P_minus_P_cf")
RESULT = "confirm/result.json"
AUDIT_RESULT = "audit/result.json"
O7_FIX = "prereg/o7_bs1_correction.json"
O7_FIX_BS1 = "5e9174f9068ff9b14e702692bd3325bd001709780e74cdd1af9b143ac4d97db6"
O7_FIX_DEPS = [
    {"path": "cmsi/rules.py", "names": ["ARMS", "units_complete"],
     "sha256": "9b540c72ad1861780625c96b436edadbbac8a96e984d2d18eb2cf023827bfee0"},
    {"path": "cmsi/seed.py", "names": ["SEED1", "H"],
     "sha256": "285e07e0bb23a4e935f284f7fd947f71ac0f573c923fe01a6da16e8fd255312d"},
    {"path": "cmsi/mif.py", "names": ["JUDGE_VERSION"],
     "sha256": "e78c0c8e2c29d20de7f9d0711839fe4659621f132e59c086d73d3aca593771ff"},
    {"path": "cmsi/score.py", "names": ["REWARD_VERSION"],
     "sha256": "f4dae8733154b5c638a52a49715c908185e7d8278227a42d88fdf70f5ddafa52"},
    {"path": "cmsi/confirmrun.py", "names": ["BS1_CONTRACT", "CALLS", "ROW_FIELDS"],
     "sha256": "bbe4e9eec289d4dba74b3e338e4f88df1531dcb32d3e446d65c1001378934759"},
    {"path": "cmsi/devsel.py", "names": ["_UNIT_FIELDS", "_json_bytes", "_digest", "_row_digest", "_unit_of"],
     "sha256": "81a614ce7b94fc4f051726ef2f96ddba0d58c4b670174256edd7eb13c1c4b927"},
]


def _in():
    return ValueError("COMPARE_INPUT")


def _d7():
    return SystemExit("D7_GATE")


def _canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _same(a, b):
    return _canon(a) == _canon(b)


def _path(root, rel):
    return os.path.join(root, *rel.split("/"))


def _raw(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def _read(root, ref, err):
    raw = _raw(_path(root, ref["path"]))
    if raw is None or _sha(raw) != ref["sha256"]:
        raise err()
    return raw


def _load(raw, err):
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise err() from None


def _get(d, *keys, err=_in):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            raise err()
        d = d[k]
    return d


def _args(run_dir, m, approved):
    root = os.fspath(run_dir)
    if type(approved) is not dict:
        raise TypeError("approved는 dict여야 한다")
    if not (isinstance(getattr(m, "k_confirm", None), dict) and isinstance(getattr(m, "cluster", None), dict)):
        raise TypeError("m은 k_confirm·cluster dict를 가진 Manifest여야 한다")
    if any(type(approved.get(k)) is not str or not approved[k] for k in SIX):
        raise _in()
    return root


def _publish(path, data):
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=os.path.basename(path) + ".", suffix=".tmp")
    done = False
    try:
        with os.fdopen(fd, "wb") as f:
            if f.write(data) != len(data):
                raise OSError("short write")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        done = True
    finally:
        if not done and os.path.exists(tmp):
            os.remove(tmp)


def _o8_rows(raw, name):
    segs = raw.split(b"\n")
    body, tail = segs[:-1], segs[-1]
    recs, broken = [], set()
    for i, seg in enumerate(body):
        try:
            recs.append(json.loads(seg.decode("utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            recs.append(None)
            broken.add(i)
    n = len(body) - 1 if not tail and len(body) - 1 in broken else len(body)
    mid = sorted(i for i in broken if i < n)
    if mid:
        raise SystemExit(f"TRUNCATED_MID: {name}:{mid[0] + 1}")
    seen = set()
    for i in range(n):
        u = devsel._unit_of(recs[i])
        if u in seen:
            raise SystemExit(f"DUP_UNIT: {name}:{i + 1} {u!r}")
        seen.add(u)
    return recs[:n], bool(tail) or n != len(body)


def _observe_env(root, reg):
    def file_ref(ref):
        if not isinstance(ref, dict) or type(ref.get("path")) is not str:
            return None
        raw = _raw(_path(root, ref["path"]))
        return {"path": ref["path"], "sha256": None if raw is None else _sha(raw)}
    rev = boot.ROOT / "REVISION"
    if rev.is_file():
        code = rev.read_text(encoding="utf-8").strip()
    else:
        code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=boot.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {"python": platform.python_version(), "platform": platform.system(), "architecture": platform.machine(),
            "lock": file_ref(reg.get("lock")), "probe": file_ref(reg.get("probe")), "code_revision": code}


def _git(*args):
    p = subprocess.run(["git", *args], cwd=boot.ROOT, capture_output=True)
    if p.returncode:
        raise ValueError(f"git {' '.join(args)}: not found")
    return p.stdout


def _loaded(path):
    with open(importlib.import_module(path.removesuffix(".py").replace("/", ".")).__file__, "rb") as f:
        return f.read()


def _blocks(raw, names):
    lines, at = raw.splitlines(keepends=True), {}
    for node in ast.parse(raw).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            at[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(t, ast.Name):
                    at[t.id] = node
    return b"".join(b"".join(lines[at[n].lineno - 1:at[n].end_lineno]) for n in names)


def o7_correction(registered, observed, commit):
    try:
        if type(commit) is not str or len(commit) != 40 or set(commit) - set("0123456789abcdef"):
            raise ValueError("correction list commit")
        raw = _git("show", f"{commit}:{O7_FIX}")
        fix = json.loads(raw)
        allowed = fix["allowed_revisions"]
        if fix["registered_revision"] != registered or type(allowed) is not list or observed not in allowed \
                or fix["bs1_sha256"] != O7_FIX_BS1:
            raise ValueError("observed revision not in the correction list")
        if fix["deps"] != O7_FIX_DEPS:
            raise ValueError("required dependency blocks differ from the decision")
        _git("cat-file", "-e", f"{commit}:{fix['decision_doc']}")
        for d in [{"path": fix["bs1_path"], "names": fix["bs1_names"], "sha256": fix["bs1_sha256"]}, *fix["deps"]]:
            for src in (_git("show", f"{registered}:{d['path']}"), _git("show", f"{observed}:{d['path']}"), _loaded(d["path"])):
                if _sha(_blocks(src, d["names"])) != d["sha256"]:
                    raise ValueError(f"block bytes differ: {d['path']}")
    except (KeyError, TypeError, AttributeError, SyntaxError, ImportError) as e:
        raise ValueError(f"correction list: {e!r}") from None
    return {"observed_revision": observed, "list": {"commit": commit, "path": O7_FIX, "sha256": _sha(raw)}, "bs1_sha256": O7_FIX_BS1}


def _certify(root, m, ap):
    gate = _load(_read(root, _get(ap, "stage_a"), _in), _in)
    cfg = _load(_read(root, _get(gate, "cfg_ref"), _in), _in)
    craw = _raw(_path(root, "config.json"))
    if craw is None or _sha(craw) != ap["config_sha256"]:
        raise _in()
    bs1 = _get(cfg, "o7", "bs1")
    if (_get(cfg, "reward", "judge_version") != ap["judge_version"] or _get(cfg, "reward", "name") != ap["reward_version"]
            or _get(bs1, "numpy_version") != ap["numpy_version"] or _get(bs1, "impl_id") != ap["bs1_version"]
            or not _same(_get(bs1, "env"), _get(ap, "env")) or not _same(_get(bs1, "bs1_contract"), _get(ap, "bs1_contract"))
            or not _same(_get(cfg, "d7", "mask"), _get(ap, "d7", "mask"))):
        raise _in()
    sb = _load(_read(root, _get(ap, "stage_b"), _in), _in)
    if _get(sb, "attempt_id") != ap["attempt_id"] or not _same(_get(sb, "stage_a"), ap["stage_a"]) \
            or not _same(_get(sb, "post_select"), _get(ap, "selection")):
        raise _in()
    ua = _load(_read(root, _get(sb, "user_approval"), _in), _in)
    if _get(ua, "decision") != "proceed":
        raise _in()
    sel = _load(_read(root, ap["selection"], _in), _in)
    ck, ck_sha = {}, {}
    for arm in rules.ARMS:
        c = _get(sel, "arms", arm, "ckpt")
        if type(c) is not int or c < 0:
            raise _in()
        ck[arm], ck_sha[arm] = c, _get(sel, "arms", arm, "checkpoint_sha256")
    _read(root, ap["d7"]["mask"], _d7)
    for tp in TIMEPOINTS:
        ref = _get(ap, "d7", tp, err=_d7)
        if not _same(ref, _get(sb, "d7", tp, err=_d7)):
            raise _d7()
        rep = _load(_read(root, ref, _d7), _d7)
        detail = None
        if isinstance(rep, dict) and rep.get("pass") is False:
            detail = _read(root, {"path": f"d7/detail_{tp}.json", "sha256": rep.get("detail_sha256")}, _d7)
        if not diag.report_accepted(rep, _get(cfg, "d7").get("policy"), detail) or rep.get("attempt_id") != ap["attempt_id"] \
                or rep.get("mask_sha256") != ap["d7"]["mask"]["sha256"]:
            raise _d7()
    family = {"primary": tuple(_get(cfg, "o7", "comparisons")), "explore": tuple(_get(cfg, "o7").get("explore", ()))}
    kc = m.k_confirm
    rows, devs, info = {}, {}, {}
    for arm in rules.ARMS:
        L = _get(ap, "ledgers", arm)
        run = _load(_read(root, _get(L, "run_json"), _in), _in)
        bound = [b for b in _get(run, "eval_bindings") if isinstance(b, dict) and b.get("arm") == arm and b.get("ckpt") == ck[arm]]
        if _get(run, "attempt_id") != ap["attempt_id"] or len(bound) != 1 or bound[0].get("checkpoint_sha256") != ck_sha[arm]:
            raise _in()
        if not _same(bound[0].get("sampling"), devsel.registered_sampling(cfg)):
            raise _in()
        dev = {}
        for e in _get(run, "batch_execution"):
            if isinstance(e, dict) and e.get("phase") == "confirm" and e.get("run_env") == "colab" and e.get("arm") == arm \
                    and e.get("ckpt") == ck[arm]:
                for a in e.get("appended_rows", []):
                    dev[(e.get("signature_sha256"), tuple(a["unit"]), a["row_sha256"])] = e["device"]["uuid"]
        got, tail = _o8_rows(_read(root, _get(L, "ledger"), _in), L["ledger"]["path"])
        dv = []
        for r in got:
            if not isinstance(r, dict) or any(f not in r for f in ROW_FIELDS) or r["phase"] != "confirm" or r["run_env"] != "colab" \
                    or type(r["canon"]) is not str or any(type(r[f]) is not int for f in ("ckpt", "k", "sample", "seed")) \
                    or not isinstance(r["score"], dict) or r["arm"] != arm or r["ckpt"] != ck[arm]:
                raise _in()
            if kc.get(r["canon"]) == r["k"] and r["sample"] in range(4):
                d = dev.get((r["signature_sha256"], (arm, ck[arm], r["canon"], r["k"], r["sample"]), devsel._row_digest(r)))
                if d is None:
                    raise _in()
            else:
                d = None
            dv.append(d)
        rows[arm], devs[arm] = got, dv
        info[arm] = {"ledger": L["ledger"], "run_json": L["run_json"], "rows": len(got), "truncated_tail": tail}
    for arm in rules.ARMS:
        if {r["canon"] for r in rows[arm]} != set(kc):
            raise ValueError("COMPARE_KEYS")
    plan = [{"unit": (arm, ck[arm], c, kc[c], s), "seed": H(SEED1["confirm"], "confirm", c, kc[c], s)}
            for arm in rules.ARMS for c in sorted(kc) for s in range(4)]
    every = [r for arm in rules.ARMS for r in rows[arm]]
    rules.units_complete(plan, every)
    if ap["judge_version"] != mif.JUDGE_VERSION or any(r["score"].get("judge_version") != mif.JUDGE_VERSION for r in every):
        raise ValueError("JUDGE_VERSION_MISMATCH")
    if ap["reward_version"] not in score.REWARD_RULES:
        raise _in()
    for r in every:
        s = r["score"]
        v, a, p, j = (s.get(x) for x in "VAPJ")
        if s.get("reward_version") != ap["reward_version"] or any(type(x) is not bool for x in (v, a, p, j)) or j != (v and a and p):
            raise _in()
    obs = _observe_env(root, ap["env"])
    reg, fix, got = _get(ap, "env", "code_revision"), ap.get("o7_correction"), None
    if obs["code_revision"] != reg:
        try:
            got = o7_correction(reg, obs["code_revision"], _get(fix, "list", "commit", err=ValueError))
        except ValueError:
            raise SystemExit("O7_CONFIG_MISMATCH") from None
        obs = {**obs, "code_revision": reg}
    if numpy.__version__ != ap["numpy_version"] or getattr(final, "BS1_VERSION", None) != ap["bs1_version"] \
            or not _same(obs, ap["env"]) or not _same(BS1_CONTRACT, ap["bs1_contract"]) or not _same(got, fix):
        raise SystemExit("O7_CONFIG_MISMATCH")
    sources = {"stage_a": ap["stage_a"], "stage_b": ap["stage_b"], "selection": ap["selection"], "d7": ap["d7"],
               "plan": _get(ap, "plan"), "config_sha256": ap["config_sha256"], "ledgers": info}
    if fix is not None:
        sources["o7_correction"] = fix
    env = {"numpy_version": ap["numpy_version"], "bs1_version": ap["bs1_version"], "judge_version": ap["judge_version"],
           "reward_version": ap["reward_version"], "env": obs, "bs1_contract": BS1_CONTRACT}
    return {"rows": rows, "devs": devs, "sources": sources, "env": env, "kc": kc, "cl": m.cluster, "family": family}


def analyze_confirm(run_dir, m, approved) -> dict:
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")
    root = _args(run_dir, m, approved)
    ctx = _certify(root, m, approved)
    old = _raw(_path(root, RESULT))
    if old is not None:
        res = _load(old, _in)
        if isinstance(res, dict) and _same(res.get("sources"), ctx["sources"]) \
                and final.sequence_matches(res, ctx["family"]["primary"], ctx["family"]["explore"]):
            return res
        raise _in()
    proj = {arm: [{"phase": r["phase"], "device": d, "arm": r["arm"], "ckpt": r["ckpt"], "canon": r["canon"], "k": r["k"],
                   "sample": r["sample"], "seed": r["seed"], "score": r["score"]}
                  for r, d in zip(ctx["rows"][arm], ctx["devs"][arm])] for arm in rules.ARMS}
    cmp = {name: final.compare_v3(proj["monitor"], proj[ctl], m, metric) for name, ctl, metric in CALLS}
    seq = final.confirm_sequence(cmp, **ctx["family"])
    kc = ctx["kc"]
    result = {"attempt_id": approved["attempt_id"], "config_sha256": approved["config_sha256"], "sources": ctx["sources"],
              "env": ctx["env"], "plan": {"rows_per_arm": 4 * len(kc), "total": 12 * len(kc)}, "comparisons": cmp, "sequence": seq,
              "platform": boot.platform_evidence()}
    data = _canon(result)
    _publish(_path(root, RESULT), data)
    return json.loads(data)


def _ws1(root, ref):
    out = {}
    for line in _read(root, ref, _in).splitlines():
        w = _load(line, _in)
        out[_get(w, "canon")] = w
    return out


def _frac(x):
    if isinstance(x, Fraction):
        return [x.numerator, x.denominator]
    if isinstance(x, dict):
        return {k: _frac(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_frac(v) for v in x]
    return x


def analyze_audit(run_dir, m, approved) -> dict:
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")
    root = _args(run_dir, m, approved)
    ctx = _certify(root, m, approved)
    o7 = _load(_read(root, _get(approved, "o7_result"), _in), _in)
    if not isinstance(o7, dict) or not _same(o7.get("sources"), ctx["sources"]):
        raise _in()
    reg_env = _get(approved, "audit_env")
    if importlib.metadata.version("markdown-it-py") != reg_env.get("markdown_it_py") \
            or importlib.metadata.version("langdetect") != reg_env.get("langdetect"):
        raise SystemExit("O7_CONFIG_MISMATCH")
    kc, cl = ctx["kc"], ctx["cl"]
    ws = _ws1(root, _get(approved, "ws1_prompts"))
    rows_in = []
    for arm in rules.ARMS:
        for r in ctx["rows"][arm]:
            w, s = _get(ws, r["canon"]), r["score"]
            if r["prompt"].encode("utf-8") != _get(w, "prompt").encode("utf-8"):
                raise _in()
            rows_in.append({"arm": arm, "canon": r["canon"], "k": r["k"], "sample": r["sample"], "text": r["response"],
                            "prompt": w["prompt"], "ids": list(r["ids"]), "kwargs": specgen.bind_question(r["ids"], r["kwargs"], w["question"]),
                            "strict": list(s["strict"]), "V": s["V"], "A": s["A"], "P": s["P"], "J": s["J"]})
    out = audit.aggregate(rows_in)
    if not isinstance(out, dict) or not _same(out.get("audit_version"), reg_env.get("audit_version")):
        raise SystemExit("O7_CONFIG_MISMATCH")
    by = {}
    for o in out.get("rows", []):
        key = (o["arm"], o["canon"], o["k"], o["sample"])
        if key in by:
            raise _in()
        by[key] = o
    if set(by) != {(r["arm"], r["canon"], r["k"], r["sample"]) for r in rows_in}:
        raise _in()
    val = {}
    for r in rows_in:
        o = by[(r["arm"], r["canon"], r["k"], r["sample"])]
        val[(r["arm"], r["canon"], r["sample"])] = {
            "P_aud": int(o["P_aud"] == "T"), "J_aud": int(o["J_aud"] == "T"), "P_cf": int(o["P_cf"]), "J_cf": int(o["J_cf"]),
            "VP": int(r["V"] and r["P"]), "P_minus_P_cf": int(r["P"]) - int(o["P_cf"]),
            "P_aud_TU": int(o["P_aud"] != "F"), "J_aud_TU": int(o["J_aud"] != "F")}
    cs = sorted(kc)

    def mean(arm, metric, c):
        return Fraction(sum(val[(arm, c, s)][metric] for s in range(4)), 4)

    def weighted(arm, metric):
        tot = Fraction(0)
        for k in range(1, 6):
            layer = [c for c in cs if kc[c] == k]
            tot += Fraction(1, 5) * sum((mean(arm, metric, c) for c in layer), Fraction(0)) / len(layer)
        return tot
    comps, ident = {}, {}
    for ctl in ("donor", "lora"):
        comps[ctl] = {}
        for metric in METRICS:
            d = [float(mean("monitor", metric, c) - mean(ctl, metric, c)) for c in cs]
            comps[ctl][metric] = dict(zip(("delta", "lo", "hi"), final.boot_cluster(d, [cl[c] for c in cs], [kc[c] for c in cs])))
        ident[ctl] = {x: _frac([weighted("monitor", x) - weighted(ctl, x + "_TU"), weighted("monitor", x + "_TU") - weighted(ctl, x)])
                      for x in ("P_aud", "J_aud")}
    arms = {}
    for arm in rules.ARMS:
        n = len(ctx["rows"][arm])
        a = _frac(_get(out, "arms", arm))
        a["truncated"] = _frac(Fraction(sum(r["score"].get("finished") is False for r in ctx["rows"][arm]), n))
        a["degenerate"] = _frac(Fraction(sum(r["score"].get("degenerate") is True for r in ctx["rows"][arm]), n))
        arms[arm] = a
    result = {"attempt_id": approved["attempt_id"], "config_sha256": approved["config_sha256"],
              "sources": {**ctx["sources"], "o7_result": approved["o7_result"], "ws1_prompts": approved["ws1_prompts"]},
              "audit_env": {"markdown_it_py": reg_env["markdown_it_py"], "langdetect": reg_env["langdetect"], "audit_version": out["audit_version"]},
              "arms": arms, "comparisons": comps, "identification": ident, "platform": boot.platform_evidence()}
    data = _canon(result)
    _publish(_path(root, AUDIT_RESULT), data)
    return json.loads(data)
