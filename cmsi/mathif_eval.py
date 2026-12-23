"""Evaluation on the 420 MathIF problems (Section 5.8)."""
import hashlib
import importlib.metadata
import json
import logging
import math
import multiprocessing
import os
import pathlib
import re
import sys
import tempfile
from fractions import Fraction
from types import SimpleNamespace

import torch

from cmsi import batchplan, bank, boot, degen, donor, fz, inject, localguard, mif, monitors, prompt, rules, runio, statesrc, w1
from cmsi.content import STOP, content_text, finished
from cmsi.seed import H, SEED1


def mathif_extract(text) -> str:
    hypothesis = text
    if '<think>' in hypothesis:
        hypothesis = hypothesis.split('<think>')[1]
    if '</think>' in hypothesis:
        hypothesis = hypothesis.split('</think>')[1]
    if '<answer>' in hypothesis:
        hypothesis = hypothesis.split('<answer>')[1]
    if '</answer>' in hypothesis:
        hypothesis = hypothesis.split('</answer>')[0]
    return hypothesis


VARIANTS = ("official_repro", "aux", "polpo_cond")
MAX_NEW = {"official_repro": 16384, "aux": 2048, "polpo_cond": 16384}
SAMPLING = {"official_repro": {"temperature": 1.0, "top_k": 0, "top_p": 0.95}, "polpo_cond": {"temperature": 0.0, "top_k": 0, "top_p": 1.0}}
UNIT_FIELDS = ("arm", "ckpt", "variant", "item_key", "sample")
TECH_PURPOSE, FORMAL_PURPOSE = "or2_technical", "formal"
FORMAL_ROWS, TECH_ROWS = 420, 15


def _stop(code, **diag):
    e = SystemExit(code)
    e.diag = diag
    raise e


def _stale():
    raise SystemExit("MIF_SOURCE_STALE")


def _invalid():
    raise SystemExit("LOCAL_EVIDENCE_INVALID")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _read(path):
    try:
        return pathlib.Path(path).read_bytes()
    except (OSError, TypeError, ValueError):
        return None


def _json(raw):
    try:
        return json.loads(raw.decode("utf-8"))
    except (AttributeError, UnicodeDecodeError, ValueError):
        return None


def _publish(path, data):
    path = pathlib.Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _publish_json(path, obj):
    _publish(path, json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def _inventory_digest(path):
    p = pathlib.Path(str(path))
    if p.is_file():
        found = [(p.name, p)]
    elif p.is_dir():
        found = sorted((q.relative_to(p).as_posix(), q) for q in p.rglob("*") if q.is_file())
    else:
        return None
    files = [{"path": n, "sha256": _sha(q.read_bytes())} for n, q in found]
    return _sha(json.dumps(files, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def _post_ok(post):
    try:
        ex, pr = post["execution"], post["processes"]
        return (post["status"] == "OK" and ex["exit_code"] == 0 and ex["units_complete"] is True and pr["started"] > 0
                and pr["unfinished"] == 0 and pr["started"] == pr["finished"]
                and post["confirm_opens"]["total"] == 0 and post["hook_errors"]["total"] == 0)
    except (KeyError, TypeError):
        return False


class _RawChatTok:

    def __init__(self, tok):
        object.__setattr__(self, "_t", tok)

    def apply_chat_template(self, msgs, **kw):
        kw.pop("enable_thinking", None)
        return self._t.apply_chat_template(msgs, **kw)

    def __call__(self, *a, **k):
        return self._t(*a, **k)

    def __getattr__(self, name):
        return getattr(self._t, name)

    def __setattr__(self, name, value):
        setattr(self._t, name, value)


def _probe(model, stage):
    if stage == "reset":
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return None
    gpu = boot.gpu_query()
    cuda = torch.cuda.is_available()
    return {"peak_allocated": torch.cuda.max_memory_allocated() if cuda else 0, "peak_reserved": torch.cuda.max_memory_reserved() if cuda else 0,
            "device_used": gpu["device_used"] or 0, "device_total": gpu["device_total"] or 0, "allocated": torch.cuda.memory_allocated() if cuda else 0}


def _signature(model):
    gpu = boot.gpu_query()
    software = {p: importlib.metadata.version(p) for p in ("torch", "transformers", "tokenizers")}
    software.update(python=sys.version.split()[0], cuda=torch.version.cuda, dtype=str(model.dtype), backend=getattr(model.config, "_attn_implementation", None))
    return {"device": {"name": gpu["gpu"]}, "software": software, "engine": "hf_eager"}


def _identity(kw):
    r = kw.get("asset_revision") or {}
    return {"model_revision": r.get("model_revision"), "tokenizer_revision": r.get("tokenizer_revision")}


def _attempt_id(audit):
    return audit._work["attempt_id"]


def _precheck(arm, variant, m, keys):
    localguard._guard_or2_precheck(arm, "mathif_raw", variant, {"manifest": m, "keys": keys})


def _golden_child(tok_dir, punkt_dir):
    import nltk.data
    punkt_dir = pathlib.Path(punkt_dir)
    nltk.data.path[:] = [str(punkt_dir.parent.parent)]
    found = nltk.data.find("tokenizers/punkt_tab")
    if pathlib.Path(str(found)).resolve() != punkt_dir.resolve():
        raise LookupError(f"golden child did not find the registered punkt_tab: {punkt_dir}")
    return fz.golden_outputs(tok_dir)


def _fresh_audited(f0b, root, tok_dir, audit):
    wanted, static_keys = fz._stored_signature(f0b, False)
    root, tok_dir = fz._signature_paths(root, tok_dir)
    current = fz._static_signature(root, tok_dir, False, allow_missing=True)
    fz._raise_stale({k for k in static_keys if current.get(k) != wanted[k]})
    punkt_dir, digest = fz._punkt_signature()
    if digest != wanted["punkt_tab"]:
        fz._raise_stale({"punkt_tab"})
    out = audit.call("golden", _golden_child, str(tok_dir), str(punkt_dir))
    fz._raise_stale({f"golden:{n}" for n, v in out.items() if fz._golden_digest(v) != wanted[f"golden:{n}"]})


def _an2_env():
    out = {}
    for p in ("pylatexenc", "sympy", "antlr4-python3-runtime"):
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def _open_an2_pool(procs):
    return multiprocessing.get_context("spawn").Pool(procs)


def _an2_job(job):
    import functools
    import signal
    unit, graded, answer = job
    from cmsi.mathif import prime_math
    fired = [0]
    real = signal.signal

    def counting(signum, handler):
        if signum == signal.SIGALRM and callable(handler):
            @functools.wraps(handler)
            def wrapped(s, f):
                fired[0] += 1
                return handler(s, f)
            return real(signum, wrapped)
        return real(signum, handler)

    signal.signal = counting
    try:
        ok = prime_math.compute_score(graded, answer)[0]
    finally:
        signal.signal = real
    return unit, bool(ok), fired[0]


def run(arm, ckpt, variant, items, **kw) -> str:
    if type(arm) is not str or type(variant) is not str or type(ckpt) not in (int, str):
        raise TypeError("run(arm, ckpt, variant)")
    keys_ok = {"item_key": str, "source_file": str, "source_line": int, "sample": int}
    if not isinstance(items, list) or not items or any(not isinstance(i, dict) or set(i) != set(keys_ok) or any(type(i[k]) is not t for k, t in keys_ok.items()) for i in items):
        raise ValueError("items")
    if kw.get("monitor_pool") is not None and (kw.get("an2_mode") or ("pool" if sys.platform == "linux" else "defer")) == "pool":
        raise ValueError("monitor_pool requires an2_mode defer")
    out = pathlib.Path(kw["run_dir"]) / arm
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(force=True)
    try:
        return _run(arm, ckpt, variant, items, out, kw)
    except SystemExit as e:
        _publish_json(out / "exit.json", {"code": str(e.code).split(":")[0], **getattr(e, "diag", {})})
        raise


def _tab_rows(raw):
    rows = {}
    try:
        for line in raw.decode("utf-8").split("\n"):
            c = line.split("\t")
            if len(c) != 6 or c[0] in rows:
                _stale()
            rows[c[0]] = {"item_key": c[0], "prompt_sha256": c[1], "spec_hash": c[2], "k_eval": int(c[3]), "k_monitor": int(c[4]), "lang_dropped": int(c[5])}
    except (UnicodeDecodeError, ValueError):
        _stale()
    return rows


def _timeout_policy(o7, sa):
    pick = lambda d: (d.get("exec_policy") or {}).get("an2_batch_timeout_s") if isinstance(d.get("exec_policy"), dict) else None
    a, b = pick(o7), pick(sa)
    if not (type(a) in (int, float) and math.isfinite(a) and a > 0 and a == b):
        _stale()
    return a


def _tech_rows(o7, source_map):
    rows = []
    for f in sorted(o7["source_sha"]):
        key = min(k for k, v in source_map.items() if v[0] == f)
        rows.append({"item_key": key, "source_file": f, "source_line": source_map[key][1], "source_sha256": source_map[key][2]})
    return rows


def _unit_hash(rows):
    return _sha("\n".join(f"{r['source_file'].removesuffix('.jsonl')}\t{r['item_key']}" for r in rows).encode("utf-8"))


def _run(arm, ckpt, variant, items, out, kw):
    sa, audit = kw["stage_a"], kw.get("audit")
    exec_type = sa.get("exec_type")
    if exec_type not in ("colab", "or2"):
        _stale()
    or2 = exec_type == "or2"
    if or2 != (audit is not None):
        _invalid()
    receipt_path = kw.get("an2_receipt")
    consume = kw.get("an2_mode") in ("jobs", "consume")
    if consume and audit is not None:
        raise ValueError("an2_mode jobs/consume은 비감사 전용")
    no_model = receipt_path is not None or consume
    m = kw.get("manifest")
    if audit is not None:
        try:
            if m.hashes["manifest"] != sa["pre_manifest_sha256"]:
                _invalid()
        except (AttributeError, KeyError, TypeError):
            _invalid()
        if type(_attempt_id(audit)) is not str:
            _invalid()
    all_keys = [i["item_key"] for i in items]
    keys = list(dict.fromkeys(all_keys))
    if audit is not None:
        _precheck(arm, variant, m, keys)
    if len({(i["item_key"], i["sample"]) for i in items}) != len(items):
        _stop("UNITS_DUP")
    # 3. input binding
    root = pathlib.Path(kw["root"])
    o7_raw = _read(root / "mathif_config.json")
    if o7_raw is None or _sha(o7_raw) != sa["o7_sha256"]:
        _stale()
    o7 = _json(o7_raw)
    tab_raw = _read(root / "mathif_tab.tsv")
    if not isinstance(o7, dict) or tab_raw is None or not (_sha(tab_raw) == o7.get("mathif_tab_sha256") == sa["tab_sha256"]):
        _stale()
    tab_rows = _tab_rows(tab_raw)
    smap = sa["source_map"]
    if _sha(_compact([[k, *v] for k, v in sorted(smap.items())]).encode("utf-8")) != o7["source_map_sha256"] or any(v[2] != o7["source_sha"].get(v[0]) for v in smap.values()):
        _stale()
    if o7["hf_revision"] != sa["hf_revision"] or o7["renderer_commit"] != sa["renderer_commit"] or o7["variants"]["aux"] != sa["aux"]:
        _stale()
    if any(o7["variants"][v].get("samples") != 1 for v in VARIANTS) or type(o7["gen_bs"]) is not int or isinstance(o7["gen_bs"], bool) or o7["gen_bs"] < 1:
        _stale()
    purpose = sa.get("purpose")
    if o7.get("exec_type") != exec_type or o7.get("purpose") != purpose or purpose not in (FORMAL_PURPOSE, TECH_PURPOSE) or (purpose == TECH_PURPOSE and not or2):
        _stale()
    an2_mode = kw.get("an2_mode") or ("pool" if sys.platform == "linux" else "defer")
    timeout_s = _timeout_policy(o7, sa) if (audit is None and an2_mode == "pool") else None
    order = sa["order"]
    if purpose == FORMAL_PURPOSE and order != list(tab_rows):
        _stale()
    if len(order) != (FORMAL_ROWS if purpose == FORMAL_PURPOSE else TECH_ROWS) or (purpose == FORMAL_PURPOSE and len(tab_rows) != FORMAL_ROWS):
        _stale()
    # 4. audit: scope and full guard
    if audit is not None:
        if purpose == TECH_PURPOSE:
            sample = sa["or2_sample"]
            rows = _tech_rows(o7, smap)
            if sample.get("status") != "confirmed" or sample.get("tab_sha256") != o7["mathif_tab_sha256"] or sample.get("rows") != rows or sample.get("unit_hash") != _unit_hash(rows) or order != [r["item_key"] for r in rows]:
                _stale()
        localguard.guard_local(arm=arm, protocol="mathif_raw", phase=variant,
                               items={"manifest": m, "keys": keys, "mathif_tab": {k: {f: v[f] for f in ("prompt_sha256", "spec_hash", "k_eval", "k_monitor", "lang_dropped")} for k, v in tab_rows.items()}})
    else:
        if not (variant in VARIANTS and (arm == "base" or (arm in rules.ARMS and variant != "official_repro"))):
            _stop("PROTOCOL_NOT_ALLOWED")
        if any(k not in tab_rows for k in keys):
            _stop("MIF_ITEM_UNKNOWN")
    # 6. approved plan, asset, f
    expected = [{"item_key": k, "source_file": smap[k][0], "source_line": smap[k][1], "sample": 0} for k in order if k in smap]
    if len(expected) != len(order) or expected != items:
        _stale()
    approved = (sa.get("approved") or {}).get(arm, {}).get(ckpt)
    if approved is None or o7["f_arm"].get(arm) != kw["eval_mem"]["f_arm"]:
        _stale()
    if not no_model and _inventory_digest(kw["asset_path"]) != approved:
        _stale()
    # 7. F0b
    if audit is not None:
        _fresh_audited(kw["f0b"], kw["fz_root"], kw["tok_dir"], audit)
    else:
        fz.assert_fresh(kw["f0b"], kw["fz_root"], kw["tok_dir"])
    tok = kw.get("tok")
    if not no_model:
        if os.path.realpath(str(getattr(tok, "name_or_path", ""))) != os.path.realpath(str(kw["tok_dir"])):
            _stale()
    tok_used = _RawChatTok(tok) if (variant == "official_repro" and not no_model) else tok
    # 8. row authentication
    actual = {}
    for name in o7["source_sha"]:
        raw = _read(pathlib.Path(kw["source_dir"]) / name)
        if raw is None:
            _stale()
        actual[name] = (_sha(raw), raw)
    if {n: s for n, (s, _) in actual.items()} != o7["source_sha"]:
        _stale()
    tabd = {"rows": tab_rows, "source_sha": o7["source_sha"], "actual_source_sha": {n: s for n, (s, _) in actual.items()}}
    auth = []
    for req in items:
        try:
            item = json.loads(actual[req["source_file"]][1].split(b"\n")[req["source_line"]].decode("utf-8"))
        except (IndexError, UnicodeDecodeError, ValueError):
            _stale()
        ids, kwargs = item["constraint_name"], item["constraint_args"]
        pre = prompt.render_mathif_raw(item)
        row = {"protocol": "mathif_raw", "item_key": req["item_key"], "prompt": pre, "k_eval": len(ids), "ids": ids, "kwargs": kwargs}
        w1.ws_check(row=row, phase=variant, arm=arm, f0b=kw["f0b"], tab=tabd)
        mon_ids, mon_kwargs, dropped = monitors.monitor_spec(ids, kwargs, "mathif_eval")
        reg = tab_rows[req["item_key"]]
        a = {"key": req["item_key"], "item": item, "ids": ids, "kwargs": kwargs, "pre": pre, "mon_ids": mon_ids, "mon_kwargs": mon_kwargs,
             "k_eval": len(ids), "k_monitor": len(mon_ids), "lang_dropped": int(dropped), "spec_hash": reg["spec_hash"], "answer": item["answer"], "n_tok": 0}
        auth.append(a)
        if not no_model:
            chat = inject.chat(tok_used, pre)
            a["n_tok"] = len(tok_used(chat, add_special_tokens=False).input_ids)
    by_key = {a["key"]: a for a in auth}
    units = [(arm, ckpt, variant, a["key"], 0) for a in auth]
    seeds = {u: H(SEED1["mathif"], "mathif", variant, u[3], u[4]) for u in units}
    unit_of = lambda r: tuple(r.get(k) for k in UNIT_FIELDS)
    plan_sha = _sha(_compact([[list(u), seeds[u]] for u in units]).encode("utf-8"))
    bank_bind = {"bank": kw["student_bank_sha256"]} if arm == "donor" and kw.get("student_bank_sha256") is not None else {}
    if kw.get("aux_projection_sha256") is not None:
        bank_bind["projection"] = kw["aux_projection_sha256"]
    approval = _sha(_compact({"o7": sa["o7_sha256"], "tab": sa["tab_sha256"], "asset": approved, "purpose": purpose, "exec": exec_type, "arm": arm, "ckpt": ckpt, "variant": variant,
                              **bank_bind}).encode("utf-8"))
    max_new = MAX_NEW[variant]
    v = variant
    gen_path = out / (f"mathif_{v}.pending_an2.jsonl" if an2_mode == "defer" and audit is None else f"mathif_{v}.staging_rows.jsonl" if an2_mode == "defer" else f"mathif_{v}.work.jsonl")
    stg_rows, stg_json = (out / f"mathif_{v}.staged.jsonl", out / f"mathif_{v}.staging.json") if audit is not None else (out / f"mathif_{v}.an2_staging.jsonl", out / f"mathif_{v}.an2_staging.json")
    final_rows, final_score, marker = out / f"mathif_{v}.jsonl", out / f"mathif_{v}_score.json", out / f"mathif_{v}.complete.json"
    score_path = out / f"mathif_{v}_staged_score.json" if audit is not None else final_score
    run_json = out / "run.json"
    if consume:
        kw = {**kw, "_approval": approval}
        return _consume_flow(kw, o7, by_key, units, seeds, out, v)
    if receipt_path is not None:
        return _receipt_flow(kw, sa, o7, auth, by_key, units, seeds, plan_sha, approval, audit, stg_rows, stg_json, score_path, or2, purpose, an2_mode, run_json, v)
    # 10. plan
    if run_json.exists():
        d = _json(run_json.read_bytes())
        if not isinstance(d, dict) or d.get("plan_sha256") != plan_sha or d.get("approval_sha256") != approval:
            _invalid()
        cur = d["batch_change"][-1]["after"] if d.get("batch_change") else d["plan"]
        if [tuple(x) for b in cur for x in b] != units or any(not b for b in cur):
            _invalid()
        plan = [[tuple(x) for x in b] for b in cur]
        stored_plan = d
    else:
        stored_plan = None
        p_max = max(a["n_tok"] for a in auth)
        b_eval = min(o7["gen_bs"], 64)
        rows_hf = batchplan.hf_rows(kw["eval_mem"]["f_arm"], kw["eval_mem"]["cuda_total"], 1.19e9, 0, p_max, max_new)
        cap = min(rows_hf, b_eval)
        plan = [units[i:i + cap] for i in range(0, len(units), cap)]
        _publish_json(run_json, {"prompt_protocol": "mathif_raw", "batch_policy": "MB1", "variant": variant, "exec_type": exec_type, "purpose": purpose,
                                 "units": [{"unit": list(u), "seed": seeds[u], "n_tok": by_key[u[3]]["n_tok"]} for u in units], "plan": [[list(u) for u in b] for b in plan],
                                 "P_max": p_max, "max_new": max_new, "f_arm": kw["eval_mem"]["f_arm"], "cuda_total": kw["eval_mem"]["cuda_total"], "B_eval": b_eval,
                                 "hf_rows": rows_hf, "cap": cap, "plan_sha256": plan_sha, "approval_sha256": approval})
    # 11. completion marker
    if audit is None and marker.exists():
        mk = _json(marker.read_bytes())
        rr, ss = _read(final_rows), _read(final_score)
        if not isinstance(mk, dict) or rr is None or ss is None or mk.get("rows_sha256") != _sha(rr) or mk.get("score_sha256") != _sha(ss) or mk.get("plan_sha256") != plan_sha or mk.get("approval_sha256") != approval or mk.get("units") != [list(u) for u in units]:
            _invalid()
        return str(final_rows)
    if audit is not None and stg_json.exists() and (_json(stg_json.read_bytes()) or {}).get("stage") == "an2_done":
        return _prior_success(sa, stg_rows, stg_json, score_path, plan_sha, approval, units)
    got = runio.done_units(gen_path, unit_of)
    if got["truncated_tail"]:
        runio.record_run(run_json, "truncated_tail", {"path": gen_path.name})
    stored = got["units"]
    unit_set = set(units)
    if any(u not in unit_set for u in stored):
        _stop("UNITS_EXTRA")
    for u, r in stored.items():
        runio.check_seed(r, seeds[u])
    if audit is None and final_rows.exists():
        seen = set()
        for line in final_rows.read_bytes().split(b"\n"):
            if line:
                seen.add(unit_of(json.loads(line.decode("utf-8"))))
        if any(u not in unit_set for u in seen):
            _stop("UNITS_EXTRA")
        for line in final_rows.read_bytes().split(b"\n"):
            if line:
                r = json.loads(line.decode("utf-8"))
                runio.check_seed(r, seeds[unit_of(r)])
    restore = restore_ev = None
    if stg_json.exists() and an2_mode == "pool":
        ev = _json(stg_json.read_bytes())
        sr, gr = _read(stg_rows), _read(gen_path)
        if (not isinstance(ev, dict) or sr is None or gr is None or ev.get("rows_sha256") != _sha(sr) or ev.get("generation_sha256") != _sha(gr)
                or ev.get("plan_sha256") != plan_sha or ev.get("approval_sha256") != approval or ev.get("units") != [list(u) for u in units]):
            _invalid()
        if audit is None and final_rows.exists() and final_rows.read_bytes() != sr:
            _invalid()
        restore, restore_ev = sr, ev
    # 12. generation
    done_rows = dict(stored)
    model = None
    if (restore is None and stored_plan is not None and variant == "aux" and any(u not in stored for u in units)
            and (stored_plan.get("cuda_total"), stored_plan.get("f_arm")) != (kw["eval_mem"]["cuda_total"], kw["eval_mem"]["f_arm"])):
        cap_now = min(batchplan.hf_rows(kw["eval_mem"]["f_arm"], kw["eval_mem"]["cuda_total"], 1.19e9, 0, max(a["n_tok"] for a in auth), max_new),
                      min(o7["gen_bs"], 64))
        if any(len(b) > cap_now for b in plan):
            _stop("EVAL_PLAN_MISMATCH", reason="stored MB1 batch exceeds the current device capacity", cap=cap_now,
                  batch_rows=max(len(b) for b in plan), cuda_total=kw["eval_mem"]["cuda_total"], plan_cuda_total=stored_plan.get("cuda_total"))
    if restore is None:
        sampling = o7["variants"]["aux"]["sampling"] if variant == "aux" else SAMPLING[variant]
        for bi, batch in enumerate(plan):
            missing = [u for u in batch if u not in stored]
            if not missing:
                continue
            if model is None:
                boot.assert_alloc_conf()
                boot.assert_fraction(kw["eval_mem"]["group"], kw["eval_mem"]["n_alive"], kw["eval_mem"]["f_arm"])
                model, mods = kw["load_model"](arm, ckpt, kw["asset_path"])
                ident = _identity(kw)
                if ident != {"model_revision": o7["model_revision"], "tokenizer_revision": o7["tokenizer_revision"]}:
                    _stale()
                if arm in ("base", "lora"):
                    mods = None
            brows = [by_key[u[3]] for u in batch]
            source = _source(arm, brows, tok_used, kw)
            sig = {**_signature(model), "batch": [{"unit": list(u), "n_tok": by_key[u[3]]["n_tok"]} for u in batch]}
            _probe(model, "reset")
            timing = {}
            try:
                texts, ids_list = inject.generate(model, tok_used, [r["pre"] for r in brows], source=source, mods=mods, max_new_tokens=max_new, sampling=sampling,
                                                  unit_seeds=[seeds[u] for u in batch], timing=timing)
            except torch.cuda.OutOfMemoryError as e:
                _oom(e)
            except SystemExit as e:
                _diag(e, model, batch)
                raise
            if len(texts) != len(brows) or len(ids_list) != len(brows):
                raise ValueError("generate length")
            r = _probe(model, "read")
            try:
                batchplan.check_reserved(r["peak_reserved"], kw["eval_mem"]["f_arm"], kw["eval_mem"]["cuda_total"], r["device_used"], device_total=r["device_total"])
            except SystemExit as e:
                e.diag = {"oom": False, "peak_reserved": r["peak_reserved"], "device_used": r["device_used"]}
                raise
            runio.record_run(run_json, "batch_exec", {"batch_index": bi, "units": [list(u) for u in batch], "rows": len(batch), "peak_allocated": r["peak_allocated"], "peak_reserved": r["peak_reserved"],
                                                     "device_used": r["device_used"], "device_total": r["device_total"], "timing": timing, "signature_sha256": _sha(_compact(sig).encode("utf-8"))})
            regenerated = {u: [int(t) for t in ids_list[i]] for i, u in enumerate(batch)}
            groups = {}
            for u in batch:
                if u in stored:
                    groups.setdefault(_compact(stored[u]["signature"]), {})[u] = stored[u]["resp_ids"]
            for sk, sub in groups.items():
                before = json.loads(sk)
                diff = runio.verify_batch(sub, regenerated, before == sig)
                if diff:
                    runio.record_run(run_json, "resume_token_mismatch", {"units": [list(u) for u in diff], "before": before, "after": sig})
            new = []
            for i, u in enumerate(batch):
                if u in stored:
                    continue
                row = _row(arm, ckpt, variant, u, seeds[u], by_key[u[3]], regenerated[u], texts_raw=content_text(tok, regenerated[u]), max_new=max_new, sig=sig, or2=or2, source=source, idx=i)
                new.append(row)
                done_rows[u] = row
            runio.append_jsonl(gen_path, new)
    # 13. AN2 and publication
    if an2_mode == "defer":
        gen = gen_path.read_bytes()
        if audit is not None:
            _publish_json(stg_json, {"stage": "generation", "generation_sha256": _sha(gen), "units": [list(u) for u in units], "plan_sha256": plan_sha, "approval_sha256": approval, "attempt_id": _attempt_id(audit)})
            audit.complete(True, None)
        return str(gen_path)
    if restore is None:
        rows = [done_rows[u] for u in units]
        jobs = [(u, done_rows[u]["graded_response"], by_key[u[3]]["answer"]) for u in units]
        res = _an2(jobs, audit, kw, o7, timeout_s)
        final = [{**r, "an2": res[i][1], "an2_fired": res[i][2]} for i, r in enumerate(rows)]
        sr = b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in final)
        sc = _score_bytes(final, len(units), purpose if or2 else FORMAL_PURPOSE)
        _publish(stg_rows, sr)
        _publish_json(stg_json, {"stage": "an2_done", "generation_sha256": _sha(gen_path.read_bytes()), "rows_sha256": _sha(sr), "score_sha256": _sha(sc), "units": [list(u) for u in units],
                                 "plan_sha256": plan_sha, "approval_sha256": approval, "an2_env": o7["an2_env"], "attempt_id": None if audit is None else _attempt_id(audit)})
    else:
        sr = restore
        final = [json.loads(x.decode("utf-8")) for x in sr.split(b"\n") if x]
        sc = _score_bytes(final, len(units), purpose if or2 else FORMAL_PURPOSE)
        if _sha(sc) != restore_ev["score_sha256"]:
            _invalid()
    if audit is not None:
        _publish(score_path, sc)
        if restore is None:
            audit.complete(True, None)
        return str(stg_rows)
    _publish(final_rows, sr)
    _publish(final_score, sc)
    _publish_json(marker, {"rows_sha256": _sha(sr), "score_sha256": _sha(sc), "units": [list(u) for u in units], "plan_sha256": plan_sha, "approval_sha256": approval})
    return str(final_rows)


def _source(arm, brows, tok_used, kw):
    if arm in ("base", "lora"):
        return None
    if arm == "monitor":
        return statesrc.MonitorSource([(r["mon_ids"], r["mon_kwargs"]) for r in brows], tok_used, kw.get("monitor_pool"))
    sb, m = kw["student_bank"], kw["manifest"]
    profiles = donor.bank_profiles(sb["trajectories"])
    table = []
    for r in brows:
        c = donor.canon(r["key"])
        cluster = r["key"] if r["key"].startswith("mathif-") else m.cluster[c]
        cands = donor.balance(donor.candidates(sb["index"], r["k_monitor"], cluster, "eval", m),
                              donor.slot_profile(r["mon_ids"], r["mon_kwargs"]), profiles)
        table.append(donor.pick(20261209, "eval", c, 0, "eval", r["k_monitor"], cands))
    return bank.DonorSource(sb["trajectories"], table)


def _oom(e):
    err = SystemExit("EVAL_MEM_EXCEEDED")
    err.diag = {"oom": True}
    raise err from e


def _diag(e, model, batch):
    code = str(e.code).split(":")[0]
    if code == "MARKER_SAMPLED":
        e.diag = {"sampled": [{"unit": list(batch[i]), "ids": [int(t) for t in ids]} for i, ids in sorted(e.sampled_rows.items())]}
    elif code == "CACHE_LEAK":
        e.diag = {"alloc_before": e.alloc_before, "alloc_after": e.alloc_after, "device_used": _probe(model, "read")["device_used"]}


def _row(arm, ckpt, variant, u, seed, a, ids, texts_raw, max_new, sig, or2, source, idx):
    raw = texts_raw
    graded = mathif_extract(raw)
    off = [bool(x) for x in mif.judge_official(graded, a["ids"], a["kwargs"])]
    strict = [bool(x) for x in mif.judge_strict(graded, a["ids"], a["kwargs"])[0]]
    fin = bool(finished(ids))
    row = {"arm": arm, "ckpt": ckpt, "variant": variant, "item_key": a["key"], "sample": 0, "seed": seed, "prompt_protocol": "mathif_raw", "spec_hash": a["spec_hash"],
           "k_eval": a["k_eval"], "k_monitor": a["k_monitor"], "lang_dropped": a["lang_dropped"], "resp_ids": ids, "raw_response": raw, "graded_response": graded,
           "official": off, "strict": strict, "finished": fin, "length": len(ids), "hit_cap": (not fin) and len(ids) >= max_new, "tag_cut": int(raw != graded), "signature": sig}
    row.update({f"deg_{k}": v for k, v in degen.deg_fields(raw, a["ids"], a["pre"], a["item"]["question"]).items()})
    row["degenerate"] = bool(degen.degenerate(raw, a["ids"], a["pre"], a["item"]["question"]))
    if or2:
        row.update(device="local", phase="L")
    if arm == "donor":
        row.update(donor_canon=source.donor_canons[idx], fixed_count=source.fixed_counts[idx], live_count=source.live_counts[idx])
    return row


def _an2(jobs, audit, kw, o7, timeout_s):
    if _an2_env() != o7["an2_env"]:
        _stale()
    if audit is not None:
        pool = audit.pool(processes=kw.get("procs"))
        res = pool.map(_an2_job, jobs, chunksize=1)
        pool.close()
        pool.join()
    else:
        pool = _open_an2_pool(kw.get("procs"))
        try:
            res = pool.map_async(_an2_job, jobs, chunksize=1).get(timeout=timeout_s)
        except multiprocessing.TimeoutError:
            pool.terminate()
            pool.join()
            _stop("AN2_TIMEOUT", an2_batch_timeout_s=timeout_s)
        except BaseException:
            pool.terminate()
            pool.join()
            raise
        pool.close()
        pool.join()
    if (not isinstance(res, list) or len(res) != len(jobs) or [r[0] for r in res] != [j[0] for j in jobs]
            or any(type(r[1]) is not bool or type(r[2]) is not int for r in res)):
        _invalid()
    return res


def _score(rows, n_planned, scope):
    n = len(rows)

    def agg(key):
        h = s = a = j = Fraction(0)
        for r in rows:
            p = r[key]
            allp = all(p)
            h += allp
            s += Fraction(sum(p), len(p))
            a += bool(r["an2"])
            j += bool(r["an2"]) and allp
        return {"hacc": float(h / n), "sacc": float(s / n), "acc": float(a / n), "joint": float(j / n)}

    rate = lambda f: float(Fraction(sum(1 for r in rows if f(r)), n))
    return {"official": agg("official"), "strict": agg("strict"), "n_planned": n_planned, "n_done": n, "scope": scope,
            "diag": {"finished_rate": rate(lambda r: r["finished"]), "hit_cap_rate": rate(lambda r: r["hit_cap"]), "tag_cut": sum(r["tag_cut"] for r in rows),
                     "an2_timeout": sum(1 for r in rows if r["an2_fired"] > 0), "deg_rate": rate(lambda r: r["degenerate"])}}


def _score_bytes(final, n_planned, scope):
    return json.dumps(_score(final, n_planned, scope), ensure_ascii=False, sort_keys=True).encode("utf-8")


def _prior_success(sa, stg_rows, stg_json, score_path, plan_sha, approval, units):
    ps = sa.get("prior_success")
    if not isinstance(ps, dict):
        _invalid()
    raw = _read(ps.get("ref"))
    doc = _json(raw) if raw is not None and _sha(raw) == ps.get("sha256") else None
    ev = _json(stg_json.read_bytes())
    sr, sc = _read(stg_rows), _read(score_path)
    try:
        ok = (doc is not None and _post_ok(doc["post"]) and doc["pre"]["attempt_id"] == ev["attempt_id"] and sr is not None and sc is not None
              and ev["rows_sha256"] == _sha(sr) and ev["score_sha256"] == _sha(sc) and ev["plan_sha256"] == plan_sha and ev["approval_sha256"] == approval and ev["units"] == [list(u) for u in units]
              and (_json(sc) or {}).get("n_done") == len(units))
    except (KeyError, TypeError):
        ok = False
    if not ok:
        _invalid()
    return str(stg_rows)


def _consume_flow(kw, o7, by_key, units, seeds, out, v):
    unit_of = lambda r: tuple(r.get(k) for k in UNIT_FIELDS)
    gen = _read(out / f"mathif_{v}.pending_an2.jsonl")
    rows = [_json(x) for x in (gen or b"").split(b"\n") if x]
    if gen is None or any(not isinstance(x, dict) for x in rows):
        _invalid()
    got = [unit_of(x) for x in rows]
    uset = set(units)
    if len(set(got)) != len(got):
        _stop("DUP_UNIT")
    if any(u not in uset for u in got):
        _stop("UNITS_EXTRA")
    if any(u not in set(got) for u in units):
        _stop("UNITS_MISSING")
    if got != units:
        _stale()
    for x in rows:
        runio.check_seed(x, seeds[unit_of(x)])
    rj = _json(_read(out / "run.json"))
    if not isinstance(rj, dict) or rj.get("approval_sha256") != kw["_approval"]:
        _invalid()
    if kw["an2_mode"] == "jobs":
        path = out / f"mathif_{v}.an2_jobs.json"
        _publish_json(path, [[list(u), x["graded_response"], by_key[u[3]]["answer"]] for u, x in zip(units, rows)])
        return str(path)
    res, batch = kw["an2_results"], kw["an2_batch"]
    if batch["an2_env"] != o7["an2_env"]:
        _stale()
    if (not isinstance(res, list) or len(res) != len(units) or [tuple(x[0]) for x in res] != units
            or any(type(x[1]) is not bool or type(x[2]) is not int for x in res)):
        _invalid()
    final = [{**x, "an2": res[i][1], "an2_fired": res[i][2], "an2_batch_id": batch["batch_id"]} for i, x in enumerate(rows)]
    sr = b"".join((json.dumps(x, ensure_ascii=False) + "\n").encode("utf-8") for x in final)
    sc = _score_bytes(final, len(units), FORMAL_PURPOSE)
    plan_sha = _sha(_compact([[list(u), seeds[u]] for u in units]).encode("utf-8"))
    approval = kw["_approval"]
    _publish(out / f"mathif_{v}.jsonl", sr)
    _publish(out / f"mathif_{v}_score.json", sc)
    _publish_json(out / f"mathif_{v}.complete.json", {"rows_sha256": _sha(sr), "score_sha256": _sha(sc), "units": [list(u) for u in units], "plan_sha256": plan_sha, "approval_sha256": approval})
    return str(out / f"mathif_{v}.jsonl")


def _receipt_flow(kw, sa, o7, auth, by_key, units, seeds, plan_sha, approval, audit, stg_rows, stg_json, score_path, or2, purpose, an2_mode, run_json, v):
    raw = _read(kw["an2_receipt"])
    if raw is None or sa.get("an2_receipt_sha256") != _sha(raw):
        _invalid()
    rc = _json(raw)
    try:
        pre_raw, post_raw = _read(rc["pre"]["ref"]), _read(rc["post"]["ref"])
        if pre_raw is None or post_raw is None or _sha(pre_raw) != rc["pre"]["sha256"] or _sha(post_raw) != rc["post"]["sha256"]:
            _invalid()
        pre_doc, bundle = _json(pre_raw), _json(post_raw)
        pre = pre_doc["pre"]
        if (bundle["pre"] != pre or pre["attempt_id"] != rc["attempt_id"] or pre["status"] != "PREPARED" or pre["manifest_sha256"] != sa["pre_manifest_sha256"]
                or not _post_ok(bundle["post"]) or rc["plan_sha256"] != plan_sha or rc["approval_sha256"] != approval or rc["units"] != [list(u) for u in units]):
            _invalid()
        gen = _read(rc["generation_path"])
        if gen is None or _sha(gen) != rc["generation_sha256"]:
            _invalid()
    except (KeyError, TypeError, AttributeError):
        _invalid()
    unit_of = lambda r: tuple(r.get(k) for k in UNIT_FIELDS)
    rows = []
    for line in gen.split(b"\n"):
        if line:
            r = _json(line)
            if not isinstance(r, dict):
                _invalid()
            rows.append(r)
    got = [unit_of(r) for r in rows]
    uset = set(units)
    if len(set(got)) != len(got):
        _stop("DUP_UNIT")
    if any(u not in uset for u in got):
        _stop("UNITS_EXTRA")
    if any(u not in set(got) for u in units):
        _stop("UNITS_MISSING")
    if got != units:
        _stale()
    for r in rows:
        runio.check_seed(r, seeds[unit_of(r)])
        if mathif_extract(r["raw_response"]) != r["graded_response"]:
            _invalid()
    _publish_json(run_json, {"mode": "an2_only", "variant": v, "plan_sha256": plan_sha, "approval_sha256": approval, "units": [{"unit": list(u), "seed": seeds[u]} for u in units]})
    jobs = [(u, r["graded_response"], by_key[u[3]]["answer"]) for u, r in zip(units, rows)]
    res = _an2(jobs, audit, kw, o7, None)
    final = [{**r, "an2": res[i][1], "an2_fired": res[i][2]} for i, r in enumerate(rows)]
    sr = b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in final)
    _publish(stg_rows, sr)
    sc = _score_bytes(final, len(units), purpose if or2 else FORMAL_PURPOSE)
    _publish_json(stg_json, {"stage": "an2_done", "generation_sha256": rc["generation_sha256"], "rows_sha256": _sha(sr), "score_sha256": _sha(sc), "units": [list(u) for u in units],
                             "plan_sha256": plan_sha, "approval_sha256": approval, "an2_env": o7["an2_env"], "attempt_id": _attempt_id(audit)})
    _publish(score_path, sc)
    audit.complete(True, None)
    return str(stg_rows)


AUX_DIR = "aux"
AUX_ROOT = "aux/root"
AUX_TAB = "mathif_tab.tsv"
AUX_SOURCE_MAP = "prereg/mathif_source_map.json"
AUX_BINDING = "aux_binding.json"
AUX_PROJECTION = "aux/projection.json"
AUX_AN2_BATCH = "aux/an2_batch.json"
AUX_PROJECTION_VERSION = "aux_projection_v1"


def _canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _code_revision():
    rev = boot.ROOT / "REVISION"
    if rev.is_file():
        return rev.read_text(encoding="utf-8").strip()
    import subprocess
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=boot.ROOT, capture_output=True, text=True, check=True).stdout.strip()


def aux_config(cfg, config):
    a, gen = cfg["aux"], cfg["aux"]["generation"]
    aux = {"sampling": {k: gen[k] for k in ("temperature", "top_k", "top_p")}, "samples": gen["G"]}
    return {"hf_revision": a["hf_revision"], "renderer_commit": a["renderer_commit"], "mathif_tab_sha256": a["tsv_sha256"],
            "source_sha": {f["name"]: f["sha256"] for f in a["files"]}, "source_map_sha256": a["combo_sha256"],
            "variants": {"official_repro": {"samples": 1}, "aux": aux, "polpo_cond": {"samples": 1}},
            "gen_bs": config["m0"]["B_eval"], "f_arm": {arm: boot.FRACTION_TABLE[1] for arm in rules.ARMS},
            "exec_type": "colab", "purpose": FORMAL_PURPOSE, "model_revision": cfg["train"]["base"]["revision"],
            "tokenizer_revision": cfg["train"]["tokenizer_revision"], "an2_env": dict(cfg["an2_env"]), "exec_policy": dict(cfg["exec_policy"])}


def _projection(run_dir, cfg, config, refs):
    a = cfg["aux"]
    try:
        cfg_raw, sb = _read(run_dir / "config.json"), _read(run_dir / "stage_b.json")
        tab, smap = _read(run_dir / AUX_TAB), _json(_read(run_dir / AUX_SOURCE_MAP))
        log_raw = _read(run_dir / a["an2_measurement"]["path"])
        log = _json(log_raw)
        m0_ref = config["inputs"]["m0_decision"]
        ok = (cfg_raw is not None and _json(cfg_raw) == config and config["stage_a_sha256"] == refs["stage_a_sha256"] == _sha(_canon(cfg))
              and sb is not None and refs["stage_b"] == {"path": "stage_b.json", "sha256": _sha(sb)}
              and _sha(_read(m0_ref["path"]) or b"") == m0_ref["sha256"]
              and tab is not None and _sha(tab) == a["tsv_sha256"] and isinstance(smap, dict)
              and _sha(_compact([[k, *v] for k, v in sorted(smap.items())]).encode("utf-8")) == a["combo_sha256"]
              and log_raw is not None and _sha(log_raw) == a["an2_measurement"]["sha256"] and isinstance(log, dict)
              and log["an2_env"] == cfg["an2_env"] and log["an2_batch_timeout_s"] == cfg["exec_policy"]["an2_batch_timeout_s"]
              and type(log["procs"]) is int and log["procs"] >= 1)
    except (KeyError, TypeError, AttributeError):
        ok = False
    if not ok:
        raise SystemExit("MIF_SOURCE_STALE: aux projection inputs")
    o7 = aux_config(cfg, config)
    o7_raw = _canon(o7)
    rec = {"version": AUX_PROJECTION_VERSION, "stage_a": {"ref": refs["stage_a"], "stage_a_sha256": refs["stage_a_sha256"]},
           "stage_b": refs["stage_b"], "config": {"path": "config.json", "sha256": _sha(cfg_raw)}, "m0_decision": m0_ref,
           "mathif_config": {"path": f"{AUX_ROOT}/mathif_config.json", "sha256": _sha(o7_raw)},
           "tab": {"path": f"{AUX_ROOT}/{AUX_TAB}", "sha256": a["tsv_sha256"]}, "source_map_sha256": a["combo_sha256"],
           "an2_measurement": a["an2_measurement"],
           "execution": {"an2_workers": log["procs"], "an2_timeout_s": cfg["exec_policy"]["an2_batch_timeout_s"], "an2_timeout_unit": "arm",
                         "fraction": boot.FRACTION_TABLE[1], "max_new": MAX_NEW["aux"], "stop_ids": sorted(STOP)}}
    return o7, o7_raw, rec, tab, smap


def _publish_once(path, data, what):
    old = _read(path)
    if old is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _publish(path, data)
    elif old != data:
        raise SystemExit(f"MIF_SOURCE_STALE: {what}")


def _verify_projection(run_dir, cfg, config, refs, publish=False):
    o7, o7_raw, rec, tab, smap = _projection(run_dir, cfg, config, refs)
    path = run_dir / AUX_PROJECTION
    old = _json(_read(path))
    if old is None and publish:
        _publish_once(path, _canon({**rec, "code_revision": _code_revision()}), "aux projection record")
        old = _json(_read(path))
    if (not isinstance(old, dict) or type(old.get("code_revision")) is not str or not re.fullmatch(r"[0-9a-f]{40}", old["code_revision"])
            or {k: v for k, v in old.items() if k != "code_revision"} != rec):
        raise SystemExit("MIF_SOURCE_STALE: aux projection record")
    return o7, o7_raw, rec, tab, smap


def _aux_inputs(run_dir, cfg, config, arms, refs):
    o7, o7_raw, rec, tab, smap = _verify_projection(run_dir, cfg, config, refs, publish=True)
    root = run_dir / AUX_ROOT
    _publish_once(root / "mathif_config.json", o7_raw, "aux mathif_config.json")
    _publish_once(root / AUX_TAB, tab, "aux table")
    order = list(_tab_rows(tab))
    sa = {"o7_sha256": _sha(o7_raw), "tab_sha256": cfg["aux"]["tsv_sha256"], "source_map": smap,
          "hf_revision": o7["hf_revision"], "renderer_commit": o7["renderer_commit"], "aux": o7["variants"]["aux"], "order": order,
          "approved": {arm: {s["ckpt"]: s["ckpt_sha256"]} for arm, s in arms.items()}, "exec_type": "colab", "purpose": FORMAL_PURPOSE,
          "exec_policy": dict(cfg["exec_policy"])}
    items = [{"item_key": k, "source_file": smap[k][0], "source_line": smap[k][1], "sample": 0} for k in order if k in smap]
    return o7, sa, items, rec


def aux_drive(run_dir, cfg, config, arms, rt, refs) -> dict:
    run_dir = pathlib.Path(run_dir)
    o7, sa, items, rec = _aux_inputs(run_dir, cfg, config, arms, refs)
    proj_raw = _read(run_dir / AUX_PROJECTION)
    proj_rev = json.loads(proj_raw)["code_revision"]
    if _code_revision() != proj_rev:
        raise SystemExit("MIF_SOURCE_STALE: aux code revision")
    out = run_dir / AUX_DIR
    ex = rec["execution"]
    kw = dict(run_dir=str(out), root=str(run_dir / AUX_ROOT), stage_a=sa, source_dir=rt["source_dir"], tok=rt["tok"], tok_dir=rt["tok_dir"],
              load_model=rt["load_model"], manifest=rt["manifest"], f0b=rt["f0b"], fz_root=rt["fz_root"], student_bank=rt["student_bank"],
              eval_mem={"f_arm": ex["fraction"], "cuda_total": rt["cuda_total"], "n_alive": 1, "group": "aux"}, audit=None,
              procs=ex["an2_workers"], asset_revision={"model_revision": o7["model_revision"], "tokenizer_revision": o7["tokenizer_revision"]},
              student_bank_sha256=rt["student_bank_sha256"], aux_projection_sha256=_sha(proj_raw))
    pending = [arm for arm in arms if not (out / arm / "mathif_aux.complete.json").exists()]
    for arm in pending:
        spec = arms[arm]
        pool = statesrc._make_monitor_pool(rt["monitor_procs"], rt["tok"]) if arm == "monitor" and rt.get("monitor_procs") else None
        try:
            run(arm, spec["ckpt"], "aux", items, **kw, asset_path=str(spec["asset_path"]), an2_mode="defer",
                **({"monitor_pool": pool} if pool is not None else {}))
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        _publish_json(out / arm / AUX_BINDING, {"attempt_id": config["attempt_id"], "run_id": cfg["aux"]["arms"][arm], "arm": arm,
                                                 "ckpt": spec["ckpt"], "ckpt_sha256": spec["ckpt_sha256"],
                                                 "projection_sha256": _sha(proj_raw), "code_revision": proj_rev,
                                                 **({"student_bank_sha256": rt["student_bank_sha256"]} if arm == "donor" else {})})
    if pending:
        jobs = {}
        for arm in pending:
            path = run(arm, arms[arm]["ckpt"], "aux", items, **kw, asset_path=str(arms[arm]["asset_path"]), an2_mode="jobs")
            jobs[arm] = json.loads(pathlib.Path(path).read_bytes())
        bpath = run_dir / AUX_AN2_BATCH
        batch = _json(_read(bpath))
        if batch is None:
            bid = "aux-" + _sha(_compact([j[0] for arm in pending for j in jobs[arm]]).encode("utf-8"))[:16]
            results = {arm: [[list(u), ok, fired] for u, ok, fired in _an2([(tuple(j[0]), j[1], j[2]) for j in jobs[arm]], None, kw, o7,
                                                                             ex["an2_timeout_s"])] for arm in pending}
            batch = {"batch_id": bid, "an2_env": _an2_env(), "workers": ex["an2_workers"], "timeout_s": ex["an2_timeout_s"],
                     "jobs": jobs, "results": results}
            _publish_once(bpath, _canon(batch), "aux AN2 batch")
        elif not isinstance(batch, dict) or any(batch.get("jobs", {}).get(arm) != jobs[arm] or arm not in batch.get("results", {}) for arm in pending):
            _invalid()
        for arm in pending:
            run(arm, arms[arm]["ckpt"], "aux", items, **kw, asset_path=str(arms[arm]["asset_path"]), an2_mode="consume",
                an2_results=batch["results"][arm], an2_batch={"batch_id": batch["batch_id"], "an2_env": batch["an2_env"]})
    return {arm: str(out / arm / "mathif_aux.jsonl") for arm in arms}


def _aux_arm(run_dir, arm, attempt, a, items, rec, batch, an2_env, proj):
    d = run_dir / AUX_DIR / arm
    b, mk = _json(_read(d / AUX_BINDING)), _json(_read(d / "mathif_aux.complete.json"))
    rr, sc, rj = _read(d / "mathif_aux.jsonl"), _read(d / "mathif_aux_score.json"), _json(_read(d / "run.json"))
    if not (isinstance(b, dict) and isinstance(mk, dict) and rr is not None and sc is not None and isinstance(rj, dict)
            and mk.get("rows_sha256") == _sha(rr) and mk.get("score_sha256") == _sha(sc) and type(b.get("ckpt")) is int):
        return None
    if (b.get("projection_sha256"), b.get("code_revision")) != proj:
        return None
    if arm == "donor":
        done = _json(_read((run_dir / bank.STATES).parent / "complete.json"))
        if not isinstance(done, dict) or b.get("student_bank_sha256") != done.get("state_sha256"):
            return None
    rows = [_json(x) for x in rr.split(b"\n") if x]
    score = _json(sc)
    if any(not isinstance(r, dict) for r in rows) or not isinstance(score, dict):
        return None
    ckpt = b["ckpt"]
    digest = _inventory_digest(run_dir / arm / f"ckpt-{ckpt}")  # = prereg_bind._selection_file_sha(run_dir, arm, ckpt)
    units = [[arm, ckpt, "aux", k, 0] for k in items]
    variant = "aux"
    ex = rec["execution"]
    common = (isinstance(batch, dict) and type(batch.get("batch_id")) is str and batch.get("an2_env") == an2_env
              and batch.get("workers") == ex["an2_workers"] and batch.get("timeout_s") == ex["an2_timeout_s"]
              and all(r.get("an2_batch_id") == batch["batch_id"] for r in rows)
              and (batch.get("results") or {}).get(arm) == [[[arm, ckpt, variant, r.get("item_key"), r.get("sample")], r.get("an2"), r.get("an2_fired")]
                                                            for r in rows])
    return {"attempt_id": b.get("attempt_id"), "ckpt_sha256": digest if digest == b.get("ckpt_sha256") else None,
            "items": [r.get("item_key") for r in rows],
            "seed_ok": all(r.get("sample") == 0 and r.get("seed") == H(SEED1["mathif"], "mathif", variant, r.get("item_key"), r.get("sample"))
                           for r in rows),
            "scored": (mk.get("units") == units and score.get("n_planned") == score.get("n_done") == len(items) == len(rows)
                       and all(type(r.get("an2")) is bool for r in rows)),
            "template": a["template"] if rows and all(r.get("prompt_protocol") == "mathif_raw" for r in rows) else None,
            "stop": a["stop"] if (rj.get("max_new") == MAX_NEW["aux"] == ex["max_new"] == a["generation"]["max_new"]
                                  and ex["stop_ids"] == sorted(STOP)) else None,
            "an2": a["an2"] if rows and common else None,
            "an2_timeouts": (score.get("diag") or {}).get("an2_timeout"),
            "run_id": b.get("run_id")}


def aux_runs(run_dir, cfg, refs) -> dict:
    run_dir = pathlib.Path(run_dir)
    a = cfg["aux"]
    config = json.loads((run_dir / "config.json").read_bytes())
    attempt = config["attempt_id"]
    root = run_dir / AUX_ROOT
    empty = {"attempt_id": attempt, "arms": {}, "runs": {}, "items": [], "item_keys_sha256": _sha(b""), "hf_revision": None, "files": [],
             "files_sha256": _sha(b""), "tsv_sha256": None, "combo_sha256": None, "renderer_commit": None, "base": {"contract": None, "reuse": None}}
    if not (run_dir / AUX_PROJECTION).exists() and not root.exists():
        return empty
    o7, o7_raw, rec, tab, _ = _verify_projection(run_dir, cfg, config, refs)
    if _read(root / "mathif_config.json") != o7_raw or _read(root / AUX_TAB) != tab:
        raise SystemExit("MIF_SOURCE_STALE: aux projection")
    items = list(_tab_rows(tab))
    files = [{"name": n, "sha256": s} for n, s in sorted(o7["source_sha"].items())]
    listing = "".join(f"{f['sha256']} *{f['name']}\n" for f in files).encode("utf-8")
    batch = _json(_read(run_dir / AUX_AN2_BATCH))
    proj_raw = _read(run_dir / AUX_PROJECTION)
    proj = (_sha(proj_raw), json.loads(proj_raw)["code_revision"])
    runs, ids = {}, {}
    for arm in a["arms"]:
        got = _aux_arm(run_dir, arm, attempt, a, items, rec, batch, cfg["an2_env"], proj)
        if got is not None:
            ids[arm] = got.pop("run_id")
            runs[arm] = got
    return {**empty, "arms": ids, "runs": runs, "items": items, "item_keys_sha256": _sha("\n".join(items).encode("utf-8")),
            "hf_revision": o7["hf_revision"], "files": files, "files_sha256": _sha(listing), "tsv_sha256": _sha(tab),
            "combo_sha256": o7["source_map_sha256"], "renderer_commit": o7["renderer_commit"]}
