"""Validate the run configuration and connect the pipeline stages."""
import copy
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import psutil

from cmsi import bank, boot, diag, fz, gsm8k, launch, m0, rules, score, seed, sft, w1

S, H64, H40, PI, PF = "str", "h64", "h40", "posint", "posfloat"
_AUDIT_KEYS = ("markdown_it_py", "langdetect", "audit_version")
TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


def _bad(code, field, why):
    raise ValueError(f"{code}: {field}: {why}")


def _json_exact(v, path, stack):
    t = type(v)
    if t in (dict, list):
        if id(v) in stack:
            _bad("PREREG", path or "cfg", "cycle")
        stack = stack | {id(v)}
        for k, x in (v.items() if t is dict else enumerate(v)):
            if t is dict and type(k) is not str:
                _bad("PREREG", path or "cfg", "non-string key")
            _json_exact(x, f"{path}.{k}" if path else str(k), stack)
    elif t is str:
        try:
            v.encode("utf-8")
        except UnicodeEncodeError:
            _bad("PREREG", path, "not utf-8")
    elif t is float:
        if not math.isfinite(v):
            _bad("PREREG", path, "non-finite")
    elif t not in (int, bool) and v is not None:
        _bad("PREREG", path, "not json")


def _canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


SEED1 = dict(seed.SEED1)
_RULES = {"SEL_ACC": "1/20", "SEL_SP": "1/100", "ANOM_ACC": "1/20", "ANOM_SP": "1/50", "DIV_MIN": "1/5",
          "KL_MAX": "3/100", "BOXED_MIN": "19/20"}
_REF = {"path": S, "sha256": H64}
_EXPLORE = {"windows": {"main": 4, "aux": 8}, "resample": "singleton", "weights": "equal_k", "bit_generator": "PCG64", "seed": 0,
            "n_boot": 20000, "index_dtype": "int64", "percentile_method": "linear", "level": [19, 20],
            "order": "canon_input_then_cluster_id"}
_POWER = {"bit_generator": "PCG64", "seed": 20261126, "n_boot": 20000, "inflation": [3, 2], "quantile": [79, 80],
          "z": 1.959964, "n": [652, 652, 652, 652, 651], "r": [3, 1, 2, 0, 3],
          "deltas": [[1, 200], [1, 100], [3, 200], [1, 50], [3, 100]], "ddof": 1, "index": "shared_across_tests",
          "quantile_method": "linear"}
_EXACT = {"train.grpo.lora", "dev_power", "dev_power.population", "r0"}
_WHOLE = {"train.seeds.seed1", "train.seeds.phase_formulas", "dev_power.explore_ci", "dev_power.power"}
_OPTIONAL = {"r0": {"f2"}}
_CONTRACT = {"G": 4, "sample": [0, 1, 2, 3], "weight": "1/5", "order": ["canon", "k", "cluster_id"],
             "rng": {"generator": "PCG64", "seed": 0, "call": "integers(0, M_k, size=(20000, M_k), dtype=int64)",
                     "calls_per_stratum": 1},
             "n": 20000, "dtype": "int64", "quantile": [2.5, 97.5], "method": "linear", "common_index": True,
             "denominator": "n_items", "paired_unit": "canon_pair_of_4_means", "g5_abs_tol": "1e-9"}
_PHASE_SEEDS = {"d7": 'H(SEED1["d7"],"post_sft"|"post_select",canon,sample)',
                "dev_select": 'H(SEED1["dev_select"],"dev_select",canon,k,sample)',
                "dev_power": 'H(SEED1["dev_power"],"dev_power",canon,k,sample)',
                "confirm": 'H(SEED1["confirm"],"confirm",canon,k,sample)'}
_TEMPLATE = {
    "version": "prereg-v1",
    "reward": {"name": S, "judge_version": "mathif-0f92ee5/strict-v1/lowercap", "lang_seed": 0,
               "formula": "V*A*(strict_pass/k; k=0->1)", "calls": ["monitor", "donor", "lora"],
               "input_contract": S, "error_contract": S,
               "definitions": {"V": "terminated&non_degenerate&language", "A": S, "P": "strict_all", "J": "V&A&P"},
               "k0_policy": {"dev_select": "accuracy_protection", "excluded": ["J", "P", "diversity"]}},
    "data": {"manifest_sha256": H64, "cluster_sha256": H64, "k_assign_sha256": H64, "fz1_sha256": H64,
             "cb1_sha256": H64, "generator_commit": H40, "st_anchor": H64},
    "train": {"base": {"model": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca"},
              "tokenizer_revision": S, "rules_version": "rules_v3", "teacher": {"model": S, "adopt_rule": S},
              "bank": {"version": S, "d_rules": "D1-D8",
                       "student_bank": {"arm": bank.PRODUCER, "sft_done": bank.SFT_DONE,
                                        "sampling": {"temperature": 1.0, "top_k": 0, "top_p": 1.0}}},
              "sft": {"epochs": 2, "tokens": PI, "accum": PI, "checkpoint_every": 5, "d2_fixture": _REF,
                      "boxed_delim_weight": 4,
                      "lora": {"r": 16, "alpha": 32, "dropout": "0.05", "task": "CAUSAL_LM",
                               "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
                      "optimizer": {"name": "AdamW", "lora_lr": "0.0002", "mods_lr": "0.0005", "weight_decay": "0",
                                    "clip_norm": "1"},
                      "scheduler": {"name": "pilot2_lambda", "warmup": "max(1,updates//20)"}},
              "grpo": {"steps": 40, "prompts": 16, "G": 8, "max_new": "cap", "beta": "beta", "kl_reference": "own_arm_sft",
                       "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0,
                                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}},
              "select": {"candidates": [0, 10, 20, 40]},
              "rules": dict(_RULES),
              "seeds": {"tr1": "tr1", "seed1": SEED1, "phase_formulas": dict(_PHASE_SEEDS)}},
    "m0": {"rule_version": "m0-v3", "candidates": ["F1", "F2", "F3", "F4"], "select_rule": S, "tie_rule": S,
           "snapshot_sha256": H64, "fixture_sha256": H64, "scope": S, "production_confirm": True, "fixture_ref": _REF},
    "r0": {"launch_plan": _REF},
    "o7": {"G": 4, "samples": [0, 1, 2, 3], "truncated": "saved_normally_included", "missing": "recover_else_hold",
           "k_weight": "1/5", "pass_rule": "lower_bound_gt_0_before_rounding",  # comparisons·explore·direction: _REGISTRATIONS
           "bs1": {"numpy_version": S, "impl_id": "bs1-v1",
                   "env": {"python": S, "platform": S, "architecture": S, "lock": _REF, "probe": _REF, "code_revision": S},
                   "bs1_contract": _CONTRACT},
           "audit_env": {"markdown_it_py": S, "langdetect": S, "audit_version": "audit_ver"}},
    "dev_power": {"population": _REF, "explore_ci": _EXPLORE, "power": _POWER},
    "d7": {"mask": _REF, "selection_version": "D7S-v1",
           "timepoints": {"post_sft": {"units": _REF, "selection": _REF}, "post_select": {"units": _REF, "selection": _REF}}},
    "aux": {"arms": "arms4", "n_items": 420, "item_keys_sha256": H64,
            "hf_revision": S, "files": "files15", "files_sha256": H64, "tsv_sha256": H64, "combo_sha256": H64,
            "renderer_commit": H40, "template": S, "stop": S, "an2": S, "batch": S, "recovery": S,
            "text_selection_rule": S,
            "generation": {"G": 1, "sample": 0, "temperature": 0.0, "top_k": 0, "top_p": 1.0, "max_new": 2048,
                           "thinking": "off", "seed": "H(20261208,mathif,aux,item_key,0)"},
            "pairs": ["monitor-donor", "monitor-lora", "monitor-text"],
            "bootstrap": {"item": {"seed": 0, "resamples": 20000, "method": "linear", "quantiles": [2.5, 97.5],
                                   "abs_tol": "1e-9", "denominator": 420},
                          "spec_cluster": {"seed": 0, "resamples": 20000, "method": "linear",
                                           "quantiles": [2.5, 97.5], "abs_tol": "1e-9", "denominator": "drawn_items"}},
            "base": {"role": "diagnostic_column", "reuse_rule": "same_contract_only", "contract": S}},
}


_REGISTRATIONS = {
    None: {"o7": {"comparisons": ["J_bank", "P_bank", "J_base", "P_base"], "direction": "monitor-donor/lora"}, "train": {},
           "m0": {}},
    "report": {"o7": {"comparisons": ["J_base", "P_base"], "explore": ["J_bank", "P_bank"], "direction": "monitor-lora"},
               "train": {"gate_arms": ["monitor", "lora"]}, "m0": {"device_rule": "fit"}},
}
_REGISTERED_KEYS = {"o7": ("comparisons", "explore", "direction"), "train": ("gate_arms",), "m0": ("device_rule",)}
_REWARD_A = {score.REWARD_VERSION: "AN1_correct", score.REWARD_LASTBOX: "last_box_correct"}


def _check_registration(cfg):
    reward = cfg["reward"]
    if reward["name"] not in _REWARD_A:
        _bad("PREREG", "reward.name", "value")
    if reward["definitions"]["A"] != _REWARD_A[reward["name"]]:
        _bad("PREREG", "reward.definitions.A", "value")
    d7 = cfg["d7"]
    if "policy" in d7 and d7["policy"] != "report":
        _bad("PREREG", "d7.policy", "value")
    want = _REGISTRATIONS[d7.get("policy")]
    for section, keys in _REGISTERED_KEYS.items():
        got, expected = cfg[section], want[section]
        for key in keys:
            if (key in got, got.get(key)) != (key in expected, expected.get(key)):
                _bad("PREREG", f"{section}.{key}", "value" if key in got else "missing")
    if "boxed_gate" in cfg["train"] and (cfg["train"]["boxed_gate"] not in ("select", "report") or d7.get("policy") != "report"):
        _bad("PREREG", "train.boxed_gate", "value")
    if "kl_stop" in cfg["train"]:
        _check_leaf("train.kl_stop", "kl_stop", cfg["train"]["kl_stop"])
    if "eval" in cfg:
        from cmsi import devsel
        ev = cfg["eval"]
        if (type(ev) is not dict or set(ev) != {"sampling"} or type(ev["sampling"]) is not dict
                or set(ev["sampling"]) != set(devsel._EVAL_DECODER)):
            _bad("PREREG", "eval.sampling", "keys")
        if not devsel.eval_sampling_ok(ev["sampling"]):
            _bad("PREREG", "eval.sampling", "value")
    for key, values in (("alarm_policy", ("stop", "report")), ("select_rule", rules.SELECT_RULES)):
        if key in cfg["train"] and (type(cfg["train"][key]) is not str or cfg["train"][key] not in values):
            _bad("PREREG", f"train.{key}", "value")
    if "boxed_delim_scope" in cfg["train"]["sft"]:
        scope = cfg["train"]["sft"]["boxed_delim_scope"]
        if type(scope) is not dict or set(scope) != {"version", "mask_sha256"} or "f2" not in cfg["r0"]:
            _bad("PREREG", "train.sft.boxed_delim_scope", "keys")
        _walk_template({"version": sft.BOXED_TAIL_STOP, "mask_sha256": H64}, scope, "train.sft.boxed_delim_scope")
    if "f2" in cfg["r0"]:
        f2 = cfg["r0"]["f2"]
        if type(f2) is not dict or set(f2) != set(_REF):
            _bad("PREREG", "r0.f2", "keys")
        _walk_template(_REF, f2, "r0.f2")


def _check_leaf(path, want, got):
    kinds = (S, H64, H40, PI, PF, "files15", "arms4", "strlist", "audit_ver", "cap", "beta", "kl_stop", "tr1")
    if want == S:
        ok = type(got) is str and bool(got)
    elif want == H64:
        ok = type(got) is str and re.fullmatch(r"[0-9a-f]{64}", got) is not None
    elif want == H40:
        ok = type(got) is str and re.fullmatch(r"[0-9a-f]{40}", got) is not None
    elif want == PI:
        ok = type(got) is int and got > 0
    elif want == PF:
        ok = type(got) is float and math.isfinite(got) and got > 0
    elif want == "files15":
        ok = (isinstance(got, list) and len(got) == 15 and all(
            isinstance(f, dict) and set(f) == {"name", "sha256"} and type(f["name"]) is str
            and re.fullmatch(r"[0-9a-f]{64}", str(f["sha256"])) for f in got))
    elif want == "audit_ver":
        ok = (type(got) is str and bool(got)) or (type(got) is dict and bool(got))
    elif want == "cap":
        ok = type(got) is int and got in (768, 2048)
    elif want == "beta":
        ok = type(got) is float and got in (0.0, 0.04, 0.08) and math.copysign(1.0, got) > 0
    elif want == "tr1":
        ok = type(got) is int and got in (0, 1, 2)
    elif want == "kl_stop":
        ok = type(got) is str and got in ("kl4", "record")
    elif want == "strlist":
        ok = type(got) is list and bool(got) and all(type(x) is str and x for x in got)
    elif want == "arms4":
        ok = type(got) is dict and set(got) == {"monitor", "donor", "lora", "text"} and all(type(v) is str and v for v in got.values())
    elif isinstance(want, bool):
        ok = got is want
    else:
        ok = type(got) is type(want) and _canon(got) == _canon(want)
    if not ok:
        _bad("PREREG", path, "type" if want in kinds else "value")


def _walk_template(tpl, cfg, path):
    for k, want in tpl.items():
        p = f"{path}.{k}" if path else k
        if not isinstance(cfg, dict) or k not in cfg:
            _bad("PREREG", p, "missing")
        got = cfg[k]
        if isinstance(want, dict) and p not in _WHOLE:
            if type(got) is not dict:
                _bad("PREREG", p, "type")
            if p in _EXACT and set(got) - _OPTIONAL.get(p, set()) != set(want):
                _bad("PREREG", p, "keys")
            _walk_template(want, got, p)
        else:
            _check_leaf(p, want, got)


def stage_a(cfg) -> tuple:
    if type(cfg) is not dict:
        _bad("PREREG", "cfg", "not a dict")
    _json_exact(cfg, "", frozenset())
    _walk_template(_TEMPLATE, cfg, "")
    _check_registration(cfg)
    if cfg["train"]["tokenizer_revision"] != cfg["train"]["base"]["revision"]:
        _bad("PREREG", "train.tokenizer_revision", "value")
    for name, text in cfg["train"]["rules"].items():
        if Fraction(text) != getattr(rules, name):
            _bad("PREREG", f"train.rules.{name}", "value")
    return copy.deepcopy(cfg), _sha(_canon(cfg))


def _strict_json(raw, name, code="R0_HANDOFF"):
    def hook(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                _bad(code, name, "duplicate key")
            d[k] = v
        return d

    def const(c):
        _bad(code, name, "non-finite")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=hook, parse_constant=const)
    except (UnicodeDecodeError, json.JSONDecodeError):
        _bad(code, name, "json")
    if type(value) is not dict:
        _bad(code, name, "not an object")
    if any(type(x) is float and not math.isfinite(x) for x in _floats(value)):
        _bad(code, name, "non-finite")
    return value


def _floats(v):
    if isinstance(v, dict):
        for x in v.values():
            yield from _floats(x)
    elif isinstance(v, list):
        for x in v:
            yield from _floats(x)
    elif type(v) is float:
        yield v


def _under(root, rel, code, field):
    root = Path(root)
    if type(rel) is not str or not rel or Path(rel).is_absolute() or not (root / rel).resolve().is_relative_to(root.resolve()):
        _bad(code, field, "outside root")
    return root / rel


def _git_show(commit, path):
    p = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=boot.ROOT, capture_output=True)
    if p.returncode != 0:
        _bad("PREREG", "prereg_commit", "object not found")
    return p.stdout


def _verify_approval(record_ref, root):
    root = Path(root)
    if type(record_ref) is not dict or set(record_ref) != {"path", "sha256"}:
        _bad("PREREG", "record_ref", "ref")
    raw = _under(root, record_ref["path"], "PREREG", "record_ref.path").read_bytes()
    if _sha(raw) != record_ref["sha256"]:
        _bad("PREREG", "record_ref.sha256", "mismatch")
    record = _strict_json(raw, "approval", "PREREG")
    commit = record.get("prereg_commit")
    if type(commit) is not str or not re.fullmatch(r"[0-9a-f]{40}", commit):
        _bad("PREREG", "prereg_commit", "format")
    if type(record.get("approved_utc")) is not str or not TIME.fullmatch(record["approved_utc"]):
        _bad("PREREG", "approved_utc", "format")
    cfg = None
    for key in ("doc_ref", "cfg_ref"):
        ref = record.get(key)
        if type(ref) is not dict or set(ref) != {"path", "sha256"}:
            _bad("PREREG", key, "missing")
        data = _under(root, ref["path"], "PREREG", f"{key}.path").read_bytes()
        if _sha(data) != ref["sha256"]:
            _bad("PREREG", f"{key}.sha256", "mismatch")
        if _sha(_git_show(commit, ref["path"])) != ref["sha256"]:
            _bad("PREREG", "prereg_commit", f"{key} differs at the approval commit")
        if key == "cfg_ref":
            cfg = _strict_json(data, key, "PREREG")
    bound, digest = stage_a(cfg)
    if digest != record.get("stage_a_sha256"):
        _bad("PREREG", "stage_a_sha256", "mismatch")
    return {"cfg": bound, "stage_a_sha256": digest, "prereg_commit": commit, "approved_utc": record["approved_utc"],
            "stage_a_ref": dict(record_ref)}


def _contract_leaves(d, prefix=""):
    for k, v in d.items():
        p = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            yield from _contract_leaves(v, p)
        else:
            yield p, v


def _dig(d, path):
    for p in path.split("."):
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def _check_env(cfg, actual, correction=None):
    stage_a(cfg)
    b = cfg["o7"]["bs1"]
    env, fix = actual.get("env"), None
    reg = b["env"]["code_revision"]
    if isinstance(env, dict) and env.get("code_revision") != reg:
        from cmsi import confirmrun
        try:
            fix = confirmrun.o7_correction(reg, env.get("code_revision"), correction)
        except ValueError as e:
            _bad("PREREG_ENV", "o7.bs1.env.code_revision", f"mismatch without a valid correction ({e})")
        env = {**env, "code_revision": reg}
    for k in ("numpy_version", "impl_id", "env"):
        if _canon(b[k]) != _canon(env if k == "env" else actual.get(k)):
            _bad("PREREG_ENV", f"o7.bs1.{k}", "mismatch")
    ac = actual.get("bs1_contract")
    for path, want in _contract_leaves(b["bs1_contract"]):
        got = _dig(ac, path) if isinstance(ac, dict) else None
        if _canon(want) != _canon(got):
            _bad("PREREG_ENV", f"o7.bs1.bs1_contract.{path}", "mismatch")
    return fix


def _check_audit_env(cfg, actual) -> None:
    stage_a(cfg)
    for k in _AUDIT_KEYS:
        if cfg["o7"]["audit_env"][k] != actual.get(k):
            _bad("PREREG_ENV", f"o7.audit_env.{k}", "mismatch")


def _publish_atomic(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        n = os.write(fd, data)
        if n != len(data):
            raise OSError(f"short write {n}/{len(data)}")
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(tmp, path)
    except BaseException:
        if fd is not None:
            os.close(fd)
        Path(tmp).unlink(missing_ok=True)
        raise
    return _sha(data)


_R0 = ("teacher_done.json", "r0_barrier.json", "m0_decision.json")


def _read_handoff(attempt_dir, f2_rel, expected):
    root = Path(attempt_dir)
    if not root.is_absolute():
        _bad("R0_HANDOFF", "attempt_dir", "not absolute")
    f2 = root / f2_rel if type(f2_rel) is str and not Path(f2_rel).is_absolute() else None
    if f2 is None or not f2.resolve().is_relative_to(root.resolve()):
        _bad("R0_HANDOFF", "f2_rel", "cross_attempt")
    if type(expected) is not dict or set(expected) != {"attempt_id", "rev"}:
        _bad("R0_HANDOFF", "expected", "keys")
    hp = root / "r0_r1_handoff.json"
    if not hp.is_file():
        _bad("R0_HANDOFF", "handoff", "missing")
    handoff = _strict_json(hp.read_bytes(), "handoff")
    keys = ("teacher_done_sha256", "barrier_sha256", "m0_decision_sha256")
    if set(handoff) != set(keys) or any(type(handoff[k]) is not str or not re.fullmatch(r"[0-9a-f]{64}", handoff[k]) for k in keys):
        _bad("R0_HANDOFF", "handoff", "keys")
    raws = {}
    for name, key in zip(_R0, keys):
        p = root / name
        if not p.is_file():
            _bad("R0_HANDOFF", name, "missing")
        raws[name] = p.read_bytes()
        if _sha(raws[name]) != handoff[key]:
            _bad("R0_HANDOFF", name, "sha")
    done = _strict_json(raws[_R0[0]], "teacher_done")
    barrier = _strict_json(raws[_R0[1]], "r0_barrier")
    run_p = root / "run.json"
    if not run_p.is_file():
        _bad("R0_HANDOFF", "run.json", "missing")
    run = _strict_json(run_p.read_bytes(), "run.json")
    meas, comp = run.get("r0_measurement"), run.get("completion")
    if type(meas) is not dict or type(comp) is not dict:
        _bad("R0_HANDOFF", "run.json", "keys")
    if set(meas) != {"attempt_id", "rev", *keys}:
        _bad("R0_HANDOFF", "run.json.r0_measurement", "keys")
    for k, v in zip(keys, (handoff[keys[0]], handoff[keys[1]], handoff[keys[2]])):
        if meas.get(k) != v:
            _bad("R0_HANDOFF", f"run.json.r0_measurement.{k}", "sha")
    for k in ("attempt_id", "rev"):
        if not (meas.get(k) == comp.get(k) == done.get(k) == expected[k]) or meas.get(k) is None:
            _bad("R0_HANDOFF", k, "attempt")
    if barrier.get("m0_allowed") is not True:
        _bad("R0_HANDOFF", "barrier.m0_allowed", "not true")
    if barrier.get("r1_teacher_ok") is not True:
        _bad("R0_HANDOFF", "barrier.r1_teacher_ok", "not true")
    teacher = barrier.get("teacher")
    if type(teacher) is not dict:
        _bad("R0_HANDOFF", "barrier.teacher", "type")
    for name, v in (("barrier.teacher.exit_code", teacher.get("exit_code")), ("teacher_done.exit_code", done.get("exit_code"))):
        if type(v) is not int or v != 0:
            _bad("R0_HANDOFF", name, "not 0")
    for k in ("boot_time_utc", "teacher_started_utc"):
        if type(done.get(k)) is not str or not done[k]:
            _bad("R0_HANDOFF", f"teacher_done.{k}", "missing")
    if teacher.get("done_sha256") != handoff[keys[0]]:
        _bad("R0_HANDOFF", "barrier.teacher.done_sha256", "sha")
    if not f2.is_file():
        _bad("R0_HANDOFF", "f2", "missing")
    f2_sha = _sha(f2.read_bytes())
    for name, v in (("barrier.teacher.f2_sha256", teacher.get("f2_sha256")), ("teacher_done.f2_sha256", done.get("f2_sha256")),
                    ("run.json.completion.f2_sha256", comp.get("f2_sha256")), ("f2", f2_sha)):
        if v != f2_sha:
            _bad("R0_HANDOFF", name, "sha")
    f2_doc = _strict_json(f2.read_bytes(), "f2")
    for key in ("grpo_rows", "used_keys", "teacher_bank", "selection"):
        ref = f2_doc.get(key)
        if type(ref) is not dict or set(ref) != {"path", "sha256"} or type(ref["sha256"]) is not str:
            _bad("R0_HANDOFF", f"f2.{key}", "ref")
        child = _under(f2.parent, ref["path"], "R0_HANDOFF", f"f2.{key}")
        if not child.is_file():
            _bad("R0_HANDOFF", f"f2.{key}", "missing")
        if _sha(child.read_bytes()) != ref["sha256"]:
            _bad("R0_HANDOFF", f"f2.{key}", "sha")
    m0_bytes = raws[_R0[2]]
    decision = m0._read_decision(m0_bytes)
    for k in ("cuda_total", "device_total"):
        if type(decision.get(k)) is not int or decision[k] <= 0:
            _bad("R0_HANDOFF", f"m0_decision.{k}", "not a positive int")
    return {"m0_bytes": m0_bytes, "f2_path": f2, "m0_path": root / _R0[2], "teacher_done": done, "barrier": barrier,
            "shas": {"teacher_done_sha256": handoff[keys[0]], "barrier_sha256": handoff[keys[1]],
                     "m0_decision_sha256": handoff[keys[2]], "f2_sha256": f2_sha}}


def _run_module(args):
    p = subprocess.run([sys.executable, *args], cwd=boot.ROOT, capture_output=True, text=True, errors="replace")
    return p.returncode, p.stderr[-2000:]


def _run(args):
    r = _run_module(args)
    return (r, "") if isinstance(r, int) else (r[0], r[1])


def _py(*args):
    return ["python", "-m", *args]


def _argv_for(stage, run_dir, decision):
    d = str(run_dir)
    phases = {"G_d7a": "d7_post_sft", "G_post_d7": "d7_post_select", "G_post_dp": "dev_power", "G_conf": "confirm"}
    out = {}
    for base, phase, _, _ in m0._STAGES[stage]:
        # G_bank arms follow the approved launch projection (m0.bank_phases), not the original decision bytes.
        for arm in [a for g in m0.bank_phases(decision["phases"], bank.PRODUCER)[phase]["groups"] for a in g]:
            if base == "G_sft":
                a = r = _py("cmsi.sft", "--run-dir", d, "--arm", arm)
            elif base == "G_bank":
                a = r = _py("cmsi.bank", "student", "--run-dir", d)
            elif base in phases:
                a = r = _py("cmsi.evalrun", "--phase", phases[base], "--arm", arm, "--run-dir", d)
            else:
                a, r = _py("cmsi.grpo", "--run-dir", d, "--arm", arm), _py("cmsi.grpo", "--run-dir", d, "--arm", arm)
                if base == "G_grpo0":
                    a, r = a + ["--pause_at", "0"], r + ["--resume", "--pause_at", "0"]
                elif base == "G_grpo10":
                    a, r = a + ["--resume", "--pause_at", "10"], r + ["--resume", "--pause_at", "10"]
                elif base == "G_grpo40":
                    a, r = a + ["--resume"], r + ["--resume"]
            out.setdefault(base, {})[arm] = {"argv": list(a), "resume_argv": list(r)}
    return out


def _boot_time_utc():
    return datetime.datetime.fromtimestamp(psutil.boot_time(), datetime.timezone.utc).strftime(boot.TIME_FMT)


class _Lock:
    def __init__(self, run_dir, attempt_id, role="wP0"):
        self.path = Path(run_dir) / "wP0.lock"
        self.attempt_id = attempt_id
        self.role = role
        self.mine = False

    def __enter__(self):
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise SystemExit("LAUNCH_ALIVE: wP0.lock")
        self.mine = True
        os.write(fd, _canon({"attempt_id": self.attempt_id, "pid": os.getpid(), "boot_time_utc": _boot_time_utc(), "role": self.role}))
        os.close(fd)
        return self

    def __exit__(self, *a):
        if self.mine:
            self.path.unlink(missing_ok=True)


def _publish_config(run_dir, config):
    path = Path(run_dir) / "config.json"
    data = _canon(config)
    if path.exists():
        existing = json.loads(path.read_bytes())
        if _canon(existing) != data:
            raise SystemExit("CONFIG_MISMATCH")
        return _sha(path.read_bytes())
    return _publish_atomic(path, data)


def _prepare_teacher(run_dir, bindings, config_sha256, approved, *, recover=False):
    run_dir = Path(run_dir)
    ej = run_dir / "teacher_bank" / "exit.json"
    if ej.exists():
        if not recover:
            rec = json.loads(ej.read_bytes())
            raise SystemExit(f"{rec['code']}: {rec.get('detail', '')}")
        n = 0
        while True:
            prev = run_dir / "teacher_bank" / ("exit.prev.json" if n == 0 else f"exit.prev-{n}.json")
            if not prev.exists():
                break
            n += 1
        os.replace(ej, prev)
    rc, err = _run(["-m", "cmsi.bank", "prepare-teacher", "--run-dir", str(run_dir)])
    if ej.exists():
        rec = json.loads(ej.read_bytes())
        raise SystemExit(f"{rec['code']}: {rec.get('detail', '')}")
    if rc != 0:
        raise SystemExit(f"TEACHER_PREPARE_FAILED: rc={rc}: {err.strip()[-500:]}")
    pub = bank.read_prepared_teacher(run_dir, bindings, config_sha256)[3]
    published = pub.get("bindings", pub)
    if (published.get("config_sha256") != config_sha256 or published.get("manifest_sha256") != approved["cfg"]["data"]["manifest_sha256"]
            or published.get("train_sha256") != gsm8k.TRAIN_SHA):
        raise SystemExit("BANK_STALE: SFT publication or train binding")


def _publish_sft_plan(run_dir, approved, req, h):
    import transformers
    from cmsi import manifest
    cfg = approved["cfg"]
    inputs = req["inputs"]
    run_dir = Path(run_dir)
    f0b_path = Path(inputs["f0b"]["path"])
    f0b_raw = f0b_path.read_bytes()
    f0b_sha = _sha(f0b_raw)
    if f0b_sha != inputs["f0b"]["sha256"]:
        raise SystemExit("F0_STALE: F0b digest")
    f0b = json.loads(f0b_raw)
    tok_dir = Path(inputs["tokenizer_dir"])
    fz.assert_fresh(f0b, boot.ROOT, tok_dir)
    rows, k0_keys, bindings = bank.read_sft_inputs(h["f2_path"], f0b_sha)
    want_f2 = h["shas"]["f2_sha256"] if "shas" in h else inputs["f2"]["sha256"]
    if bindings.get("f2_sha256") != want_f2:
        raise SystemExit("BANK_STALE: SFT F2 digest")
    if bindings.get("f0b_sha256") != f0b_sha:
        raise SystemExit("BANK_STALE: SFT F0b digest")
    m = manifest.load(req["drive_root"])
    questions = gsm8k.qa([r["canon"] for r in rows], "sft", m, inputs["train_path"])
    tok = transformers.AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    tab = sft._local_ws2_context(run_dir, inputs, f0b_path, f0b, k0_keys)
    authed = []
    for original in rows:
        row = {**original, "question": questions[original["canon"]][0], "protocol": original.get("prompt_protocol")}
        out = {}
        w1.ws_check(row=row, phase="sft", arm="lora", f0b=f0b, tab={**tab, "tok": tok, "prompt_ids_out": out})
        if "prompt_ids" not in out:
            raise RuntimeError("ws_check did not provide prompt_ids")
        authed.append({**row, "prompt_ids": out["prompt_ids"]})
    exs = sft.encode_all_v3(authed, tok, "lora")
    s = cfg["train"]["sft"]
    plan, digest = sft.sft_schedule(exs, s["tokens"], s["accum"], s["epochs"],
                                    sft.boxed_delim(exs, tok, s["boxed_delim_weight"], s.get("boxed_delim_scope")),
                                    seed=cfg["train"]["seeds"]["tr1"])
    data = _canon(plan)
    path = run_dir / "sft_plan.json"
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit("SFT_PLAN_MISMATCH: sft_plan.json differs from approved plan")
    else:
        _publish_atomic(path, data)
    return {"path": "sft_plan.json", "sha256": digest, "n_examples": len(exs), "bindings": bindings,
            "f0a_sha256": f0b.get("f0a_sha")}


def _config_draft(approved, req, sftref, h):
    from cmsi import devsel
    cfg = approved["cfg"]
    s = cfg["train"]["sft"]
    inp = req["inputs"]
    g = cfg["train"]["grpo"]
    f2 = {"path": str(h["f2_path"]), "sha256": h["shas"]["f2_sha256"]}
    m0r = {"path": str(h["m0_path"]), "sha256": h["shas"]["m0_decision_sha256"]}
    return {"attempt_id": req["attempt_id"], "prereg_commit": approved["prereg_commit"],
            "stage_a_sha256": approved["stage_a_sha256"], "drive_root": req["drive_root"],
            "base": dict(cfg["train"]["base"]), "tokenizer": dict(cfg["train"]["base"]),
            "manifest_sha256": cfg["data"]["manifest_sha256"],
            "f0a": {"path": inp["f0a"], "sha256": sftref.get("f0a_sha256")}, "f0b": inp["f0b"], "f2": f2,
            "dev_select": {"sampling": copy.deepcopy(devsel.registered_sampling(cfg))},
            "eval_sampling": {p: copy.deepcopy(devsel.registered_sampling(cfg))
                              for p in ("d7_post_sft", "d7_post_select", "dev_power", "confirm")},
            "judge_version": cfg["reward"]["judge_version"], "reward_version": cfg["reward"]["name"],
            "grpo": {"steps": g["steps"], "prompts": g["prompts"], "G": g["G"], "max_new": g["max_new"], "beta": g["beta"],
                     "training_seed": cfg["train"]["seeds"]["tr1"], "lora": copy.deepcopy(g["lora"])},
            "inputs": {"f0b": inp["f0b"], "f2": f2, "m0_decision": m0r, "f0a": inp["f0a"],
                       "tokenizer_dir": inp["tokenizer_dir"], "train_path": inp["train_path"], "drive_root": req["drive_root"],
                       "student_bank": _STUDENT_BANK},
            "sft": {"tokens": s["tokens"], "accum": s["accum"], "epochs": s["epochs"], "plan": {"path": sftref["path"], "sha256": sftref["sha256"]},
                    "checkpoint_every": s["checkpoint_every"], "d2_fixture": s["d2_fixture"],
                    "boxed_delim_weight": s["boxed_delim_weight"],
                    **({"boxed_delim_scope": dict(s["boxed_delim_scope"])} if "boxed_delim_scope" in s else {})},
            "student_bank": cfg["train"]["bank"]["student_bank"], "d7": cfg["d7"],
            **({"gate_arms": list(cfg["train"]["gate_arms"])} if "gate_arms" in cfg["train"] else {}),
            **({"boxed_gate": cfg["train"]["boxed_gate"]} if "boxed_gate" in cfg["train"] else {}),
            **({"kl_stop": cfg["train"]["kl_stop"]} if "kl_stop" in cfg["train"] else {}),
            **({key: cfg["train"][key] for key in ("alarm_policy", "select_rule") if key in cfg["train"]}),
            **({"device_rule": cfg["m0"]["device_rule"]} if "device_rule" in cfg["m0"] else {})}


_STUDENT_BANK = bank.STATES


def _grpo_training_options(config):
    from cmsi import grpo
    return grpo._training_options(config)


def _grpo_cli_context(run_dir):
    from types import SimpleNamespace
    from cmsi import grpo
    return grpo._cli_context(SimpleNamespace(run_dir=Path(run_dir), resume=False, pause_at=None))


def _verify_plan(run_dir, phase):
    if phase != "grpo":
        from cmsi import evalrun
        return evalrun._verify_plan(run_dir, phase)
    from cmsi import grpo, manifest
    config, cfg, decision = _grpo_cli_context(run_dir)
    ctx = grpo._context(cfg, "lora", config["base"], manifest.load(cfg["drive_root"]), decision)
    grpo._consume_plan(ctx, decision["cuda_total"])
    return {"path": _PLAN_PATH["grpo"], "sha256": _sha(grpo._plan_path(ctx).read_bytes())}


def _eval_completion(run_dir, phase):
    from cmsi import evalrun
    return evalrun._eval_completion(run_dir, phase)


def _eval_completion_certified(run_dir, phase, stage_b_sha):
    prev = os.environ.get("CMSI_STAGE_B_SHA256")
    os.environ["CMSI_STAGE_B_SHA256"] = stage_b_sha
    try:
        return _eval_completion(run_dir, phase)
    finally:
        if prev is None:
            os.environ.pop("CMSI_STAGE_B_SHA256", None)
        else:
            os.environ["CMSI_STAGE_B_SHA256"] = prev


def _aux_runs(run_dir, cfg, refs):
    from cmsi import mathif_eval
    return mathif_eval.aux_runs(run_dir, cfg, refs)


def _resolve_run(run_dir, value):
    p = Path(value)
    return p if p.is_absolute() else Path(run_dir) / p


def _check_f0a(run_dir, req, sftref):
    p = _resolve_run(run_dir, req["inputs"]["f0a"])
    if not p.is_file() or _sha(p.read_bytes()) != sftref.get("f0a_sha256"):
        raise SystemExit("F0_STALE: approved F0a file differs from the F0b F0a digest")


def _verify_student_bank(run_dir, config_sha):
    out = Path(run_dir) / _STUDENT_BANK
    complete = out.parent / "complete.json"
    if not out.is_file() or not complete.is_file():
        raise SystemExit("BANK_STALE: student_bank publication missing")
    bank.load_bank(out)
    rec = _strict_json(complete.read_bytes(), "student_bank.complete", "BANK_STALE")
    if type(rec.get("bindings")) is not dict or rec["bindings"].get("config_sha256") != config_sha:
        raise SystemExit("BANK_STALE: student_bank binding")
    done = Path(run_dir) / bank.SFT_DONE
    if not done.is_file() or rec["bindings"].get("sft_done_sha256") != _sha(done.read_bytes()):
        raise SystemExit("BANK_STALE: student_bank producer SFT binding")


def _check_req(approved, req):
    if approved.get("stage_a_sha256") != stage_a(approved["cfg"])[1]:
        _bad("PREREG", "stage_a_sha256", "mismatch")
    for k in ("attempt_dir", "f2_rel", "expected_r0", "run_dir", "drive_root", "blob_manifest", "attempt_id", "prereg_commit", "inputs"):
        if k not in req:
            _bad("R1_ARGS", k, "missing")
    if req["prereg_commit"] != approved["prereg_commit"]:
        _bad("R1_ARGS", "prereg_commit", "differs from approval")
    for k in ("attempt_dir", "run_dir"):
        if not Path(req[k]).is_absolute():
            _bad("R1_ARGS", k, "not absolute")
    if not Path(req["drive_root"]).is_absolute():
        _bad("R1_ARGS", "drive_root", "not absolute")


def _launch_segment(plan, names, label):
    seg = {**plan, "groups": [g for g in plan["groups"] if g["name"] in names]}
    status = launch.launch(seg)
    if status.get("stopped") is not None or not set(names) <= set(status.get("done", [])):
        return status, False
    return status, True


_PLAN_PATH = {"grpo": "dev_select/eval_plan.json"}


def _record_plan(run_dir, phase):
    run_dir = Path(run_dir)
    ref = _verify_plan(run_dir, phase)
    rel = _PLAN_PATH.get(phase, f"{phase}/eval_plan.json")
    if type(ref) is not dict or ref.get("path") != rel or _sha((run_dir / rel).read_bytes()) != ref.get("sha256"):
        raise SystemExit(f"DEV_PLAN_MISMATCH: {phase}: verified plan reference")
    rec_p = run_dir / "wP0_plans.json"
    rec = json.loads(rec_p.read_bytes()) if rec_p.exists() else {}
    if phase in rec:
        if rec[phase] != ref["sha256"] and rec[phase] not in (ref.get("ancestors") or []):
            raise SystemExit(f"DEV_PLAN_MISMATCH: {phase}: plan bytes changed")
    else:
        rec[phase] = ref["sha256"]
        _publish_atomic(rec_p, _canon(rec))
    return ref


def _prep(phase, run_dir):
    args = ["-m", "cmsi.grpo", "--run-dir", str(run_dir), "--prepare-plan"] if phase == "grpo" else \
        ["-m", "cmsi.evalrun", "--phase", phase, "--run-dir", str(run_dir), "--prepare-plan"]
    rc, err = _run(args)
    if rc != 0:
        raise SystemExit(f"EVAL_PREPARE: {phase}: rc={rc}: {err.strip()[-500:]}")
    return _record_plan(run_dir, phase)


def _names(plan, prefix):
    return [g["name"] for g in plan["groups"] if g["name"] == prefix or g["name"].startswith(prefix + "-")]


def _check_d7_registration(approved, reg):
    d7 = approved["cfg"]["d7"]
    diag = reg["diag"]
    canons = [c for c, _ in diag]
    ks = [k for _, k in diag]
    if (len(diag) != 500 or len(set(canons)) != 500 or any(type(c) is not str or not c or "|" in c or "\n" in c or "\r" in c for c in canons)
            or any(type(k) is not int or not 1 <= k <= 5 for k in ks) or any(ks.count(k) != 100 for k in range(1, 6))):
        raise SystemExit("D7_FAIL: registered diag population")
    for ph in ("post_sft", "post_select"):
        want = {(a, c, k, s) for c, k in diag for a in ("monitor", "donor") for s in (0, 1)}
        units = reg["units"][ph]
        if len(units) != 2000 or set(units) != want:
            raise SystemExit(f"D7_FAIL: {ph}: units differ from the registered population")
        ub = _d7_units_bytes(units, ph)
        if _sha(ub) != d7["timepoints"][ph]["units"]["sha256"]:
            raise SystemExit(f"D7_FAIL: {ph}: units ref")
        sel, sel_sha = _d7s_list(units, ph)
        if sel != reg["selection"][ph] or sel_sha != d7["timepoints"][ph]["selection"]["sha256"]:
            raise SystemExit(f"D7_FAIL: {ph}: selection list")
    raw = reg["mask"]
    try:
        mask = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise SystemExit("D7_FAIL: mask json")
    if (type(mask) is not list or len(mask) != 14 or any(type(r) is not list or len(r) != 10 or any(type(x) is not bool for x in r) for r in mask)
            or _sha(raw) != d7["mask"]["sha256"]):
        raise SystemExit("D7_FAIL: mask")


def _d7_units_bytes(units, phase):
    return "\n".join(sorted(f"{a}|{phase}|{c}|{k}|{s}" for a, c, k, s in units)).encode("utf-8")


_GATE_GROUP = {"post_sft": "G_d7a", "post_select": "G_post_d7"}


def _in_family(name, base):
    return type(name) is str and (name == base or name.startswith(base + "-"))


def _gate_d7(run_dir, approved, observed, phases, *, certify=False, before=(), final=None):
    cfg = approved["cfg"]["d7"]
    run_dir = Path(run_dir)
    rec_p = run_dir / "wP0_d7_refs.json"
    rec = json.loads(rec_p.read_bytes()) if rec_p.exists() else {}
    sp = run_dir / "launch_status.json"
    status = json.loads(sp.read_bytes()) if sp.is_file() else {"done": [], "stopped": None}
    stopped = status.get("stopped") or {}
    refs = {}
    for ph in phases:
        group = _GATE_GROUP[ph]
        if (run_dir / "d7" / f"fail_{ph}.json").exists():
            raise SystemExit(f"D7_GATE: {ph}: current gate failure recorded")
        if _in_family(stopped.get("group"), group):
            raise SystemExit(f"D7_GATE: {ph}: gate stopped")
        p = run_dir / "d7" / f"report_{ph}.json"
        if not p.is_file():
            raise SystemExit(f"D7_GATE: {ph}: missing")
        raw = p.read_bytes()
        rep = _strict_json(raw, f"d7.report_{ph}", "D7_GATE")
        detail = run_dir / "d7" / f"detail_{ph}.json"
        detail_raw = detail.read_bytes() if rep.get("pass") is False and detail.is_file() else None
        if rep.get("phase") != ph or not diag.report_accepted(rep, cfg.get("policy"), detail_raw):
            raise SystemExit(f"D7_GATE: {ph}: not a passed report or a registered negative report")
        if observed["mask_sha256"] != cfg["mask"]["sha256"]:
            raise SystemExit(f"D7_GATE: {ph}: mask")
        if observed["list_sha256"][ph] != cfg["timepoints"][ph]["selection"]["sha256"]:
            raise SystemExit(f"D7_GATE: {ph}: selection list")
        for k in ("attempt_id", "config_sha256", "mask_sha256", "student_bank_sha256"):
            if rep[k] != observed[k]:
                raise SystemExit(f"D7_GATE: {ph}: {k}")
        for k in ("checkpoints", "batch_plan_sha256", "ledger_sha256", "list_sha256"):
            if _canon(rep[k]) != _canon(observed[k][ph]):
                raise SystemExit(f"D7_GATE: {ph}: {k}")
        ref = {"path": f"d7/report_{ph}.json", "sha256": _sha(raw)}
        if ph in rec:
            if rec[ph] != ref:
                raise SystemExit(f"D7_GATE: {ph}: report differs from the first certified reference")
        elif not certify:
            raise SystemExit(f"D7_GATE: {ph}: no first certified reference")
        elif not ((final in status.get("done", []) and final not in set(before)) if final is not None
                  else {n for n in status.get("done", []) if _in_family(n, group)} - set(before)):
            raise SystemExit(f"D7_GATE: {ph}: gate not completed by this call")
        refs[ph] = ref
    new = {ph: r for ph, r in refs.items() if ph not in rec}
    if new:
        _publish_atomic(rec_p, _canon({**rec, **new}))
    return refs


def _run_r1(approved, req) -> dict:
    _check_req(approved, req)
    run_dir = Path(req["run_dir"])
    if "d7_registration" in req:
        _check_d7_registration(approved, req["d7_registration"])
    with _Lock(run_dir, req["attempt_id"]):
        h = _read_handoff(req["attempt_dir"], req["f2_rel"], req["expected_r0"])
        registered = approved["cfg"]["r0"].get("f2")
        if registered is not None and registered["sha256"] != h["shas"]["f2_sha256"]:
            _bad("R1_ARGS", "r0.f2", "differs from the registered F2")
        if req["inputs"]["f2"]["sha256"] != h["shas"]["f2_sha256"]:
            _bad("R1_ARGS", "inputs.f2", "differs from the verified R0 F2")
        if req["inputs"]["m0_decision"]["sha256"] != h["shas"]["m0_decision_sha256"]:
            _bad("R1_ARGS", "inputs.m0_decision", "differs from the verified R0 decision")
        decision = json.loads(h["m0_bytes"])
        sftref = _publish_sft_plan(run_dir, approved, req, h)
        _check_f0a(run_dir, req, sftref)
        draft = _config_draft(approved, req, sftref, h)
        _grpo_training_options(draft)
        plan = m0.launch_plan(h["m0_bytes"], "R1", run_dir, req["drive_root"], req["blob_manifest"], draft,
                              _argv_for("R1", run_dir, decision))
        config_sha = _publish_config(run_dir, plan["config"])
        _prepare_teacher(run_dir, sftref["bindings"], config_sha, approved, recover=req.get("recover", False))
        status, ok = _launch_segment(plan, _names(plan, "G_sft") + _names(plan, "G_bank"), "S1")
        if not ok:
            return status
        _verify_student_bank(run_dir, config_sha)
        _prep("d7_post_sft", run_dir)
        before = set(_read_status(run_dir)["done"])
        status, ok = _launch_segment(plan, _names(plan, "G_d7a"), "S2")
        if not ok:
            return status
        _gate_d7(run_dir, approved, req["d7_observed"](run_dir), ("post_sft",), certify=True, before=before,
                  final=_names(plan, "G_d7a")[-1])
        _prep("grpo", run_dir)
        status, ok = _launch_segment(plan, _names(plan, "G_grpo0") + _names(plan, "G_grpo10"), "S3")
        return status


def _g3_approved(drive_root, prereg_commit, *, mode):
    if type(prereg_commit) is not str or not re.fullmatch(r"[0-9a-f]{40}", prereg_commit):
        _bad("R1_ARGS", "prereg_commit", "format")
    if mode not in ("fresh_train", "pause_reached", "completed", "scientific_stop"):
        _bad("R1_ARGS", "mode", "unknown")
    if mode != "fresh_train":
        return None
    p = Path(drive_root) / "G3_APPROVED"
    if not p.is_file():
        raise SystemExit("G3_NOT_APPROVED")
    raw = p.read_bytes()
    if re.fullmatch(rb"[0-9a-f]{40}(\r?\n)?", raw) is None or raw[:40].decode() != prereg_commit:
        raise SystemExit("G3_NOT_APPROVED")
    return None


_OK = ("completed", "scientific_stop")


def _read_grpo_outcome(cfg, arm, launch_group):
    from cmsi import grpo
    return grpo.read_grpo_outcome(cfg, arm, launch_group=launch_group)


_POLICY_DEFAULTS = (("boxed_gate", "select"), ("select_rule", "v3"), ("alarm_policy", "stop"))


def _policy(config):
    got = {"boxed_gate": rules.boxed_gate(config), "select_rule": rules.select_rule(config), "alarm_policy": rules.alarm_policy(config)}
    return {key: got[key] for key, default in _POLICY_DEFAULTS if got[key] != default}


def _basis(config):
    return rules.boxed_gate(config) != "e0" or rules.select_rule(config) != "v3" or rules.alarm_policy(config) != "stop"


def _select_bind(run_dir, approved, groups, cfg_sha):
    run_dir = Path(run_dir)
    config, cfg, _ = _grpo_cli_context(run_dir)
    if cfg.get("config_sha256") != cfg_sha:
        raise SystemExit("CONFIG_MISMATCH: reader context differs from the certified config")
    select, gate = _basis(config), rules.gate_arms(config)
    boxed = {"e0": False, "select": True, "report": "report"}[rules.boxed_gate(config)]
    arms, basis, blocked = {}, {}, []
    for arm in rules.ARMS:
        out = _read_grpo_outcome(cfg, arm, groups[arm])
        st = out.get("status")
        if st == "io_failed":
            raise SystemExit("EXIT_PUBLISH_FAILED")
        if st == "failed":
            raise SystemExit(f"{out.get('stop_code') or 'GRPO_FAILED'}: {arm}: exit_code={out.get('exit_code')}")
        if st not in _OK:
            raise SystemExit(f"GRPO_INCOMPLETE: {arm}: {st}")
        if out.get("attempt_id") != config["attempt_id"] or out.get("config_sha256") != cfg_sha:
            raise SystemExit(f"DEV_PLAN_MISMATCH: {arm}: reader attempt or config")
        evals = out["evals"]
        step = out["step"]
        want = [c for c in rules.CANDS if c <= step]
        if sorted(evals) != want or any(type(k) is not int for k in evals) or (st == "completed" and want != list(rules.CANDS)):
            raise SystemExit(f"DEV_PLAN_MISMATCH: {arm}: scheduled evaluations")
        if not select:
            ck = rules.select_ckpt(evals)
        else:
            rows = rules.select_table(evals, boxed=boxed, rule=rules.select_rule(config))
            ck, status = rules.pick(rows), "eligible"
            if ck is None and arm in gate:
                status = "SELECT_BOXED"
                blocked.append(arm)
            elif ck is None:
                ck, status = rules.pick(rows, "quality"), "boxed_ineligible_exploratory"
            basis[arm] = {"candidates": rows, "ckpt": ck, "status": status}
            if rules.alarm_policy(config) == "report":
                basis[arm]["alarms"] = rules.alarm_events(evals)
            if ck is None:
                continue
        arms[arm] = {"ckpt": ck, "checkpoint_sha256": out["checkpoints"][ck]["checkpoint_sha256"], "evals_sha256": out["evals_sha256"]}
    rec = {"attempt_id": config["attempt_id"], "config_sha256": cfg_sha, "arms": arms}
    if select:
        _publish_post_select(run_dir, {"attempt_id": config["attempt_id"], "config_sha256": cfg_sha, "gate_arms": list(gate),
                                       "arms": basis, "post_select_sha256": None if blocked else _sha(_canon(rec)), **_policy(config)},
                             "select_boxed.json")
        if blocked:
            raise SystemExit(f"SELECT_BOXED: {','.join(blocked)}")
    return rec


def _publish_post_select(run_dir, rec, name="post_select.json"):
    data = _canon(rec)
    path = Path(run_dir) / name
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit(f"DEV_PLAN_MISMATCH: {name} changed")
    else:
        _publish_atomic(path, data)


def _read_status(run_dir):
    p = Path(run_dir) / "launch_status.json"
    return json.loads(p.read_bytes()) if p.is_file() else {"done": [], "stopped": None}


def _check_receipts(run_dir, phase, comp, post, cfg_raw):
    run_dir = Path(run_dir)
    config = json.loads(cfg_raw)
    cp = comp.get("plan")
    plan_ref = {k: cp.get(k) for k in ("path", "sha256")} if type(cp) is dict else cp
    _ref_ok(run_dir, plan_ref, f"{phase}.plan")
    plan = _strict_json((run_dir / comp["plan"]["path"]).read_bytes(), f"{phase}.plan", "PREREG")
    bundle = plan.get("batch_plan")
    bundle_sha = _sha(json.dumps(bundle, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    if plan.get("eval_plan_sha256") != bundle_sha:
        _bad("PREREG", f"{phase}.plan", "bundle sha256")
    if type(comp.get("ledgers")) is not dict or set(comp["ledgers"]) != set(rules.ARMS):
        _bad("PREREG", f"{phase}.ledgers", "arms")
    for arm in rules.ARMS:
        led = comp["ledgers"][arm]
        if type(led) is not dict or set(led) != {"ledger", "run_json"}:
            _bad("PREREG", f"{phase}.ledgers.{arm}", "keys")
        _ref_ok(run_dir, led["run_json"], f"{phase}.{arm}.run_json")
        rj = _strict_json((run_dir / led["run_json"]["path"]).read_bytes(), f"{phase}.{arm}.run_json", "PREREG")
        r = rj.get("eval_completion")
        sel = post["arms"][arm]
        if (rj.get("attempt_id") != config["attempt_id"] or rj.get("config_sha256") != _sha(cfg_raw) or type(r) is not dict
                or r.get("phase") != phase or r.get("arm") != arm or r.get("ckpt") != sel["ckpt"]
                or r.get("checkpoint_sha256") != sel["checkpoint_sha256"] or r.get("attempt_id") != config["attempt_id"]
                or r.get("config_sha256") != _sha(cfg_raw) or r.get("eval_plan_sha256") != plan_ref["sha256"]
                or r.get("ledger") != led["ledger"]):
            _bad("PREREG", f"{phase}.{arm}.eval_completion", "receipt differs from the supplied evidence")
    return plan_ref


def _dev_power_report(run_dir, approved, dp):
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")
    run_dir = Path(run_dir)
    cfg_raw = (run_dir / "config.json").read_bytes()
    config = json.loads(cfg_raw)
    post_raw = (run_dir / "post_select.json").read_bytes()
    comp = _eval_completion(run_dir, "dev_power")
    plan_ref = _check_receipts(run_dir, "dev_power", comp, json.loads(post_raw), cfg_raw)
    cfg = approved["cfg"]
    env = {"attempt_id": config["attempt_id"], "config_sha256": _sha(cfg_raw), "judge_version": cfg["reward"]["judge_version"],
           "reward_version": cfg["reward"]["name"], "numpy_version": cfg["o7"]["bs1"]["numpy_version"],
           "stage_a": dict(approved["stage_a_ref"]), "post_select": {"path": "post_select.json", "sha256": _sha(post_raw)},
           "plan": dict(plan_ref), "ledgers": copy.deepcopy(comp["ledgers"])}
    ret = dp["report"](str(run_dir), dp["m"], copy.deepcopy(env))
    p = run_dir / "dev_power" / "report.json"
    if not p.is_file():
        _bad("PREREG", "dev_power.report", "not published")
    raw = p.read_bytes()
    src = ret.get("sources") if type(ret) is dict else None
    if (type(ret) is not dict or _canon(ret) != raw or ret.get("attempt_id") != env["attempt_id"]
            or ret.get("config_sha256") != env["config_sha256"] or type(src) is not dict
            or src.get("stage_a") != env["stage_a"] or src.get("post_select") != env["post_select"] or src.get("plan") != env["plan"]
            or type(src.get("arms")) is not dict or set(src["arms"]) != set(rules.ARMS)
            or any({k: src["arms"][a].get(k) for k in ("ledger", "run_json")} != env["ledgers"][a] for a in rules.ARMS)):
        _bad("PREREG", "dev_power.report", "returned report differs from the published original or the approved inputs")
    return {"path": "dev_power/report.json", "sha256": _sha(raw)}


def _record_d6_groups(run_dir, config, cfg_sha, plan, names):
    groups = {arm: next(g["name"] for g in plan["groups"] if g["name"] in names and any(p["arm"] == arm for p in g["procs"]))
              for arm in rules.ARMS}
    rp = Path(run_dir) / "run.json"
    rec = _strict_json(rp.read_bytes(), "run.json", "PREREG") if rp.exists() else {}
    before = _canon(rec)
    for k, v in (("attempt_id", config["attempt_id"]), ("config_sha256", cfg_sha)):
        if k in rec and rec[k] != v:
            _bad("PREREG", f"run.json.{k}", "differs from the immutable config")
        rec[k] = v
    d6 = rec.setdefault("d6", {})
    if type(d6) is not dict:
        _bad("PREREG", "run.json.d6", "type")
    if "grpo_groups" in d6 and d6["grpo_groups"] != groups:
        _bad("PREREG", "run.json.d6.grpo_groups", "differs from the recorded launch groups")
    d6["grpo_groups"] = groups
    if _canon(rec) != before:
        _publish_atomic(rp, _canon(rec))


def _run_r2(approved, req) -> dict:
    run_dir = Path(req["run_dir"])
    raw = (run_dir / "config.json").read_bytes()
    config = json.loads(raw)
    with _Lock(run_dir, config.get("attempt_id")):
        if config.get("stage_a_sha256") != approved["stage_a_sha256"] or config.get("prereg_commit") != approved["prereg_commit"]:
            _bad("PREREG", "config", "not the approved config")
        cfg_sha = _sha(raw)
        st = _read_status(run_dir)
        mp = Path(config["inputs"]["m0_decision"]["path"])
        mraw = mp.read_bytes()
        if _sha(mraw) != config["inputs"]["m0_decision"]["sha256"]:
            _bad("R1_ARGS", "m0_decision", "sha")
        decision = json.loads(mraw)
        draft = {k: v for k, v in config.items() if k != "m0"}
        plan = m0.launch_plan(mraw, "R2", run_dir, req["drive_root"], req["blob_manifest"], draft, _argv_for("R2", run_dir, decision))
        if _canon(plan["config"]) != _canon(config):
            raise SystemExit("CONFIG_MISMATCH")
        r1_plan = m0.launch_plan(mraw, "R1", run_dir, req["drive_root"], req["blob_manifest"], draft, _argv_for("R1", run_dir, decision))
        r1_names = _names(r1_plan, "G_grpo0") + _names(r1_plan, "G_grpo10")
        if st.get("stopped") is not None or not r1_names or not set(r1_names) <= set(st.get("done", [])):
            _bad("R1_ARGS", "launch_status", "R1 not passed")
        names = _names(plan, "G_grpo40")
        fresh = not set(names) <= set(st.get("done", []))
        _g3_approved(req["drive_root"], approved["prereg_commit"], mode="fresh_train" if fresh else "completed")
        if fresh:
            status, ok = _launch_segment(plan, names, "R2")
            if not ok:
                return status
        groups = {arm: next(g["name"] for g in plan["groups"] if g["name"] in names and any(p["arm"] == arm for p in g["procs"]))
                  for arm in rules.ARMS}
        selection = _select_bind(run_dir, approved, groups, cfg_sha)
        _record_d6_groups(run_dir, config, cfg_sha, plan, names)
        _publish_post_select(run_dir, selection)
        mc = req.get("manuscript_commit")
        if mc is None:
            return {**_read_status(run_dir), "awaiting": "manuscript_frame"}
        if type(mc) is not str or not re.fullmatch(r"[0-9a-f]{40}", mc):
            _bad("R1_ARGS", "manuscript_commit", "format")
        mrec = {"post_select_sha256": _sha((run_dir / "post_select.json").read_bytes()), "manuscript_commit": mc}
        mp = run_dir / "wP0_manuscript.json"
        if mp.exists():
            if mp.read_bytes() != _canon(mrec):
                _bad("PREREG", "manuscript_commit", "differs from the recorded frame commit")
        else:
            _publish_atomic(mp, _canon(mrec))
        _prep("d7_post_select", run_dir)
        before = set(_read_status(run_dir)["done"])
        status, ok = _launch_segment(plan, _names(plan, "G_post_d7"), "post_d7")
        if not ok:
            return status
        _gate_d7(run_dir, approved, req["d7_observed"](run_dir), ("post_select",), certify=True, before=before,
                  final=_names(plan, "G_post_d7")[-1])
        if not w1._colab():
            raise SystemExit("CONFIRM_LOCAL")
        _prep("dev_power", run_dir)
        status, ok = _launch_segment(plan, _names(plan, "G_post_dp"), "post_dp")
        if not ok:
            return status
        return {**status, "dev_power_report": _dev_power_report(run_dir, approved, req["dev_power"])}


_SB_KEYS = {"attempt_id", "config_sha256", "stage_a", "post_select", "d7", "dev_power_report", "manuscript_commit",
            "approval_commit", "approved_utc", "user_approval"}


def _sb_keys(config):
    return _SB_KEYS | {"select_boxed"} if _basis(config) else _SB_KEYS


def _check_select_boxed(run_dir, ref, post_ref, config):
    if type(ref) is not dict or ref.get("path") != "select_boxed.json":
        _bad("PREREG", "select_boxed", "ref")
    _ref_ok(run_dir, ref, "select_boxed")
    basis = _strict_json((Path(run_dir) / ref["path"]).read_bytes(), "select_boxed", "PREREG")
    post = _strict_json((Path(run_dir) / post_ref["path"]).read_bytes(), "post_select", "PREREG")
    gate = rules.gate_arms(config)
    if ([basis.get(k) for k in ("attempt_id", "config_sha256", "post_select_sha256", "gate_arms")]
            != [post.get("attempt_id"), post.get("config_sha256"), post_ref["sha256"], list(gate)]
            or {k: basis[k] for k, _ in _POLICY_DEFAULTS if k in basis} != _policy(config)
            or type(basis.get("arms")) is not dict or set(basis["arms"]) != set(rules.ARMS)):
        _bad("PREREG", "select_boxed", "differs from the selection")
    for arm in rules.ARMS:
        a = basis["arms"][arm]
        try:
            ck = rules.pick(a["candidates"])
            want = (ck, "eligible") if ck is not None else (
                (rules.pick(a["candidates"], "quality"), "boxed_ineligible_exploratory") if arm not in gate else (None, "SELECT_BOXED"))
            same = (a["ckpt"], a["status"]) == want and want[0] == post["arms"][arm]["ckpt"]
        except (KeyError, TypeError, ValueError):
            same = False
        if not same:
            _bad("PREREG", f"select_boxed.{arm}", "differs from the selection")


def _ref_ok(run_dir, ref, name):
    if type(ref) is not dict or set(ref) != {"path", "sha256"}:
        _bad("PREREG", name, "ref")
    p = _under(run_dir, ref["path"], "PREREG", name)
    if not p.is_file() or _sha(p.read_bytes()) != ref["sha256"]:
        _bad("PREREG", name, "sha")


def _check_user_approval(run_dir, ev_or_sb, attempt_id):
    ua = _strict_json((Path(run_dir) / ev_or_sb["user_approval"]["path"]).read_bytes(), "user_approval", "PREREG")
    if ua.get("decision") != "proceed" or ua.get("dev_report_sha256") != ev_or_sb["dev_power_report"]["sha256"]:
        _bad("PREREG", "user_approval", "not a proceed decision for this report")
    if ua.get("attempt_id") != attempt_id:
        _bad("PREREG", "user_approval.attempt_id", "other attempt")
    if type(ua.get("utc")) is not str or not TIME.fullmatch(ua["utc"]) or ua["utc"] > ev_or_sb["approved_utc"]:
        _bad("PREREG", "user_approval.utc", "missing or after the stage B approval")


def _stage_b_record(run_dir, approved, ev, observed):
    run_dir = Path(run_dir)
    cfg_raw = (run_dir / "config.json").read_bytes()
    config = json.loads(cfg_raw)
    with _Lock(run_dir, config.get("attempt_id"), "stage_b"):
        if set(ev) != _sb_keys(config) - {"stage_a", "attempt_id", "config_sha256"}:
            _bad("PREREG", "stage_b", "keys")
        for k in ("manuscript_commit", "approval_commit"):
            if type(ev[k]) is not str or not re.fullmatch(r"[0-9a-f]{40}", ev[k]):
                _bad("PREREG", k, "format")
        if type(ev["approved_utc"]) is not str or not TIME.fullmatch(ev["approved_utc"]):
            _bad("PREREG", "approved_utc", "format")
        for k in ("post_select", "dev_power_report", "user_approval"):
            _ref_ok(run_dir, ev[k], k)
        if "select_boxed" in ev:
            _check_select_boxed(run_dir, ev["select_boxed"], ev["post_select"], config)
        if type(ev["d7"]) is not dict or set(ev["d7"]) != {"post_sft", "post_select"}:
            _bad("PREREG", "d7", "keys")
        for ph, ref in ev["d7"].items():
            _ref_ok(run_dir, ref, f"d7.{ph}")
        if _gate_d7(run_dir, approved, observed, ("post_sft", "post_select")) != ev["d7"]:
            raise SystemExit("D7_GATE: stage B d7 references differ from the first certified references")
        mp = run_dir / "wP0_manuscript.json"
        if not mp.is_file() or _strict_json(mp.read_bytes(), "manuscript", "PREREG").get("manuscript_commit") != ev["manuscript_commit"]:
            _bad("PREREG", "manuscript_commit", "not the frame commit recorded before the follow-up evaluations")
        _check_user_approval(run_dir, ev, config["attempt_id"])
        if _sha(_git_show(ev["approval_commit"], ev["user_approval"]["path"])) != ev["user_approval"]["sha256"]:
            _bad("PREREG", "approval_commit", "user approval differs at the approval commit")
        rec = {"attempt_id": config["attempt_id"], "config_sha256": _sha(cfg_raw), "stage_a": dict(approved["stage_a_ref"]), **ev}
        data = _canon(rec)
        path = run_dir / "stage_b.json"
        if path.exists():
            if path.read_bytes() != data:
                _bad("PREREG", "stage_b.json", "differs")
        else:
            _publish_atomic(path, data)
        return {"path": "stage_b.json", "sha256": _sha(data)}


def _selection_file_sha(run_dir, arm, ckpt):
    d = Path(run_dir) / arm / f"ckpt-{ckpt}"
    names = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())
    files = [{"path": n, "sha256": _sha((d / n).read_bytes())} for n in names]
    return _sha(json.dumps(files, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def _certified_stage_b(run_dir, approved, stage_b_ref, observed):
    run_dir = Path(run_dir)
    raw = (run_dir / "stage_b.json").read_bytes()
    if type(stage_b_ref) is not dict or stage_b_ref.get("path") != "stage_b.json" or _sha(raw) != stage_b_ref.get("sha256"):
        _bad("PREREG", "stage_b.json", "sha")
    sb = _strict_json(raw, "stage_b", "PREREG")
    cfg_raw = (run_dir / "config.json").read_bytes()
    config = json.loads(cfg_raw)
    if set(sb) != _sb_keys(config):
        _bad("PREREG", "stage_b", "keys")
    if sb["attempt_id"] != config["attempt_id"] or sb["config_sha256"] != _sha(cfg_raw):
        _bad("PREREG", "stage_b", "attempt/config")
    if config.get("stage_a_sha256") != approved["stage_a_sha256"] or config.get("prereg_commit") != approved["prereg_commit"]:
        _bad("PREREG", "config", "not the approved config")
    if sb["stage_a"] != approved["stage_a_ref"]:
        _bad("PREREG", "stage_b.stage_a", "differs from the approved gate record")
    for k in ("post_select", "dev_power_report", "user_approval"):
        _ref_ok(run_dir, sb[k], k)
    _check_user_approval(run_dir, sb, config["attempt_id"])
    if _sha(_git_show(sb["approval_commit"], sb["user_approval"]["path"])) != sb["user_approval"]["sha256"]:
        _bad("PREREG", "approval_commit", "user approval differs at the approval commit")
    post = _strict_json((run_dir / sb["post_select"]["path"]).read_bytes(), "post_select", "PREREG")
    if post.get("attempt_id") != config["attempt_id"] or post.get("config_sha256") != sb["config_sha256"]:
        _bad("PREREG", "post_select", "attempt/config")
    if "select_boxed" in sb:
        _check_select_boxed(run_dir, sb["select_boxed"], sb["post_select"], config)
    if _gate_d7(run_dir, approved, observed, ("post_sft", "post_select")) != sb["d7"]:
        raise SystemExit("D7_GATE: stage_b d7 refs")
    return sb, post, config, cfg_raw


def _enter_conf(approved, req):
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")
    run_dir = Path(req["run_dir"])
    with _Lock(run_dir, json.loads((run_dir / "config.json").read_bytes()).get("attempt_id"), "r3"):
        sb, post, config, _ = _certified_stage_b(run_dir, approved, req["stage_b_ref"], req["d7_observed"](run_dir))
        for arm in rules.ARMS:
            sel = post["arms"][arm]
            if _selection_file_sha(run_dir, arm, sel["ckpt"]) != sel["checkpoint_sha256"]:
                _bad("PREREG", f"post_select.{arm}", "selected checkpoint files differ")
        req["guard"]()
        decision_raw = Path(config["inputs"]["m0_decision"]["path"]).read_bytes()
        os.environ["CMSI_STAGE_B_SHA256"] = req["stage_b_ref"]["sha256"]
        _prep("confirm", run_dir)
        plan = m0.launch_plan(decision_raw, "R3", run_dir, req["drive_root"], req["blob_manifest"],
                              {k: v for k, v in config.items() if k != "m0"}, _argv_for("R3", run_dir, json.loads(decision_raw)))
        status, ok = _launch_segment(plan, _names(plan, "G_conf"), "conf")
        return {**status, "conf_groups": _names(plan, "G_conf")}


def _o7_envelope(approved, env_actual, req):
    run_dir = Path(req["run_dir"])
    cfg = approved["cfg"]
    fix = _check_env(cfg, env_actual, req.get("o7_correction"))
    sb, post, config, cfg_raw = _certified_stage_b(run_dir, approved, req["stage_b_ref"], req["d7_observed"](run_dir))
    decision_raw = Path(config["inputs"]["m0_decision"]["path"]).read_bytes()
    if _sha(decision_raw) != config["inputs"]["m0_decision"]["sha256"]:
        _bad("PREREG", "m0_decision", "sha")
    plan = m0.launch_plan(decision_raw, "R3", run_dir, req["drive_root"], req["blob_manifest"],
                          {k: v for k, v in config.items() if k != "m0"}, _argv_for("R3", run_dir, json.loads(decision_raw)))
    names = _names(plan, "G_conf")
    st = _read_status(run_dir)
    if not names or st.get("stopped") is not None or not set(names) <= set(st.get("done", [])):
        _bad("PREREG", "evidence", "G_conf not completed")
    _ref_ok(run_dir, cfg["d7"]["mask"], "d7.mask")
    comp = _eval_completion_certified(run_dir, "confirm", req["stage_b_ref"]["sha256"])
    plan_ref = _check_receipts(run_dir, "confirm", comp, post, cfg_raw)
    b = cfg["o7"]["bs1"]
    return {"attempt_id": config["attempt_id"], "config_sha256": _sha(cfg_raw),
            "judge_version": cfg["reward"]["judge_version"], "reward_version": cfg["reward"]["name"],
            "numpy_version": b["numpy_version"], "bs1_version": b["impl_id"],
            "stage_a": dict(approved["stage_a_ref"]), "stage_b": dict(req["stage_b_ref"]), "selection": dict(sb["post_select"]),
            "d7": {"mask": dict(cfg["d7"]["mask"]), **copy.deepcopy(sb["d7"])}, "plan": dict(plan_ref),
            "ledgers": copy.deepcopy(comp["ledgers"]), "env": copy.deepcopy(b["env"]), "bs1_contract": copy.deepcopy(b["bs1_contract"]),
            **({"o7_correction": fix} if fix else {})}


def _run_o7(approved, env_actual, req, analyze, m):
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")
    run_dir = Path(req["run_dir"])
    with _Lock(run_dir, json.loads((run_dir / "config.json").read_bytes()).get("attempt_id"), "o7"):
        envelope = _o7_envelope(approved, env_actual, req)
        return analyze(req["run_dir"], m, envelope)


def _o7_result_ok(run_dir, ref, code, o7):
    run_dir = Path(run_dir)
    if type(ref) is not dict or set(ref) != {"path", "sha256"} or type(ref["path"]) is not str:
        _bad(code, "o7_result", "ref")
    if ref["path"] != "confirm/result.json":
        _bad(code, "o7_result", "not the final comparison result role")
    p = _under(run_dir, ref["path"], code, "o7_result")
    if not p.is_file() or _sha(p.read_bytes()) != ref["sha256"]:
        _bad(code, "o7_result", "sha")
    res = _strict_json(p.read_bytes(), "o7_result", code)
    from cmsi import final
    if not final.sequence_matches(res, tuple(o7["comparisons"]), tuple(o7.get("explore", ()))):
        _bad(code, "o7_result", "final comparison incomplete or not the registered verdicts")
    cfg_raw = (run_dir / "config.json").read_bytes()
    if res.get("attempt_id") != json.loads(cfg_raw).get("attempt_id") or res.get("config_sha256") != _sha(cfg_raw):
        _bad(code, "o7_result", "other attempt or config")


def _run_audit(approved, env_actual, audit_actual, req, analyze_audit, m):
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")
    run_dir = Path(req["run_dir"])
    with _Lock(run_dir, json.loads((run_dir / "config.json").read_bytes()).get("attempt_id"), "audit"):
        _check_audit_env(approved["cfg"], audit_actual)
        envelope = _o7_envelope(approved, env_actual, req)
        _o7_result_ok(run_dir, req.get("o7_result"), "PREREG", approved["cfg"]["o7"])
        _ref_ok(run_dir, req.get("ws1_prompts"), "ws1_prompts")
        return analyze_audit(req["run_dir"], m, {**envelope, "o7_result": dict(req["o7_result"]), "ws1_prompts": dict(req["ws1_prompts"]),
                                                 "audit_env": dict(audit_actual)})


def _d7s_digest(arm, phase, canon, k, sample):
    return hashlib.sha256(f"20261128|D7S-v1|{arm}|{phase}|{canon}|{k}|{sample}".encode("utf-8")).digest()


def _d7s_list(units, phase):
    if phase not in ("post_sft", "post_select"):
        raise SystemExit("D7_FAIL: phase")
    units = list(units)
    seen = set()
    for u in units:
        if (type(u) is not tuple or len(u) != 4 or u[0] not in ("monitor", "donor") or type(u[1]) is not str
                or not u[1] or "|" in u[1] or "\n" in u[1] or "\r" in u[1]
                or type(u[2]) is not int or not 1 <= u[2] <= 5 or type(u[3]) is not int or u[3] not in (0, 1)):
            raise SystemExit("D7_FAIL: units")
        seen.add(u)
    if len(units) != 2000 or len(seen) != 2000:
        raise SystemExit("D7_FAIL: units")
    top = sorted(units, key=lambda u: (_d7s_digest(u[0], phase, u[1], u[2], u[3]), u[0], u[1], u[2], u[3]))[:20]
    data = "\n".join(f"{u[0]}|{phase}|{u[1]}|{u[2]}|{u[3]}" for u in top).encode("utf-8")
    return data, _sha(data)


def _check_d7s(units, phase, registered):
    if _d7s_list(units, phase)[0] != registered:
        raise SystemExit("D7_FAIL: list differs")


def _check_aux(cfg, actual, selection):
    stage_a(cfg)
    a = cfg["aux"]
    items = actual["items"]
    if len(items) != a["n_items"]:
        _bad("PREREG_ENV", "aux.n_items", "count")
    if len(set(items)) != len(items):
        _bad("PREREG_ENV", "aux.items", "duplicate")
    if _sha("\n".join(items).encode("utf-8")) != a["item_keys_sha256"] or actual["item_keys_sha256"] != a["item_keys_sha256"]:
        _bad("PREREG_ENV", "aux.item_keys_sha256", "order or content")
    if actual["hf_revision"] != a["hf_revision"]:
        _bad("PREREG_ENV", "aux.hf_revision", "mismatch")
    if len(actual["files"]) != 15:
        _bad("PREREG_ENV", "aux.files", "count")
    for want, got in zip(a["files"], actual["files"]):
        if want != got:
            _bad("PREREG_ENV", f"aux.files.{want['name']}", "sha")
    for k in ("files_sha256", "tsv_sha256", "combo_sha256", "renderer_commit"):
        if actual[k] != a[k]:
            _bad("PREREG_ENV", f"aux.{k}", "mismatch")
    held, info = [], {}
    for arm in ("monitor", "donor", "lora", "text"):
        run = actual["runs"].get(arm)
        ok = (type(run) is dict and actual["arms"].get(arm) == a["arms"][arm]
              and type(selection.get(arm)) is str and re.fullmatch(r"[0-9a-f]{64}", selection[arm]) is not None
              and run.get("ckpt_sha256") == selection.get(arm) and run.get("attempt_id") == actual["attempt_id"]
              and run.get("items") == items and run.get("seed_ok") is True and run.get("scored") is True
              and run.get("template") == a["template"] and run.get("stop") == a["stop"] and run.get("an2") == a["an2"])
        if ok:
            info[arm] = {"denominator": a["n_items"], "an2_timeouts": run.get("an2_timeouts")}
        else:
            held.append(arm)
    pairs = [] if not held else (list(a["pairs"]) if "monitor" in held else [f"monitor-{x}" for x in held])
    reuse = actual["base"]["contract"] == a["base"]["contract"] and actual["base"].get("reuse") is not None
    return {"contract": {"pairs": copy.deepcopy(a["pairs"]), "bootstrap": copy.deepcopy(a["bootstrap"]),
                         "generation": copy.deepcopy(a["generation"])},
            "held_arms": held, "held_comparisons": [p for p in a["pairs"] if p in pairs], "scores": info,
            "base": {"in_pair_comparison": False, "reuse_allowed": reuse}}


def _start_aux(approved, run_dir, result_ref, start):
    _o7_result_ok(run_dir, result_ref, "R1_ARGS", approved["cfg"]["o7"])
    return start()


def _aux_selection(approved, run_dir, stage_b_ref, text_ref):
    run_dir = Path(run_dir)
    cfg = approved["cfg"]
    raw = (run_dir / "stage_b.json").read_bytes()
    if type(stage_b_ref) is not dict or stage_b_ref.get("path") != "stage_b.json" or _sha(raw) != stage_b_ref.get("sha256"):
        _bad("PREREG", "stage_b.json", "sha")
    sb = _strict_json(raw, "stage_b", "PREREG")
    _ref_ok(run_dir, sb.get("post_select"), "post_select")
    post = _strict_json((run_dir / sb["post_select"]["path"]).read_bytes(), "post_select", "PREREG")
    cfg_raw = (run_dir / "config.json").read_bytes()
    attempt = json.loads(cfg_raw)["attempt_id"]
    if post.get("attempt_id") != attempt or post.get("config_sha256") != _sha(cfg_raw) or sb.get("config_sha256") != _sha(cfg_raw):
        _bad("PREREG", "post_select", "attempt/config")
    sel = {arm: post["arms"][arm]["checkpoint_sha256"] for arm in rules.ARMS}
    if type(text_ref) is dict and set(text_ref) == {"path", "sha256"} and type(text_ref["path"]) is str:
        p = run_dir / text_ref["path"]
        if (not Path(text_ref["path"]).is_absolute() and ".." not in Path(text_ref["path"]).parts and p.is_file()
                and _sha(p.read_bytes()) == text_ref["sha256"]):
            rec = json.loads(p.read_bytes())
            if (type(rec) is dict and rec.get("attempt_id") == attempt and rec.get("config_sha256") == _sha(cfg_raw)
                    and rec.get("stage_b") == stage_b_ref and rec.get("arm") == "text" and rec.get("run_id") == cfg["aux"]["arms"]["text"]
                    and rec.get("rule") == cfg["aux"]["text_selection_rule"]
                    and type(rec.get("checkpoint_sha256")) is str and re.fullmatch(r"[0-9a-f]{64}", rec["checkpoint_sha256"])):
                sel["text"] = rec["checkpoint_sha256"]
    return sel


def _aux_report(approved, req):
    run_dir = Path(req["run_dir"])
    _o7_result_ok(run_dir, req.get("o7_result"), "R1_ARGS", approved["cfg"]["o7"])
    sel = _aux_selection(approved, run_dir, req.get("stage_b_ref"), req.get("text_selection_ref"))
    actual = copy.deepcopy(_aux_runs(run_dir, approved["cfg"], {"stage_a": approved["stage_a_ref"], "stage_a_sha256": approved["stage_a_sha256"],
                                                                   "stage_b": req.get("stage_b_ref")}))
    reuse = actual.get("base", {}).get("reuse")
    if reuse is not None:
        out = reuse.get("output") if type(reuse) is dict else None
        ok = (type(out) is dict and set(out) == {"path", "sha256"} and type(out["path"]) is str
              and not Path(out["path"]).is_absolute() and ".." not in Path(out["path"]).parts
              and (run_dir / out["path"]).is_file() and _sha((run_dir / out["path"]).read_bytes()) == out["sha256"])
        if not ok:
            actual["base"]["reuse"] = None
    return _check_aux(approved["cfg"], actual, sel)


def _d6_handoff(approved, plan_sha256, f2_ref, sft_records, grpo_records):
    stage_a(approved["cfg"])
    for arm in rules.ARMS:
        r = sft_records.get(arm)
        if type(r) is not dict:
            _bad("PREREG", f"d6.{arm}", "missing")
        if r.get("sft_cfg_sha256") != plan_sha256:
            _bad("PREREG", "d6.sft_cfg_sha256", arm)
        if r.get("export") != f"{arm}/sft/final":
            _bad("PREREG", "d6.export", arm)
        if type(r.get("export_files_sha256")) is not str or not re.fullmatch(r"[0-9a-f]{64}", r["export_files_sha256"]):
            _bad("PREREG", f"d6.{arm}.export_files_sha256", "missing")
        for k in ("n_sft_updates", "planned_updates", "wall_shared", "n_train_tokens"):
            if r.get(k) is None:
                _bad("PREREG", f"d6.{arm}.{k}", "missing")
        g = grpo_records.get(arm)
        if type(g) is not dict or not g:
            _bad("PREREG", f"d6.{arm}.grpo", "missing")
        if g.get("kl_reference") != r["export"]:
            _bad("PREREG", f"d6.{arm}.kl_reference", "not the own SFT export")
        for k in ("step", "n_rollout", "n_gen_tokens_roll"):
            if g.get(k) is None:
                _bad("PREREG", f"d6.{arm}.grpo.{k}", "missing")
    return {"grpo_candidates": [dict(x) for x in f2_ref["pos_rows"]], "plan_sha256": plan_sha256,
            "sft_cfg_sha256": plan_sha256,
            "arms": {arm: {"export": sft_records[arm]["export"], "export_files_sha256": sft_records[arm]["export_files_sha256"],
                           "sft_actual": {k: sft_records[arm][k] for k in ("n_sft_updates", "planned_updates", "wall_shared", "n_train_tokens")},
                           "grpo_actual": copy.deepcopy(grpo_records[arm])} for arm in rules.ARMS},
            "common": {"max_new": approved["cfg"]["train"]["grpo"]["max_new"], "tr1": approved["cfg"]["train"]["seeds"]["tr1"]}}
