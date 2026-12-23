"""Generation on the evaluation and planning splits, with restart."""
from contextlib import contextmanager
from datetime import datetime
from time import time_ns
from io import BytesIO
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch

from cmsi import bank, batchplan, boot, devsel, diag, fz, gsm8k, inject, m0, manifest, rules, runio, seed, specgen, statesrc, w1

_PHASES = {
    "d7_post_sft": dict(qa="d7", split="diag", tp="post_sft", arms=("monitor", "donor"), G=2, key="d7", counts={k: 100 for k in range(1, 6)}),
    "d7_post_select": dict(qa="d7", split="diag", tp="post_select", arms=("monitor", "donor"), G=2, key="d7", counts={k: 100 for k in range(1, 6)}),
    "dev_power": dict(qa="dev_power", split="dev_power", tp=None, arms=rules.ARMS, G=8, key="dev_power", counts={k: 40 for k in range(1, 6)}),
    "confirm": dict(qa="confirm", split="confirm", tp=None, arms=rules.ARMS, G=4, key="confirm", counts={1: 652, 2: 652, 3: 652, 4: 652, 5: 651}),
}
_PROTECTED = ("dev_power", "confirm")
_KW = ("model", "mods", "src_factory", "m", "plan")
_FORMAT = devsel._FORMAT_ERRORS
_PLAN_FIELDS = devsel._PLAN_FIELDS


def _jb(value, *, sort_keys=True):
    return devsel._json_bytes(value, sort_keys=sort_keys)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _spec(phase):
    if phase == "L":
        return {"tp": None}
    return _PHASES[phase]


def _check_request(phase, arm, ckpt, units, kw):
    if type(phase) is not str:
        raise TypeError("phase")
    if phase not in _PHASES:
        raise ValueError("phase")
    spec = _PHASES[phase]
    if type(arm) is not str:
        raise TypeError("arm")
    if arm not in spec["arms"]:
        raise ValueError("arm")
    if type(ckpt) is not int:
        raise TypeError("ckpt")
    if ckpt < 0 or (phase == "d7_post_sft" and ckpt != 0):
        raise ValueError("ckpt")
    if not isinstance(units, list):
        raise TypeError("units")
    if set(kw) - set(_KW):
        raise TypeError("unexpected kw")
    if not isinstance(kw.get("plan"), dict):
        raise TypeError("plan")
    for unit in units:
        if type(unit) is not tuple or len(unit) != 5:
            raise TypeError("unit")
        unit_arm, second, canon, k, sample = unit
        if (type(unit_arm) is not str or type(second) is not (str if spec["tp"] else int)
                or type(canon) is not str or type(k) is not int or type(sample) is not int):
            raise TypeError("unit fields")
        if not canon or canon.endswith("-k0") or not 1 <= k <= 5 or not 0 <= sample < spec["G"]:
            raise ValueError("unit range")


def _require_colab(phase):
    if phase in _PROTECTED and not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")


def _population(phase, m):
    spec = _spec(phase)
    layers_src = m.k_confirm if phase == "confirm" else m.k
    canons = sorted(c for c, s in m.split.items() if s == spec["split"])
    layers = {c: layers_src.get(c) for c in canons}
    from collections import Counter
    if (len(set(canons)) != len(canons) or any(type(c) is not str or c.endswith("-k0") for c in canons)
            or any(type(k) is not int for k in layers.values())
            or Counter(layers.values()) != spec["counts"]):
        raise SystemExit("EVAL_PLAN_MISMATCH")
    return canons, layers


def _unit_seed(phase, canon, k, sample):
    spec = _spec(phase)
    if spec["tp"]:
        return seed.H(seed.SEED1[spec["key"]], spec["tp"], canon, sample)
    return seed.H(seed.SEED1[spec["key"]], phase, canon, k, sample)


def _expected_units(phase, arm, ckpt, m):
    spec = _spec(phase)
    canons, layers = _population(phase, m)
    second = spec["tp"] or ckpt
    return [(arm, second, c, layers[c], s) for c in canons for s in range(spec["G"])], layers


def _ledger_path(run_dir, phase, arm, ckpt):
    spec = _spec(phase)
    if spec["tp"]:
        return Path(run_dir) / "d7" / arm / f"{spec['tp']}.jsonl"
    return Path(run_dir) / phase / arm / f"ckpt-{ckpt}.jsonl"


def _current_d7_failure(root):
    d7 = Path(root) / "d7"
    for point in ("post_sft", "post_select"):
        path = d7 / f"fail_{point}.json"
        if path.exists() or path.is_symlink():
            raise SystemExit("D7_GATE")
    status = Path(root) / "launch_status.json"
    if status.exists():
        stopped = json.loads(status.read_bytes())["stopped"]
        if stopped and stopped.get("gate") in {
            "cmsi.evalrun:gate_d7_post_sft", "cmsi.evalrun:gate_d7_post_select",
        }:
            raise SystemExit("D7_GATE")


def _gate_confirm(plan):
    try:
        root = plan["root"]
        expected = os.environ.get("CMSI_STAGE_B_SHA256")
        if expected is None or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise SystemExit("D7_GATE")
        b = json.loads(_ref_bytes(root, {"path": "stage_b.json", "sha256": expected}, "D7_GATE"))
        if any(b[key] != plan[key] for key in ("attempt_id", "config_sha256")):
            raise ValueError("stage B")
        if "config_body" in plan:
            stage_a = json.loads(_ref_bytes(root, b["stage_a"], "D7_GATE"))
            if any(stage_a[key] != plan["config_body"][key] for key in ("stage_a_sha256", "prereg_commit")):
                raise ValueError("stage A")
            plan["post_select"] = b["post_select"]
            plan["_stage_b_record"] = b
        elif any(b[key] != plan[key] for key in ("stage_a", "post_select")):
            raise ValueError("stage B references")
        user = json.loads(_ref_bytes(root, b["user_approval"], "D7_GATE"))
        _ref_bytes(root, b["dev_power_report"], "D7_GATE")
        datetime.strptime(user["utc"], "%Y-%m-%dT%H:%M:%SZ")
        if user["decision"] != "proceed" or user["dev_report_sha256"] != b["dev_power_report"]["sha256"]:
            raise ValueError("proceed")
        if "config_body" in plan and (user["attempt_id"] != plan["attempt_id"]
                or datetime.strptime(user["utc"], "%Y-%m-%dT%H:%M:%SZ")
                > datetime.strptime(b["approved_utc"], "%Y-%m-%dT%H:%M:%SZ")):
            raise ValueError("user approval binding")
        _current_d7_failure(root)
        reports = _read_d7_reports(plan)
        masks = set()
        for tp in ("post_sft", "post_select"):
            report = json.loads(_ref_bytes(root, b["d7"][tp], "D7_GATE"))
            ev = reports[tp]
            if (report["phase"] != tp or ev["ref"] != b["d7"][tp]
                    or report != {key: value for key, value in ev.items() if key != "ref"}
                    or any(report[key] != plan[key] for key in ("attempt_id", "config_sha256"))):
                raise ValueError("current D7 evidence")
            masks.add(report["mask_sha256"])
        if len(masks) != 1:
            raise ValueError("mask")
    except (*_FORMAT, OSError) as exc:
        raise SystemExit("D7_GATE") from exc
    return b


def _ref_bytes(root, ref, code):
    try:
        base = Path(root).resolve()
        relative = Path(ref["path"])
        path = (base / relative).resolve()
        if relative.is_absolute() or relative.drive or base not in path.parents:
            raise ValueError("outside the approved root")
        raw = path.read_bytes()
        if _sha(raw) != ref["sha256"]:
            raise ValueError("sha256")
        return raw
    except (*_FORMAT, OSError) as exc:
        raise SystemExit(code) from exc


def _check_evidence(phase, arm, ckpt, plan, selected=None):
    code = "EVAL_PLAN_MISMATCH"
    ev = _read_checkpoint_evidence(phase, arm, ckpt, plan)
    try:
        if (any(ev[key] != plan[key] for key in ("attempt_id", "config_sha256")) or ev["arm"] != arm
                or type(ev["ckpt"]) is not int or ev["ckpt"] != ckpt
                or ("checkpoint_sha256" in plan.get("binding", {})
                    and ev["checkpoint_sha256"] != plan["binding"]["checkpoint_sha256"])):
            raise ValueError("checkpoint")
        if phase != "d7_post_sft":
            sel = selected if selected is not None else json.loads(_ref_bytes(plan["root"], plan["post_select"], code))
            item = sel["arms"][arm]
            if (any(sel[key] != plan[key] for key in ("attempt_id", "config_sha256"))
                    or type(item["ckpt"]) is not int or item["ckpt"] != ckpt
                    or any(item[key] != ev[key] for key in ("checkpoint_sha256", "evals_sha256"))):
                raise ValueError("selection")
    except _FORMAT as exc:
        raise SystemExit(code) from exc
    return ev


def _config(plan):
    code = "EVAL_PLAN_MISMATCH"
    try:
        raw = _ref_bytes(plan["root"], plan["config"], code)
        body = json.loads(raw)
        if (_sha(raw) != plan["config_sha256"] or body["attempt_id"] != plan["attempt_id"]
                or body["d7"] != plan["d7"]):
            raise ValueError("approved config")
    except _FORMAT as exc:
        raise SystemExit(code) from exc
    return body, _sha(raw)


def _d7_registration(phase, m, plan, *, selection=True):
    code = "EVAL_PLAN_MISMATCH"
    cfg, config_sha = _config(plan)
    d7 = cfg["d7"]
    try:
        if d7["selection_version"] != "D7S-v1":
            raise ValueError("selection version")
        mask = json.loads(_ref_bytes(plan["root"], d7["mask"], code))
        if len(mask) != 14 or any(len(row) != 10 or any(type(cell) is not bool for cell in row) for row in mask):
            raise ValueError("mask")
        for point in ("post_sft", "post_select"):
            refs = d7["timepoints"][point]
            for name in ("units", "selection"):
                if set(refs[name]) != {"path", "sha256"}:
                    raise ValueError("ref")
        tp = _spec(phase)["tp"]
        refs = d7["timepoints"][tp]
        units = sorted(u for arm in ("monitor", "donor") for u in _expected_units(phase, arm, 0, m)[0])
        encoded = "\n".join(sorted("|".join(map(str, unit)) for unit in units)).encode()  # producer line order (prereg_bind._d7_units_bytes)
        if _ref_bytes(plan["root"], refs["units"], code) != encoded:
            raise ValueError("units")
        if selection:
            _validate_selection(plan, refs["selection"])
    except (_FORMAT + (UnicodeError,)) as exc:
        raise SystemExit(code) from exc
    return d7, units, config_sha


def _validate_selection(plan, ref):
    raw = _ref_bytes(plan["root"], ref, "EVAL_PLAN_MISMATCH")
    lines = raw.decode("utf-8").split("\n")
    if len(lines) != 20 or len(set(lines)) != 20 or any(len(line.split("|")) != 5 for line in lines):
        raise SystemExit("EVAL_PLAN_MISMATCH")


def _prepare_rows(phase, arm, m, plan, canons, layers):
    spec = _spec(phase)
    f0b = plan["f0b"]
    qa = gsm8k.qa(canons, spec["qa"], m, plan["gsm8k_path"])
    prepared = {}
    for canon in canons:
        question, answer = qa[canon]
        reg = plan["specs"][canon]
        row = {**reg, "question": question}
        cert = w1.prepare_self_row(row, spec["qa"], arm, f0b, plan["tab"], plan["tok"])
        if cert["k"] != layers[canon]:
            raise SystemExit("EVAL_PLAN_MISMATCH")
        prepared[canon, cert["k"]] = {**cert, "answer": answer}
    return prepared


def _certify_row(row, phase, arm, f0b, tab, tok):
    w1.ws_check(row, phase, arm, f0b, {**tab, "tok": tok})
    return row


def _checkpoint_binding(state, binding, arm, ckpt):
    recorded, = (r for r in state["eval_bindings"] if r["arm"] == arm and type(r["ckpt"]) is int and r["ckpt"] == ckpt)
    recorded = {k: v for k, v in recorded.items() if k != "time"}
    if (set(binding) != devsel._BINDING_FIELDS or binding["arm"] != arm or type(binding["ckpt"]) is not int
            or binding["ckpt"] != ckpt or not devsel.eval_sampling_ok(binding["sampling"])
            or _jb(recorded) != _jb(binding) or state["prompt_protocol"] != "self"
            or any(not _digest_ok(binding[key]) for key in ("checkpoint_sha256", "tokenizer_sha256", "inputs_sha256"))):
        raise ValueError("binding")
    return devsel._digest(binding)


def _plan_total(plan, device, cuda_total):
    config = plan.get("config_body", {})
    if config.get("device_rule") != "fit":
        return cuda_total
    with devsel._bound_nvml(device) as (identity, measure):
        reading = measure()
    current = {"gpu": identity["name"], "device_total": reading["total"], "cuda_total": cuda_total, "device_used": reading["used"]}
    m0.device_fit(plan["decision"], _registered_path(plan["root"], config["inputs"]["m0_decision"]["path"]), current)
    return plan["decision"]["cuda_total"]


def _verify_execution_plan(phase, arm, ckpt, plan, prompts, cuda_total):
    if cuda_total != plan["decision"]["cuda_total"]:
        raise SystemExit("EVAL_PLAN_MISMATCH")
    return devsel._verify_plan(arm, ckpt, plan, prompts, cuda_total, phase=phase, f_key=phase,
                               r_train=0, code="EVAL_PLAN_MISMATCH", binding_reader=_checkpoint_binding,
                               initial_state=plan.get("_initial_eval_state"), shared_raw=plan.get("_common_plan_bytes"))


def _unit_of(phase):
    tp = _spec(phase)["tp"]
    def f(row):
        if isinstance(row, dict):
            second = row.get("phase") if tp else row.get("ckpt")
            unit = tuple([row.get("arm"), second, row.get("canon"), row.get("k"), row.get("sample")])
            if tuple(map(type, unit)) == (str, str if tp else int, str, int, int):
                return unit
        return ("malformed", json.dumps(row, sort_keys=True, ensure_ascii=False))
    return f


def _scan_saved(phase, path, run_json, state, arm, ckpt, binding_sha, history, seeds, prepared,
                *, plan, complete_raw=None):
    def reject_local(done, state):
        def from_local(record):
            return record.get("phase") == "L" or record.get("run_env") == "local"

        def references_unit(entry):
            unit = entry.get("unit") if isinstance(entry, dict) else None
            return isinstance(unit, list) and all(type(field) in (str, int) for field in unit) and tuple(unit) in done

        if any(from_local(row) for row in done.values()) or any(
            isinstance(proof, dict) and from_local(proof)
            and isinstance(proof.get("appended_rows"), list)
            and any(references_unit(entry) for entry in proof["appended_rows"])
            for proof in state.get("batch_execution", ())
        ):
            raise SystemExit("CONFIRM_LOCAL")

    shards = {}

    def validate(unit, row):
        if phase == "confirm" and row.get("prompt") != prepared[unit[2:4]]["prompt"]:
            raise ValueError("prompt")
        judgment = row["score"]
        if judgment["J"] != (judgment["V"] and judgment["A"] and judgment["P"]):
            raise ValueError("J")
        if _spec(phase)["tp"]:
            _validate_shard(row, plan, shards, prepared[unit[2:4]])

    return devsel._scan_saved(
        path, run_json, state, arm, ckpt, binding_sha, history, seeds, prepared,
        phase=phase, unit_slot=_spec(phase)["tp"], unit_of=_unit_of(phase), code="EVAL_PLAN_MISMATCH",
        precheck_saved=reject_local if phase in _PROTECTED else None, validate_saved=validate,
        repair_tail=complete_raw is None, complete_raw=complete_raw,
        reward_version=devsel._score_version(plan, "EVAL_PLAN_MISMATCH"),
    )


def _validate_shard(row, plan, cache, prepared):
    ref = row["shard"]
    index = ref["row_index"]
    if type(index) is not int or index < 0:
        raise ValueError("row index")
    key = ref["path"], ref["sha256"]
    if key not in cache:
        raw = _ref_bytes(plan["root"], ref, "EVAL_PLAN_MISMATCH")
        try:
            with np.load(BytesIO(raw), allow_pickle=False) as npz:
                if len(npz.files) != 3 or set(npz.files) != {"rows", "C", "Fm"}:
                    raise ValueError("shard fields")
                rows = npz["rows"]
                if rows.ndim != 0 or rows.dtype.kind != "U":
                    raise ValueError("shard rows")
                meta = json.loads(rows.item())
                n = sum(item["n"] for item in meta)
                n_k = sum(item["n"] * item["k"] for item in meta)
                counters, features = npz["C"], npz["Fm"]
                if (counters.dtype != np.float32 or counters.shape != (n, 5)
                        or features.dtype != np.float32 or features.shape != (n_k, 10)
                        or not np.isfinite(counters).all() or not np.isfinite(features).all()):
                    raise ValueError("shard shape or values")
        except (BadZipFile, EOFError) as exc:
            raise ValueError("shard NPZ") from exc
        cache[key] = meta
    if index >= len(cache[key]):
        raise ValueError("row index")
    observed = cache[key][index]
    keys = ("phase", "arm", "canon", "k", "sample", "resp_ids")
    if any(observed[name] != row[name] for name in keys) or observed["n"] != len(row["resp_ids"]):
        raise ValueError("shard row")
    k = prepared["k"]
    if (len(observed["types"]) != k or len(observed["mmask"]) != k
            or any(type(value) is not int or not 0 <= value < 14 for value in observed["types"])
            or any(type(value) is not int or value not in (0, 1) for value in observed["mmask"])):
        raise ValueError("shard slots")
    if "population" in plan and observed["cluster"] != plan["population"].cluster[row["canon"]]:
        raise ValueError("shard cluster")
    if row["arm"] == "donor":
        ld = len(plan["verified_trajectories"][observed["donor_canon"]][0]) - 1
        if (observed["L_d"] != ld or observed["fixed_count"] != max(0, observed["n"] - ld - 1)
                or observed["live_count"] != observed["n"]
                or any(observed[key] != row[key] for key in devsel._DONOR_FIELDS)):
            raise ValueError("donor length")


def _publish_shard(root, directory, rows, states):
    meta, cs, fms = [], [], []
    for row, (c, fm) in zip(rows, states, strict=True):
        n = len(row["resp_ids"])
        c = np.asarray(c.detach().cpu().numpy() if hasattr(c, "detach") else c, dtype=np.float32)
        fm = np.asarray(fm.detach().cpu().numpy() if hasattr(fm, "detach") else fm, dtype=np.float32)
        if c.shape != (n, 5) or fm.shape != (n, row["_shard_meta"]["k"], 10):
            raise ValueError("state shape")
        meta.append(row["_shard_meta"])
        cs.append(c)
        fms.append(fm.reshape(-1, 10))
    payload = {"rows": np.array(json.dumps(meta, ensure_ascii=False)), "C": np.concatenate(cs), "Fm": np.concatenate(fms)}
    fd, tmp = tempfile.mkstemp(dir=directory, prefix="shard-", suffix=".tmp")
    final = Path(tmp).with_suffix(".npz")
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, **payload)
            size = stream.tell()
            stream.flush()
            os.fsync(stream.fileno())
        raw = Path(tmp).read_bytes()
        if len(raw) != size or final.exists():
            raise OSError("D7 shard publication")
        digest = _sha(raw)
        os.replace(tmp, final)
    finally:
        Path(tmp).unlink(missing_ok=True)
    rel = Path(os.path.relpath(final, root)).as_posix()
    return [{"path": rel, "sha256": digest, "row_index": i} for i in range(len(rows))]


def _shard_publisher(plan, path, m, timepoint):
    def publish(pending, positions, states, source):
        shard_rows, shard_states = [], []
        types, mask = source.types_mask()
        for (unit, row), pos in zip(pending.items(), positions, strict=True):
            arm, _, canon, k, sample = unit
            metadata = dict(
                phase=timepoint, arm=arm, canon=canon, k=k, sample=sample, cluster=m.cluster[canon],
                n=len(row["resp_ids"]), seed=row["seed"], resp_ids=row["resp_ids"],
                types=types[pos, :k].tolist(), mmask=[int(value) for value in mask[pos, :k].tolist()],
            )
            if arm == "donor":
                origin = row["donor_canon"]
                metadata.update(
                    donor_canon=origin, L_d=len(plan["verified_trajectories"][origin][0]) - 1,
                    fixed_count=row["fixed_count"], live_count=row["live_count"],
                )
            shard_rows.append({"resp_ids": row["resp_ids"], "_shard_meta": metadata})
            shard_states.append(states[pos])
        for row, ref in zip(pending.values(), _publish_shard(plan["root"], path.parent, shard_rows, shard_states),
                            strict=True):
            row["shard"] = ref

    return publish


def _approve(phase, arm, ckpt, route):
    if phase != "confirm":
        return None
    approval = _gate_confirm(route)
    code = "EVAL_PLAN_MISMATCH"
    try:
        chosen = json.loads(_ref_bytes(route["root"], approval["post_select"], code))
        if arm is not None:
            if ckpt is None:
                ckpt = chosen["arms"][arm]["ckpt"]
            if type(ckpt) is not int or ckpt < 0:
                raise ValueError("checkpoint")
            evidence = _check_evidence(phase, arm, ckpt, route, chosen)
            if "config_body" in route:
                route["binding"] = {"arm": arm, "ckpt": ckpt}
            return evidence
        per_arm = {key: value for key, value in route.items() if key != "binding"}
        if set(chosen["arms"]) != set(_spec(phase)["arms"]):
            raise ValueError("arms")
        out = {}
        for target in _spec(phase)["arms"]:
            selected_ckpt = chosen["arms"][target]["ckpt"]
            if type(selected_ckpt) is not int or selected_ckpt < 0:
                raise ValueError("ckpt")
            out[target] = _check_evidence(phase, target, selected_ckpt, per_arm, chosen)
        return out
    except _FORMAT as exc:
        raise SystemExit(code) from exc


def _cpu(phase, arm, ckpt, m, plan, *, units=None, evidence=None, prepare=False):
    expected, layers = _expected_units(phase, arm, ckpt, m)
    if units is not None and [tuple(unit) for unit in units] != expected:
        raise ValueError("units differ from the independent list")
    if _spec(phase)["tp"]:
        _d7_registration(phase, m, plan)
    fz.assert_fresh(plan["f0b"], plan.get("frozen_root", plan["root"]), plan["tok_dir"])
    if not prepare:
        if evidence is None:
            evidence = _check_evidence(phase, arm, ckpt, plan)
        _bind_execution(phase, arm, ckpt, plan, evidence)
    prepared = _prepare_rows(phase, arm, m, plan, sorted(layers), layers)
    seeds = {u: _unit_seed(phase, *u[2:]) for u in expected}
    prompts = [{"canon": u[2], "k": u[3], "sample": u[4], "n_tok": prepared[u[2:4]]["n_tok"]} for u in expected]
    return expected, prepared, seeds, prompts, evidence


def _completion(plan, phase, arm, ckpt, path, plan_sha, raw, *, publish, run_bytes=None):
    run_json = Path(plan["run_json"])
    state = json.loads(run_json.read_bytes() if run_bytes is None else run_bytes)
    relative = path.relative_to(Path(plan["root"])).as_posix()
    digest = _sha(raw)
    expected = {"phase": phase, "arm": arm, "ckpt": ckpt, "attempt_id": plan["attempt_id"],
                "config_sha256": plan["config_sha256"], "checkpoint_sha256": plan["binding"]["checkpoint_sha256"],
                "eval_plan_sha256": plan_sha}
    if phase in _PROTECTED:
        expected["eval_plan_sha256"] = plan["_plan_ref_sha256"]
        receipt = {**expected, "ledger": {"path": relative, "sha256": digest}}
        if "eval_completion" not in state and publish:
            _publish_bytes(run_json, _jb({**state, "eval_completion": receipt}))
        elif state.get("eval_completion") != receipt:
            raise SystemExit("EVAL_PLAN_MISMATCH")
        return digest

    records = state.get("eval_completion", [])
    if not records and publish:
        runio.record_run(run_json, "eval_completion", {**expected, "ledger": {"path": relative, "sha256": digest}})
        return digest
    if len(records) != 1:
        raise SystemExit("EVAL_PLAN_MISMATCH")
    receipt = records[0]
    if (any(receipt.get(key) != value for key, value in expected.items())
            or receipt["ledger"]["path"] != relative):
        raise SystemExit("EVAL_PLAN_MISMATCH")
    return receipt["ledger"]["sha256"]


def _execute(phase, arm, ckpt, m, plan, cpu, runtime, device, cuda_total, verified, *, done=None):
    expected, prepared, seeds, _, _ = cpu
    model, mods, src_factory = runtime
    batches, sha, history, state, bsha = verified
    path = _ledger_path(plan["run_dir"], phase, arm, ckpt)
    if done is None:
        done = _scan_saved(phase, path, plan["run_json"], state, arm, ckpt, bsha, history, seeds, prepared, plan=plan)
    initial = plan.pop("_initial_eval_state", None)
    if initial is not None:
        _publish_bytes(Path(plan["run_json"]), _jb(initial))
    if len(done) != len(seeds):
        path.parent.mkdir(parents=True, exist_ok=True)
        timepoint = _spec(phase)["tp"]
        publisher = _shard_publisher(plan, path, m, timepoint) if timepoint else None
        devsel._evaluate_batches(
            arm, ckpt, model, mods, src_factory, m, plan, device, cuda_total, prepared, seeds,
            batches, sha, bsha, path, done, phase=phase, unit_slot=timepoint,
            code="EVAL_PLAN_MISMATCH", publish_shard=publisher,
        )
    plan_units = [{"unit": list(u), "seed": seeds[u]} for u in expected]
    rows = [done[u] for u in expected if u in done]
    if _spec(phase)["tp"]:
        rows = [{**r, "ckpt": r["phase"]} for r in rows]
    rules.units_complete(plan_units, rows)
    if _spec(phase)["tp"] or "config_body" in plan:
        raw = path.read_bytes()
        if _completion(plan, phase, arm, ckpt, path, sha, raw, publish=True) != _sha(raw):
            raise SystemExit("EVAL_PLAN_MISMATCH")
    return str(path)


def run_phase(phase, arm, ckpt, units, **kw) -> str:
    _check_request(phase, arm, ckpt, units, kw)
    if set(_KW) - set(kw):
        raise TypeError("missing kw")
    _require_colab(phase)
    model, mods, src_factory, m, plan = (kw[k] for k in _KW)
    if phase in _PROTECTED and plan.get("run_env") == "local":
        raise SystemExit("CONFIRM_LOCAL")
    plan = {key: value for key, value in plan.items() if not key.startswith("_")}
    evidence = _approve(phase, arm, ckpt, plan)
    cpu = _cpu(phase, arm, ckpt, m, plan, units=units, evidence=evidence)
    device, cuda_total = devsel._cuda_context(model, plan["device"])
    with devsel._bound_nvml(device):
        verified = _verify_execution_plan(phase, arm, ckpt, plan, cpu[3], _plan_total(plan, device, cuda_total))
    return _execute(phase, arm, ckpt, m, plan, cpu, (model, mods, src_factory), device, cuda_total, verified)


def _run_local(arm, ckpt, units, *, prepared, seeds, model, mods, src_factory, m, plan):
    """Run certified L inputs supplied by the supervisor after its READY/GO."""
    if arm not in rules.ARMS or type(ckpt) is not int or ckpt < 0 or plan.get("run_env") != "local":
        raise ValueError("invalid local evaluation context")
    if list(seeds) != units or any(unit[:2] != (arm, ckpt) or unit[2:4] not in prepared
                                   or type(seeds[unit]) is not int for unit in units):
        raise ValueError("local evaluation units")
    if any(m.split.get(unit[2]) in _PROTECTED for unit in units):
        raise SystemExit("CONFIRM_LOCAL")
    prompts = [{"canon": unit[2], "k": unit[3], "sample": unit[4], "n_tok": prepared[unit[2:4]]["n_tok"]}
               for unit in units]
    device, total = devsel._cuda_context(model, plan["device"])
    with devsel._bound_nvml(device):
        verified = _verify_execution_plan("L", arm, ckpt, plan, prompts, _plan_total(plan, device, total))
    return _execute("L", arm, ckpt, m, plan, (units, prepared, seeds, prompts, None),
                    (model, mods, src_factory), device, total, verified)


def _plan_context(run_dir, phase):
    _require_colab(phase)
    spec = _spec(phase)
    route = _load_route(run_dir, phase, None)
    evidence = _approve(phase, None, None, route)
    m, plan = _load_request(run_dir, phase, None, route)
    arm = spec["arms"][0]
    cpu = _cpu(phase, arm, plan["binding"]["ckpt"], m, plan, evidence=evidence, prepare=True)
    decision = plan["decision"]
    budget = (decision["phases"][phase]["f_plan"], decision["cuda_total"], 0,
              decision["B_eval"], plan["max_prompt"], plan["max_new"])
    batches, digest = batchplan.plan_eval(cpu[3], *budget)
    record = dict(zip(_PLAN_FIELDS, (phase, batches, digest, *budget)))
    if "config_body" in plan:
        record["config_sha256"] = plan["config_sha256"]
    record.update(devsel.plan_sampling(plan["sampling"]))
    return record, m, plan, cpu


def _prepare_plan(run_dir, phase):
    record, _, plan, _ = _plan_context(run_dir, phase)
    path = Path(plan["eval_plan_path"])
    raw = _jb(record, sort_keys=False)
    if path.exists():
        if path.read_bytes() != raw:
            raise SystemExit("EVAL_PLAN_MISMATCH")
    else:
        _publish_bytes(path, raw)
    return path


def _validated_plan_ref(run_dir, phase, current, plan, prompts):
    """Validate producer-owned plan bytes and their approved transition history."""
    path = Path(plan["eval_plan_path"])
    code = "EVAL_PLAN_MISMATCH"
    try:
        raw = path.read_bytes()
        stored = json.loads(raw)
        if (stored["phase"] != phase or stored["config_sha256"] != plan["config_sha256"]
                or set(stored) - {*_PLAN_FIELDS, "config_sha256", "batch_change", "sampling"}
                or _jb(stored.get("sampling")) != _jb(current.get("sampling"))):
            raise ValueError("common evaluation plan identity")
        history, _ = devsel._phase_history(stored, stored.get("batch_change", []), phase=phase)
        expected = {key: current[key] for key in _PLAN_FIELDS}
        if history[-1] != expected:
            raise ValueError("current evaluation plan inputs")
        devsel._approved_batches(history, current, prompts, current["max_prompt"], phase=phase, r_train=0)
        return {"path": path.relative_to(Path(run_dir)).as_posix(), "sha256": _sha(raw)}
    except (*_FORMAT, OSError) as exc:
        raise SystemExit(code) from exc


def _verify_plan(run_dir, phase):
    current, _, plan, cpu = _plan_context(run_dir, phase)
    return _validated_plan_ref(run_dir, phase, current, plan, cpu[3])


def _eval_completion(run_dir, phase):
    if phase not in _PROTECTED:
        raise ValueError("completion supply requires a protected assessment phase")
    current, m, common, cpu = _plan_context(run_dir, phase)
    _, prepared, _, prompts, approved = cpu
    root, code = Path(run_dir), "EVAL_PLAN_MISMATCH"
    plan_ref = _validated_plan_ref(root, phase, current, common, prompts)
    refs = {}
    try:
        selected = json.loads(_ref_bytes(root, common["post_select"], code))
        for arm in _spec(phase)["arms"]:
            ckpt = selected["arms"][arm]["ckpt"]
            if type(ckpt) is not int or ckpt < 0:
                raise ValueError("checkpoint")
            path = _ledger_path(root, phase, arm, ckpt)
            run_json = path.with_suffix("") / "run.json"
            plan = {**common, "run_json": str(run_json), "binding": {"arm": arm, "ckpt": ckpt}}
            evidence = approved[arm] if approved else _check_evidence(phase, arm, ckpt, plan, selected)
            _bind_execution(phase, arm, ckpt, plan, evidence)
            if "_initial_eval_state" in plan or plan["_plan_ref_sha256"] != plan_ref["sha256"]:
                raise ValueError("missing or changed completion inputs")
            units, _ = _expected_units(phase, arm, ckpt, m)
            seeds = {unit: _unit_seed(phase, *unit[2:]) for unit in units}
            _, batch_sha, history, state, binding = _verify_execution_plan(
                phase, arm, ckpt, plan, prompts, current["cuda_total"],
            )
            ledger, run_bytes = path.read_bytes(), run_json.read_bytes()
            if json.loads(run_bytes) != state:
                raise ValueError("execution evidence changed while reading")
            done = _scan_saved(phase, path, run_json, state, arm, ckpt, binding, history, seeds, prepared,
                               plan=plan, complete_raw=ledger)
            rules.units_complete([{"unit": unit, "seed": seeds[unit]} for unit in units], list(done.values()))
            ledger_sha = _completion(plan, phase, arm, ckpt, path, batch_sha, ledger,
                                     publish=False, run_bytes=run_bytes)
            refs[arm] = {
                "ledger": {"path": path.relative_to(root).as_posix(), "sha256": ledger_sha},
                "run_json": {"path": run_json.relative_to(root).as_posix(), "sha256": _sha(run_bytes)},
            }
    except (*_FORMAT, OSError) as exc:
        raise SystemExit(code) from exc
    return {"plan": plan_ref, "ledgers": refs}


def _publish_exit(path, code, detail):
    raw = _jb({"code": code, **detail})
    fd, tmp = tempfile.mkstemp(dir=Path(path).parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            n = f.write(raw)
            if n != len(raw):
                raise OSError("short write")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        print(f"{code} exit-publish write/replace {exc}", file=sys.stderr)
        return 78
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--phase", required=True, choices=sorted(_PHASES))
    ap.add_argument("--arm")
    ap.add_argument("--prepare-plan", action="store_true")
    a = ap.parse_args(argv)
    phase, run_dir, arm = a.phase, a.run_dir, a.arm
    if not run_dir.is_absolute():
        ap.error("--run-dir must be absolute")
    if (a.prepare_plan and arm is not None) or (not a.prepare_plan and arm not in _spec(phase)["arms"]):
        ap.error("choose either --prepare-plan or a registered --arm")
    try:
        _require_colab(phase)
    except SystemExit as exc:
        print(exc.code, file=sys.stderr)
        return 1
    if a.prepare_plan:
        try:
            _prepare_plan(run_dir, phase)
        except SystemExit as exc:
            print(str(exc.code).split(":")[0], file=sys.stderr)
            return 1
        return 0
    exit_path = run_dir / arm / "exit.json"
    if exit_path.exists():
        json.loads(exit_path.read_bytes())
        return 1
    try:
        route = _load_route(run_dir, phase, arm)
        ckpt = None if phase == "confirm" and "config_body" in route else route["binding"]["ckpt"]
        evidence = _approve(phase, arm, ckpt, route)
        ckpt = route["binding"]["ckpt"]
        m, plan = _load_request(run_dir, phase, arm, route)
        cpu = _cpu(phase, arm, ckpt, m, plan, evidence=evidence)
        if "config_body" in plan and _completed_without_model(phase, arm, ckpt, m, plan, cpu):
            return 0

        def verify(total):
            return _verify_execution_plan(phase, arm, ckpt, plan, cpu[3], total)
        with _load_runtime((arm, plan, cpu[4], verify)) as (runtime, device, total, verified):
            _execute(phase, arm, ckpt, m, plan, cpu, runtime, device, total, verified)
    except SystemExit as exc:
        if not isinstance(exc.code, str):
            raise
        exit_path.parent.mkdir(parents=True, exist_ok=True)
        return _publish_exit(exit_path, exc.code.split(":")[0], {"phase": phase, "arm": arm})
    return 0


def _completed_without_model(phase, arm, ckpt, m, plan, cpu):
    path = _ledger_path(plan["run_dir"], phase, arm, ckpt)
    if not path.exists() or "_initial_eval_state" in plan:
        return False
    _, prepared, seeds, prompts, _ = cpu
    raw = path.read_bytes()
    if not raw.endswith(b"\n") or raw.count(b"\n") != len(seeds):
        return False
    total = plan["decision"]["cuda_total"]
    verified = _verify_execution_plan(phase, arm, ckpt, plan, prompts, total)
    _, _, history, state, binding = verified
    done = _scan_saved(phase, path, plan["run_json"], state, arm, ckpt, binding, history, seeds, prepared,
                       plan=plan, complete_raw=raw)
    if len(done) != len(seeds):
        return False
    _execute(phase, arm, ckpt, m, plan, cpu, (None, None, None), None, total, verified, done=done)
    return True


def _digest_ok(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _registered_path(root, value):
    path = Path(value)
    if ".." in path.parts:
        raise ValueError("registered path")
    return path if path.is_absolute() else Path(root) / path


def _checkpoint_path(root, relative):
    base = Path(root).resolve()
    path = Path(relative)
    resolved = (base / path).resolve()
    if path.is_absolute() or path.drive or base not in resolved.parents:
        raise ValueError("checkpoint path")
    return resolved


def _tree_inventory(directory):
    if not directory.is_dir():
        raise ValueError("checkpoint directory")
    records = []
    for path in sorted(directory.rglob("*"), key=lambda item: item.relative_to(directory).as_posix()):
        if path.is_symlink():
            raise ValueError("checkpoint symlink")
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            records.append({"path": path.relative_to(directory).as_posix(), "sha256": digest})
    if not {"adapter_config.json", "adapter_model.safetensors"} <= {item["path"] for item in records}:
        raise ValueError("checkpoint loader inventory")
    return records


def _sft_export(root, arm, attempt, config_sha):
    try:
        raw = (root / arm / "sft_done.json").read_bytes()
        record = json.loads(raw)
        if any(record[key] != value for key, value in
               (("attempt_id", attempt), ("arm", arm), ("config_sha256", config_sha))):
            raise ValueError("SFT completion binding")
        path = _checkpoint_path(root, record["checkpoint"])
        if path != root.resolve() / arm / "sft" / "final":
            raise ValueError("SFT completion path")
        inventory = _tree_inventory(path)
        if record["files"] != inventory:
            raise ValueError("SFT completion files")
        binding = json.loads((path / "binding.json").read_bytes())
        if (any(binding[key] != record[key] for key in ("attempt_id", "arm", "config_sha256"))
                or binding["files"] != [item for item in inventory if item["path"] != "binding.json"]):
            raise ValueError("SFT export binding")
        return record["checkpoint"], devsel._digest(inventory), _sha(raw)
    except (*_FORMAT, OSError) as exc:
        raise SystemExit("SFT_CHECKPOINT_STALE") from exc


def _verified_export(plan, arm):
    cache = plan.setdefault("_checkpoint_checks", {})
    key = ("sft", arm)
    if key not in cache:
        cache[key] = _sft_export(Path(plan["root"]), arm, plan["attempt_id"], plan["config_sha256"])
    return cache[key]


def _read_bank(root, config_sha, *, sft_sha):
    try:
        state = root / bank.STATES
        directory = state.parent
        complete = json.loads((directory / "complete.json").read_bytes())
        binding = complete["bindings"]
        if binding["config_sha256"] != config_sha or binding["sft_done_sha256"] != sft_sha:
            raise ValueError("student bank source")
        with (directory / "responses.jsonl").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != complete["log_sha256"]:
                raise ValueError("student bank ledger")
        index, trajectories = bank._read_published_state(state, complete)
        if index["kind"] != "student":
            raise ValueError("student bank kind")
        return complete["state_sha256"], index, trajectories
    except (*_FORMAT, OSError) as exc:
        raise SystemExit("BANK_STALE") from exc


def _grpo_checkpoint(root, arm, ckpt, attempt, config_sha):
    code = "EVAL_PLAN_MISMATCH"
    try:
        groups = json.loads((root / "run.json").read_bytes())
        if groups["attempt_id"] != attempt or groups["config_sha256"] != config_sha:
            raise ValueError("GRPO group binding")
        group = groups["d6"]["grpo_groups"][arm]
        status = json.loads((root / "launch_status.json").read_bytes())
        observation = status[group][arm]
        rc = observation["exit"]
        if rc == 78:
            raise SystemExit("EXIT_PUBLISH_FAILED")
        if rc != 0:
            raise SystemExit(observation.get("stop_code") or code)
        if group not in status["done"]:
            raise ValueError("GRPO not reaped")
        state = json.loads((root / arm / "state.json").read_bytes())
        if (any(state[key] != value for key, value in
                (("attempt_id", attempt), ("arm", arm), ("config_sha256", config_sha)))
                or state["outcome"] not in ("completed", "scientific_stop")
                or type(state["step"]) is not int or ckpt not in rules.CANDS or ckpt > state["step"]):
            raise ValueError("GRPO completion binding")
        evals = state["evals"]
        if set(evals) != {str(step) for step in rules.CANDS if step <= state["step"]}:
            raise ValueError("GRPO evaluation inventory")
        selected = f"{arm}/ckpt-{ckpt}"
        inventory = _tree_inventory(_checkpoint_path(root, selected))
        if ckpt == state["step"] and inventory != state["files"]:
            raise ValueError("GRPO completion file inventory")
        return selected, devsel._digest(inventory), devsel._digest(evals)
    except (*_FORMAT, OSError) as exc:
        raise SystemExit(code) from exc


def _read_checkpoint_evidence(phase, arm, ckpt, plan):
    root = Path(plan["root"])
    attempt, config_sha = plan["attempt_id"], plan["config_sha256"]
    cache = plan.setdefault("_checkpoint_checks", {})
    bank_sha = None
    if arm == "donor":
        if "bank" not in cache:
            _, _, base_sha = _verified_export(plan, bank.PRODUCER)
            cache["bank"] = _read_bank(root, config_sha, sft_sha=base_sha)
        bank_sha, plan["bank_index"], plan["verified_trajectories"] = cache["bank"]
    sft, sft_digest, _ = _verified_export(plan, arm)
    if phase == "d7_post_sft":
        relative, digest, evaluations = sft, sft_digest, None
    else:
        key = ("grpo", arm, ckpt)
        if key not in cache:
            cache[key] = _grpo_checkpoint(root, arm, ckpt, attempt, config_sha)
        relative, digest, evaluations = cache[key]
    return {"attempt_id": attempt, "config_sha256": config_sha, "arm": arm, "ckpt": ckpt,
            "checkpoint": relative, "checkpoint_sha256": digest, "evals_sha256": evaluations,
            "student_bank_sha256": bank_sha}


def _read_d7_reports(plan):
    """Authenticate current producer bytes, without repairing or re-running the two gates."""
    root, code = Path(plan["root"]), "D7_GATE"
    try:
        result = {}
        references = plan["_stage_b_record"]["d7"]
        config, _ = _config(plan)
        mask = config["d7"]["mask"]
        _ref_bytes(root, mask, code)
        for point in ("post_sft", "post_select"):
            reference = references[point]
            if reference["path"] != f"d7/report_{point}.json":
                raise ValueError("current D7 report path")
            report = json.loads(_ref_bytes(root, reference, code))
            detail = None
            if isinstance(report, dict) and report.get("pass") is False:  # plan B1 negative: detail bytes bound by SHA
                detail = _ref_bytes(root, {"path": f"d7/detail_{point}.json", "sha256": report.get("detail_sha256")}, code)
            if (not diag.report_accepted(report, config["d7"].get("policy"), detail)
                    or set(report["checkpoints"]) != {"monitor", "donor"} or report["mask_sha256"] != mask["sha256"]):
                raise ValueError("D7 report schema")
            selection = config["d7"]["timepoints"][point]["selection"]
            _ref_bytes(root, selection, code)
            if report["list_sha256"] != selection["sha256"]:
                raise ValueError("D7 selection binding")
            plan_record = json.loads((root / f"d7_{point}" / "eval_plan.json").read_bytes())
            if plan_record["phase"] != f"d7_{point}" or plan_record["config_sha256"] != plan["config_sha256"]:
                raise ValueError("D7 plan identity")
            current = plan_record.get("batch_change", [])
            last = current[-1]["after"] if current else plan_record
            plan_sha = last["eval_plan_sha256"]
            if (_sha(_jb(last["batch_plan"], sort_keys=False)) != plan_sha
                    or report["batch_plan_sha256"] != plan_sha):
                raise ValueError("D7 plan binding")

            ledger_hashes = []
            for arm in ("monitor", "donor"):
                run = json.loads((root / "d7" / arm / point / "run.json").read_bytes())
                receipt, = run["eval_completion"]
                phase = f"d7_{point}"
                for key, value in {
                    "phase": phase, "arm": arm, "config_sha256": plan["config_sha256"],
                    "attempt_id": plan["attempt_id"], "eval_plan_sha256": plan_sha,
                }.items():
                    if receipt[key] != value:
                        raise ValueError("D7 completion receipt")
                evidence = _read_checkpoint_evidence(phase, arm, receipt["ckpt"], plan)
                if not (receipt["checkpoint_sha256"] == report["checkpoints"][arm] == evidence["checkpoint_sha256"]):
                    raise ValueError("D7 checkpoint binding")
                if arm == "donor" and report["student_bank_sha256"] != evidence["student_bank_sha256"]:
                    raise ValueError("D7 student bank binding")
                path = f"d7/{arm}/{point}.jsonl"
                if receipt["ledger"]["path"] != path:
                    raise ValueError("D7 ledger path")
                raw = _ref_bytes(root, receipt["ledger"], code)
                rows = devsel._complete_rows(raw, _unit_of(phase))
                refs = {(entry["shard"]["path"], entry["shard"]["sha256"]) for entry in rows.values()}
                for name, digest in refs:
                    _ref_bytes(root, {"path": name, "sha256": digest}, code)
                ledger_hashes.append(f"{arm}|{_sha(raw)}")
            if report["ledger_sha256"] != _sha("\n".join(ledger_hashes).encode("utf-8")):
                raise ValueError("D7 ledger binding")
            result[point] = {**report, "ref": reference}
        return result
    except (*_FORMAT, OSError) as exc:
        raise SystemExit(code) from exc
    except SystemExit as exc:
        raise SystemExit(code) from exc


def _load_route(run_dir, phase, arm):
    """Read only the attempt and previously approved routing metadata."""
    root, code = Path(run_dir), "EVAL_PLAN_MISMATCH"
    try:
        raw = (root / "config.json").read_bytes()
        config = json.loads(raw)
        attempt = config["attempt_id"]
        if not isinstance(attempt, str) or not attempt.strip() or not _digest_ok(config["stage_a_sha256"]):
            raise ValueError("attempt or approved configuration")
        route = {"root": str(root), "attempt_id": attempt, "config_sha256": _sha(raw), "config_body": config,
                 "config": {"path": "config.json", "sha256": _sha(raw)}, "d7": config["d7"],
                 "_checkpoint_checks": {}}
        route["binding"] = {"arm": arm, "ckpt": 0}
        if phase in ("d7_post_select", "dev_power"):
            selection = (root / "post_select.json").read_bytes()
            chosen = json.loads(selection)
            route["post_select"] = {"path": "post_select.json", "sha256": _sha(selection)}
            if arm is not None:
                route["binding"]["ckpt"] = chosen["arms"][arm]["ckpt"]
        return route
    except (*_FORMAT, OSError) as exc:
        raise SystemExit(code) from exc


def _load_request(run_dir, phase, arm, route=None):
    from transformers import AutoTokenizer

    if route is None:
        route = _load_route(run_dir, phase, arm)
    root = Path(run_dir)
    config = route["config_body"]
    code = "EVAL_PLAN_MISMATCH"
    try:
        inputs = config["inputs"]
        drive = _registered_path(root, inputs["drive_root"])
        tok_dir = _registered_path(root, inputs["tokenizer_dir"])
        m = manifest.load(drive)
        if m.hashes["manifest"] != config["manifest_sha256"]:
            raise SystemExit("MANIFEST_STALE")
        canons, layers = _population(phase, m)
        f0b_path = _registered_path(root, inputs["f0b"]["path"])
        f0b_raw = f0b_path.read_bytes()
        if _sha(f0b_raw) != inputs["f0b"]["sha256"]:
            raise SystemExit("FZ_STALE")
        f0b = json.loads(f0b_raw)
        f0a_raw = _registered_path(root, inputs["f0a"]).read_bytes()
        if _sha(f0a_raw) != f0b["f0a_sha"]:
            raise SystemExit("F0_STALE")
        f0a = json.loads(f0a_raw)
        table_scope = "confirm" if phase == "confirm" else "local"
        registered = f0b["passes"][table_scope]
        table_raw = _ref_bytes(f0b_path.parent, {"path": registered["ref"], "sha256": registered["sha"]}, "W1_STALE")
        passed = frozenset((canon, int(k), digest) for canon, k, digest in (
            line.split("\t") for line in table_raw.decode("utf-8").splitlines()
        ))
        tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
        tab = {"scope": table_scope, "f0a": f0a, "f0a_sha": _sha(f0a_raw), "pass_ref": registered,
               "passed": passed, "tok": tok}
        decision_ref = inputs["m0_decision"]
        decision_raw = _registered_path(root, decision_ref["path"]).read_bytes()
        if _sha(decision_raw) != decision_ref["sha256"]:
            raise ValueError("M0 source")
        decision = m0._read_decision(decision_raw)
        m0_binding = {key: decision[key] for key in ("form", "sft", "gen_bs", "tokens", "B_eval")}
        if config["m0"] != {**m0_binding, "decision_sha256": _sha(decision_raw)}:
            raise ValueError("M0 config")
        sampling = config["eval_sampling"][phase]
        if not devsel.eval_sampling_ok(sampling):
            raise ValueError("approved sampling")
        specs = {}
        for canon in canons:
            k = layers[canon]
            ids, kwargs = specgen.spec(canon, k)
            specs[canon] = {"canon": canon, "row_key": canon, "k": k, "protocol": "self",
                            "ids": ids, "kwargs": kwargs, "spec_hash": specgen.spec_hash(ids, kwargs)}
        timepoint = _spec(phase)["tp"]
        ckpt = route["binding"]["ckpt"]
        output = root / "d7" / arm / timepoint if timepoint and arm else root / phase
        if arm and not timepoint:
            output = output / arm / f"ckpt-{ckpt}"
        binding = dict(route["binding"])
        plan = {**route, "run_dir": str(root), "frozen_root": boot.ROOT, "decision": decision,
                "run_json": str(output / "run.json"), "eval_plan_path": str(root / phase / "eval_plan.json"),
                "tok": tok, "tok_dir": str(tok_dir), "f0b": f0b, "tab": tab, "specs": specs,
                "population": m, "max_prompt": f0a["max_prompt"], "max_new": config["grpo"]["max_new"],
                "gsm8k_path": str(_registered_path(drive, inputs["train_path"])),
                "binding": binding, "sampling": sampling,
                "inputs_sha256": devsel._digest({"config": route["config_sha256"], "f0b": _sha(f0b_raw),
                                                 "manifest": m.hashes["manifest"], "pass_table": _sha(table_raw)}),
                "tokenizer_sha256": f0b["fz"]["tok:tokenizer.json"], "device": torch.device("cuda:0"),
                "software": {"torch": str(torch.__version__), "f0b": _sha(f0b_raw)}}
        if arm is not None:
            group = next(group for group in decision["phases"][phase]["groups"] if arm in group)
            base = {"d7_post_sft": "G_d7a", "d7_post_select": "G_post_d7",
                    "dev_power": "G_post_dp", "confirm": "G_conf"}[phase]
            label = base if len(decision["phases"][phase]["groups"]) == 1 else f"{base}-{m0._label(group)}"
            plan["approved_group"] = {"name": label, "members": list(group), "f": boot.FRACTION_TABLE[len(group)]}
            plan["f_arm"] = plan["approved_group"]["f"]
    except (*_FORMAT, OSError, AssertionError, StopIteration) as exc:
        raise SystemExit(code) from exc
    return m, plan


def _load_model(evidence, plan):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = plan["config_body"]["base"]
    path = _checkpoint_path(plan["root"], evidence["checkpoint"])
    model = AutoModelForCausalLM.from_pretrained(
        base["model"], revision=base["revision"], dtype=torch.bfloat16, attn_implementation="eager",
    )
    if evidence["evals_sha256"] is not None:
        sft, _, _ = _verified_export(plan, evidence["arm"])
        model = PeftModel.from_pretrained(model, _checkpoint_path(plan["root"], sft)).merge_and_unload()
    model = PeftModel.from_pretrained(model, path).merge_and_unload().to(plan["device"]).eval()
    mods = None
    if evidence["arm"] != "lora":
        mods = inject.Modulators(model).to(plan["device"]).eval()
        mods.load_state_dict(torch.load(path / "modulators.pt", map_location="cpu", weights_only=True), strict=True)
    return model, mods


def _source_factory(plan, pool):
    arm = plan["binding"]["arm"]
    if arm == "lora":
        return None
    if arm == "monitor":
        from cmsi import monitors

        def monitor(rows):
            specs = [monitors.monitor_spec(row["ids"], row["kwargs"], "train")[:2] for row in rows]
            return statesrc.MonitorSource(specs, plan["tok"], pool=pool)

        return monitor

    def student(rows):
        from cmsi import donor

        index, m = plan["bank_index"], plan["population"]
        profiles = donor.bank_profiles(plan["verified_trajectories"])
        keys = []
        for row in rows:
            params = row["donor"]
            candidates = donor.balance(donor.candidates(index, row["k"], params["cluster"], "eval", m),
                                       donor.slot_profile(row["ids"], row["kwargs"]), profiles)
            keys.append(donor.pick(params["donor_seed"], "eval", row["canon"], row["sample"], "eval",
                                   row["k"], candidates))
        return bank.DonorSource(plan["verified_trajectories"], keys)

    return student


def _bind_execution(phase, arm, ckpt, plan, evidence):
    if "config_body" not in plan:
        return
    code = "EVAL_PLAN_MISMATCH"
    try:
        if arm == "donor" and "bank_index" not in plan:
            cache = plan.setdefault("_checkpoint_checks", {})
            if "bank" not in cache:
                _, _, sft_sha = _verified_export(plan, bank.PRODUCER)
                cache["bank"] = _read_bank(Path(plan["root"]), plan["config_sha256"], sft_sha=sft_sha)
            sha, plan["bank_index"], plan["verified_trajectories"] = cache["bank"]
            if sha != evidence["student_bank_sha256"]:
                raise ValueError("checkpoint bank binding")
        approval = plan.get("_stage_b_record")
        binding_inputs = {"inputs": plan["inputs_sha256"], "selection": plan.get("post_select"),
                          "stage_b": approval, "student_bank_sha256": evidence["student_bank_sha256"]}
        plan["binding"] = {"arm": arm, "ckpt": ckpt, "checkpoint_sha256": evidence["checkpoint_sha256"],
                           "sampling": plan["sampling"], "inputs_sha256": devsel._digest(binding_inputs),
                           "tokenizer_sha256": plan["tokenizer_sha256"]}
        plan_raw = Path(plan["eval_plan_path"]).read_bytes()
        shared = json.loads(plan_raw)
        if shared["config_sha256"] != plan["config_sha256"] or shared["phase"] != phase:
            raise ValueError("evaluation plan identity")
        plan["_plan_ref_sha256"] = _sha(plan_raw)
        plan["_common_plan_bytes"] = plan_raw
        changes = shared.get("batch_change", [])
        active = changes[-1]["after"] if changes else shared
        plan["batch_plan"], plan["eval_plan_sha256"] = active["batch_plan"], active["eval_plan_sha256"]
        state = Path(plan["run_json"])
        if not state.exists():
            initial = {key: shared[key] for key in _PLAN_FIELDS}
            plan["_initial_eval_state"] = {"attempt_id": plan["attempt_id"], "config_sha256": plan["config_sha256"],
                                           "eval_plan": [initial], "eval_bindings": [plan["binding"]],
                                           "batch_change": changes, "prompt_protocol": "self"}
        else:
            existing = json.loads(state.read_bytes())
            if any(existing[key] != plan[key] for key in ("attempt_id", "config_sha256")):
                raise ValueError("evaluation run identity")
        plan["replay_src_factory"] = _source_factory(plan, None)
    except (*_FORMAT, OSError) as exc:
        raise SystemExit(code) from exc


@contextmanager
def _load_runtime(request):
    arm, plan, evidence, verify = request
    group = plan["approved_group"]
    f = float(os.environ["CMSI_F"])
    n = int(os.environ["CMSI_N_ALIVE"])
    if (os.environ["CMSI_GROUP"] != group["name"] or len(group["members"]) != n
            or arm not in group["members"] or f != group["f"] or f != plan["f_arm"]):
        raise SystemExit("EVAL_PLAN_MISMATCH")
    boot.assert_fraction(group["name"], n, f)
    boot.assert_alloc_conf()
    device, total = devsel._cuda_context(None, plan["device"])
    with devsel._bound_nvml(device):
        verified = verify(_plan_total(plan, device, total))
    torch.cuda.set_per_process_memory_fraction(f, device)
    model, mods = _load_model(evidence, plan)
    if torch.device(model.device) != device:
        raise SystemExit("EVAL_DEVICE_MISMATCH")
    pool = None
    if arm == "monitor":
        torch.set_num_threads(2)
        workers = int(os.environ["CMSI_PROCS"]) if "config_body" in plan else group.get("monitor_workers", 1)
        if workers <= 0 or ("config_body" in plan and os.environ.get("OMP_NUM_THREADS") != "1"):
            raise SystemExit("EVAL_PLAN_MISMATCH")
        pool = statesrc._make_monitor_pool(workers, plan["tok"])
    try:
        yield (model, mods, _source_factory(plan, pool)), device, total, verified
    except BaseException:
        if pool:
            pool.terminate()
        raise
    else:
        if pool:
            pool.close()
    finally:
        if pool:
            pool.join()


# --- D7 gate ---
def _publish_bytes(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            if handle.write(raw) != len(raw):
                raise OSError("short D7 publication")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    except OSError:
        try:
            Path(name).unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _archive_d7_report(current):
    if not current.exists():
        return
    previous = current.with_name(f"{current.stem}.prev-{time_ns()}.json")
    if previous.exists() or previous.is_symlink():
        raise FileExistsError(previous)
    os.replace(current, previous)


def _gate_d7(run_dir, phase):
    spec = _spec(phase)
    tp = spec["tp"]
    run_dir = Path(run_dir)
    if tp not in ("post_sft", "post_select") or not run_dir.is_absolute():
        raise ValueError("D7 gate arguments")
    current = run_dir / "d7" / f"report_{tp}.json"
    _archive_d7_report(current)
    explore_path = run_dir / "d7" / f"explore_{tp}.json"
    _archive_d7_report(explore_path)
    detail_path = run_dir / "d7" / f"detail_{tp}.json"
    _archive_d7_report(detail_path)
    fail = run_dir / "d7" / f"fail_{tp}.json"

    def stop(stage, cause, arm=None, counts=None, details=None):
        _publish_bytes(fail, _jb({"code": "D7_FAIL", "timepoint": tp, "stage": stage, "cause": cause,
                                     "arm": arm, "counts": counts, "details": details or {}}))
        raise SystemExit("D7_FAIL")

    def code(exc):
        return str(exc.code).split(":", 1)[0]

    try:
        plans = {arm: _load_request(run_dir, phase, arm) for arm in spec["arms"]}
        m0_, plan0 = plans["monitor"]
        d7, expected, current_config = _d7_registration(phase, m0_, plan0, selection=False)
    except SystemExit as exc:
        stop("config", code(exc))
    ledgers, approvals, evidence, rows, prepared = {}, {}, {}, {}, {}
    all_refs = []
    ledger_refs = {}
    for arm, (m, plan) in plans.items():
        ckpt = plan["binding"]["ckpt"]
        path = _ledger_path(run_dir, phase, arm, ckpt)
        raw = path.read_bytes() if path.exists() else b""
        try:
            parsed = devsel._complete_rows(raw, _unit_of(phase))
            wanted = {unit for unit in expected if unit[0] == arm}
            counts = {"expected": len(wanted), "found": len(parsed)}
            if wanted - parsed.keys():
                stop("ledger", "UNITS_MISSING", arm, counts)
            if parsed.keys() - wanted:
                stop("ledger", "UNITS_EXTRA", arm, counts)
            _, prep, seeds, prompts, ev = _cpu_for_gate(phase, arm, ckpt, m, plan)
            _, sha, history, state, binding = _verify_execution_plan(phase, arm, ckpt, plan, prompts, plan["decision"]["cuda_total"])
            done = _scan_saved(phase, path, plan["run_json"], state, arm, ckpt, binding, history, seeds, prep,
                               plan=plan, complete_raw=raw)
            approved = _completion(plan, phase, arm, ckpt, path, sha, raw, publish=False)
            for row in done.values():
                ref = row["shard"]
                all_refs.append((str((run_dir / ref["path"]).resolve()), ref["sha256"]))
        except SystemExit as exc:
            if code(exc) == "D7_FAIL":
                raise
            stop("ledger", code(exc), arm)
        ledger_refs[arm] = {"path": str(path.resolve()), "sha256": _sha(raw)}
        ledgers[arm], approvals[arm], evidence[arm], rows[arm], prepared[arm] = _sha(raw), approved, ev, done, prep

    def digest(shas):
        return _sha("\n".join(f"{arm}|{shas[arm]}" for arm in spec["arms"]).encode("utf-8"))

    common = dict(attempt_id=plan0["attempt_id"], mask_sha256=d7["mask"]["sha256"],
                  student_bank_sha256=evidence["donor"]["student_bank_sha256"],
                  batch_plan_sha256=plan0["eval_plan_sha256"],
                  checkpoints={arm: evidence[arm]["checkpoint_sha256"] for arm in spec["arms"]})
    approved = {**common, "config_sha256": plan0["config_sha256"], "ledger_sha256": digest(approvals)}
    execution = {**common, "config_sha256": current_config, "ledger_sha256": digest(ledgers)}
    if approved != execution:
        stop("ledger", "EVAL_PLAN_MISMATCH")

    def absolute(ref):
        return {"path": str((run_dir / ref["path"]).resolve()), "sha256": ref["sha256"]}

    def recompute(unit):
        arm = unit[0]
        m, plan = plans[arm]
        return _recompute(unit, rows[arm][unit], prepared[arm], m, plan["replay_src_factory"])

    ref = d7["timepoints"][tp]["selection"]
    try:
        _validate_selection(plan0, ref)
    except SystemExit:
        stop("report", "D7_FAIL", details={"reason": "selection_ref"})
    shards = {"phase": tp, "expected_units": expected, "approved": approved, "execution": execution, "ledgers": ledger_refs,
              "shards": [{"path": path, "sha256": sha} for path, sha in dict.fromkeys(all_refs)],
              "audit": {**absolute(ref), "version": d7["selection_version"], "recompute": recompute}}
    def stats_bytes(payload):
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
                          default=float).encode("utf-8")

    def publish_explore(stage, values):
        # Explore cells (256-767, fixed rate after 256) do not gate; bind them to this gate's execution and list.
        payload = {**execution, "phase": tp, "stage": stage, "list_sha256": ref["sha256"], "explore": values}
        _publish_bytes(explore_path, stats_bytes(payload))

    def publish_report(result, stage):
        payload = {**execution, "pass": stage == "pass", "phase": tp, "list_sha256": result["audit_sha256"]}
        if stage != "pass":
            # Plan B1 (d7.policy "report"): a completed, audited support/threshold result is a negative report bound
            # to its required-cell detail; the launcher continues and consumers accept it only under that policy.
            detail = diag.detail_bytes({**execution, "phase": tp, "stage": stage, "list_sha256": result["audit_sha256"],
                                        "required": result["required"]})
            _publish_bytes(detail_path, detail)
            payload.update(stage=stage, detail_sha256=_sha(detail))
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        _publish_bytes(current, raw)
        if _sha(current.read_bytes()) != _sha(raw):
            raise OSError("published D7 report SHA mismatch")
        return True, []

    try:
        result = diag.report(shards, absolute(d7["mask"]), limits=None, max_new=plan0["max_new"])
    except SystemExit as exc:
        if code(exc) == "D7_FAIL":
            diagnostic = exc.details
            if "explore" in diagnostic:
                publish_explore(diagnostic["stage"], diagnostic["explore"])
            if (d7.get("policy") == "report" and diagnostic["stage"] in diag.NEGATIVE
                    and diagnostic.get("audit_sha256") == ref["sha256"]):
                return publish_report(diagnostic, diagnostic["stage"])
            detail = {key: diagnostic[key] for key in ("reason", "k", "window", "feature", "position")
                      if type(diagnostic.get(key)) in (str, int)}
            stop("report", "D7_FAIL", details={"diag_stage": diagnostic["stage"], **detail})
        raise
    if result["pass"] is not True or result["audit_sha256"] != ref["sha256"]:
        stop("report", "D7_FAIL", details={"reason": "audit_sha"})
    publish_explore("pass", result["explore"])
    return publish_report(result, "pass")


def _recompute(unit, row, prepared, m, src_factory):
    ids = row["resp_ids"]
    src = devsel._make_source(unit[0], [unit], prepared, src_factory, m)
    cs, fms = [], []
    for t in range(len(ids)):
        c, fm = src.step([0], [ids[:t]])
        cs.append(c[0].detach().cpu().float())
        fms.append(fm[0, :unit[3]].detach().cpu().float())
    return torch.stack(cs).numpy(), torch.stack(fms).numpy()


def _cpu_for_gate(phase, arm, ckpt, m, plan):
    expected, layers = _expected_units(phase, arm, ckpt, m)
    fz.assert_fresh(plan["f0b"], plan.get("frozen_root", plan["root"]), plan["tok_dir"])
    ev = _check_evidence(phase, arm, ckpt, plan)
    _bind_execution(phase, arm, ckpt, plan, ev)
    if "_initial_eval_state" in plan:
        raise SystemExit("EVAL_PLAN_MISMATCH")
    prep = _prepare_rows(phase, arm, m, plan, sorted(layers), layers)
    seeds = {u: _unit_seed(phase, *u[2:]) for u in expected}
    prompts = [{"canon": u[2], "k": u[3], "sample": u[4], "n_tok": prep[u[2:4]]["n_tok"]} for u in expected]
    return expected, prep, seeds, prompts, ev


def gate_d7_post_sft(run_dir) -> tuple:
    return _gate_d7(run_dir, "d7_post_sft")


def gate_d7_post_select(run_dir) -> tuple:
    return _gate_d7(run_dir, "d7_post_select")


if __name__ == "__main__":
    raise SystemExit(main())
