"""Command-line entry for training, selection, and evaluation."""
import argparse
import copy
import importlib.metadata
import json
import re
import subprocess
from pathlib import Path

import numpy

from cmsi import audit, bank, boot, confirmrun, devpower, devsel, evalrun, final, launch, m0, manifest, mathif_eval, prereg_bind as pb, rules


def refs_of(cfg):
    tp = cfg["d7"]["timepoints"]
    return [cfg["train"]["sft"]["d2_fixture"], cfg["d7"]["mask"],
            *(tp[p][n] for p in ("post_sft", "post_select") for n in ("units", "selection"))]


def copy_refs(src_root, run_dir, refs):
    for ref in refs:
        dst = pb._under(run_dir, ref["path"], "R1_COPY", ref["path"])
        src = dst if dst.exists() else pb._under(src_root, ref["path"], "R1_COPY", ref["path"])
        raw = src.read_bytes()
        if pb._sha(raw) != ref["sha256"]:
            raise SystemExit(f"R1_COPY: {ref['path']}")
        if src is not dst:
            dst.parent.mkdir(parents=True, exist_ok=True)
            pb._publish_atomic(dst, raw)
    return refs


GATE = "approval/gate.json"


def stage_refs(approved, drive_root):
    record = json.loads(pb._under(drive_root, approved["stage_a_ref"]["path"], "R1_COPY", "stage_a").read_bytes())
    env = approved["cfg"]["o7"]["bs1"]["env"]
    return (record, [approved["stage_a_ref"], record["doc_ref"], record["cfg_ref"]],
            [approved["cfg"]["dev_power"]["population"], env["lock"], env["probe"]])


def place_stage_a(a, approved, attempt_id):
    record, drive_refs, r0_refs = stage_refs(approved, a.drive_root)
    run = Path(a.run_dir)
    missing = [ref["path"] for ref in drive_refs + r0_refs if not (run / ref["path"]).is_file()]
    missing += [GATE] if not (run / GATE).is_file() else []
    gate = pb._canon({"attempt_id": attempt_id, "doc_ref": record["doc_ref"], "cfg_ref": record["cfg_ref"],
                      "stage_a_sha256": approved["stage_a_sha256"], "prereg_commit": approved["prereg_commit"],
                      "approved_utc": approved["approved_utc"]})
    if a.dry:
        return missing, None
    absent = [ref["path"] for ref in r0_refs if ref["path"] in missing]
    if absent and not getattr(a, "r0_dir", None):
        raise SystemExit(f"R1_COPY: {absent[0]} missing in run_dir and no --r0-dir")
    copy_refs(a.drive_root, run, drive_refs)
    copy_refs(getattr(a, "r0_dir", None) or run, run, r0_refs)
    path = run / GATE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pb._publish_atomic(path, gate)
    elif path.read_bytes() != gate:
        raise SystemExit(f"R1_COPY: {GATE} differs from the verified approval")
    return missing, {"path": GATE, "sha256": pb._sha(gate)}


def check_manuscript(a):
    if not (Path(a.run_dir) / "post_select.json").is_file():
        raise SystemExit("R2_ORDER: post_select.json is not published; run r2 without --manuscript-commit first")
    p = subprocess.run(["git", "cat-file", "-t", a.manuscript_commit], cwd=boot.ROOT, capture_output=True, text=True)
    if not re.fullmatch(r"[0-9a-f]{40}", a.manuscript_commit) or p.returncode != 0 or p.stdout.strip() != "commit":
        raise SystemExit(f"R2_ORDER: manuscript commit {a.manuscript_commit} is not a commit object")


def observed(run_dir):
    root = Path(run_dir)
    route = evalrun._load_route(root, "d7_post_sft", None)
    d7 = route["d7"]

    def file_sha(ref):
        return evalrun._sha((root / ref["path"]).read_bytes())

    out = {"attempt_id": route["attempt_id"], "config_sha256": route["config_sha256"], "mask_sha256": file_sha(d7["mask"]),
           "student_bank_sha256": None, "checkpoints": {}, "batch_plan_sha256": {}, "ledger_sha256": {}, "list_sha256": {}}
    for tp in ("post_sft", "post_select"):
        phase = f"d7_{tp}"
        plan_p = root / phase / "eval_plan.json"
        if not plan_p.is_file():
            continue
        rec = json.loads(plan_p.read_bytes())
        last = rec["batch_change"][-1]["after"] if rec.get("batch_change") else rec
        out["batch_plan_sha256"][tp] = evalrun._sha(evalrun._jb(last["batch_plan"], sort_keys=False))
        out["list_sha256"][tp] = file_sha(d7["timepoints"][tp]["selection"])
        out["checkpoints"][tp], ledgers = {}, []
        for arm in ("monitor", "donor"):
            arm_route = evalrun._load_route(root, phase, arm)
            ckpt = arm_route["binding"]["ckpt"]
            ev = evalrun._read_checkpoint_evidence(phase, arm, ckpt, arm_route)
            out["checkpoints"][tp][arm] = ev["checkpoint_sha256"]
            if arm == "donor":
                out["student_bank_sha256"] = ev["student_bank_sha256"]
            ledgers.append(f"{arm}|{evalrun._sha(evalrun._ledger_path(root, phase, arm, ckpt).read_bytes())}")
        out["ledger_sha256"][tp] = evalrun._sha("\n".join(ledgers).encode("utf-8"))
    return out


def preflight(decision, blob, *, cuda, decision_path=None):
    gpu = boot.gpu_query()
    device_total = gpu["device_total"]
    if decision_path is None and device_total != decision["device_total"]:
        raise SystemExit(f"M0_DEVICE_MISMATCH: device_total {device_total} != {decision['device_total']}")
    if blob != boot.blob_manifest(boot.ROOT):
        raise SystemExit("BLOB_MISMATCH")
    out = {"device_total": device_total, "blob_ok": True}
    if cuda:
        _, out["cuda_total"] = devsel._cuda_context(None, "cuda")
        if decision_path is None and out["cuda_total"] != decision["cuda_total"]:
            raise SystemExit(f"M0_DEVICE_MISMATCH: cuda_total {out['cuda_total']} != {decision['cuda_total']}")
    if decision_path is not None:
        current = {**gpu, "cuda_total": out["cuda_total"] if cuda else launch._cuda_total()}
        out["device_fit"] = m0.device_fit(decision, decision_path, current)
    return out


def bank_launch(h, approved, run_dir, drive_root, blob):
    decision = json.loads(h["m0_bytes"])
    plan = m0.launch_plan(h["m0_bytes"], "R1", run_dir, drive_root, blob,
                          {"student_bank": approved["cfg"]["train"]["bank"]["student_bank"]},
                          pb._argv_for("R1", run_dir, decision))
    group, = (g for g in plan["groups"] if g["name"] == "G_bank")
    return {"m0_decision_sha256": plan["config"]["m0"]["decision_sha256"], "form": decision["form"],
            "B_eval": plan["config"]["m0"]["B_eval"], "f": group["f"],
            "f_plan": decision["phases"]["student_bank"]["f_plan"],
            "procs": [{"arm": p["arm"], "pool": p["pool"]} for p in group["procs"]]}


def build_req(a, approved, h, blob):
    return {"attempt_dir": a.r0_dir, "f2_rel": "f2.json", "expected_r0": {"attempt_id": a.r0_attempt, "rev": a.r0_rev},
            "run_dir": a.run_dir, "drive_root": a.drive_root, "blob_manifest": blob, "attempt_id": a.attempt,
            "prereg_commit": approved["prereg_commit"], "recover": a.recover, "d7_observed": observed,
            "inputs": {"f0b": {"path": a.f0b, "sha256": pb._sha(Path(a.f0b).read_bytes())}, "f0a": a.f0a,
                       "tokenizer_dir": a.tokenizer_dir, "train_path": a.train,
                       "f2": {"path": str(h["f2_path"]), "sha256": h["shas"]["f2_sha256"]},
                       "m0_decision": {"path": str(h["m0_path"]), "sha256": h["shas"]["m0_decision_sha256"]}}}


def run(a):
    approved = pb._verify_approval(json.loads(Path(a.stage_a).read_bytes()), a.drive_root)
    h = pb._read_handoff(Path(a.r0_dir), "f2.json", {"attempt_id": a.r0_attempt, "rev": a.r0_rev})
    blob = json.loads(Path(a.blob).read_bytes())
    fit = approved["cfg"]["m0"].get("device_rule") == "fit"
    out = preflight(json.loads(h["m0_bytes"]), blob, cuda=a.dry, decision_path=h["m0_path"] if fit else None)
    Path(a.run_dir).mkdir(parents=True, exist_ok=True)
    out["copied"] = copy_refs(a.r0_dir, a.run_dir, refs_of(approved["cfg"]))
    req = build_req(a, approved, h, blob)
    if a.dry:
        pb._check_req(approved, req)
        out["bank_launch"] = bank_launch(h, approved, a.run_dir, a.drive_root, blob)
        return 0, out
    status = pb._run_r1(approved, req)
    done = status.get("done") or [None]
    return (0 if status.get("stopped") is None and pb._in_family(done[-1], "G_grpo10") else 2), status


def run_context(a):
    approved = pb._verify_approval(json.loads(Path(a.stage_a).read_bytes()), a.drive_root)
    config = json.loads((Path(a.run_dir) / "config.json").read_bytes())
    if config.get("stage_a_sha256") != approved["stage_a_sha256"] or config.get("prereg_commit") != approved["prereg_commit"]:
        pb._bad("PREREG", "config", "not the approved config")
    m0_path = Path(config["inputs"]["m0_decision"]["path"])
    mraw = m0_path.read_bytes()
    if pb._sha(mraw) != config["inputs"]["m0_decision"]["sha256"]:
        pb._bad("R1_ARGS", "m0_decision", "sha")
    fit = approved["cfg"]["m0"].get("device_rule") == "fit"
    return approved, config, json.loads(mraw), m0_path if fit else None


def run_r2(a):
    approved, config, decision, fit_path = run_context(a)
    if a.manuscript_commit is not None:
        check_manuscript(a)
    blob = json.loads(Path(a.blob).read_bytes())
    out = preflight(decision, blob, cuda=a.dry, decision_path=fit_path)
    missing, gate_ref = place_stage_a(a, approved, config["attempt_id"])
    if a.dry:
        pb._g3_approved(a.drive_root, approved["prereg_commit"], mode="fresh_train")
        return 0, {**out, "g3_approved": True, "stage_a_missing": missing, "status": pb._read_status(a.run_dir)}
    req = {"run_dir": a.run_dir, "drive_root": a.drive_root, "blob_manifest": blob, "d7_observed": observed}
    if a.manuscript_commit is not None:
        req.update(manuscript_commit=a.manuscript_commit,
                   dev_power={"report": devpower.report_dev_power, "m": manifest.load(a.drive_root)})
        approved = {**approved, "stage_a_ref": gate_ref}
    status = pb._run_r2(approved, req)
    done = status.get("awaiting") == "manuscript_frame" or "dev_power_report" in status
    return (0 if status.get("stopped") is None and done else 2), status


def run_stage_b(a):
    approved, config, _, _ = run_context(a)
    place_stage_a(a, approved, config["attempt_id"])
    run = Path(a.run_dir)
    raw = pb._git_show(a.approval_commit, a.user_approval)
    dst = pb._under(run, a.user_approval, "R1_ARGS", "user_approval")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        pb._publish_atomic(dst, raw)
    elif dst.read_bytes() != raw:
        pb._bad("R1_ARGS", "user_approval", "run_dir copy differs from the approval commit")

    def ref(rel):
        return {"path": rel, "sha256": pb._sha((run / rel).read_bytes())}
    ev = {"post_select": ref("post_select.json"), "dev_power_report": ref("dev_power/report.json"), "user_approval": ref(a.user_approval),
          "d7": json.loads((run / "wP0_d7_refs.json").read_bytes()),
          "manuscript_commit": json.loads((run / "wP0_manuscript.json").read_bytes())["manuscript_commit"],
          "approval_commit": a.approval_commit, "approved_utc": a.approved_utc}
    if "select_boxed" in pb._sb_keys(config):
        ev["select_boxed"] = ref("select_boxed.json")
    return 0, pb._stage_b_record(run, approved, ev, observed(run))


def run_r3(a):
    approved, config, decision, fit_path = run_context(a)
    blob = json.loads(Path(a.blob).read_bytes())
    preflight(decision, blob, cuda=False, decision_path=fit_path)
    place_stage_a(a, approved, config["attempt_id"])

    def guard():
        manifest.load(a.drive_root)
        preflight(decision, blob, cuda=False, decision_path=fit_path)
    status = pb._enter_conf(approved, {"run_dir": a.run_dir, "drive_root": a.drive_root, "blob_manifest": blob,
                                       "stage_b_ref": json.loads(Path(a.stage_b).read_bytes()), "d7_observed": observed,
                                       "guard": guard})
    conf = status.get("conf_groups") or [None]
    return (0 if status.get("stopped") is None and set(conf) <= set(status.get("done", [])) else 2), status


def place_aux(a, cfg):
    copy_refs(getattr(a, "r0_dir", None) or a.run_dir, a.run_dir,
              [{"path": mathif_eval.AUX_TAB, "sha256": cfg["aux"]["tsv_sha256"]}, cfg["aux"]["an2_measurement"]])
    dst = Path(a.run_dir) / mathif_eval.AUX_SOURCE_MAP
    if not dst.is_file():
        raw = pb._under(getattr(a, "r0_dir", None) or a.run_dir, mathif_eval.AUX_SOURCE_MAP, "R1_COPY", mathif_eval.AUX_SOURCE_MAP).read_bytes()
        dst.parent.mkdir(parents=True, exist_ok=True)
        pb._publish_atomic(dst, raw)


def aux_runtime(a, run_dir, config, post):
    import torch
    from transformers import AutoTokenizer
    run_dir = Path(run_dir)
    inputs = config["inputs"]
    tok_dir = evalrun._registered_path(run_dir, inputs["tokenizer_dir"])
    f0b_raw = evalrun._registered_path(run_dir, inputs["f0b"]["path"]).read_bytes()
    if pb._sha(f0b_raw) != inputs["f0b"]["sha256"]:
        raise SystemExit("FZ_STALE")
    m = manifest.load(a.drive_root)
    if m.hashes["manifest"] != config["manifest_sha256"]:
        raise SystemExit("MANIFEST_STALE")
    cfg_sha = pb._sha((run_dir / "config.json").read_bytes())
    device, total = devsel._cuda_context(None, "cuda")
    plan = {"config_body": config, "root": str(run_dir), "device": device, "attempt_id": config["attempt_id"], "config_sha256": cfg_sha}
    _, _, sft_sha = evalrun._verified_export(plan, bank.PRODUCER)
    bank_sha, index, trajectories = evalrun._read_bank(run_dir, cfg_sha, sft_sha=sft_sha)

    def load_model(arm, ckpt, asset_path):
        torch.cuda.set_per_process_memory_fraction(boot.FRACTION_TABLE[1], device)
        model, mods = evalrun._load_model({"arm": arm, "checkpoint": f"{arm}/ckpt-{ckpt}", "evals_sha256": post["arms"][arm]["evals_sha256"]}, plan)
        if torch.device(model.device) != device:
            raise SystemExit("EVAL_DEVICE_MISMATCH")
        return model, mods
    return {"tok": AutoTokenizer.from_pretrained(tok_dir, local_files_only=True), "tok_dir": str(tok_dir), "f0b": json.loads(f0b_raw),
            "fz_root": boot.ROOT, "source_dir": a.mathif_dir, "manifest": m, "student_bank": {"index": index, "trajectories": trajectories},
            "student_bank_sha256": bank_sha, "load_model": load_model, "cuda_total": total, "monitor_procs": a.monitor_procs}


AUX_STATUS = {"text": "미실행(실행 경로 미연결)", "base": None}


def aux_entry(a, approved, config):
    run_dir = Path(a.run_dir)
    o7_ref = json.loads(Path(a.o7_result).read_bytes())
    sb_ref = json.loads(Path(a.stage_b).read_bytes())
    text_ref = json.loads(Path(a.text_selection).read_bytes()) if a.text_selection else None

    def start():
        sel = pb._aux_selection(approved, run_dir, sb_ref, text_ref)
        post = json.loads((run_dir / "post_select.json").read_bytes())
        arms = {arm: {"ckpt": post["arms"][arm]["ckpt"], "ckpt_sha256": sel[arm], "asset_path": run_dir / arm / f"ckpt-{post['arms'][arm]['ckpt']}"}
                for arm in rules.ARMS}
        place_aux(a, approved["cfg"])
        refs = {"stage_a": approved["stage_a_ref"], "stage_a_sha256": approved["stage_a_sha256"], "stage_b": sb_ref}
        return mathif_eval.aux_drive(run_dir, approved["cfg"], config, arms, aux_runtime(a, run_dir, config, post), refs)
    pb._start_aux(approved, run_dir, o7_ref, start)
    report = pb._aux_report(approved, {"run_dir": run_dir, "stage_b_ref": sb_ref, "o7_result": o7_ref, "text_selection_ref": text_ref})
    return 0, {**report, "aux_status": {**AUX_STATUS, "complete": not report["held_arms"]}}


def run_aux(a):
    approved, config, decision, fit_path = run_context(a)
    preflight(decision, json.loads(Path(a.blob).read_bytes()), cuda=False, decision_path=fit_path)
    place_stage_a(a, approved, config["attempt_id"])
    return aux_entry(a, approved, config)


def env_actual(run_dir, cfg):
    return {"numpy_version": numpy.__version__, "impl_id": final.BS1_VERSION,
            "env": confirmrun._observe_env(str(run_dir), cfg["o7"]["bs1"]["env"]), "bs1_contract": copy.deepcopy(confirmrun.BS1_CONTRACT)}


def o7_req(a):
    return {"run_dir": a.run_dir, "drive_root": a.drive_root, "blob_manifest": json.loads(Path(a.blob).read_bytes()),
            "stage_b_ref": json.loads(Path(a.stage_b).read_bytes()), "d7_observed": observed,
            **({"o7_correction": a.o7_correction} if a.o7_correction else {})}


def run_o7(a):
    approved, config, _, _ = run_context(a)
    place_stage_a(a, approved, config["attempt_id"])
    pb._run_o7(approved, env_actual(a.run_dir, approved["cfg"]), o7_req(a), confirmrun.analyze_confirm, manifest.load(a.drive_root))
    ref = {"path": confirmrun.RESULT, "sha256": pb._sha((Path(a.run_dir) / confirmrun.RESULT).read_bytes())}
    pb._o7_result_ok(a.run_dir, ref, "PREREG", approved["cfg"]["o7"])
    return 0, ref


def audit_actual():
    return {"markdown_it_py": importlib.metadata.version("markdown-it-py"), "langdetect": importlib.metadata.version("langdetect"),
            "audit_version": dict(audit.AUDIT_VERSION)}


def run_audit(a):
    approved, config, _, _ = run_context(a)
    place_stage_a(a, approved, config["attempt_id"])
    req = {**o7_req(a), "o7_result": json.loads(Path(a.o7_result).read_bytes()), "ws1_prompts": json.loads(Path(a.ws1).read_bytes())}
    pb._run_audit(approved, env_actual(a.run_dir, approved["cfg"]), audit_actual(), req, confirmrun.analyze_audit, manifest.load(a.drive_root))
    return 0, {"path": confirmrun.AUDIT_RESULT, "sha256": pb._sha((Path(a.run_dir) / confirmrun.AUDIT_RESULT).read_bytes())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    for name in ("--drive-root", "--r0-dir", "--run-dir", "--stage-a", "--r0-attempt", "--attempt", "--f0a", "--f0b",
                 "--tokenizer-dir", "--train", "--blob"):
        r.add_argument(name, required=True)
    r.add_argument("--r0-rev", type=int, default=0)
    r.add_argument("--dry", action="store_true")
    r.add_argument("--recover", action="store_true")
    r2 = sub.add_parser("r2")
    for name in ("--drive-root", "--run-dir", "--stage-a", "--blob"):
        r2.add_argument(name, required=True)
    r2.add_argument("--r0-dir")
    r2.add_argument("--manuscript-commit")
    r2.add_argument("--dry", action="store_true")
    sb = sub.add_parser("stage-b")
    for name in ("--drive-root", "--run-dir", "--stage-a", "--user-approval", "--approval-commit", "--approved-utc"):
        sb.add_argument(name, required=True)
    sb.add_argument("--r0-dir")
    r3 = sub.add_parser("r3")
    for name in ("--drive-root", "--run-dir", "--stage-a", "--blob", "--stage-b"):
        r3.add_argument(name, required=True)
    r3.add_argument("--r0-dir")
    o7 = sub.add_parser("o7")
    for name in ("--drive-root", "--run-dir", "--stage-a", "--blob", "--stage-b"):
        o7.add_argument(name, required=True)
    o7.add_argument("--r0-dir")
    o7.add_argument("--o7-correction")
    au = sub.add_parser("audit")
    for name in ("--drive-root", "--run-dir", "--stage-a", "--blob", "--stage-b", "--o7-result", "--ws1"):
        au.add_argument(name, required=True)
    au.add_argument("--r0-dir")
    au.add_argument("--o7-correction")
    ax = sub.add_parser("aux")
    for name in ("--drive-root", "--run-dir", "--stage-a", "--blob", "--stage-b", "--o7-result", "--mathif-dir"):
        ax.add_argument(name, required=True)
    ax.add_argument("--text-selection")
    ax.add_argument("--r0-dir")
    ax.add_argument("--monitor-procs", type=int, default=0)
    a = parser.parse_args(argv)
    a.dry = getattr(a, "dry", False)
    code, out = {"run": run, "r2": run_r2, "stage-b": run_stage_b, "r3": run_r3, "o7": run_o7, "audit": run_audit, "aux": run_aux}[a.cmd](a)
    print(json.dumps(out, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
