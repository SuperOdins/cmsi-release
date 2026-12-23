"""Evaluate the selected checkpoints of training seeds 1 and 2."""
import argparse
import json
import os
from pathlib import Path

import torch

from cmsi import batchplan, confirmrun, devsel, evalrun, rules, statesrc, w1
from tools import base_confirm as bc

PHASE, CODE, BATCH_RULE = "confirm", "EVAL_PLAN_MISMATCH", "plan_eval_sample0_v1"
BOUND_KEYS = ("arm", "ckpt", "attempt_id", "config_sha256", "checkpoint_sha256", "evals_sha256", "student_bank_sha256",
              "r3_eval_plan_sha256", "batch_rule", "seed_plan_sha256", "plan_budget", "sampling", "max_new", "reward_version",
              "judge_version")


def sample0_batches(batches):
    return [kept for kept in ([t for t in batch if t[2] == 0] for batch in batches) if kept]


def check_batches(batches, seeds, arm, ckpt):
    planned = [(arm, ckpt, *triple) for batch in batches for triple in batch]
    if len(planned) != len(set(planned)) or set(planned) != set(seeds):
        raise SystemExit(CODE)


def r3_plan(r3_dir, plan):
    try:
        r3_config = (Path(r3_dir) / "config.json").read_bytes()
    except OSError as exc:
        raise SystemExit(CODE) from exc
    probe = {"eval_plan_path": str(Path(r3_dir) / PHASE / "eval_plan.json"), "config_sha256": evalrun._sha(r3_config),
             "sampling": plan["sampling"], "max_new": plan["max_new"]}
    batches, sha = bc.r3_batches(r3_dir, probe)
    try:
        raw = Path(probe["eval_plan_path"]).read_bytes()
        active = bc.active_batches(json.loads(raw))
        budget = tuple(active[key] for key in devsel._BUDGET_FIELDS)
        if evalrun._sha(raw) != sha or active["batch_plan"] != batches or active["max_new"] != plan["max_new"]:
            raise ValueError("R3 plan changed while reading")
    except (*devsel._FORMAT_ERRORS, OSError) as exc:
        raise SystemExit(CODE) from exc
    return sample0_batches(batches), budget, sha


def seed_plan(prompts, budget):
    return batchplan.plan_eval([p for p in prompts if p["sample"] == 0], *budget)


def load(run_dir, r3_dir, arm):
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")
    route = evalrun._load_route(run_dir, PHASE, None)
    m, plan = evalrun._load_request(run_dir, PHASE, None, route)
    try:
        chosen = json.loads((Path(run_dir) / "post_select.json").read_bytes())
        if set(chosen["arms"]) != set(rules.ARMS):
            raise ValueError("arms")
        ckpt = chosen["arms"][arm]["ckpt"]
        if type(ckpt) is not int or ckpt < 0:
            raise ValueError("checkpoint")
    except (*devsel._FORMAT_ERRORS, OSError) as exc:
        raise SystemExit(CODE) from exc
    evidence = evalrun._check_evidence(PHASE, arm, ckpt, plan, chosen)
    _, prepared, seeds, prompts, _ = evalrun._cpu(PHASE, arm, ckpt, m, plan, prepare=True)
    seeds = {unit: value for unit, value in seeds.items() if unit[4] == 0}
    r3_sample0, budget, plan["r3_eval_plan_sha256"] = r3_plan(r3_dir, plan)
    check_batches(r3_sample0, seeds, arm, ckpt)
    batches, plan["seed_plan_sha256"] = seed_plan(prompts, budget)
    plan["plan_budget"] = dict(zip(devsel._BUDGET_FIELDS, budget))
    check_batches(batches, seeds, arm, ckpt)
    plan["binding"] = {"arm": arm, "ckpt": ckpt, "sampling": plan["sampling"]}
    return plan, m, prepared, seeds, batches, evidence


def binding(plan, evidence):
    return {"arm": evidence["arm"], "ckpt": evidence["ckpt"], "attempt_id": plan["attempt_id"],
            "config_sha256": plan["config_sha256"], "checkpoint_sha256": evidence["checkpoint_sha256"],
            "evals_sha256": evidence["evals_sha256"], "student_bank_sha256": evidence["student_bank_sha256"],
            "r3_eval_plan_sha256": plan["r3_eval_plan_sha256"], "batch_rule": BATCH_RULE,
            "seed_plan_sha256": plan["seed_plan_sha256"], "plan_budget": plan["plan_budget"], "sampling": plan["sampling"],
            "max_new": plan["max_new"], "reward_version": devsel._score_version(plan, CODE),
            "judge_version": devsel.JUDGE_VERSION}


def runtime(plan, evidence, fraction):
    arm = evidence["arm"]
    device, _ = devsel._cuda_context(None, plan["device"])
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    plan["f_arm"] = fraction
    model, mods = evalrun._load_model(evidence, plan)
    pool = None
    if arm == "monitor":
        torch.set_num_threads(2)
        workers = int(os.environ.get("CMSI_PROCS", "8"))
        if workers <= 0 or os.environ.get("OMP_NUM_THREADS") != "1":
            raise SystemExit(CODE)
        pool = statesrc._make_monitor_pool(workers, plan["tok"])
    return model, mods, evalrun._source_factory(plan, pool), pool


def generate(model, mods, src_factory, plan, m, prepared, seeds, batches, out_dir, bound):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm, ckpt = bound["arm"], bound["ckpt"]
    path, run_json = out_dir / f"{arm}.jsonl", out_dir / f"{arm}.run.json"
    if run_json.exists():
        if {key: json.loads(run_json.read_bytes()).get(key) for key in bound} != bound:
            raise SystemExit(CODE)
    elif path.exists():
        raise SystemExit(CODE)
    else:
        run_json.write_text(json.dumps(bound), encoding="utf-8")
    if evalrun._sha(evalrun._jb(batches, sort_keys=False)) != bound["seed_plan_sha256"]:
        raise SystemExit(CODE)
    plan["run_json"] = str(run_json)
    state, binding_sha = json.loads(run_json.read_bytes()), devsel._digest(bound)
    done = evalrun._scan_saved(PHASE, path, run_json, state, arm, ckpt, binding_sha, {bound["seed_plan_sha256"]: batches},
                               seeds, prepared, plan=plan)
    if len(done) != len(seeds):
        device, total = devsel._cuda_context(model, plan["device"])
        devsel._evaluate_batches(arm, ckpt, model, mods, src_factory, m, plan, device, total, prepared, seeds, batches,
                                 bound["seed_plan_sha256"], binding_sha, path, done, phase=PHASE, code=CODE)
    return done


def summarize(out_dir, n_planned):
    out_dir, result = Path(out_dir), {}
    for arm in rules.ARMS:
        path, run_json = out_dir / f"{arm}.jsonl", out_dir / f"{arm}.run.json"
        if not run_json.exists():
            continue
        bound = json.loads(run_json.read_bytes())
        rows = confirmrun._o8_rows(path.read_bytes(), path.name)[0] if path.exists() else []
        summary = bc.summarize(rows, n_planned)
        summary.update(arm=arm, ckpt=bound["ckpt"], o7="excluded (exploratory)",
                       binding={key: bound[key] for key in bound if key in ("arm", "ckpt", "checkpoint_sha256", "batch_rule",
                                                                             "r3_eval_plan_sha256", "seed_plan_sha256", "config_sha256")})
        result[arm] = summary
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--r3-dir", required=True, type=Path)
    ap.add_argument("--arm", required=True, choices=rules.ARMS)
    ap.add_argument("--fraction", type=float, default=0.9, help="CUDA 메모리 분율(세 갈래 동시 실행이면 0.3)")
    a = ap.parse_args(argv)
    plan, m, prepared, seeds, batches, evidence = load(a.run_dir, a.r3_dir, a.arm)
    bound = binding(plan, evidence)
    out = a.run_dir / "confirm_seed"
    model, mods, factory, pool = runtime(plan, evidence, a.fraction)
    try:
        done = generate(model, mods, factory, plan, m, prepared, seeds, batches, out, bound)
    except BaseException:
        if pool:
            pool.terminate()
        raise
    if pool:
        pool.close()
        pool.join()
    summary = summarize(out, len(seeds))
    evalrun._publish_bytes(out / "summary.json", json.dumps(summary, indent=1).encode("utf-8"))
    print(json.dumps(summary[a.arm]["overall"]))
    return 0 if len(done) == len(seeds) and summary[a.arm]["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
