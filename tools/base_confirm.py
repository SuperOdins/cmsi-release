"""Evaluate the base model on the evaluation split."""
import argparse
import json
from pathlib import Path

from cmsi import devsel, evalrun, rules, runio, w1

PHASE, ARM, CKPT = "confirm", "base", -1
CODE = "EVAL_PLAN_MISMATCH"


def active_batches(eval_plan):
    changes = eval_plan.get("batch_change", [])
    return changes[-1]["after"] if changes else eval_plan


def check_batches(batches, seeds):
    planned = [(ARM, CKPT, *triple) for batch in batches for triple in batch]
    if len(planned) != len(set(planned)) or set(planned) != set(seeds):
        raise SystemExit(CODE)


def r3_batches(run_dir, plan):
    root = Path(run_dir)
    try:
        raw = Path(plan["eval_plan_path"]).read_bytes()
        eval_plan, plan_sha = json.loads(raw), evalrun._sha(raw)
        if (eval_plan["phase"] != PHASE or eval_plan["config_sha256"] != plan["config_sha256"]
                or eval_plan.get("sampling", devsel._SAMPLING) != plan["sampling"] or eval_plan["max_new"] != plan["max_new"]):
            raise ValueError("evaluation plan identity")
        active = active_batches(eval_plan)
        if evalrun._sha(evalrun._jb(active["batch_plan"], sort_keys=False)) != active["eval_plan_sha256"]:
            raise ValueError("batch plan digest")
        chosen = json.loads((root / "post_select.json").read_bytes())
        for arm in rules.ARMS:
            run = json.loads((root / PHASE / arm / f"ckpt-{chosen['arms'][arm]['ckpt']}" / "run.json").read_bytes())
            if run["eval_completion"]["eval_plan_sha256"] != plan_sha:
                raise ValueError("R3 receipt")
    except (*devsel._FORMAT_ERRORS, OSError) as exc:
        raise SystemExit(CODE) from exc
    return active["batch_plan"], plan_sha


def load(run_dir):
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")
    route = evalrun._load_route(run_dir, PHASE, None)
    m, plan = evalrun._load_request(run_dir, PHASE, None, route)
    _, prepared, seeds, _, _ = evalrun._cpu(PHASE, ARM, CKPT, m, plan, prepare=True)
    batches, plan["base_eval_plan_sha256"] = r3_batches(run_dir, plan)
    check_batches(batches, seeds)
    return plan, prepared, seeds, batches


def binding(plan):
    return {"arm": ARM, "ckpt": CKPT, "base": plan["config_body"]["base"], "config_sha256": plan["config_sha256"],
            "eval_plan_sha256": plan["base_eval_plan_sha256"], "sampling": plan["sampling"], "max_new": plan["max_new"],
            "reward_version": devsel._score_version(plan, CODE), "judge_version": devsel.JUDGE_VERSION}


def check_saved(done, seeds, prepared, reward_version):
    try:
        for unit, row in done.items():
            if unit not in seeds:
                raise ValueError("extra unit")
            item, s = prepared[unit[2:4]], row["score"]
            if (not devsel._valid_saved_row(row, item, ARM, reward_version) or row["prompt"] != item["prompt"]
                    or row["phase"] != PHASE or s["J"] != (s["V"] and s["A"] and s["P"])):
                raise ValueError("saved row")
    except devsel._FORMAT_ERRORS as exc:
        raise SystemExit(CODE) from exc
    for unit, row in done.items():
        runio.check_seed(row, seeds[unit])


def load_model(plan):
    import torch
    from transformers import AutoModelForCausalLM

    base = plan["config_body"]["base"]
    model = AutoModelForCausalLM.from_pretrained(
        base["model"], revision=base["revision"], dtype=torch.bfloat16, attn_implementation="eager",
    )
    return model.to(plan["device"]).eval()


def generate(model, plan, prepared, seeds, batches, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path, run_json = out_dir / "base.jsonl", out_dir / "run.json"
    bound = binding(plan)
    if run_json.exists():
        if {key: json.loads(run_json.read_bytes()).get(key) for key in bound} != bound:
            raise SystemExit(CODE)
    elif path.exists():
        raise SystemExit(CODE)
    else:
        run_json.write_text(json.dumps(bound), encoding="utf-8")
    done = runio.done_units(path, devsel._unit_of)["units"]
    reward_version = bound["reward_version"]
    check_saved(done, seeds, prepared, reward_version)
    tok, device = plan["tok"], plan["device"]
    run_env = plan.get("run_env", "colab")
    with devsel._bound_nvml(device) as (identity, measure):
        for batch in batches:
            units = [(ARM, CKPT, *triple) for triple in batch]
            if all(unit in done for unit in units):
                continue
            prompts = [prepared[unit[2:4]]["prompt"] for unit in units]
            responses, _ = devsel._generate_batch(
                model, None, tok, device, units, prompts, [seeds[unit] for unit in units], None, plan["sampling"],
                run_json, measure, max_new=plan["max_new"],
            )
            blocks = {"device": identity, "software": plan["software"],
                      "batch": devsel._batch_slots(units, prepared), "engine": "hf_eager"}
            signature = devsel._digest(blocks)
            for mismatch in devsel._verify_resumed_tokens(units, done, responses, signature):
                runio.record_run(run_json, "resume_token_mismatch", mismatch)
            pending = {}
            for unit, response in zip(units, responses):
                if unit in done:
                    continue
                row = devsel._score_row(unit, seeds[unit], prepared[unit[2:4]], response, signature, tok, None,
                                        code=CODE, store_prompt=True, reward_version=reward_version)
                row.update(phase=PHASE, run_env=run_env)
                pending[unit] = row
            runio.append_jsonl(path, pending.values())
            done.update(pending)
    return done


def summarize(rows, n_planned):
    by_k = {k: [r["score"] for r in rows if r["k"] == k] for k in range(1, 6)}
    keys = {"J": "J", "P": "P", "A": "A", "truncated": "finished", "degenerate": "degenerate"}
    per_k = {}
    for k, scores in by_k.items():
        per_k[str(k)] = {"n": len(scores), **{
            name: (sum((s[f] is False) if name == "truncated" else bool(s[f]) for s in scores) / len(scores) if scores else None)
            for name, f in keys.items()}}
    full = all(per_k[str(k)]["n"] for k in range(1, 6))
    overall = {name: (sum(per_k[str(k)][name] for k in range(1, 6)) / 5 if full else None) for name in keys}
    return {"arm": ARM, "ckpt": CKPT, "complete": len(rows) == n_planned, "n_rows": len(rows), "n_planned": n_planned,
            "weight": "k 1/5", "per_k": per_k, "overall": overall, "o7": "excluded (exploratory descriptive row)"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    a = ap.parse_args(argv)
    plan, prepared, seeds, batches = load(a.run_dir)
    out = a.run_dir / "confirm_base"
    done = generate(load_model(plan), plan, prepared, seeds, batches, out)
    summary = {**summarize(list(done.values()), len(seeds)), **binding(plan)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["overall"]))
    return 0 if summary["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
