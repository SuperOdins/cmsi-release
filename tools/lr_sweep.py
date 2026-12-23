"""LoRA-only learning-rate search (Section 4.6)."""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path

DRIVE = Path(os.environ["CMSI_DRIVE"])
R1M = DRIVE / "runs/r1m"

ap = argparse.ArgumentParser()
ap.add_argument("--lr", type=float, required=True)
ap.add_argument("--run-dir", type=Path, required=True)
ap.add_argument("--extend", type=int, default=0, help="target steps beyond 40 (60 or 80)")
ap.add_argument("--src", type=Path, default=None, help="extend only: copy an existing finished lora run (e.g. r1m for 1e-5)")
a = ap.parse_args()
run = a.run_dir
from cmsi import grpo, rules, runio  # noqa: E402  (env vars are read only at train time)
assert run.is_absolute() and "posthoc" in run.parts, run


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stage():
    """Place the r1m GRPO inputs in the new run dir (idempotent)."""
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "config.json").exists():
        shutil.copyfile(R1M / "config.json", run / "config.json")
    (run / "dev_select").mkdir(exist_ok=True)
    if not (run / "dev_select/eval_plan.json").exists():
        shutil.copyfile(R1M / "dev_select/eval_plan.json", run / "dev_select/eval_plan.json")
    (run / "lora").mkdir(exist_ok=True)
    if not (run / "lora/sft_done.json").exists():
        shutil.copytree(R1M / "lora/sft/final", run / "lora/sft/final", dirs_exist_ok=True)
        shutil.copyfile(R1M / "lora/sft_done.json", run / "lora/sft_done.json")
    meta = run / "posthoc.json"
    rec = json.loads(meta.read_text()) if meta.exists() else {}
    rec.update(status="post hoc", lr=a.lr, source=str(R1M), config_sha256=sha(run / "config.json"),
               sft_done_sha256=sha(run / "lora/sft_done.json"), wrapper_sha256=sha(__file__),
               patches=["P1 lr inject", "P2 gate skipped", "P3 E0 reused from r1m lora"] + (["P4 extend %d" % a.extend] if a.extend else []))
    meta.write_text(json.dumps(rec, indent=1))


def prepare_extend():
    """Reopen a completed 40-update run for --extend: keep a copy of the published pointer, clear its final outcome."""
    lora = run / "lora"
    if a.src is not None and not (lora / "state.json").exists():
        for name in ("state.json", "run.json", "steps.jsonl", "rollouts.jsonl"):
            shutil.copyfile(a.src / "lora" / name, lora / name)
        (run / "dev_select/lora").mkdir(parents=True, exist_ok=True)
        for c in (0, 10, 20, 40):
            shutil.copytree(a.src / f"lora/ckpt-{c}", lora / f"ckpt-{c}")
            shutil.copyfile(a.src / f"dev_select/lora/ckpt-{c}.jsonl", run / f"dev_select/lora/ckpt-{c}.jsonl")
    st = json.loads((lora / "state.json").read_text())
    if st.get("outcome") == "completed" and st["step"] == 40:
        shutil.copyfile(lora / "state.json", lora / "state_completed40.json")
        for k in ("outcome", "d6", "checkpoint_eval_sec_sha256"):
            st.pop(k, None)
        grpo._atomic(lora / "state.json", st)
        r = json.loads((lora / "run.json").read_text())
        r["grpo_budget"]["plan"]["steps"] = a.extend  # the budget plan binds steps; record the change
        r.setdefault("posthoc_extend", []).append({"from": 40, "to": a.extend})
        grpo._atomic(lora / "run.json", r)


stage()
if a.extend:
    prepare_extend()

os.environ.update(CMSI_GROUP=f"posthoc_lr_{a.lr:g}", CMSI_N_ALIVE="1", CMSI_F="0.85", CMSI_PROCS="0")

LR, EXT = a.lr, a.extend
if EXT:
    assert EXT > 40 and EXT % 20 == 0
    rules.CANDS = tuple(sorted(set(rules.CANDS) | set(range(60, EXT + 1, 20))))

_bound = grpo._bound_config
def bound_config(cfg):  # P1
    config = _bound(cfg)
    g = {**config["grpo"], "lr": LR}
    if EXT:
        g["steps"] = EXT
    return {**config, "grpo": g}
grpo._bound_config = bound_config

_opts = grpo._training_options
def training_options(config):  # P4: same checks with steps clamped to the registered 40
    if EXT:
        _opts({**config, "grpo": {**config["grpo"], "steps": 40}})
        return config["grpo"]
    return _opts(config)
grpo._training_options = training_options

grpo._gate = lambda ctx, full: {}  # P2

E0 = json.loads((R1M / "lora/state.json").read_text())["evals"]["0"]
E0_BYTES = grpo._json_bytes(E0)

_sched = grpo._scheduled_boundary
def scheduled_boundary(ctx, state):  # P3
    if state["step"] == 0 and "0" not in state["evals"]:
        grpo._save_checkpoint(ctx, state)
        state["evals"]["0"] = json.loads(E0_BYTES)
        ctx.verified[ctx.arm, 0] = state["evals"]["0"]
        run_json = ctx.arm_dir / "run.json"
        runio.record_run(run_json, "checkpoint_eval_sec", {"ckpt": 0, "sec": 0.0})
        runio.record_run(run_json, "posthoc_e0", {"source": "runs/r1m/lora/state.json evals[0]",
                                                 "state_sha256": sha(R1M / "lora/state.json")})
        return
    _sched(ctx, state)
grpo._scheduled_boundary = scheduled_boundary

_ve = grpo._verified_eval
def verified_eval(ctx, arm, ckpt, expected):  # P3
    if ckpt == 0:
        if grpo._json_bytes(expected) != E0_BYTES:
            grpo._stop("DEV_PLAN_MISMATCH", "posthoc E0 differs from r1m")
        ctx.verified[arm, 0] = expected
        return expected
    return _ve(ctx, arm, ckpt, expected)
grpo._verified_eval = verified_eval

sys.argv = ["cmsi.grpo", "--run-dir", str(run), "--arm", "lora"] + (["--resume"] if (run / "lora/state.json").exists() else [])
print("POSTHOC_START", json.dumps({"lr": LR, "extend": EXT, "cands": rules.CANDS, "argv": sys.argv}), flush=True)
grpo.main()
print("POSTHOC_DONE", flush=True)
