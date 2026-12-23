"""LoRA-only training at the tuned rate for training seeds 1 and 2 (Section 4.6)."""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path

DRIVE = Path(os.environ["CMSI_DRIVE"])
LR, E0_J = 1e-4, {1: [143, 800], 2: [135, 800]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True, choices=(1, 2))
ap.add_argument("--sft-adapter", type=Path, default=None, help="seed 2: reproduced adapter_model.safetensors (sha must equal sft_done.json)")
a = ap.parse_args()
SRC, run = DRIVE / f"runs/r1s{a.seed}", DRIVE / f"runs/posthoc/slr_s{a.seed}"
from cmsi import grpo, rules, runio  # noqa: E402

cfg0 = json.loads((SRC / "config.json").read_bytes())
assert cfg0["grpo"]["training_seed"] == a.seed and "lr" not in cfg0["grpo"], cfg0["grpo"]
E0 = json.loads((SRC / "lora/state.json").read_text())["evals"]["0"]
assert E0["J"] == E0_J[a.seed], E0["J"]
done = json.loads((SRC / "lora/sft_done.json").read_bytes())
assert done["config_sha256"] == sha(SRC / "config.json")


def stage():
    (run / "dev_select").mkdir(parents=True, exist_ok=True)
    (run / "lora/sft").mkdir(parents=True, exist_ok=True)
    for rel in ("config.json", "dev_select/eval_plan.json"):
        if not (run / rel).exists():
            shutil.copyfile(SRC / rel, run / rel)
    if not (run / "lora/sft_done.json").exists():
        shutil.copytree(SRC / "lora/sft/final", run / "lora/sft/final", dirs_exist_ok=True)
        if a.sft_adapter is not None:
            shutil.copyfile(a.sft_adapter, run / "lora/sft/final/adapter_model.safetensors")
        shutil.copyfile(SRC / "lora/sft_done.json", run / "lora/sft_done.json")
    for f in done["files"]:
        assert sha(run / "lora/sft/final" / f["path"]) == f["sha256"], ("SFT file", f["path"])
    meta = run / "posthoc.json"
    meta.write_text(json.dumps({"status": "post hoc", "seed": a.seed, "lr": LR, "source": str(SRC), "config_sha256": sha(run / "config.json"),
        "sft_done_sha256": sha(run / "lora/sft_done.json"), "sft_adapter_source": str(a.sft_adapter) if a.sft_adapter else "runs/r1s1",
        "wrapper_sha256": sha(__file__), "patches": ["P1 lr inject", "P2 gate skipped", f"P3 E0 reused from r1s{a.seed} lora"]}, indent=1))


stage()
os.environ.update(CMSI_GROUP=f"posthoc_slr_s{a.seed}", CMSI_N_ALIVE="1", CMSI_F="0.85", CMSI_PROCS="0")

_bound = grpo._bound_config
def bound_config(cfg):  # P1
    config = _bound(cfg)
    return {**config, "grpo": {**config["grpo"], "lr": LR}}
grpo._bound_config = bound_config
grpo._gate = lambda ctx, full: {}  # P2

E0_BYTES = grpo._json_bytes(E0)
_sched = grpo._scheduled_boundary
def scheduled_boundary(ctx, state):  # P3
    if state["step"] == 0 and "0" not in state["evals"]:
        grpo._save_checkpoint(ctx, state)
        state["evals"]["0"] = json.loads(E0_BYTES)
        ctx.verified[ctx.arm, 0] = state["evals"]["0"]
        run_json = ctx.arm_dir / "run.json"
        runio.record_run(run_json, "checkpoint_eval_sec", {"ckpt": 0, "sec": 0.0})
        runio.record_run(run_json, "posthoc_e0", {"source": f"runs/r1s{a.seed}/lora/state.json evals[0]", "state_sha256": sha(SRC / "lora/state.json")})
        return
    _sched(ctx, state)
grpo._scheduled_boundary = scheduled_boundary

_ve = grpo._verified_eval
def verified_eval(ctx, arm, ckpt, expected):  # P3
    if ckpt == 0:
        if grpo._json_bytes(expected) != E0_BYTES:
            grpo._stop("DEV_PLAN_MISMATCH", "posthoc E0 differs from source")
        ctx.verified[arm, 0] = expected
        return expected
    return _ve(ctx, arm, ckpt, expected)
grpo._verified_eval = verified_eval

sys.argv = ["cmsi.grpo", "--run-dir", str(run), "--arm", "lora"] + (["--resume"] if (run / "lora/state.json").exists() else [])
print("POSTHOC_START", json.dumps({"seed": a.seed, "lr": LR, "cands": rules.CANDS, "argv": sys.argv}), flush=True)
grpo.main()
print("POSTHOC_DONE", flush=True)
