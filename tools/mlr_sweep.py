"""Monitor-model learning-rate search (Section 4.6)."""
import os

os.environ["OMP_NUM_THREADS"] = "1"

import argparse, hashlib, json, shutil, sys  # noqa: E402
from pathlib import Path  # noqa: E402

DRIVE = Path(os.environ["CMSI_DRIVE"])
R1M = DRIVE / "runs/r1m"
ARM = "monitor"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# argument parsing, staging, patches and training run only under the __main__ guard.
def main():
    global a, run

    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args()
    run = a.run_dir
    from cmsi import grpo, runio  # noqa: E402  (env vars are read only at train time)
    assert run.is_absolute() and "posthoc" in run.parts, run

    def stage():
        """Place the r1m GRPO inputs in the new run dir (idempotent)."""
        run.mkdir(parents=True, exist_ok=True)
        if not (run / "config.json").exists():
            shutil.copyfile(R1M / "config.json", run / "config.json")
        (run / "dev_select").mkdir(exist_ok=True)
        if not (run / "dev_select/eval_plan.json").exists():
            shutil.copyfile(R1M / "dev_select/eval_plan.json", run / "dev_select/eval_plan.json")
        (run / ARM).mkdir(exist_ok=True)
        if not (run / ARM / "sft_done.json").exists():
            shutil.copytree(R1M / ARM / "sft/final", run / ARM / "sft/final", dirs_exist_ok=True)
            shutil.copyfile(R1M / ARM / "sft_done.json", run / ARM / "sft_done.json")
        meta = run / "posthoc.json"
        rec = json.loads(meta.read_text()) if meta.exists() else {}
        rec.update(status="post hoc", arm=ARM, lr=a.lr, lr_mods="registered default 1e-4 (config has no lr_mods)", source=str(R1M),
                   config_sha256=sha(run / "config.json"), sft_done_sha256=sha(run / ARM / "sft_done.json"),
                   wrapper_sha256=sha(__file__), cmsi_procs=os.environ["CMSI_PROCS"], omp=os.environ["OMP_NUM_THREADS"],
                   patches=["P1 lr inject (LoRA group only)", "P2 gate skipped", "P3 E0 reused from r1m monitor"])
        meta.write_text(json.dumps(rec, indent=1))

    os.environ.update(CMSI_GROUP=f"posthoc_mlr_{a.lr:g}", CMSI_N_ALIVE="1", CMSI_F="0.85",
                      CMSI_PROCS=str(min((os.cpu_count() or 2) - 1 - 1, 8)))
    assert int(os.environ["CMSI_PROCS"]) > 0
    stage()

    LR = a.lr
    _bound = grpo._bound_config
    def bound_config(cfg):  # P1
        config = _bound(cfg)
        assert "lr_mods" not in config["grpo"]  # modulator group stays at the _initialize_arm default 1e-4
        return {**config, "grpo": {**config["grpo"], "lr": LR}}
    grpo._bound_config = bound_config

    grpo._gate = lambda ctx, full: {}  # P2

    E0 = json.loads((R1M / ARM / "state.json").read_text())["evals"]["0"]
    E0_BYTES = grpo._json_bytes(E0)

    _sched = grpo._scheduled_boundary
    def scheduled_boundary(ctx, state):  # P3
        if state["step"] == 0 and "0" not in state["evals"]:
            grpo._save_checkpoint(ctx, state)
            state["evals"]["0"] = json.loads(E0_BYTES)
            ctx.verified[ctx.arm, 0] = state["evals"]["0"]
            run_json = ctx.arm_dir / "run.json"
            runio.record_run(run_json, "checkpoint_eval_sec", {"ckpt": 0, "sec": 0.0})
            runio.record_run(run_json, "posthoc_e0", {"source": f"runs/r1m/{ARM}/state.json evals[0]",
                                                     "state_sha256": sha(R1M / ARM / "state.json")})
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

    sys.argv = ["cmsi.grpo", "--run-dir", str(run), "--arm", ARM] + (["--resume"] if (run / ARM / "state.json").exists() else [])
    print("POSTHOC_START", json.dumps({"lr": LR, "procs": os.environ["CMSI_PROCS"], "argv": sys.argv}), flush=True)
    grpo.main()
    print("POSTHOC_DONE", flush=True)


if __name__ == "__main__":
    main()
