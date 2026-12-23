"""Inference-time ablations and extra samples (Section 4.6, Table 4)."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cmsi import batchplan, devsel, evalrun, inject, specgen, statesrc
from cmsi.confirmrun import _o8_rows

VARIANTS = ("none", "mod_off", "const_state", "zero_c123", "zero_count", "other_spec")
PAIR_SEED = 20261207
PHASE = "confirm"


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def pairing(canons, layers, cluster):
    out = {}
    for k in range(1, 6):
        cs = sorted(c for c in canons if layers[c] == k)
        for tries in range(100):
            perm = [cs[i] for i in np.random.Generator(np.random.PCG64(PAIR_SEED + 1000 * k + tries)).permutation(len(cs))]
            pairs = {perm[i]: perm[(i + 1) % len(perm)] for i in range(len(perm))}
            if all(cluster[a] != cluster[b] for a, b in pairs.items()):
                out.update(pairs)
                break
        else:
            raise SystemExit("PAIRING_FAILED")
    return out


def wrap_source(src, variant):
    if variant in ("none", "other_spec"):
        return src
    orig = src.step
    if variant == "const_state":
        cache = {}

        def step(live, out_ids):
            if not cache:
                assert all(len(out_ids[i]) == 0 for i in live) and len(live) == len(out_ids)
                C, Fm = orig(live, out_ids)
                cache["v"] = (C.clone(), Fm.clone())
            C, Fm = cache["v"]
            return C.clone(), Fm.clone()
    else:
        def step(live, out_ids):
            C, Fm = orig(live, out_ids)
            if variant == "zero_c123":
                Fm[..., 0:3] = 0
            elif variant == "zero_count":
                Fm[..., 3:7] = 0
                C[...] = 0
            return C, Fm
    src.step = step
    return src


def load_plan_batches(plan_file, samples):
    shared = json.loads(Path(plan_file).read_bytes())
    changes = shared.get("batch_change", [])
    active = changes[-1]["after"] if changes else shared
    out = []
    for batch in active["batch_plan"]:
        units = [(c, k, s) for c, k, base in batch for s in samples if s % 4 == base]
        if units:
            out.append(units)
    return out, sha_file(plan_file)


def done_units(path):
    if not path.exists():
        return {}
    rows, tail = _o8_rows(path.read_bytes(), path.name)
    if tail:
        raw = path.read_bytes()
        path.write_bytes(raw[: raw.rfind(b"\n") + 1])
    return {devsel._unit_of(r): r for r in rows}


def append_rows(path, rows):
    with open(path, "ab") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n")
        f.flush()
        os.fsync(f.fileno())


def code_sha():
    root = Path(evalrun.__file__).parent
    out = {"posthoc_eval.py": sha_file(__file__)}
    for f in ("evalrun.py", "devsel.py", "inject.py", "statesrc.py", "monitors.py", "score.py", "sampling.py", "seed.py", "specgen.py"):
        out["cmsi/" + f] = sha_file(root / f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path, help="config·명세·tokenizer 출처(보통 runs/r1m)")
    ap.add_argument("--arm", required=True, choices=("monitor", "donor", "lora"))
    ap.add_argument("--ckpt", required=True, type=int)
    ap.add_argument("--samples", required=True, help="예 0,1,2,3 또는 4,5,6,7")
    ap.add_argument("--variant", default="none", choices=VARIANTS)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--plan-file", type=Path, default=None, help="기본 run-dir/confirm/eval_plan.json")
    ap.add_argument("--replan", action="store_true",
                    help="표본 일부만 돌릴 때 원 계획의 예산(f_plan·cuda_total·B_eval·max_prompt·max_new)으로 batchplan.plan_eval을 다시 돌려 묶음을 채운다")
    ap.add_argument("--batches", default=None, help="계획 묶음 번호 목록(재현 점검용), 기본 전부")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--ckpt-root", type=Path, default=None, help="체크포인트가 있는 다른 run 디렉터리")
    ap.add_argument("--ckpt-rel", default=None, help="ckpt-root 기준 상대 경로(adapter 폴더)")
    ap.add_argument("--sft-rel", default=None, help="ckpt-root 기준 SFT 최종 adapter 상대 경로(먼저 병합)")
    ap.add_argument("--load-threads", type=int, default=None,
                    help="모델 적재(CPU LoRA 병합) torch 스레드 수. 기본: monitor·donor 1(OMP_NUM_THREADS=1), lora 6(OMP 미설정)")
    ap.add_argument("--max-new", type=int, default=None, help="연기 시험 전용(본 실행에서 쓰지 않음)")
    ap.add_argument("--repro-ledger", type=Path, default=None, help="재현 점검: 기존 확증 장부와 resp_ids·score 대조")
    a = ap.parse_args()
    samples = [int(s) for s in a.samples.split(",")]
    if a.variant != "none" and a.arm != "monitor":
        raise SystemExit("variant는 monitor 갈래 전용")
    a.out.mkdir(parents=True, exist_ok=True)
    ledger = a.out / "ledger.jsonl"
    log = a.out / "batches.jsonl"

    route = evalrun._load_route(a.run_dir, PHASE, a.arm)
    m, plan = evalrun._load_request(a.run_dir, PHASE, a.arm, route)
    canons, layers = evalrun._population(PHASE, m)
    prepared = evalrun._prepare_rows(PHASE, a.arm, m, plan, canons, layers)
    tok, sampling, max_new = plan["tok"], plan["sampling"], a.max_new or plan["max_new"]
    reward_version = devsel._score_version(plan, "EVAL_PLAN_MISMATCH")

    load_threads = a.load_threads or (6 if a.arm == "lora" else 1)
    torch.set_num_threads(load_threads)
    if a.ckpt_rel is None:
        ev = evalrun._read_checkpoint_evidence(PHASE, a.arm, a.ckpt, plan)
        sel_path = a.run_dir / "post_select.json"
        selected = None
        if sel_path.exists():
            item = json.loads(sel_path.read_bytes())["arms"].get(a.arm, {})
            selected = item.get("ckpt") == a.ckpt and item.get("checkpoint_sha256") == ev["checkpoint_sha256"]
        model, mods = evalrun._load_model(ev, plan)
        ckpt_info = {"checkpoint": ev["checkpoint"], "checkpoint_sha256": ev["checkpoint_sha256"],
                     "evals_sha256": ev["evals_sha256"], "matches_post_select": selected}
    else:
        root = a.ckpt_root or a.run_dir
        ev = {"arm": a.arm, "checkpoint": a.ckpt_rel, "evals_sha256": "override" if a.sft_rel else None}
        lp = {"config_body": plan["config_body"], "root": str(root), "device": plan["device"],
              "_checkpoint_checks": {("sft", a.arm): (a.sft_rel, None, None)}}
        model, mods = evalrun._load_model(ev, lp)
        inv = evalrun._tree_inventory(evalrun._checkpoint_path(root, a.ckpt_rel))
        sft_inv = evalrun._tree_inventory(evalrun._checkpoint_path(root, a.sft_rel)) if a.sft_rel else None
        ckpt_info = {"root": str(root), "checkpoint": a.ckpt_rel, "checkpoint_sha256": devsel._digest(inv),
                     "sft": a.sft_rel, "sft_sha256": devsel._digest(sft_inv) if sft_inv else None}

    torch.set_num_threads(1)
    pool = None
    src_factory = None
    if a.arm == "monitor" and a.variant != "mod_off":
        torch.set_num_threads(2)
        pool = statesrc._make_monitor_pool(a.procs, tok)
        src_factory = evalrun._source_factory(plan, pool)
    elif a.arm == "donor":
        evalrun._bind_execution
        raise SystemExit("donor 미지원")
    if a.variant == "mod_off":
        mods = None

    partner = None
    if a.variant == "other_spec":
        partner = pairing(canons, layers, m.cluster)
        (a.out / "pairing.json").write_text(json.dumps(partner, sort_keys=True), encoding="utf-8")
        state_prepared = {(c, layers[c]): {**prepared[(c, layers[c])], "ids": prepared[(partner[c], layers[c])]["ids"],
                                           "kwargs": prepared[(partner[c], layers[c])]["kwargs"]} for c in canons}
    else:
        state_prepared = prepared

    plan_file = a.plan_file or (a.run_dir / "confirm" / "eval_plan.json")
    batches, plan_sha = load_plan_batches(plan_file, samples)
    replan_sha = None
    if a.replan:
        shared = json.loads(Path(plan_file).read_bytes())
        act = shared["batch_change"][-1]["after"] if shared.get("batch_change") else shared
        prompts_ = [{"canon": c, "k": layers[c], "sample": s, "n_tok": prepared[(c, layers[c])]["n_tok"]} for c in canons for s in samples]
        plan_, replan_sha = batchplan.plan_eval(prompts_, act["f_plan"], act["cuda_total"], act["R_train"], act["B_eval"],
                                                act["max_prompt"], act["max_new"])
        batches = [[tuple(u) for u in b] for b in plan_]
    index = list(range(len(batches)))
    if a.batches:
        index = [int(i) for i in a.batches.split(",")]
    gpu = torch.cuda.get_device_name(0)
    meta = {"status": "post hoc", "args": {k: str(v) for k, v in vars(a).items()}, "samples": samples, "variant": a.variant,
            "arm": a.arm, "ckpt": a.ckpt, "ckpt_info": ckpt_info, "sampling": sampling, "max_new": max_new,
            "reward_version": reward_version, "load_threads": load_threads, "gpu": gpu, "torch": str(torch.__version__), "procs": a.procs,
            "plan_file": str(plan_file), "plan_sha256": plan_sha, "replan_sha256": replan_sha, "n_batches": len(index),
            "n_units": sum(len(batches[i]) for i in index),
            "config_sha256": plan["config_sha256"], "manifest_sha256": m.hashes["manifest"],
            "pair_seed": PAIR_SEED if partner else None,
            "pairing_sha256": sha_file(a.out / "pairing.json") if partner else None, "code_sha256": code_sha()}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    done = done_units(ledger)
    t_all = time.time()
    for n_b, bi in enumerate(index):
        units = [(a.arm, a.ckpt, c, k, s) for c, k, s in batches[bi]]
        if all(u in done for u in units):
            continue
        t0 = time.time()
        prompts = [prepared[u[2:4]]["prompt"] for u in units]
        seeds = [evalrun._unit_seed(PHASE, *u[2:]) for u in units]
        source = None
        if src_factory is not None:
            source = wrap_source(devsel._make_source(a.arm, units, state_prepared, src_factory, m), a.variant)
        timing = {}
        _, responses = inject.generate(model, tok, prompts, source=source, mods=mods if source is not None else None,
                                       max_new_tokens=max_new, sampling=sampling, unit_seeds=seeds, timing=timing)
        blocks = {"device": {"name": gpu}, "software": plan["software"], "batch": devsel._batch_slots(units, prepared),
                  "engine": "hf_eager"}
        signature = devsel._digest(blocks)
        rows = []
        for u, seed_, resp in zip(units, seeds, responses, strict=True):
            if u in done:
                continue
            row = devsel._score_row(u, seed_, prepared[u[2:4]], resp, signature, tok, None, code="EVAL_PLAN_MISMATCH",
                                    store_prompt=True, reward_version=reward_version)
            row.update(phase=PHASE, run_env="thunder_posthoc", variant=a.variant, posthoc=True)
            rows.append(row)
        append_rows(ledger, rows)
        done.update({devsel._unit_of(r): r for r in rows})
        wall = time.time() - t0
        rec = {"batch": bi, "n": len(units), "wall_sec": wall, "gen_sec": timing.get("gen_sec"),
               "mon_sec": timing.get("mon_sec"), "gpu_sec": timing.get("gpu_sec"), "n_steps": timing.get("n_steps"),
               "max_resp": max(map(len, responses)), "t": time.time()}
        append_rows(log, [rec])
        print(json.dumps({"progress": f"{n_b + 1}/{len(index)}", "rows_done": len(done), **rec}), flush=True)
    if pool is not None:
        pool.close()
        pool.join()

    want = {(a.arm, a.ckpt, c, k, s) for i in index for c, k, s in batches[i]}
    missing = want - done.keys()
    result = {"complete": not missing, "n_rows": len(want & done.keys()), "missing": len(missing),
              "ledger_sha256": sha_file(ledger), "elapsed_sec": time.time() - t_all}
    if a.repro_ledger:
        orig, _ = _o8_rows(a.repro_ledger.read_bytes(), a.repro_ledger.name)
        orig = {devsel._unit_of(r): r for r in orig}
        cmp = {"n": 0, "tokens_equal": 0, "score_equal": 0, "J_equal": 0, "P_equal": 0, "first_diverge_pos": []}
        for u in sorted(want):
            o, r = orig[u], done[u]
            cmp["n"] += 1
            eq = o["resp_ids"] == r["resp_ids"]
            cmp["tokens_equal"] += eq
            cmp["score_equal"] += o["score"] == r["score"]
            cmp["J_equal"] += o["score"]["J"] == r["score"]["J"]
            cmp["P_equal"] += o["score"]["P"] == r["score"]["P"]
            assert o["seed"] == r["seed"] and o["prompt"] == r["prompt"], "seed/prompt mismatch"
            if not eq:
                pos = next((i for i, (x, y) in enumerate(zip(o["resp_ids"], r["resp_ids"])) if x != y),
                           min(len(o["resp_ids"]), len(r["resp_ids"])))
                cmp["first_diverge_pos"].append(pos)
        cmp["first_diverge_pos"].sort()
        cmp["orig_ledger_sha256"] = sha_file(a.repro_ledger)
        result["repro"] = cmp
    (a.out / "done.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("DONE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
