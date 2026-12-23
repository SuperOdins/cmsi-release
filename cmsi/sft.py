"""Supervised fine-tuning with teacher-forced monitor states (Section 3.5)."""
import argparse
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
import json
from math import isfinite
import multiprocessing
from multiprocessing.connection import wait
import os
from pathlib import Path, PurePosixPath
import pickle
from random import Random
import re
import tempfile
from time import perf_counter, process_time
from zipfile import BadZipFile

import peft
import torch
import transformers

from . import bank, boot, boxed as an1, content, fz, gsm8k, inject, manifest, monitors, runio, specgen, w1
from .rules import ARMS


_BASE = {"model": "Qwen/Qwen3-0.6B", "revision": "c1899de289a04d12100db370d81485cdf75e47ca"}
_MODULATOR_WIDTH = 256
_ENCODER_PARAMETER_SHAPES = {
    "enc.kind.weight": (len(monitors.TYPES), _MODULATOR_WIDTH),
    "enc.mon.0.weight": (_MODULATOR_WIDTH, _MODULATOR_WIDTH + monitors.N_FEAT),
    "enc.mon.0.bias": (_MODULATOR_WIDTH,),
    "enc.mon.2.weight": (_MODULATOR_WIDTH, _MODULATOR_WIDTH),
    "enc.mon.2.bias": (_MODULATOR_WIDTH,),
    "enc.cnt.0.weight": (_MODULATOR_WIDTH, monitors.N_COUNTER),
    "enc.cnt.0.bias": (_MODULATOR_WIDTH,),
    "enc.cnt.2.weight": (_MODULATOR_WIDTH, _MODULATOR_WIDTH),
    "enc.cnt.2.bias": (_MODULATOR_WIDTH,),
}
_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_PLAN_ROW = ("canon", "row_key", "k", "sample", "spec_hash", "prompt_protocol", "prompt_ids", "resp_ids")
_RECORD_SETTINGS = ("base", "seed", "lora", "optimizer", "scheduler", "tokens", "accum")
_RUNTIME_SETTINGS = ("sft_cfg_sha256", "alloc_conf", "fraction", "execution", "wall_shared")
_STATE_DTYPES = (torch.float32, torch.float32, torch.int64, torch.float32)
_EXIT_CODES = frozenset({
    "F0_STALE", "FZ_STALE", "FRACTION_MISMATCH", "ALLOC_CONF_MISMATCH", "BANK_STALE",
    "MANIFEST_STALE", "MANIFEST_BK2", "QA_KEY", "GUARD_SPLIT", "GUARD_PHASE", "GUARD_UNKNOWN",
    "CONFIRM_KEY", "CONFIRM_LOCAL",
    "GSM8K_STALE", "GOLD_FORMAT", "PROTOCOL_NOT_ALLOWED", "K_SPEC_MISMATCH", "W1_STALE",
    "W1_NOT_PASSED", "PROMPT_MISMATCH", "PROMPT_TOO_LONG", "K0_PHASE", "K0_SPEC_NONEMPTY",
    "K0_KEY_NOT_ALLOWED", "K0_ROWKEY", "K0_PROMPT_MISMATCH", "TOKENS_LT_EXAMPLE",
    "SFT_PLAN_MISMATCH", "SFT_CHECKPOINT_STALE", "D2_FAIL",
})
_MISSING_PATH = (FileNotFoundError, IsADirectoryError, NotADirectoryError)


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(raw):
    return sha256(raw).hexdigest()


def _stop(code, detail):
    raise SystemExit(f"{code}: {detail}")


def _load_json(raw, code, detail):
    def unique(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("duplicate key")
        return value

    def nonfinite(token):
        raise ValueError(f"non-finite JSON number {token}")

    try:
        return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)
    except (UnicodeDecodeError, ValueError):
        _stop(code, detail)


def _record(raw, code, detail):
    result = _load_json(raw, code, detail)
    if not isinstance(result, dict):
        _stop(code, detail)
    return result


def _atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    try:
        with os.fdopen(fd, "wb") as stream:
            if stream.write(data) != len(data):
                raise OSError("short SFT metadata write")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    except OSError:
        try:
            Path(name).unlink(missing_ok=True)
        except OSError:
            pass  # Preserve the original write or replace error.
        raise


def _relative(root, value, code, detail):
    if not isinstance(value, str) or not value or any(ch in value for ch in ("\\", ":", "\0")):
        _stop(code, detail)
    ref = PurePosixPath(value)
    if ref.is_absolute() or not ref.parts or ".." in ref.parts or ref.as_posix() != value:
        _stop(code, detail)
    out = root.joinpath(*ref.parts)
    if not out.resolve().is_relative_to(root.resolve()):
        _stop(code, detail)
    return out


def _registered_path(root, value, code, detail):
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str) or not value:
        _stop(code, detail)
    path = Path(value)
    return path if path.is_absolute() else _relative(root, value, code, detail)


def _bound(root, entry, code, detail, *, relative=False):
    if not isinstance(entry, dict):
        _stop(code, detail)
    resolver = _relative if relative else _registered_path
    path = resolver(root, entry.get("path"), code, detail)
    try:
        raw = path.read_bytes()
    except _MISSING_PATH:
        _stop(code, detail)
    digest = _sha(raw)
    if digest != entry.get("sha256"):
        _stop(code, detail)
    return path, raw, digest


@dataclass
class _TeacherSnapshot:
    rows: list
    m: object
    train_path: Path
    k0_keys: frozenset
    trajectories: dict
    donor_table: dict
    shas: dict


def _state_values(values, length, k, code):
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        _stop(code, "state tuple")
    try:
        tensors = tuple(torch.as_tensor(value) for value in values)
    except (TypeError, ValueError):
        _stop(code, "state arrays")
    if length is None and tensors[0].ndim:
        length = tensors[0].shape[0]
    shapes = ((length, monitors.N_COUNTER), (length, k, monitors.N_FEAT), (k,), (k,))
    if tuple(t.shape for t in tensors) != shapes:
        _stop(code, "state shape")
    if tuple(t.dtype for t in tensors) != _STATE_DTYPES or any(t.device.type != "cpu" for t in tensors):
        _stop(code, "state dtype or device")
    return tensors


def _check_teacher_states(rows, index, trajectories, table, clusters):
    expected = {row["canon"]: row["k"] for row in rows}
    if (not isinstance(index, dict) or index.get("kind") != "teacher" or index.get("k") != expected
            or set(trajectories) != set(expected)):
        _stop("BANK_STALE", "teacher state index")
    if len(expected) != len(rows) or set(table) != {row["row_key"] for row in rows}:
        _stop("BANK_STALE", "teacher receiver keys")
    for row in rows:
        canon, k = row["canon"], row["k"]
        _state_values(trajectories[canon], len(row["resp_ids"]) + 1, k, "BANK_STALE")
        source = table[row["row_key"]]
        if source not in expected or expected[source] != k:
            _stop("BANK_STALE", "teacher donor canon or k")
        if canon not in clusters or source not in clusters or clusters[canon] == clusters[source]:
            _stop("BANK_STALE", "teacher donor cluster")


def _read_teacher_snapshot(run_dir, config, config_sha, f0b, f0b_sha):
    inputs = config["inputs"]
    f2_ref = inputs.get("f2")
    if not isinstance(f2_ref, dict):
        _stop("BANK_STALE", "SFT F2 binding")
    f2_path = _registered_path(run_dir, f2_ref.get("path"), "BANK_STALE", "SFT F2 path")
    rows, k0_keys, bindings = bank.read_sft_inputs(f2_path, f0b_sha)
    if (not bindings.get("f2_sha256") or bindings["f2_sha256"] != f2_ref.get("sha256")
            or bindings.get("f0b_sha256") != f0b_sha):
        _stop("BANK_STALE", "SFT F2 or F0b digest")
    index, trajectories, table, publication = bank.read_prepared_teacher(run_dir, bindings, config_sha)
    # The publication may expose the validated complete.json bindings as one member.
    published_inputs = publication.get("bindings", publication)
    m = manifest.load(_registered_path(run_dir, inputs.get("drive_root"), "BANK_STALE", "manifest root"))
    train_path = _registered_path(run_dir, inputs.get("train_path"), "BANK_STALE", "registered train")
    if (published_inputs.get("config_sha256") != config_sha
            or published_inputs.get("manifest_sha256") != m.hashes["manifest"]
            or published_inputs.get("train_sha256") != gsm8k.TRAIN_SHA):
        _stop("BANK_STALE", "SFT publication or train binding")
    _check_teacher_states(rows, index, trajectories, table, m.cluster)
    shas = {**bindings, "manifest_sha256": m.hashes["manifest"], "train_sha256": gsm8k.TRAIN_SHA,
            "state_sha256": publication["state_sha256"], "sft_donors_sha256": publication["sft_donors_sha256"]}
    return _TeacherSnapshot(rows, m, train_path, k0_keys, trajectories, table, shas)


def _local_ws2_context(run_dir, inputs, f0b_path, f0b, k0_keys):
    tab = {"scope": "local", "k0_keys": k0_keys}
    # Leave unverifiable bindings absent so ws_check keeps protocol/structure and k=0 precedence.
    try:
        _, raw, digest = _bound(run_dir, {"path": inputs.get("f0a"), "sha256": f0b.get("f0a_sha")},
                                "F0_STALE", "SFT F0a")
        tab.update(f0a=_record(raw, "F0_STALE", "SFT F0a"), f0a_sha=digest)
    except SystemExit as error:
        if not str(error).startswith("F0_STALE:"):
            raise
    passes = f0b.get("passes")
    local = passes.get("local") if isinstance(passes, dict) else None
    if not isinstance(local, dict):
        return tab
    try:
        _, raw, _ = _bound(f0b_path.parent, {"path": local.get("ref"), "sha256": local.get("sha")},
                           "W1_STALE", "SFT local W1 table", relative=True)
        rows = [(canon, int(k), spec_hash) for canon, k, spec_hash in
                (line.split("\t") for line in raw.decode("utf-8").splitlines())]
    except (UnicodeDecodeError, ValueError):
        return tab
    except SystemExit as error:
        if not str(error).startswith("W1_STALE:"):
            raise
        return tab
    passed = frozenset(rows)
    if len(rows) == len(passed) and all(key and 1 <= k <= 5 and digest for key, k, digest in rows):
        tab.update(pass_ref=local, passed=passed)
    return tab


def _authenticated_rows(snapshot, questions, tok, f0b, tab, arm):
    out = []
    for original in snapshot.rows:
        row = {**original, "question": questions[original["canon"]][0]}
        row["protocol"] = original.get("prompt_protocol")
        prompt_ids_out = {}
        w1.ws_check(row=row, phase="sft", arm=arm, f0b=f0b,
                    tab={**tab, "tok": tok, "prompt_ids_out": prompt_ids_out})
        if "prompt_ids" not in prompt_ids_out:
            raise RuntimeError("SFT ws_check did not provide the authenticated prompt IDs")
        out.append({**row, "prompt_ids": prompt_ids_out["prompt_ids"], "teacher_states": snapshot.trajectories})
    return out


def _setting(config, name):
    try:
        return config["sft"][name]
    except (KeyError, TypeError):
        _stop("SFT_PLAN_MISMATCH", f"missing SFT {name}")


def _verify_plan_file(root, ref, plan, digest, *, relative):
    _, raw, registered = _bound(root, ref, "SFT_PLAN_MISMATCH", "SFT plan file or digest", relative=relative)
    if registered != digest or raw != _json_bytes(plan):
        _stop("SFT_PLAN_MISMATCH", "SFT file differs from the plan for the applied inputs")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one registered v3 SFT arm")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=ARMS)
    args = parser.parse_args(argv)
    run_dir, arm = args.run_dir, args.arm
    if not run_dir.is_absolute():
        parser.error("--run-dir must be absolute")

    try:
        started = perf_counter()
        raw = (run_dir / "config.json").read_bytes()
        config_sha = _sha(raw)
        config = _record(raw, "F0_STALE", "SFT config")
        inputs = config["inputs"]
        f0b_path, raw, f0b_sha = _bound(run_dir, inputs.get("f0b"), "F0_STALE", "SFT F0b")
        f0b = _record(raw, "F0_STALE", "SFT F0b")
        tok_dir = _registered_path(run_dir, inputs.get("tokenizer_dir"), "F0_STALE", "SFT tokenizer")
        fz.assert_fresh(f0b, boot.ROOT, tok_dir)

        fraction = float(os.environ["CMSI_F"])
        boot.assert_fraction(os.environ["CMSI_GROUP"], int(os.environ["CMSI_N_ALIVE"]), fraction)
        boot.assert_alloc_conf()
        torch.cuda.set_per_process_memory_fraction(fraction)
        torch.set_num_threads(2)

        snapshot = _read_teacher_snapshot(run_dir, config, config_sha, f0b, f0b_sha)
        questions = gsm8k.qa([row["canon"] for row in snapshot.rows], "sft", snapshot.m, snapshot.train_path)
        tok = transformers.AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
        tab = _local_ws2_context(run_dir, inputs, f0b_path, f0b, snapshot.k0_keys)
        rows = _authenticated_rows(snapshot, questions, tok, f0b, tab, arm)
        examples = encode_all_v3(rows, tok, arm, snapshot.donor_table)

        seed = config.get("grpo", {}).get("training_seed", 0)
        plan, digest = sft_schedule(examples, _setting(config, "tokens"), _setting(config, "accum"), _setting(config, "epochs"),
                                    boxed_delim(examples, tok, config["sft"].get("boxed_delim_weight"),
                                                config["sft"].get("boxed_delim_scope")), seed=seed)
        _verify_plan_file(run_dir, _setting(config, "plan"), plan, digest, relative=True)
        interval = _setting(config, "checkpoint_every")
        if type(interval) is not int or interval <= 0:
            _stop("SFT_PLAN_MISMATCH", "invalid SFT checkpoint interval")
        execution = {"sequential": "solo", "concurrent": "concurrent"}.get(config.get("m0", {}).get("sft"))
        if execution is None:
            _stop("SFT_PLAN_MISMATCH", "missing registered SFT execution mode")
        fixture, fixture_sha = None, None
        if arm != "lora":
            fixture, fixture_sha = _registered_d2(
                run_dir, config["sft"].get("d2_fixture"), arm, f0b["fz"].get("tok:tokenizer.json"),
            )
        sched = {
            "plan": plan, "sft_cfg_sha256": digest, "training_seed": seed, "run_dir": run_dir, "attempt_id": config["attempt_id"],
            "config_sha256": config_sha, "inputs": {"f0b_sha256": f0b_sha, **getattr(snapshot, "shas", {})},
            "device": "cuda", "pad_id": tok.pad_token_id, "alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
            "fraction": fraction, "execution": execution, "wall_shared": execution == "concurrent",
            "d2_fixture": fixture, "d2_fixture_sha256": fixture_sha, "checkpoint_every": interval,
            "prepare_sec": perf_counter() - started,
        }
        train_sft(arm, examples, run_dir / arm / "sft", _BASE, sched)
    except SystemExit as error:
        code, _, detail = str(error).partition(":")
        if code in _EXIT_CODES and not _is_link(run_dir / arm):
            _atomic_bytes(run_dir / arm / "exit.json", _json_bytes({"code": code, "detail": detail.strip()}))
        raise
    return 0


def _monitor_trajectory(tok, job):
    ids, kwargs, response = job
    monitor = monitors.Monitors(ids, kwargs)
    prefixes = monitors.prefixes(tok, response)
    tensors = inject.pack([monitor], [prefixes], "cpu")
    return tuple(t[0].numpy() for t in tensors)


def _monitor_worker(tok, indexed_jobs, send):
    try:
        torch.set_num_threads(1)
        try:
            result = [(index, _monitor_trajectory(tok, job)) for index, job in indexed_jobs]
        except (ValueError, TypeError, LookupError, AssertionError, RuntimeError, OSError) as error:
            send.send((False, error))
        else:
            send.send((True, result))
    finally:
        send.close()


def _parallel_trajectories(tok, jobs, procs):
    ctx = multiprocessing.get_context("spawn")
    indexed = list(enumerate(jobs))
    count = min(procs, 8, len(jobs))
    old_omp = os.environ.get("OMP_NUM_THREADS")
    processes, pending, results = [], set(), {}
    completed = False
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        try:
            for rank in range(count):
                receive, send = ctx.Pipe(duplex=False)
                pending.add(receive)
                try:
                    child = ctx.Process(target=_monitor_worker, args=(tok, indexed[rank::count], send))
                    child.start()
                    processes.append(child)
                finally:
                    send.close()
        finally:
            if old_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = old_omp
        while pending:
            for receive in wait(pending):
                try:
                    ok, payload = receive.recv()
                except (EOFError, BrokenPipeError) as error:
                    raise RuntimeError("SFT monitor worker ended without returning a result") from error
                finally:
                    pending.remove(receive)
                    receive.close()
                if not ok:
                    raise payload
                results.update(payload)
        completed = True
    finally:
        for receive in pending:
            receive.close()
        for child in processes:
            if not completed and child.is_alive():
                child.terminate()
            child.join()
            child.close()
    return [results[i] for i in range(len(jobs))]


def _attach_state(example, source, values, *, donated, code="BANK_STALE"):
    n, k = example["n"], example["k"]
    c, fm, types, mask = _state_values(values, None, k, code)
    last = len(c) - 1
    if last < 0 or (not donated and last != n):
        _stop(code, "state trajectory length")
    fixed_count = 0
    if donated:
        take = torch.arange(n).clamp_(max=last)
        c, fm = c[take], fm[take]
        fixed_count = max(0, n - last - 1)
    else:
        c, fm = c[:n], fm[:n]
    example.update(C=c, Fm=fm, types=types, mmask=mask, source_canon=source,
                   fixed_count=fixed_count, live_count=n)


def encode_all_v3(rows, tok, arm, donor_table=None, procs=None) -> list:
    if arm not in ARMS:
        raise ValueError("unknown SFT arm")
    examples, pending, jobs = [], [], []
    for row in rows:
        prompt_ids = row["prompt_ids"] if "prompt_ids" in row else tok(
            inject.chat(tok, row["prompt"]), add_special_tokens=False,
        ).input_ids
        example = {key: row[key] for key in _PLAN_ROW if key != "prompt_ids"}
        example.update(prompt_ids=prompt_ids, P=len(prompt_ids), n=len(row["resp_ids"]))
        examples.append(example)
        if arm == "lora":
            continue
        if arm == "donor":
            source = (donor_table or {}).get(row["row_key"])
            trajectories = row.get("teacher_states", {})
            if source not in trajectories:
                _stop("BANK_STALE", "missing fixed donor trajectory")
            _attach_state(example, source, trajectories[source], donated=True)
        elif "teacher_states" in row:
            source = row["canon"]
            if source not in row["teacher_states"]:
                _stop("BANK_STALE", "missing teacher trajectory")
            _attach_state(example, source, row["teacher_states"][source], donated=False)
        else:
            bound = specgen.bind_question(row["ids"], row["kwargs"], row["question"])
            ids, kwargs, _ = monitors.monitor_spec(row["ids"], bound, "train")
            pending.append(example)
            jobs.append((ids, kwargs, row["resp_ids"]))
    if jobs:
        if procs is not None and procs > 1:
            computed = _parallel_trajectories(tok, jobs, procs)
        else:
            computed = [_monitor_trajectory(tok, job) for job in jobs]
        for example, values in zip(pending, computed, strict=True):
            _attach_state(example, example["canon"], values, donated=False)
    return examples


def sft_schedule(exs, tokens, accum, epochs=1, boxed=None, seed=0) -> tuple:
    if (not exs or any(type(v) is not int or v <= 0 for v in (tokens, accum, epochs))
            or type(seed) is not int or seed < 0):
        _stop("SFT_PLAN_MISMATCH", "SFT requires examples, positive integer tokens, accum and epochs, and an integer seed >= 0")
    lengths = [len(row["prompt_ids"]) + len(row["resp_ids"]) for row in exs]
    if max(lengths) > tokens:
        _stop("TOKENS_LT_EXAMPLE", f"{max(lengths)} > {tokens}")
    batches, batch = [], []
    for index in sorted(range(len(exs)), key=lengths.__getitem__):
        if batch and (len(batch) + 1) * lengths[index] > tokens:
            batches.append(batch)
            batch = []
        batch.append(index)
    batches.append(batch)
    packed, batches, windows = batches, [], []
    for epoch in range(epochs):
        order = list(packed)
        Random(1000003 * seed + epoch).shuffle(order)
        windows += [[len(batches) + first, len(batches) + min(first + accum, len(order))]
                    for first in range(0, len(order), accum)]
        batches += order
    rows = [{key: row[key] for key in _PLAN_ROW} for row in exs]
    plan = {
        "base": dict(_BASE), "epochs": epochs, "seed": 10 * seed, "tokens": tokens, "accum": accum,
        "rows_sha256": _sha(_json_bytes(rows)), "batches": batches, "windows": windows, "updates": len(windows),
        "lora": {"r": 16, "alpha": 32, "dropout": "0.05", "task": "CAUSAL_LM", "targets": list(_TARGETS)},
        "optimizer": {"name": "AdamW", "lora_lr": "0.0002", "mods_lr": "0.0005",
                      "weight_decay": "0", "clip_norm": "1"},
        "scheduler": {"name": "pilot2_lambda", "warmup_updates": max(1, len(windows) // 20)},
    }
    if boxed is not None:
        plan["boxed_delim"] = _boxed_record(exs, boxed)
    return plan, _sha(_json_bytes(plan))


_BOX = re.compile(r"\\+boxed\s*\{", re.I)


def _an1_box(text):
    if an1.boxed_num(text) is None:
        return None
    kept = []
    for match in _BOX.finditer(text):
        j, depth = match.end(), 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        if not depth and text[match.end():j - 1].strip():
            kept.append((match.start(), match.end(), j - 1))
    if len(kept) != 1:
        raise AssertionError("boxed delimiter scan disagrees with AN1")
    return kept[0]


BOXED_TAIL_STOP = "tail_stop_v1"


def _row_mask(tok, ids, tail=False):
    """Opening form, weighted response positions and skipped mixed tokens of one original response.

    tail (scope tail_stop_v1) widens the closing span from "}" to the end of the text, so the original tail after
    the box is weighted with it, and adds the saved final label when resp_ids[-1] is a registered STOP. STOP is
    not in content_text, so it is matched on the IDs; its position is a response label like any other."""
    text = content.content_text(tok, ids)
    box = _an1_box(text)
    if box is None:
        return None, [], 0
    known = {}

    def end(t):  # characters content_text yields for the first t tokens; token t covers [end(t), end(t + 1))
        if t not in known:
            head = content.content_text(tok, ids[:t])
            if not text.startswith(head):
                _stop("SFT_PLAN_MISMATCH", "boxed delimiter token alignment")
            known[t] = len(head)
        return known[t]

    def at(c):
        return bisect_right(range(1, len(ids) + 1), c, key=end)

    start, stop, close = box
    spans = ((start, stop), (close, len(text) if tail else close + 1))
    pos, skip = [], 0
    for t in sorted({t for lo, hi in spans for t in range(at(lo), at(hi - 1) + 1)}):
        if end(t) == end(t + 1):
            if tail and close < end(t) < len(text):
                pos.append(t)  # zero-width leading byte of a multi-byte tail character
            continue
        if any(lo <= end(t) and end(t + 1) <= hi for lo, hi in spans):
            pos.append(t)
        else:
            skip += 1  # delimiter mixed with digits or surrounding text in one token: no extra weight
    if tail and ids[-1] in content.STOP:
        pos.append(len(ids) - 1)
    return text[start:stop], pos, skip


def boxed_delim(exs, tok, weight, scope=None):
    if weight is None:
        return None
    if scope is not None and (not isinstance(scope, dict) or scope.get("version") != BOXED_TAIL_STOP):
        _stop("SFT_PLAN_MISMATCH", "boxed delimiter scope")
    mask = []
    for ex in exs:
        form, pos, skip = _row_mask(tok, ex["resp_ids"], scope is not None)
        mask.append({"row_key": ex["row_key"], "k": ex["k"], "form": form, "pos": pos, "skip": skip,
                     "labels": len(ex["resp_ids"])})
    if scope is None:
        return {"weight": weight, "mask": mask}
    digest = _sha(_json_bytes(mask))
    if scope.get("mask_sha256", digest) != digest:  # absent only in an unregistered preview (r0topup.preview_sft)
        _stop("SFT_PLAN_MISMATCH", "boxed delimiter mask differs from the registered mask SHA")
    return {"weight": weight, "mask": mask, "scope": BOXED_TAIL_STOP}


def _boxed_record(exs, boxed):
    weight, mask, scope = ((boxed.get("weight"), boxed.get("mask"), boxed.get("scope")) if isinstance(boxed, dict)
                           else (None, None, None))
    if (type(weight) is not int or weight < 1 or scope not in (None, BOXED_TAIL_STOP)
            or not isinstance(mask, list) or len(mask) != len(exs)
            or any(not isinstance(row, dict) or row.get("row_key") != ex["row_key"] or row.get("k") != ex["k"]
                   or row.get("labels") != len(ex["resp_ids"]) or type(row.get("skip")) is not int
                   or not isinstance(row.get("pos"), list) or row["pos"] != sorted(set(row["pos"]))
                   or any(type(p) is not int or not 0 <= p < row["labels"] for p in row["pos"])
                   for row, ex in zip(mask, exs))):
        _stop("SFT_PLAN_MISMATCH", "boxed delimiter weight or mask")
    rates = {"by_k": {}, "by_form": {}}
    for row in mask:
        for table, key in ((rates["by_k"], str(row["k"])), (rates["by_form"], row["form"] or "none")):
            applied, total = table.get(key, (0, 0))
            table[key] = [applied + bool(row["pos"]), total + 1]
    record = {"loss": "boxed_delim_ce_v1", "weight": weight, "mask": mask, "mask_sha256": _sha(_json_bytes(mask)),
              "applied": [sum(bool(row["pos"]) for row in mask), len(mask)],
              "skipped": sum(row["skip"] for row in mask), **rates}
    if scope is None:
        return record
    layers = {}  # per k: rows, valid labels, weighted labels, rows whose final STOP label is weighted, mixed skips
    for row, ex in zip(mask, exs):
        layer = layers.setdefault(str(row["k"]), {"rows": 0, "labels": 0, "weighted": 0, "stop": 0, "skip": 0})
        layer["rows"] += 1
        layer["labels"] += row["labels"]
        layer["weighted"] += len(row["pos"])
        layer["stop"] += ex["resp_ids"][-1] in content.STOP and row["labels"] - 1 in row["pos"]
        layer["skip"] += row["skip"]
    ended = sum(ex["resp_ids"][-1] in content.STOP for ex in exs)
    return {**record, "scope": scope, "layers": layers, "stop": [sum(v["stop"] for v in layers.values()), ended]}


def _delim_loss(model, args, rows, weight):
    """sum(w*CE)/sum(w) over this minibatch's shifted valid labels; rows holds (P, weighted response positions).

    Written as (S + (w-1)*S_d) / (N + (w-1)*D) with S the summed CE, so w=1 is the model's mean CE bit for bit."""
    logits = model(input_ids=args["input_ids"], attention_mask=args["attention_mask"]).logits.float()
    flat = logits.view(-1, logits.size(-1))
    labels = args["labels"]
    target = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].reshape(-1)
    total = torch.nn.functional.cross_entropy(flat, target, ignore_index=-100, reduction="sum")
    picks = torch.tensor([i * labels.size(1) + p + r - 1 for i, (p, pos) in enumerate(rows) for r in pos],
                         dtype=torch.int64, device=flat.device)
    extra = torch.nn.functional.cross_entropy(flat[picks], target[picks], reduction="sum")
    return (total + (weight - 1) * extra) / ((target != -100).sum() + (weight - 1) * picks.numel())


def _tokens(value):
    return isinstance(value, list) and bool(value) and all(type(token) is int and token >= 0 for token in value)


def _read_torch(raw, code, detail):
    try:
        return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    except (ValueError, RuntimeError, EOFError, pickle.UnpicklingError, BadZipFile):
        _stop(code, detail)


def _validate_state_examples(rows, code):
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        _stop(code, "missing probe rows")
    seen = set()
    for row in rows:
        key, k = row.get("row_key"), row.get("k")
        if not isinstance(key, str) or not key or key in seen or type(k) is not int or not 0 <= k <= 5:
            _stop(code, "probe row identity")
        seen.add(key)
        prompt, response = row.get("prompt_ids"), row.get("resp_ids")
        if not _tokens(prompt) or not _tokens(response) or row.get("P") != len(prompt) or row.get("n") != len(response):
            _stop(code, "probe token ranges")
        tensors = tuple(row.get(name) for name in ("C", "Fm", "types", "mmask"))
        if not all(torch.is_tensor(t) for t in tensors):
            _stop(code, "probe state tensors")
        c, fm, types, mask = _state_values(tensors, len(response), k, code)
        if (not torch.isfinite(c).all() or not torch.isfinite(fm).all()
                or not torch.all((types >= 0) & (types < len(monitors.TYPES))) or not torch.all(mask == 1)):
            _stop(code, "probe state values")


def _registered_d2(run_dir, ref, arm, tokenizer_sha):
    code = "D2_FAIL"
    _, raw, digest = _bound(run_dir, ref, code, "registered probe bytes", relative=True)
    artifact = _read_torch(raw, code, "registered probe format")
    if (not isinstance(artifact, dict) or type(artifact.get("seed")) is not int or artifact["seed"] != 0
            or not tokenizer_sha or artifact.get("tokenizer_sha256") != tokenizer_sha):
        _stop(code, "registered probe seed or tokenizer")
    fixture = artifact.get(arm)
    if not isinstance(fixture, dict) or set(fixture) != {"mixed", "k0"}:
        _stop(code, "missing arm probe")
    mixed, k0 = fixture["mixed"], fixture["k0"]
    _validate_state_examples(mixed, code)
    _validate_state_examples(k0, code)
    if ({row["k"] for row in mixed} != set(range(6)) or any(row["k"] != 0 for row in k0)
            or {i for row in mixed for i in row["types"].tolist()} != set(range(len(monitors.TYPES)))):
        _stop(code, "registered probe coverage")
    if arm == "donor":
        table = artifact.get("donor_table")
        if (not isinstance(table, dict) or artifact.get("donor_table_sha256") != _sha(_json_bytes(table))
                or set(table) != {row["row_key"] for row in mixed + k0}):
            _stop(code, "registered probe donor table")
        trajectories = artifact.get("donor_trajectories")
        if (not isinstance(trajectories, dict)
                or any(not isinstance(source, str) or not source for source in table.values())
                or set(trajectories) != set(table.values())):
            _stop(code, "registered probe donor trajectories")
        for row in mixed + k0:
            source = table[row["row_key"]]
            if source == row.get("canon") or row.get("source_canon") != source:
                _stop(code, "registered probe donor state source")
            replay = {"n": row["n"], "k": row["k"]}
            _attach_state(replay, source, trajectories[source], donated=True, code=code)
            if any(not torch.equal(replay[key], row[key]) for key in ("C", "Fm", "types", "mmask")):
                _stop(code, "registered probe donor state differs from replay")
    return fixture, digest


def _collate(examples, arm, pad_id, device):
    batch = len(examples)
    width = max(row["P"] + row["n"] for row in examples)
    ids = torch.full((batch, width), pad_id, dtype=torch.int64)
    attention = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    states = None
    if arm != "lora":
        slots = max(row["k"] for row in examples)
        counters = torch.zeros((batch, width, monitors.N_COUNTER), dtype=torch.float32)
        features = torch.zeros((batch, width, slots, monitors.N_FEAT), dtype=torch.float32)
        types = torch.zeros((batch, slots), dtype=torch.int64)
        mask = torch.zeros((batch, slots), dtype=torch.float32)
        positions = torch.zeros((batch, width), dtype=torch.float32)
        states = counters, features, types, mask, positions
    for i, row in enumerate(examples):
        p, n, k = row["P"], row["n"], row["k"]
        stop = p + n
        ids[i, :stop] = torch.tensor(row["prompt_ids"] + row["resp_ids"])
        attention[i, :stop] = 1
        labels[i, p:stop] = ids[i, p:stop]
        if states is not None:
            span = slice(p - 1, stop - 1)
            counters[i, span] = row["C"]
            features[i, span, :k] = row["Fm"]
            types[i, :k] = row["types"]
            mask[i, :k] = row["mmask"]
            positions[i, span] = 1
    model_args = {"input_ids": ids.to(device), "attention_mask": attention.to(device), "labels": labels.to(device)}
    moved = None if states is None else tuple(state.to(device) for state in states)
    return model_args, moved, int(attention.sum())


def _run_d2_probe(model, mods, fixture, *, pad_id, device):
    named = dict(mods.named_parameters())
    old_mode, old_mod_mode = model.training, mods.training
    old_s, old_pm = mods.s, mods.pm
    cuda_devices = [device] if torch.device(device).type == "cuda" else []
    result = {}
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            for section in ("mixed", "k0"):
                required = {name: param for name, param in named.items()
                            if section == "mixed" or name.startswith(("enc.cnt.", "proj."))}
                args, batch, _ = _collate(fixture[section], "monitor", pad_id, device)
                with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                    mods.set(*batch)
                    loss = model(**args).loss
                gradients = torch.autograd.grad(loss, tuple(required.values()), allow_unused=True)
                norms = {}
                for name, grad in zip(required, gradients, strict=True):
                    if grad is None:
                        _stop("D2_FAIL", f"{section} {name}: gradient absent")
                    grad = grad.detach().float()
                    norm = grad.norm(dim=1) if name == "enc.kind.weight" else grad.norm()
                    if not torch.isfinite(norm).all() or not (norm > 0).all():
                        _stop("D2_FAIL", f"{section} {name}: gradient norm invalid")
                    norms[name] = norm.tolist()
                result[section] = norms
    finally:
        model.train(old_mode)
        mods.train(old_mod_mode)
        mods.s, mods.pm = old_s, old_pm
    return result


@dataclass
class _Training:
    adapter: torch.nn.Module
    mods: torch.nn.Module | None
    lora: dict
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LambdaLR
    device: torch.device


def _seed(seed, device):
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def _cuda_rng(device):
    return torch.cuda.get_rng_state(device) if device.type == "cuda" else None


def _init_training(arm, base, sched, mods_snapshot=None):
    device = torch.device(sched["device"])
    plan = sched["plan"]
    model = transformers.AutoModelForCausalLM.from_pretrained(
        base["model"], revision=base["revision"], local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="eager",
    ).to(device)
    lora_config = plan["lora"]
    _seed(plan["seed"], device)
    adapter = peft.get_peft_model(model, peft.LoraConfig(
        r=lora_config["r"], lora_alpha=lora_config["alpha"], lora_dropout=float(lora_config["dropout"]),
        target_modules=lora_config["targets"], task_type=lora_config["task"],
    ))
    lora = {name: param for name, param in adapter.named_parameters() if param.requires_grad}
    optim_config = plan["optimizer"]
    groups = [{"params": list(lora.values()), "lr": float(optim_config["lora_lr"])}]
    mods = None
    if arm != "lora":
        _seed(plan["seed"] + 1, device)
        mods = inject.Modulators(
            model, d=_MODULATOR_WIDTH, n_types=len(monitors.TYPES), n_feat=monitors.N_FEAT,
        ).to(device)
        if mods_snapshot is not None:
            mods.load_state_dict(mods_snapshot, strict=True)
        groups.append({"params": list(mods.parameters()), "lr": float(optim_config["mods_lr"])})
    _seed(plan["seed"] + 2, device)
    optimizer = torch.optim.AdamW(groups, weight_decay=float(optim_config["weight_decay"]))
    updates, warmup = plan["updates"], plan["scheduler"]["warmup_updates"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1, (step + 1) / warmup) * max(0, (updates - step) / updates),
    )
    adapter.train()
    return _Training(adapter, mods, lora, optimizer, scheduler, device)


def _restore_training(training, saved):
    # load_state_dict is strict and any resulting RuntimeError leaves this training object unused.
    with torch.no_grad():
        if set(saved["lora"]) != set(training.lora):
            _stop("SFT_CHECKPOINT_STALE", "recovery adapter parameters")
        for name, param in training.lora.items():
            value = saved["lora"][name]
            if not torch.is_tensor(value) or value.shape != param.shape or value.dtype != param.dtype:
                _stop("SFT_CHECKPOINT_STALE", "recovery adapter shape or dtype")
            param.copy_(value)
    if training.mods is not None:
        training.mods.load_state_dict(saved["mods"], strict=True)
    training.optimizer.load_state_dict(saved["optimizer"])
    training.scheduler.load_state_dict(saved["scheduler"])
    torch.random.set_rng_state(saved["cpu_rng"])
    if training.device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda_rng"], training.device)


def _initial_record(examples, sched):
    plan = sched["plan"]
    result = {name: plan[name] for name in _RECORD_SETTINGS}
    result.update({name: sched[name] for name in _RUNTIME_SETTINGS})
    result.update(
        prompt_protocol=examples[0]["prompt_protocol"], planned_updates=plan["updates"],
        attempt_id=sched["attempt_id"], config_sha256=sched["config_sha256"], input_shas=sched.get("inputs", {}),
        n_sft_updates=0, n_train_tokens=0, cpu_sec=0, train_sec=0, wall_sec=0,
        peak=0, fixed_count=0, live_count=0, d2=[], resume=[], d2_sec=0,
        checkpoint_sec=0, prepare_sec=sched.get("prepare_sec", 0),
    )
    return result


def _run_updates(examples, arm, training, sched, record, on_boundary=None):
    """Use the actual optimizer and scheduler result to advance the common work count."""
    plan = sched["plan"]
    model, mods, device = training.adapter, training.mods, training.device
    boxed = plan.get("boxed_delim")
    for start, end in plan["windows"][record["n_sft_updates"]:]:
        wall_started, cpu_started = perf_counter(), process_time()
        tokens, fixed, live = 0, 0, 0
        for indices in plan["batches"][start:end]:
            batch = [examples[i] for i in indices]
            fixed += sum(row.get("fixed_count", 0) for row in batch)
            live += sum(row.get("live_count", 0) for row in batch)
            args, states, actual_tokens = _collate(batch, arm, sched["pad_id"], device)
            tokens += actual_tokens
            try:
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    if mods is not None:
                        mods.set(*states)
                    if boxed is None:
                        loss = model(**args).loss
                    else:
                        loss = _delim_loss(model, args, [(examples[i]["P"], boxed["mask"][i]["pos"]) for i in indices],
                                           boxed["weight"])
                (loss / (end - start)).backward()
            finally:
                if mods is not None:
                    mods.clear()
        torch.nn.utils.clip_grad_norm_(
            [p for group in training.optimizer.param_groups for p in group["params"]],
            float(plan["optimizer"]["clip_norm"]),
        )
        training.optimizer.step()
        training.scheduler.step()
        training.optimizer.zero_grad()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            record["peak"] = max(record["peak"], torch.cuda.max_memory_reserved(device))
        record["n_sft_updates"] += 1
        record["n_train_tokens"] += tokens
        record["fixed_count"] += fixed
        record["live_count"] += live
        record["train_sec"] += perf_counter() - wall_started
        record["cpu_sec"] += process_time() - cpu_started
        if on_boundary is None:
            record["wall_sec"] += perf_counter() - wall_started
        else:
            on_boundary(end, record, wall_started)
    return record


def _plan_for(examples, sched, base):
    expected = sched.get("plan")
    if not isinstance(expected, dict) or base != _BASE:
        _stop("SFT_PLAN_MISMATCH", "missing SFT plan or incorrect base")
    plan, digest = sft_schedule(examples, expected.get("tokens"), expected.get("accum"), expected.get("epochs"),
                                expected.get("boxed_delim"), seed=sched.get("training_seed", 0))
    if _json_bytes(plan) != _json_bytes(expected) or digest != sched.get("sft_cfg_sha256"):
        _stop("SFT_PLAN_MISMATCH", "plan for applied SFT inputs")
    return plan, digest


def _measure_sft(arm, base, context, *, rb1, fixture, plan, snapshot):
    code = "SFT_PLAN_MISMATCH"
    if not isinstance(rb1, dict) or rb1.get("released") is not True or arm not in ARMS:
        _stop(code, "R0 SFT requires an RB1 release and registered arm")
    if (context.get("alloc_conf") != boot.ALLOC_CONF
            or context.get("fraction") not in boot.FRACTION_TABLE.values()):
        _stop(code, "R0 SFT runtime configuration")

    root = Path(context["run_dir"])
    _, fixture_raw, _ = _bound(root, fixture, code, "R0 SFT fixture binding")
    fixtures = _read_torch(fixture_raw, code, "R0 SFT fixture format")
    if not isinstance(fixtures, dict) or not isinstance(fixtures.get(arm), list):
        _stop(code, "R0 SFT arm fixture")
    examples = fixtures[arm]
    registered, digest = _plan_for(examples, context, base)
    _verify_plan_file(root, plan, registered, digest, relative=False)
    if arm != "lora":
        _validate_state_examples(examples, code)

    _, snapshot_raw, _ = _bound(root, snapshot, code, "R0 SFT snapshot binding")
    initial = _read_torch(snapshot_raw, code, "R0 SFT snapshot format")
    if not isinstance(initial, dict) or not initial:
        _stop(code, "R0 SFT snapshot state")
    sched = {**context, "plan": registered, "sft_cfg_sha256": digest}
    training = _init_training(arm, base, sched, mods_snapshot=None if arm == "lora" else initial)
    record = _run_updates(examples, arm, training, sched, _initial_record(examples, sched))
    return {"n_sft_updates": record["n_sft_updates"], "sft_cfg_sha256": digest}


_STALE = "SFT_CHECKPOINT_STALE"


def _is_link(path):
    return path.is_symlink() or (os.name == "nt" and path.is_junction())


def _check_paths(run_dir, out):
    for path in (out.parent, out, out / "final", out / "state.json", out.parent / "sft_done.json"):
        if _is_link(path) or not path.resolve().is_relative_to(run_dir.resolve()):
            _stop(_STALE, "SFT output path")


def _tree_files(directory):
    if _is_link(directory) or not directory.is_dir():
        _stop(_STALE, "checkpoint directory")
    files = []
    for entry in directory.rglob("*"):
        if _is_link(entry) or not (entry.is_file() or entry.is_dir()):
            _stop(_STALE, "non-regular checkpoint entry")
        if entry.is_file():
            files.append(entry)
    return sorted(files, key=lambda entry: entry.relative_to(directory).as_posix())


def _file_sha(file):
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _file_refs(directory, paths):
    return [{"path": path.relative_to(directory).as_posix(), "sha256": _file_sha(path)} for path in paths]


def _checkpoint_binding(arm, base, sched):
    return {
        "attempt_id": sched["attempt_id"], "arm": arm, "base": base,
        "config_sha256": sched["config_sha256"], "sft_cfg_sha256": sched["sft_cfg_sha256"],
        "inputs": sched.get("inputs", {}), "d2_fixture_sha256": sched.get("d2_fixture_sha256") if arm != "lora" else None,
    }


def _is_boundary(count, sched):
    return count in (1, sched["plan"]["updates"]) or count % sched["checkpoint_every"] == 0


def _d2_positions(count, total):
    return [name for name, number in (("first", 1), ("final", total)) if number == count]


def _d2_parameter_names(mods):
    encoder = set(_ENCODER_PARAMETER_SHAPES)
    if not isinstance(mods, dict) or not all(torch.is_tensor(value) for value in mods.values()):
        _stop(_STALE, "D2 modulator state")
    projections = set(mods) - encoder
    count = len(projections) // 2
    expected = {f"proj.{lane}.{param}" for lane in range(count) for param in ("weight", "bias")}
    if not encoder <= mods.keys() or count < 2 or count % 2 or projections != expected:
        _stop(_STALE, "D2 modulator parameter structure")
    mixed = encoder | expected
    return {"mixed": mixed, "k0": {name for name in mixed if name.startswith(("enc.cnt.", "proj."))}}


def _positive_norm(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _validate_d2_record(entries, arm, count, sched, mods):
    total = sched["plan"]["updates"]
    expected = [step for step in sorted({1, total}) if step <= count] if arm != "lora" else []
    if not isinstance(entries, list) or len(entries) != len(expected):
        _stop(_STALE, "D2 evidence count")
    if arm == "lora":
        return
    required = _d2_parameter_names(mods)
    for entry, step in zip(entries, expected, strict=True):
        if (not isinstance(entry, dict) or entry.get("passed") is not True or entry.get("completed_updates") != step
                or entry.get("positions") != _d2_positions(step, total)
                or entry.get("fixture_sha256") != sched.get("d2_fixture_sha256")):
            _stop(_STALE, "D2 evidence binding")
        norms = entry.get("norms")
        if not isinstance(norms, dict) or norms.keys() != required.keys():
            _stop(_STALE, "D2 evidence sections")
        for section, names in required.items():
            values = norms[section]
            if not isinstance(values, dict) or values.keys() != names:
                _stop(_STALE, f"D2 {section} parameter evidence")
            for name, value in values.items():
                if name == "enc.kind.weight":
                    valid = (isinstance(value, list) and len(value) == len(monitors.TYPES)
                             and all(_positive_norm(norm) for norm in value))
                else:
                    valid = _positive_norm(value)
                if not valid:
                    _stop(_STALE, f"D2 {section} {name}: invalid norm evidence")


def _read_checkpoint_file(path, detail):
    try:
        return path.read_bytes()
    except _MISSING_PATH:
        _stop(_STALE, detail)


def _verify_export_modulators(mods, base):
    # Each registered decoder layer supplies two FiLM projections, each with
    # a gain and a bias of hidden_size. Read metadata without loading the model.
    config = transformers.AutoConfig.from_pretrained(
        base["model"], revision=base["revision"], local_files_only=True,
    )
    layers, hidden = getattr(config, "num_hidden_layers", None), getattr(config, "hidden_size", None)
    if (getattr(config, "model_type", None) != "qwen3" or type(layers) is not int or layers <= 0
            or type(hidden) is not int or hidden <= 0):
        _stop(_STALE, "registered SFT model configuration")
    shapes = dict(_ENCODER_PARAMETER_SHAPES)
    for lane in range(2 * layers):
        shapes[f"proj.{lane}.weight"] = (2 * hidden, _MODULATOR_WIDTH)
        shapes[f"proj.{lane}.bias"] = (2 * hidden,)
    if not isinstance(mods, dict) or mods.keys() != shapes.keys():
        _stop(_STALE, "export modulator parameters differ from registered model")
    for name, shape in shapes.items():
        if not torch.is_tensor(mods[name]) or mods[name].shape != shape:
            _stop(_STALE, f"export modulator shape: {name}")


def _restore_boundary_telemetry(run_log, record, pointer, count, next_batch):
    """Keep post-publication observations for this boundary only."""
    if _is_link(run_log):
        return
    try:
        logged = json.loads(run_log.read_bytes())
    except (_MISSING_PATH + (UnicodeDecodeError, json.JSONDecodeError)):
        return
    if not isinstance(logged, dict):
        return

    anchor = logged.get("recovery_checkpoint")
    if anchor != pointer:
        # Older logs have no file identity. Recover their telemetry only when
        # the entire remaining record matches the verified training payload.
        if "recovery_checkpoint" in logged or "recovery_checkpoint" in record:
            return
        telemetry = {"checkpoint_sec", "resume"}
        if ({key: value for key, value in logged.items() if key not in telemetry}
                != {key: value for key, value in record.items() if key not in telemetry}):
            return

    # The log may also contain newer progress from a window to be replayed.
    # Only the confirmed save time and resume events survive reconciliation.
    seconds = logged.get("checkpoint_sec")
    if type(seconds) in (int, float) and isfinite(seconds) and seconds >= record["checkpoint_sec"]:
        record["checkpoint_sec"] = seconds
    history, previous = logged.get("resume"), record["resume"]
    if (isinstance(history, list) and history[:len(previous)] == previous
            and all(isinstance(entry, dict) and entry.get("completed_updates") == count
                    and entry.get("next_batch") == next_batch and isinstance(entry.get("time"), str)
                    for entry in history[len(previous):])):
        record["resume"] = history


def _load_boundary(out, arm, base, sched, examples):
    pointer = _record(_read_checkpoint_file(out / "state.json", "recovery pointer"),
                      _STALE, "recovery pointer format")
    if set(pointer) != {"checkpoint", "files"}:
        _stop(_STALE, "recovery pointer fields")
    path = _relative(out, pointer["checkpoint"], _STALE, "recovery directory path")
    if path.parent != out or not path.name.startswith("update-") or _tree_files(path) != [path / "training.pt"]:
        _stop(_STALE, "recovery file set")
    raw = _read_checkpoint_file(path / "training.pt", "recovery training state")
    if pointer["files"] != [{"path": "training.pt", "sha256": _sha(raw)}]:
        _stop(_STALE, "recovery file digest")
    state = _read_torch(raw, _STALE, "recovery training state format")
    binding = _checkpoint_binding(arm, base, sched)
    if not isinstance(state, dict) or any(state.get(key) != value for key, value in binding.items()):
        _stop(_STALE, "recovery input binding")

    count = state.get("completed_updates")
    plan = sched["plan"]
    if type(count) is not int or not 1 <= count <= plan["updates"] or not _is_boundary(count, sched):
        _stop(_STALE, "recovery update boundary")
    end = plan["windows"][count - 1][1]
    if type(state.get("next_batch")) is not int or state["next_batch"] != end:
        _stop(_STALE, "recovery next batch")
    record = state.get("record")
    tokens = sum(len(examples[i]["prompt_ids"]) + len(examples[i]["resp_ids"])
                 for batch in plan["batches"][:end] for i in batch)
    if (not isinstance(record, dict) or record.get("n_sft_updates") != count
            or record.get("n_train_tokens") != tokens or not isinstance(record.get("resume"), list)):
        _stop(_STALE, "recovery counters or resume")
    frozen = _RECORD_SETTINGS + _RUNTIME_SETTINGS + (
        "prompt_protocol", "planned_updates", "attempt_id", "config_sha256", "input_shas",
    )
    initial = _initial_record(examples, sched)
    if any(record.get(name) != initial[name] for name in frozen):
        _stop(_STALE, "recovery run settings")
    if (not all(isinstance(state.get(key), dict) for key in ("lora", "optimizer", "scheduler"))
            or not torch.is_tensor(state.get("cpu_rng"))
            or (arm != "lora" and not isinstance(state.get("mods"), dict))
            or (torch.device(sched["device"]).type == "cuda" and not torch.is_tensor(state.get("cuda_rng")))):
        _stop(_STALE, "recovery tensor or optimizer state")
    _validate_d2_record(record.get("d2"), arm, count, sched, state.get("mods"))
    _restore_boundary_telemetry(out.parent / "run.json", record, pointer, count, end)
    record["recovery_checkpoint"] = pointer
    return state


def _read_export(final, arm, base, sched):
    paths = _tree_files(final)
    names = {path.relative_to(final).as_posix() for path in paths}
    required = {"adapter_config.json", "adapter_model.safetensors", "binding.json"}
    if arm != "lora":
        required.add("modulators.pt")
    if not required <= names or (arm == "lora" and "modulators.pt" in names):
        _stop(_STALE, "completion export files")
    meta_path = final / "binding.json"
    meta_raw = _read_checkpoint_file(meta_path, "export evidence")
    binding = _record(meta_raw, _STALE, "export evidence format")
    expected = _checkpoint_binding(arm, base, sched)
    if (any(binding.get(name) != value for name, value in expected.items())
            or binding.get("completed_updates") != sched["plan"]["updates"]):
        _stop(_STALE, "export input or update binding")
    if "training_state_sha256" in binding:
        digest = binding["training_state_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            _stop(_STALE, "export training state digest")
    mods_path = final / "modulators.pt"
    raw_files = {meta_path: meta_raw}
    if arm != "lora":
        raw_files[mods_path] = _read_checkpoint_file(mods_path, "export modulator state")
    refs = [{"path": path.relative_to(final).as_posix(),
             "sha256": _sha(raw_files[path]) if path in raw_files else _file_sha(path)} for path in paths]
    if binding.get("files") != [ref for ref in refs if ref["path"] != "binding.json"]:
        _stop(_STALE, "export payload digest")
    mods = None if arm == "lora" else _read_torch(raw_files[mods_path], _STALE, "export modulator state format")
    if arm != "lora":
        _verify_export_modulators(mods, base)
    _validate_d2_record(binding.get("d2"), arm, sched["plan"]["updates"], sched, mods)
    return binding, refs


def _done_record(final, arm, sched, files):
    return {
        "attempt_id": sched["attempt_id"], "arm": arm, "config_sha256": sched["config_sha256"],
        "checkpoint": final.relative_to(Path(sched["run_dir"])).as_posix(), "files": files,
    }


def _restore_or_reuse(out, arm, base, sched, examples):
    final, marker, pointer = out / "final", out.parent / "sft_done.json", out / "state.json"
    if marker.exists():
        record = _record(_read_checkpoint_file(marker, "completion marker"), _STALE, "completion marker format")
        checkpoint = _relative(Path(sched["run_dir"]), record.get("checkpoint"), _STALE, "completion path escape")
        if checkpoint != final:
            _stop(_STALE, "completion path")
        _, files = _read_export(final, arm, base, sched)
        if record != _done_record(final, arm, sched, files):
            _stop(_STALE, "completion marker binding")
        return final, None
    if not pointer.exists():
        if final.exists():
            _stop(_STALE, "export without a verified final boundary")
        return None, None
    state = _load_boundary(out, arm, base, sched, examples)
    if final.exists():
        metadata, files = _read_export(final, arm, base, sched)
        boundary_sha = state["record"]["recovery_checkpoint"]["files"][0]["sha256"]
        if (state["completed_updates"] != sched["plan"]["updates"]
                or metadata.get("training_state_sha256") != boundary_sha
                or metadata["d2"] != state["record"]["d2"]):
            _stop(_STALE, "export and final recovery boundary differ")
        _atomic_bytes(marker, _json_bytes(_done_record(final, arm, sched, files)))
        return final, None
    return None, state


def _write_torch(path, value):
    with path.open("xb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _save_boundary(out, arm, base, sched, training, record, end):
    """Finish and seal immutable payload before replacing the recovery pointer."""
    count = record["n_sft_updates"]
    out.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=out, prefix=f"update-{count}-"))
    state = {
        **_checkpoint_binding(arm, base, sched), "completed_updates": count, "next_batch": end,
        "lora": {name: p.detach().cpu() for name, p in training.lora.items()},
        "mods": None if training.mods is None else training.mods.state_dict(),
        "optimizer": training.optimizer.state_dict(), "scheduler": training.scheduler.state_dict(),
        "cpu_rng": torch.random.get_rng_state(), "cuda_rng": _cuda_rng(training.device), "record": record,
    }
    path = directory / "training.pt"
    _write_torch(path, state)
    pointer = {"checkpoint": directory.name, "files": _file_refs(directory, [path])}
    _atomic_bytes(out / "state.json", _json_bytes(pointer))
    record["recovery_checkpoint"] = pointer


def _publish_final(out, arm, base, sched, training, record):
    final = out / "final"
    marker = out.parent / "sft_done.json"
    with tempfile.TemporaryDirectory(dir=out, prefix=".export-") as temp:
        staged = Path(temp) / "final"
        training.adapter.save_pretrained(staged)
        if training.mods is not None:
            _write_torch(staged / "modulators.pt", training.mods.state_dict())
        payload = _tree_files(staged)
        for file in payload:
            with file.open("r+b") as stream:
                os.fsync(stream.fileno())
        binding = {
            **_checkpoint_binding(arm, base, sched), "completed_updates": record["n_sft_updates"],
            "training_state_sha256": record["recovery_checkpoint"]["files"][0]["sha256"],
            "d2": record["d2"], "files": _file_refs(staged, payload),
        }
        _atomic_bytes(staged / "binding.json", _json_bytes(binding))
        _, files = _read_export(staged, arm, base, sched)
        os.rename(staged, final)
    _atomic_bytes(marker, _json_bytes(_done_record(final, arm, sched, files)))
    return final


def _record_boundary(out, arm, base, sched, training, run_log, end, record, wall_started):
    step = record["n_sft_updates"]
    positions = _d2_positions(step, sched["plan"]["updates"])
    if training.mods is not None and positions:
        d2_started = perf_counter()
        evidence = {
            "fixture_sha256": sched["d2_fixture_sha256"], "completed_updates": step, "positions": positions,
        }
        try:
            norms = _run_d2_probe(training.adapter, training.mods, sched["d2_fixture"],
                                  pad_id=sched["pad_id"], device=training.device)
        except SystemExit as error:
            if not str(error).startswith("D2_FAIL:"):
                raise
            record["d2"].append({**evidence, "passed": False, "detail": str(error)})
            record["d2_sec"] += perf_counter() - d2_started
            record["wall_sec"] += perf_counter() - wall_started
            _atomic_bytes(run_log, _json_bytes(record))
            raise
        record["d2"].append({**evidence, "passed": True, "norms": norms})
        record["d2_sec"] += perf_counter() - d2_started
    record["wall_sec"] += perf_counter() - wall_started
    if _is_boundary(step, sched):
        started = perf_counter()
        _save_boundary(out, arm, base, sched, training, record, end)
        record["checkpoint_sec"] += perf_counter() - started
    _atomic_bytes(run_log, _json_bytes(record))


def train_sft(arm, exs, out, base, sched) -> str:
    if arm not in ARMS:
        raise ValueError("unknown SFT arm")
    _plan_for(exs, sched, base)
    interval = sched.get("checkpoint_every")
    if type(interval) is not int or interval <= 0:
        _stop("SFT_PLAN_MISMATCH", "invalid SFT checkpoint interval")
    root, out = Path(sched["run_dir"]), Path(out)
    if out != root / arm / "sft":
        _stop(_STALE, "SFT output directory does not match arm")
    _check_paths(root, out)
    finished, saved = _restore_or_reuse(out, arm, base, sched, exs)
    if finished is not None:
        return str(finished)
    if arm != "lora" and not isinstance(sched.get("d2_fixture"), dict):
        _stop("D2_FAIL", "missing SFT arm fixture")

    training = _init_training(arm, base, sched)
    run_log = out.parent / "run.json"
    if saved is None:
        record = _initial_record(exs, sched)
        _atomic_bytes(run_log, _json_bytes(record))
    else:
        _restore_training(training, saved)
        record = saved["record"]
        _atomic_bytes(run_log, _json_bytes(record))
        if saved["completed_updates"] < sched["plan"]["updates"]:
            runio.record_run(run_log, "resume", {
                "completed_updates": saved["completed_updates"], "next_batch": saved["next_batch"],
            })
            record = _record(run_log.read_bytes(), _STALE, "SFT resume run record")

    def boundary(end, record, wall_started):
        _record_boundary(out, arm, base, sched, training, run_log, end, record, wall_started)

    record = _run_updates(exs, arm, training, sched, record, boundary)
    return str(_publish_final(out, arm, base, sched, training, record))


if __name__ == "__main__":
    raise SystemExit(main())
