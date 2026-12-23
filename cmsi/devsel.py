"""Generation and scoring on the selection split, and checkpoint selection (Section 4.3)."""
import hashlib
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime
from time import perf_counter
from pathlib import Path
from uuid import UUID

import torch

from cmsi import batchplan, donor, fz, gsm8k, inject, m0, rules, runio, score, seed, specgen, w1
from cmsi.content import content_text
from cmsi.mif import JUDGE_VERSION


_PHASE = "dev_select"
_UNIT_FIELDS = ("arm", "ckpt", "canon", "k", "sample")
_PLAN_FIELDS = (
    "phase", "batch_plan", "eval_plan_sha256", "f_plan", "cuda_total", "R_train", "B_eval", "max_prompt", "max_new",
)  # max_new: registered student cap (gen_cap_2048 C4). Records without it are pre-cap plans and fail the plan check
_BUDGET_FIELDS = _PLAN_FIELDS[3:]
_BINDING_FIELDS = {"arm", "ckpt", "checkpoint_sha256", "tokenizer_sha256", "sampling", "inputs_sha256"}
_SIGNATURE_FIELDS = ("device", "software", "batch", "engine")
_DONOR_FIELDS = ("donor_canon", "fixed_count", "live_count")
_SCORE_FLAGS = ("V", "A", "finished", "degenerate", "lang_ok", "boxed", "has_tag")
_SCORE_JUDGMENTS = ("P", "VP", "J")
_SCORE_LISTS = ("strict", "official")
_SCORE_FIELDS = {
    *_SCORE_FLAGS, *_SCORE_JUDGMENTS, *_SCORE_LISTS, "k", "prompt_protocol", "judge_version", "reward_version",
}
_SAMPLING = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
_EVAL_DECODER = ("temperature", "top_k", "top_p", "min_p")
_FORMAT_ERRORS = (KeyError, TypeError, ValueError, OverflowError)


def _json_bytes(value, *, sort_keys=True):
    return json.dumps(
        value, sort_keys=sort_keys, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _digest(value, *, sort_keys=True):
    return hashlib.sha256(_json_bytes(value, sort_keys=sort_keys)).hexdigest()


def registered_sampling(stage_a):
    return stage_a["eval"]["sampling"] if "eval" in stage_a else _SAMPLING


def eval_sampling_ok(sampling):
    if _json_bytes(sampling) == _json_bytes(_SAMPLING):
        return True
    return (type(sampling) is dict and set(sampling) == set(_EVAL_DECODER)
            and type(sampling["temperature"]) is float and 0 < sampling["temperature"] < math.inf
            and type(sampling["top_k"]) is int and sampling["top_k"] >= 0
            and type(sampling["top_p"]) is float and 0 < sampling["top_p"] <= 1
            and type(sampling["min_p"]) is float and _json_bytes(sampling["min_p"]) == b"0.0")


def plan_sampling(sampling):
    return {} if _json_bytes(sampling) == _json_bytes(_SAMPLING) else {"sampling": sampling}


def _row_digest(row):
    return _digest({key: value for key, value in row.items() if key != "seed"})


def _unit_of(row):
    if isinstance(row, dict):
        unit = tuple(row.get(key) for key in _UNIT_FIELDS)
        if tuple(map(type, unit)) == (str, int, str, int, int):
            return unit
        row = unit
    # Keep malformed keys hashable and distinct from real units, even when bool == int.
    return ("malformed", json.dumps(row, sort_keys=True, ensure_ascii=False))


def _prepare_rows(arm, m, plan):
    f0b = plan["f0b"]
    fz.assert_fresh(f0b, plan["root"], plan["tok_dir"])
    canons = sorted(m.dev_select_k0)
    qa = gsm8k.qa(canons, _PHASE, m, plan["gsm8k_path"])
    layers = [m.k.get(canon) for canon in canons]
    if (len(canons) != 100 or len(set(canons)) != 100 or any(type(k) is not int for k in layers)
            or Counter(layers) != dict.fromkeys(range(1, 6), 20)):
        raise SystemExit("DEV_PLAN_MISMATCH")

    prepared = {}
    for canon, layer in zip(canons, layers):
        question, answer = qa[canon]
        for k in (layer, 0):
            ids, kwargs = specgen.spec(canon, k) if k else ([], [])
            row = {
                "row_key": canon if k else f"{canon}-k0",
                "canon": canon,
                "k": k,
                "protocol": "self",
                "ids": ids,
                "kwargs": kwargs,
                "spec_hash": specgen.spec_hash(ids, kwargs) if k else specgen.SPEC0_HASH,
                "question": question,
            }
            certified = w1.prepare_self_row(row, _PHASE, arm, f0b, plan["tab"], plan["tok"])
            prepared[canon, k] = {**certified, "answer": answer}
    return prepared


def _phase_history(initial, changes, *, phase=_PHASE):
    """Return the dev_select records and their approved transitions in chronological order."""
    if not isinstance(changes, list):
        raise ValueError("batch_change")
    history = [{key: initial[key] for key in _PLAN_FIELDS}]
    reasons = []
    for change in changes:
        before, after = change["before"], change["after"]
        if not any(isinstance(record, dict) and record.get("phase") == phase for record in (before, after)):
            continue
        before = {key: before[key] for key in _PLAN_FIELDS}
        if (
            before["phase"] != phase or after["phase"] != phase
            or _json_bytes(before) != _json_bytes(history[-1])
            or not isinstance(change["reason"], str) or not change["reason"].strip()
            or datetime.fromisoformat(change["time"]).utcoffset() is None
        ):
            raise ValueError("dev_select approval chain")
        history.append({key: after[key] for key in _PLAN_FIELDS})
        reasons.append(change["reason"])
    return history, reasons


def _approved_batches(history, current, prompts, max_prompt, *, phase=_PHASE, r_train=m0.R_TRAIN):
    batches_by_sha = {}
    for record in history:
        if record["phase"] != phase or record["max_prompt"] != max_prompt or record["max_new"] != current["max_new"]:
            raise ValueError("dev_select phase, F0a limit or student cap")
        batches = record["batch_plan"]
        sha = record["eval_plan_sha256"]
        budget = [record[key] for key in _BUDGET_FIELDS]
        if (type(budget[0]) not in (float, int) or not math.isfinite(budget[0]) or not 0 < budget[0] <= 1
                or any(type(value) is not int for value in budget[1:])
                or budget[1] <= 0 or budget[2] != r_train or not 1 <= budget[3] <= 64):
            raise ValueError("dev_select budget inputs")
        if budget == [current[key] for key in _BUDGET_FIELDS]:
            expected_batches, expected_sha = current["batch_plan"], current["eval_plan_sha256"]
        else:
            try:
                expected_batches, expected_sha = batchplan.plan_eval(prompts, *budget)
            except SystemExit as exc:
                raise ValueError("invalid historical budget") from exc
        if sha != expected_sha or _json_bytes(batches, sort_keys=False) != _json_bytes(expected_batches, sort_keys=False):
            raise ValueError("dev_select historical batches")
        batches_by_sha[sha] = batches
    return batches_by_sha


def _checkpoint_binding(state, binding, arm, ckpt):
    recorded, = (
        rec for rec in state["dev_select_bindings"]
        if rec["arm"] == arm and type(rec["ckpt"]) is int and rec["ckpt"] == ckpt
    )
    recorded = {key: value for key, value in recorded.items() if key != "time"}
    if (
        set(binding) != _BINDING_FIELDS or binding["arm"] != arm
        or type(binding["ckpt"]) is not int or binding["ckpt"] != ckpt
        or not eval_sampling_ok(binding["sampling"])
        or _json_bytes(recorded) != _json_bytes(binding)
        or state["prompt_protocol"] != "self"
    ):
        raise ValueError("checkpoint binding")
    for key in ("checkpoint_sha256", "tokenizer_sha256", "inputs_sha256"):
        digest = binding[key]
        if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(key)
    return _digest(binding)


def _verify_plan(arm, ckpt, plan, prompts, cuda_total, *, phase=_PHASE, f_key="grpo",
                 r_train=m0.R_TRAIN, code="DEV_PLAN_MISMATCH", binding_reader=_checkpoint_binding,
                 initial_state=None, shared_raw=None):
    try:
        max_prompt = plan["tab"]["f0a"]["max_prompt"]
        if type(max_prompt) is not int or type(plan["max_prompt"]) is not int or plan["max_prompt"] != max_prompt:
            raise ValueError("F0a max_prompt")
        state = initial_state if initial_state is not None else json.loads(Path(plan["run_json"]).read_bytes())
        shared = json.loads(Path(plan["eval_plan_path"]).read_bytes() if shared_raw is None else shared_raw)
        local, = state["eval_plan"]
        shared_history, shared_reasons = _phase_history(shared, shared.get("batch_change", []), phase=phase)
        local_history, local_reasons = _phase_history(local, state.get("batch_change", []), phase=phase)
        if any(
            type(record["max_prompt"]) is not int or record["max_prompt"] != max_prompt
            for record in (*shared_history, *local_history)
        ):
            raise ValueError("approval max_prompt")
        max_new = plan["max_new"]
        if type(max_new) is not int or not 0 < max_new <= 2048:
            raise ValueError("student cap")
    except (*_FORMAT_ERRORS, OSError, AttributeError) as exc:
        raise SystemExit(code) from exc

    decision = plan["decision"]
    budget = (decision["phases"][f_key]["f_plan"], cuda_total, r_train, decision["B_eval"], max_prompt, max_new)
    batches, sha = batchplan.plan_eval(prompts, *budget)
    current = dict(zip(_PLAN_FIELDS, (phase, batches, sha, *budget)))
    try:
        if (
            _json_bytes(shared_history) != _json_bytes(local_history) or shared_reasons != local_reasons
            or _json_bytes(shared_history[-1]) != _json_bytes(current)
            or sha != plan["eval_plan_sha256"] or _json_bytes(batches) != _json_bytes(plan["batch_plan"])
            or _json_bytes(shared.get("sampling", _SAMPLING)) != _json_bytes(plan["binding"]["sampling"])
        ):
            raise ValueError("dev_select approved plan")
        history = _approved_batches(shared_history, current, prompts, max_prompt, phase=phase, r_train=r_train)
        binding_sha = binding_reader(state, plan["binding"], arm, ckpt)
    except (*_FORMAT_ERRORS, AttributeError) as exc:
        raise SystemExit(code) from exc
    return batches, sha, history, state, binding_sha


def _score_version(plan, code="DEV_PLAN_MISMATCH"):
    version = plan.get("config_body", {}).get("reward_version", score.REWARD_VERSION)
    if version not in score.REWARD_RULES:
        raise SystemExit(code)
    return version


def _valid_score(result, k, reward_version=score.REWARD_VERSION):
    if (
        type(result) is not dict or result.keys() != _SCORE_FIELDS
        or type(result["k"]) is not int or result["k"] != k
        or any(type(result[key]) is not bool for key in _SCORE_FLAGS)
        or result["prompt_protocol"] != "self" or result["judge_version"] != JUDGE_VERSION
        or result["reward_version"] != reward_version
    ):
        return False
    judgment_type = bool if k else type(None)
    if any(type(result[key]) is not judgment_type for key in _SCORE_JUDGMENTS):
        return False
    return all(
        type(result[key]) is list and len(result[key]) == k and all(type(value) is bool for value in result[key])
        for key in _SCORE_LISTS
    )


def _valid_donor(canon, fixed, live):
    return type(canon) is str and bool(canon) and type(fixed) is int and type(live) is int and 0 <= fixed <= live


def _valid_saved_row(row, prepared, arm, reward_version):
    if (
        row["prompt_protocol"] != "self"
        or any(_json_bytes(row[key]) != _json_bytes(prepared[key]) for key in ("row_key", "ids", "kwargs", "spec_hash"))
        or type(row["resp_ids"]) is not list or any(type(token) is not int for token in row["resp_ids"])
        or type(row["response"]) is not str or type(row["reward"]) not in (int, float)
        or not math.isfinite(row["reward"])
        or not _valid_score(row["score"], prepared["k"], reward_version)
    ):
        return False
    return arm != "donor" or _valid_donor(*(row[key] for key in _DONOR_FIELDS))


def _batch_slots(units, prepared):
    return [{"unit": list(unit), "n_tok": prepared[unit[2:4]]["n_tok"]} for unit in units]


def _execution_proofs(records, arm, ckpt, binding_sha, history, prepared, *, phase=_PHASE, unit_slot=None):
    """Index proofs from records scoped to this checkpoint and an approved ordered batch."""
    slot = ckpt if unit_slot is None else unit_slot
    proofs = set()
    if not isinstance(records, list):
        raise TypeError("batch_execution")
    for entry in records:
        try:
            if (entry["phase"] != phase or entry["arm"] != arm
                    or type(entry["ckpt"]) is not int or entry["ckpt"] != ckpt
                    or entry.get("checkpoint_binding_sha256") != binding_sha):
                continue
            blocks = {key: entry[key] for key in _SIGNATURE_FIELDS}
            signature = entry["signature_sha256"]
            if blocks["engine"] != "hf_eager" or _digest(blocks) != signature:
                continue
            index = entry["batch_index"]
            batches = history[entry["eval_plan_sha256"]]
            if type(index) is not int or not 0 <= index < len(batches):
                continue
            units = [(arm, slot, *triple) for triple in batches[index]]
            if _json_bytes(blocks["batch"]) != _json_bytes(_batch_slots(units, prepared)):
                continue
            if phase != _PHASE and (
                type(entry["n_rows"]) is not int or entry["n_rows"] != len(units)
                or _json_bytes(entry["units"]) != _json_bytes(units)
                or entry["run_env"] != ("local" if phase == "L" else "colab")
            ):
                continue
            batch_units = set(units)
            published_proofs = set()
            for published in entry["appended_rows"]:
                unit = tuple(published["unit"])
                row_sha = published["row_sha256"]
                if tuple(map(type, unit)) == (str, type(slot), str, int, int) and unit in batch_units and type(row_sha) is str:
                    published_proofs.add((signature, unit, row_sha))
            proofs.update(published_proofs)
        except (*_FORMAT_ERRORS, AttributeError):
            # A malformed record supplies no proof; independent valid publications can still be used.
            continue
    return proofs


def _scan_saved(path, run_json, state, arm, ckpt, binding_sha, history, seeds, prepared, *,
                phase=_PHASE, unit_slot=None, unit_of=_unit_of, code="DEV_PLAN_MISMATCH",
                precheck_saved=None, validate_saved=None, repair_tail=True, complete_raw=None,
                reward_version=score.REWARD_VERSION):
    if repair_tail:
        scanned = runio.done_units(path, unit_of)
    else:
        if complete_raw is None:
            raise ValueError("the complete ledger bytes are required")
        scanned = {"units": _complete_rows(complete_raw, unit_of), "truncated_tail": 0}
    done = scanned["units"]
    if scanned["truncated_tail"]:
        runio.record_run(run_json, "truncated_tail", {"path": str(path)})
    if any(unit not in seeds for unit in done):
        raise SystemExit("UNITS_EXTRA")
    if not done:
        return done
    if precheck_saved is not None:
        precheck_saved(done, state)

    try:
        proofs = _execution_proofs(state.get("batch_execution", []), arm, ckpt, binding_sha, history, prepared,
                                   phase=phase, unit_slot=unit_slot)
        for unit, row in done.items():
            if not _valid_saved_row(row, prepared[unit[2:4]], arm, reward_version):
                raise ValueError("saved row")
            if (row["signature_sha256"], unit, _row_digest(row)) not in proofs:
                raise ValueError("saved execution provenance")
            if validate_saved is not None:
                validate_saved(unit, row)
    except _FORMAT_ERRORS as exc:
        raise SystemExit(code) from exc

    for unit, row in done.items():
        if type(row.get("seed")) is not int:
            raise SystemExit("SEED_MISMATCH")
        runio.check_seed(row, seeds[unit])
    return done


def _complete_rows(raw, unit_of):
    """Parse previously hashed ledger bytes without repair or a second open."""
    if not raw:
        return {}
    if not raw.endswith(b"\n"):
        raise SystemExit("TRUNCATED_MID")
    rows = {}
    for line in raw[:-1].split(b"\n"):
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise SystemExit("TRUNCATED_MID") from exc
        unit = unit_of(row)
        if unit in rows:
            raise SystemExit("DUP_UNIT")
        rows[unit] = row
    return rows


def _uuid(value):
    if isinstance(value, bytes):
        value = value.decode("ascii")
    return str(UUID(str(value).lower().removeprefix("gpu-")))


def _device_error(device, cuda_uuid, nvml_uuid, reason):
    error = SystemExit("EVAL_DEVICE_MISMATCH")
    error.oom = False
    error.diagnostics = {
        "oom": False, "reason": reason, "cuda_device": str(device),
        "cuda_uuid": str(cuda_uuid) if cuda_uuid is not None else None,
        "nvml_uuid": str(nvml_uuid) if nvml_uuid is not None else None,
    }
    return error


def _cuda_context(model, device):
    try:
        cuda_device = torch.device(device)
        model_device = cuda_device if model is None else torch.device(model.device)
        if cuda_device.type != "cuda" or model_device.type != "cuda":
            raise ValueError("evaluation requires a CUDA model and plan device")
        if cuda_device.index is None:
            cuda_device = torch.device("cuda", torch.cuda.current_device())
        if model_device.index is None:
            model_device = torch.device("cuda", torch.cuda.current_device())
        if cuda_device != model_device:
            raise ValueError(f"model is on {model_device}, plan is on {cuda_device}")
        total = torch.cuda.mem_get_info(cuda_device)[1]
        if type(total) is not int or total <= 0:
            raise ValueError("invalid CUDA total")
        return cuda_device, total
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError, AssertionError) as exc:
        raise _device_error(device, None, None, str(exc)) from exc


def _nvml_probe(device):
    """Open an NVML device by UUID and return a reading with its handle lifetime."""
    import pynvml

    def release():
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            # Cleanup must preserve the generation or measurement error already in flight.
            pass

    try:
        with ExitStack() as cleanup:
            pynvml.nvmlInit()
            cleanup.callback(release)
            device_uuid = _uuid(torch.cuda.get_device_properties(device).uuid)
            handle = pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{device_uuid}".encode("ascii"))
            nvml_uuid = pynvml.nvmlDeviceGetUUID(handle)
            nvml_index = pynvml.nvmlDeviceGetIndex(handle)

            def measure():
                try:
                    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                except pynvml.NVMLError as exc:
                    raise RuntimeError(str(exc)) from exc
                return {"uuid": nvml_uuid, "nvml_index": nvml_index, "used": memory.used, "total": memory.total}

            first = measure()
            return {**first, "_measure": measure, "_release": cleanup.pop_all().close}
    except pynvml.NVMLError as exc:
        raise RuntimeError(str(exc)) from exc


def _checked_nvml(read, device, cuda_uuid, index=None):
    nvml_uuid = None
    try:
        reading = read()
        nvml_uuid = reading["uuid"]
        if _uuid(cuda_uuid) != _uuid(nvml_uuid):
            raise ValueError("CUDA and NVML UUID differ")
        nvml_index, used, total = (reading[key] for key in ("nvml_index", "used", "total"))
        if type(nvml_index) is not int or nvml_index < 0 or (index is not None and nvml_index != index):
            raise ValueError("invalid or changed NVML index")
        if type(used) is not int or type(total) is not int or used < 0 or total <= 0:
            raise ValueError("invalid NVML memory reading")
        return reading
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise _device_error(device, cuda_uuid, nvml_uuid, str(exc)) from exc


@contextmanager
def _bound_nvml(device):
    try:
        properties = torch.cuda.get_device_properties(device)
        cuda_uuid = _uuid(properties.uuid)
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, AssertionError) as exc:
        raise _device_error(device, None, None, str(exc)) from exc

    with ExitStack() as cleanup:
        def open_probe():
            reading = _nvml_probe(device)
            if "_release" in reading:
                cleanup.callback(reading["_release"])
            return reading

        initial = _checked_nvml(open_probe, device, cuda_uuid)
        index = initial["nvml_index"]
        # The real probe supplies a reader on its retained handle. Snapshot probes read again.
        read = initial.get("_measure", lambda: _nvml_probe(device))
        identity = {"name": properties.name, "uuid": cuda_uuid, "cuda_index": device.index, "nvml_index": index}
        yield identity, lambda: _checked_nvml(read, device, cuda_uuid, index)


def _donor_arrays(source, width):
    arrays = (source.donor_canons, source.fixed_counts, source.live_counts)
    if any(len(values) != width for values in arrays):
        raise ValueError("donor array length differs from the batch")
    if not all(_valid_donor(*record) for record in zip(*arrays)):
        raise ValueError("invalid donor record")
    return arrays


def _make_source(arm, units, prepared, src_factory, m):
    if arm == "lora":
        return None

    rows = []
    for unit in units:
        row = prepared[unit[2:4]]
        bound = specgen.bind_question(row["ids"], row["kwargs"], row["question"])
        cluster = m.cluster[donor.canon(row["row_key"])]
        state_row = {key: row[key] for key in ("row_key", "canon", "k", "ids", "question", "prompt")}
        state_row.update(unit=unit, kwargs=bound, cluster=cluster, sample=unit[-1])
        if arm == "donor":
            state_row["donor"] = {
                "phase": "eval", "slot": "eval", "donor_seed": seed.SEED1["donor_seed"],
                "sample": unit[-1], "k": unit[-2], "cluster": cluster,
            }
        rows.append(state_row)
    source = src_factory(rows)
    if arm == "donor":
        _donor_arrays(source, len(units))
    return source


@contextmanager
def _capture_d7_states(source, units):
    buffers = [[] for _ in units]
    original = source.step
    own = vars(source).get("step")

    def step(live, out_ids):
        c, fm = original(live, out_ids)
        for index in live:
            width = units[index][3]
            buffers[index].append((
                c[index].detach().to(device="cpu", dtype=torch.float32).clone(),
                fm[index, :width].detach().to(device="cpu", dtype=torch.float32).clone(),
            ))
        return c, fm

    source.step = step
    try:
        yield buffers
    finally:
        if own is None:
            del source.step
        else:
            source.step = own


def _generate_batch(model, mods, tok, device, units, prompts, unit_seeds, source, sampling, run_json, measure, *,
                    max_new, states=None):
    timing = {}
    torch.cuda.reset_peak_memory_stats(device)
    capture = _capture_d7_states(source, units) if states is not None else nullcontext()
    capture_args = {} if states is None else {"states": states}
    try:
        with capture as captured:
            texts, responses = inject.generate(
                model, tok, prompts, source=source, mods=mods, max_new_tokens=max_new,
                sampling=sampling, unit_seeds=unit_seeds, timing=timing, **capture_args,
            )
    except torch.cuda.OutOfMemoryError as exc:
        error = SystemExit("EVAL_MEM_EXCEEDED")
        error.oom = True
        error.diagnostics = {
            "oom": True, "exception_class": type(exc).__name__, "exception_message": str(exc),
        }
        raise error from exc
    except SystemExit as exc:
        if exc.code == "MARKER_SAMPLED":
            sampled = [{"unit": units[index], "ids": ids} for index, ids in exc.sampled_rows.items()]
            runio.record_run(run_json, "marker_sampled", {"units": sampled})
        if exc.code == "CACHE_LEAK":
            try:
                used = measure()["used"]
            except SystemExit:
                used = None
            runio.record_run(run_json, "cache_leak", {
                "alloc_before": exc.alloc_before, "alloc_after": exc.alloc_after, "device_used": used,
            })
        raise
    if len(texts) != len(units) or len(responses) != len(units):
        raise ValueError("generation result lengths differ from the batch")
    if states is not None:
        if len(states) != len(units):
            raise ValueError("native generation state count differs from the batch")
        full = []
        for unit, tokens, history in zip(units, responses, captured, strict=True):
            if not history or len(history) != len(tokens):
                raise ValueError("generation capture length")
            counters, features = map(torch.stack, zip(*history))
            if counters.shape != (len(tokens), 5) or features.shape != (len(tokens), unit[3], 10):
                raise ValueError("generation capture width")
            full.append((counters, features))
        states[:] = full
    return responses, timing


def _measure_batch(device, cuda_total, f_arm, measure):
    reading = measure()
    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    used, device_total = reading["used"], reading["total"]
    try:
        batchplan.check_reserved(reserved, f_arm, cuda_total, used, device_total=device_total)
    except SystemExit as exc:
        if exc.code == "EVAL_MEM_EXCEEDED":
            exc.oom = False
            exc.diagnostics = {
                "oom": False, "reserved": reserved, "f_arm": f_arm, "cuda_total": cuda_total,
                "device_used": used, "device_total": device_total,
            }
        raise
    return {
        "peak_allocated": allocated, "peak_reserved": reserved, "device_used": used, "device_total": device_total,
    }


def _verify_resumed_tokens(units, done, responses, signature):
    groups = defaultdict(dict)
    for unit in units:
        if unit in done:
            row = done[unit]
            groups[row["signature_sha256"]][unit] = row["resp_ids"]
    regenerated = dict(zip(units, responses))
    records = []
    for old_signature, rows in groups.items():
        changed = runio.verify_batch(rows, regenerated, old_signature == signature)
        if changed:
            records.append({"units": changed, "before": old_signature, "after": signature})
    return records


def _score_row(unit, expected_seed, prepared, response, signature, tok, donor_record, *,
               ckpt=None, protocol="self", code="DEV_PLAN_MISMATCH", store_prompt=False,
               reward_version=score.REWARD_VERSION):
    judge_row = {key: prepared[key] for key in ("ids", "kwargs", "question", "prompt", "answer", "k")}
    result = score.score_row(tok, response, judge_row, protocol, reward_version=reward_version)
    if not _valid_score(result, prepared["k"], reward_version):
        raise SystemExit(code)
    if code != "DEV_PLAN_MISMATCH" and result["J"] != (result["V"] and result["A"] and result["P"]):
        raise SystemExit(code)
    row = dict(zip(_UNIT_FIELDS, unit))
    row.update(
        row_key=prepared["row_key"], seed=expected_seed, ids=prepared["ids"], kwargs=prepared["kwargs"],
        spec_hash=prepared["spec_hash"], resp_ids=response, response=content_text(tok, response),
        score=result, reward=score.reward_v3(result), signature_sha256=signature, prompt_protocol=protocol,
    )
    if ckpt is not None:
        row["ckpt"] = ckpt
    if store_prompt:
        row["prompt"] = prepared["prompt"]
    if donor_record is not None:
        row.update(zip(_DONOR_FIELDS, donor_record))
    return row


def _evaluate_batches(arm, ckpt, model, mods, src_factory, m, plan, device, cuda_total,
                      prepared, seeds, batches, plan_sha, binding_sha, path, done, *,
                      phase=_PHASE, unit_slot=None, code="DEV_PLAN_MISMATCH", publish_shard=None):
    tok, run_json = plan["tok"], plan["run_json"]
    reward_version = _score_version(plan, code)
    mods = None if arm == "lora" else mods
    slot = ckpt if unit_slot is None else unit_slot
    run_env = {"run_env": plan.get("run_env", "colab")} if phase != _PHASE else {}
    with _bound_nvml(device) as (device_identity, measure):
        for index, batch in enumerate(batches):
            units = [(arm, slot, *triple) for triple in batch]
            if all(unit in done for unit in units):
                continue
            started = perf_counter()
            nvml_before = measure()["used"] if phase != _PHASE else None
            source = _make_source(arm, units, prepared, src_factory, m)
            prompts = [prepared[unit[2:4]]["prompt"] for unit in units]
            unit_seeds = [seeds[unit] for unit in units]
            states = [] if publish_shard is not None else None
            state_args = {} if states is None else {"states": states}
            responses, timing = _generate_batch(
                model, mods, tok, device, units, prompts, unit_seeds, source, plan["binding"]["sampling"],
                run_json, measure, max_new=plan["max_new"], **state_args,
            )
            memory = _measure_batch(device, cuda_total, plan["f_arm"], measure)
            # StateSource.step updates these counters in original batch order during generation.
            donor_records = list(zip(*_donor_arrays(source, len(units)))) if arm == "donor" else None
            blocks = {
                "device": device_identity, "software": plan["software"],
                "batch": _batch_slots(units, prepared), "engine": "hf_eager",
            }
            signature = _digest(blocks)
            mismatches = _verify_resumed_tokens(units, done, responses, signature)
            pending, positions = {}, []
            for pos, (unit, response) in enumerate(zip(units, responses)):
                if unit in done:
                    continue
                donor_record = donor_records[pos] if donor_records is not None else None
                row = _score_row(unit, seeds[unit], prepared[unit[2:4]], response, signature, tok, donor_record,
                                 ckpt=ckpt if unit_slot is not None else None,
                                 code=code, store_prompt=phase == "confirm", reward_version=reward_version)
                if phase != _PHASE:
                    row.update(phase=unit_slot if unit_slot is not None else phase, **run_env)
                pending[unit] = row
                positions.append(pos)
            if publish_shard is not None:
                publish_shard(pending, positions, states, source)
            if phase != _PHASE:
                timing["wall_sec"] = perf_counter() - started
                timing["wall_shared"] = len(plan.get("approved_group", {}).get("members", ())) > 1
                memory.update(device_used_before=nvml_before, device_used_after=memory["device_used"])
            for mismatch in mismatches:
                runio.record_run(run_json, "resume_token_mismatch", mismatch)
            runio.record_run(run_json, "batch_execution", {
                **blocks, **memory, **run_env, "phase": phase, "arm": arm, "ckpt": ckpt, "batch_index": index,
                "signature_sha256": signature, "eval_plan_sha256": plan_sha,
                "checkpoint_binding_sha256": binding_sha, "n_rows": len(units), "units": units,
                "appended_rows": [{"unit": list(unit), "row_sha256": _row_digest(row)} for unit, row in pending.items()],
                "timing": timing,
            })
            runio.append_jsonl(path, pending.values())
            done.update(pending)


def _aggregate(rows):
    by_k = defaultdict(list)
    for row in rows:
        by_k[row["k"]].append(row)
    constrained = [row for row in rows if row["k"] > 0]
    counts_by_k = {}
    for k in range(1, 6):
        rewards = defaultdict(set)
        for row in by_k[k]:
            rewards[row["canon"]].add(row["reward"])
        counts_by_k[str(k)] = [sum(len(values) > 1 for values in rewards.values()), 20]
    return {
        "acc0": [sum(row["score"]["A"] for row in by_k[0]), 800],
        "acc_cons": [sum(row["score"]["A"] for row in constrained), 800],
        "P": [sum(row["score"]["P"] for row in constrained), 800],
        "J": [sum(row["score"]["J"] for row in constrained), 800],
        "strict": [sum(sum(row["score"]["strict"]) * (60 // row["k"]) for row in constrained), 48_000],
        "div": [sum(pair[0] for pair in counts_by_k.values()), 100],
        "div_by_k": counts_by_k,
        "boxed": {
            str(k): [sum(row["score"]["boxed"] for row in by_k[k]), 160 if k else 800]
            for k in range(6)
        },
    }


def dev_select(arm, ckpt, model, mods, src_factory, m, plan) -> dict:
    """Certify, resume and evaluate a checkpoint under the registered shared batch plan."""
    if type(arm) is not str:
        raise TypeError("arm must be a string")
    if type(ckpt) is not int:
        raise TypeError("ckpt must be an integer")
    if arm not in rules.ARMS:
        raise ValueError("unknown arm")
    if ckpt < 0:
        raise ValueError("ckpt must be nonnegative")
    prepared = _prepare_rows(arm, m, plan)
    seeds, prompts, unit_plan = {}, [], []
    for (canon, k), row in prepared.items():
        for sample in range(8):
            expected_seed = seed.H(seed.SEED1["dev_select"], "dev_select", canon, k, sample)
            unit = (arm, ckpt, canon, k, sample)
            seeds[unit] = expected_seed
            prompts.append({"canon": canon, "k": k, "sample": sample, "n_tok": row["n_tok"]})
            unit_plan.append({"unit": list(unit), "seed": expected_seed})

    device, cuda_total = _cuda_context(model, plan["device"])
    batches, plan_sha, history, state, binding_sha = _verify_plan(arm, ckpt, plan, prompts,
                                                                  plan.get("plan_cuda_total", cuda_total))
    path = Path(plan["run_dir"]) / _PHASE / arm / f"ckpt-{ckpt}.jsonl"
    done = _scan_saved(path, plan["run_json"], state, arm, ckpt, binding_sha, history, seeds, prepared,
                       reward_version=_score_version(plan))
    if len(done) != len(seeds):
        path.parent.mkdir(parents=True, exist_ok=True)
        _evaluate_batches(
            arm, ckpt, model, mods, src_factory, m, plan, device, cuda_total,
            prepared, seeds, batches, plan_sha, binding_sha, path, done,
        )
    rows = [done[unit] for unit in seeds if unit in done]
    rules.units_complete(unit_plan, rows)
    return _aggregate(rows)
