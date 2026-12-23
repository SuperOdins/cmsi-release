"""Teacher generation with vLLM."""
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from cmsi import accept, content, degen, engine_sig, fz, gsm8k, inject, runio, w1
from cmsi.seed import H, SEED1
from cmsi.specgen import SPEC0_HASH


CONVERTER_VERSION = "tv1-include-v1"
_MAX_TOKENS = 768
_PHASES = ("calib", "main")
_PARTS = ("finished", "marker_free", "degenerate", "lang_ok", "correct")


def _invalid(label=None):
    raise SystemExit(f"CALIB_INVALID: {label}" if label else "CALIB_INVALID")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _read_context_artifact(units, name, label):
    code = f"CALIB_INVALID: {label}" if label else "CALIB_INVALID"
    if name + "_raw" in units:
        raw = units[name + "_raw"]
        if not isinstance(raw, bytes):
            _invalid(label)
    else:
        raw = w1._read_bytes(units[name + "_path"], code)
    return raw, w1._json_object(raw, code)


def _unit_seed(phase, unit):
    canon, k, sample = unit
    return H(SEED1[phase], phase, canon, k, sample)


def _samples(pairs):
    return [(canon, k, sample) for canon, k in pairs for sample in range(4)]


def _unit_key(row):
    if not isinstance(row, dict):
        _invalid("stored unit")
    unit = row.get("canon"), row.get("k"), row.get("sample")
    if not isinstance(unit[0], str) or any(type(i) is not int for i in unit[1:]):
        _invalid("stored unit")
    return unit


def _check_request(phase, units, f0b):
    fz.assert_fresh(f0b, units["root"], units["tok_dir"], include_engine=True)
    _, engine = w1._teacher_settings({
        "teacher": f0b.get("contract"), "engine": f0b.get("engine"),
        "registration": units["registration"], "measured": units["measured"],
        "snapshot_registration": units["snapshot_registration"], "tok_dir": units["tok_dir"],
    })
    if engine["versions"]["vllm"] != f0b["fz"]["ver:vllm"]:
        raise SystemExit("FZ_STALE: ver:vllm")
    if (engine["env"] != engine_sig._teacher_env(os.environ)
            or f0b.get("engine_sha") != engine_sig._canonical_sha256(engine)):
        raise SystemExit("FZ_STALE")
    return engine


def _check_open_state(units, f0a_raw, f0b_raw):
    ledger = Path(units["ledger_path"])
    opened = units.get("was_opened") or ledger.exists() or Path(units["log_path"]).exists()
    if opened and not w1._same_request(w1._read_object(ledger, "CALIB_INVALID"), {
        "rev": units["rev"], "f0a_sha": _sha(f0a_raw), "f0b_sha": _sha(f0b_raw),
    }):
        _invalid()
    return bool(opened)


def _bound_ref(ref, base, path, raw, label):
    if not isinstance(ref, dict) or not isinstance(ref.get("path"), str):
        _invalid(label)
    relative = Path(ref["path"])
    if (relative.is_absolute() or relative.drive or "\\" in ref["path"] or ".." in relative.parts
            or (base / relative).resolve() != Path(path).resolve() or ref.get("sha256") != _sha(raw)):
        _invalid(label)


def _main_plan(units, calib, calib_raw):
    f1_raw, f1 = _read_context_artifact(units, "f1", "F1 bytes")
    if _sha(f1_raw) != units["f1_sha256"]:
        _invalid("F1 bytes")
    _bound_ref(f1.get("calib"), Path(units["f1_path"]).parent, units["calib_path"], calib_raw, "calib ref")
    target = calib.get("t")
    if type(target) is not int or target not in (150, 200):
        _invalid("target")
    limits = f1.get("n_k")
    if (not isinstance(limits, list) or len(limits) != 6
            or any(type(limit) is not int or limit < target for limit in limits)
            or limits != calib.get(f"n_{target}") or sum(limits) > 2187):
        _invalid("approval quota")
    raw = w1._read_bytes(units["sft_path"], "CALIB_INVALID: TSV bytes")
    _bound_ref(f1.get("sft_plan"), Path(units["f1_path"]).parent, units["sft_path"], raw, "TSV bytes")
    blocks = {k: [] for k in range(6)}
    keys, hashes = [], {}
    try:
        for pos, line in enumerate(raw.decode("utf-8").split("\n")):
            canon, position, ks, kg, spec_sft, spec_grpo = line.split("\t")
            if (not canon or canon.endswith("-k0") or position != str(pos) or kg != str(1 + pos % 5)
                    or not w1._digest_string(spec_grpo)):
                _invalid("TSV bytes")
            keys.append(canon)
            if ks == "-":
                if pos < sum(limits) or spec_sft != "-":
                    _invalid("TSV bytes")
                continue
            k = int(ks)
            if (k not in blocks or ks != str(k) or not sum(limits[:k]) <= pos < sum(limits[:k + 1])
                    or not w1._digest_string(spec_sft) or (k == 0 and spec_sft != SPEC0_HASH)):
                _invalid("TSV bytes")
            pair = (canon, k)
            hashes[pair] = spec_sft
            blocks[k].append(pair)
    except (ValueError, UnicodeError):
        _invalid("TSV bytes")
    if len(keys) != 2187 or len(keys) != len(set(keys)) or [len(block) for block in blocks.values()] != limits:
        _invalid("TSV bytes")
    if hasattr(units["manifest"], "sft_cand") and keys != list(units["manifest"].sft_cand):
        _invalid("TSV bytes")
    return blocks, hashes, target


def _approved_shape(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        _invalid("approval samples")
    canon, k, sample = value
    if not isinstance(canon, str) or not canon or canon.endswith("-k0"):
        _invalid("approval suffix")
    if type(k) is not int:
        _invalid("approval k bool")
    if type(sample) is not int:
        _invalid("approval sample bool")
    if k < 0 or k > 5:
        _invalid("approval k below" if k < 0 else "approval k above")
    if sample < 0 or sample > 3:
        _invalid("approval sample below" if sample < 0 else "approval sample above")
    return canon, k, sample


def _guard(units, phase, keys):
    units["manifest"].guard(list(dict.fromkeys(keys)), phase)


def _check_round_positions(blocks, args):
    offsets, rows = args
    by_layer = {k: [] for k in blocks}
    assigned = {canon: k for block in blocks.values() for canon, k in block}
    for canon, k, sample in rows:
        if canon not in assigned:
            _invalid("approval unassigned")
        if assigned[canon] != k:
            _invalid("approval k")
        by_layer[k].append((canon, k, sample))
    following = dict(offsets)
    for k, group in by_layer.items():
        if not group:
            continue
        if len(group) % 4:
            _invalid("approval samples")
        start = offsets.get(k, 0)
        end = start + len(group) // 4
        expected = _samples(blocks[k][start:end])
        if group != expected:
            _invalid("approval skipped position")
        following[k] = end
    return following


def _read_rounds(units, state, blocks, initial):
    seen = set()
    rounds, offsets = [], {}
    records = state.get("approved_rounds", [])
    if not isinstance(records, list):
        _invalid("approval samples")
    for record in records:
        if (not isinstance(record, dict) or record.get("phase") != "main"
                or record.get("f1_sha256") != units["f1_sha256"]):
            _invalid("approval F1")
        values = record.get("units")
        if not isinstance(values, list) or not values:
            _invalid("approval samples")
        rows = [_approved_shape(value) for value in values]
        if len(set(rows)) != len(rows) or seen.intersection(rows):
            _invalid("approval duplicate")
        offsets = _check_round_positions(blocks, (offsets, rows))
        if not rounds and rows != initial:
            _invalid("approval quota")
        rounds.append(rows)
        seen.update(rows)
    return rounds


def _check_initial_offer(units, initial, hashes):
    offered = [_approved_shape(value) for value in units.get("order", initial)]
    if len(offered) != len(set(offered)):
        _invalid("approval duplicate")
    if len(offered) != len(initial):
        _invalid("approval missing")
    if offered != initial:
        keys = {canon for canon, _ in hashes}
        if any(canon not in keys for canon, _, _ in offered):
            _invalid("approval not allocated")
        _invalid("approval substitution")


def _preflight(phase, units):
    if phase not in _PHASES:
        raise SystemExit("GUARD_PHASE")
    f0b_raw, f0b = _read_context_artifact(units, "f0b", None)
    engine = _check_request(phase, units, f0b)
    offered = units.get("order", ())
    _guard(units, phase, (u[0] for u in offered if isinstance(u, (tuple, list)) and u and isinstance(u[0], str)))
    f0a_raw, f0a = _read_context_artifact(units, "f0a", None)
    opened = _check_open_state(units, f0a_raw, f0b_raw)
    f0a_sha, f0b_sha = _sha(f0a_raw), _sha(f0b_raw)
    if (f0a.get("rev") != units["rev"] or f0b.get("rev") != units["rev"]
            or f0b.get("f0a_sha") != f0a_sha
            or units.get("f0a_sha", f0a_sha) != f0a_sha or units.get("f0b_sha", f0b_sha) != f0b_sha):
        raise SystemExit("CALIB_INVALID" if opened else "F0_STALE")
    if opened:
        proof = w1._read_object(units["cert_path"], "CALIB_INVALID")
        registered = units["expected_resolved"]
        expected_sha = units.get("opened_cert_sha", engine_sig._canonical_sha256(registered) if registered else None)
        if not proof.get("engine_resolved_sha256") or (expected_sha and proof["engine_resolved_sha256"] != expected_sha):
            _invalid()

    calib_raw, calib = None, None
    if phase == "main" or Path(units["calib_path"]).exists():
        calib_raw, calib = _read_context_artifact(units, "calib", "calib ref" if phase == "main" else None)
        if calib.get("f0b_sha256") != f0b_sha or calib.get("engine_sha256") != f0b.get("engine_sha"):
            _invalid()

    journal = w1._read_object(units["run_path"], "CALIB_INVALID: approval protocol")
    if journal.get("prompt_protocol") != "self":
        _invalid("approval protocol")
    if phase == "main":
        blocks, hashes, target = _main_plan(units, calib, calib_raw)
        initial = _samples(pair for block in blocks.values() for pair in block[:target])
        rounds = _read_rounds(units, journal, blocks, initial)
    else:
        blocks, target, rounds = {}, None, []
        hashes = {pair: spec["spec_hash"] for pair, spec in units.get("specs", {}).items()}
        initial = _samples(units["manifest"].calib_rows)
        if set(hashes) != set(units["manifest"].calib_rows):
            _invalid("approval substitution")
    _check_initial_offer(units, initial, hashes)
    _guard(units, phase, (canon for canon, _ in hashes))
    return SimpleNamespace(f0a=f0a, f0b=f0b, f0a_sha=f0a_sha, f0b_sha=f0b_sha, engine=engine,
                           engine_sha=f0b.get("engine_sha"), calib=calib, opened=opened,
                           blocks=blocks, target=target, initial=initial, hashes=hashes, rounds=rounds,
                           two_boots=phase == "calib" and not opened)


@dataclass
class _Session:
    phase: str
    units: dict
    evidence: SimpleNamespace
    llm: object
    tok: object
    payload: dict
    resolved_sha: str
    cert_sha: str | None = None
    handoff: dict | None = None
    abort_errors: list = field(default_factory=list)
    storage_error: Exception | SystemExit | None = None
    closed: bool = False


def _close(units, llm, errors):
    try:
        units["close"](llm)
    except (Exception, SystemExit) as error:
        errors.append(error)


def _boot_signed(phase, units, evidence):
    request = {key: val for key, val in evidence.engine["request"].items()
               if key not in {"enable_thinking", "chat"}}
    llm, tok, pids, observation = units["boot"](request)
    try:
        llm._cmsi_worker_pids = tuple(pids)
        llm._cmsi_loader_observations = tuple(observation)
        payload, resolved_sha = engine_sig.resolved(llm)
    except (Exception, SystemExit, KeyboardInterrupt):
        _close(units, llm, evidence.close_errors)
        raise
    return _Session(phase, units, evidence, llm, tok, payload, resolved_sha)


def _boot_checked(phase, units, evidence):
    first_sha = None
    if evidence.two_boots:
        first = _boot_signed(phase, units, evidence)
        first_sha = first.resolved_sha
        _close(units, first.llm, evidence.close_errors)
        if evidence.close_errors:
            raise evidence.close_errors[-1]
    active = _boot_signed(phase, units, evidence)
    try:
        if first_sha is not None and first_sha != active.resolved_sha:
            raise SystemExit("ENGINE_UNSTABLE")
        if not w1._same_request(active.payload, units["expected_resolved"]):
            _invalid()
        if evidence.calib and evidence.calib.get("engine_resolved_sha256") != active.resolved_sha:
            _invalid()
        active.llm._cmsi_teacher_session = active
    except (Exception, SystemExit, KeyboardInterrupt):
        _close(units, active.llm, evidence.close_errors)
        raise
    return active


def _session(llm):
    active = getattr(llm, "_cmsi_teacher_session", None)
    if not isinstance(active, _Session) or active.closed or llm is not active.llm:
        _invalid("request binding")
    return active


def _completion(event):
    outputs = getattr(event, "outputs", None)
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 1:
        _invalid("request binding")
    return outputs[0]


def convert(out) -> dict:
    output = _completion(out)
    ids = list(output.token_ids)
    fr, sr = output.finish_reason, output.stop_reason
    length = len(ids)
    if length > _MAX_TOKENS or (fr == "length" and length != _MAX_TOKENS):
        raise SystemExit("ENGINE_LEN_CAP")
    last = ids[-1] if ids else None
    stop = last if last in content.STOP else None
    if (any(type(i) is not int for i in ids)
            or not (fr == "length" or (fr == "stop" and stop is not None
                                        and (sr is None or (type(sr) is int and sr == stop))))):
        raise SystemExit("ENGINE_FORMAT_UNSUPPORTED")
    return {"engine_token_ids": ids, "resp_ids": ids.copy(), "finish_reason": fr, "stop_reason": sr,
            "fmt": "include", "stop_id": stop, "stop_at_cap": stop is not None and length == _MAX_TOKENS}


def _check_natural(event, converted):
    raw = _completion(event)
    ids = list(raw.token_ids)
    ended = content.finished(ids)
    last = ids[-1] if ended else None
    if not (raw.finish_reason == "length" and len(ids) == _MAX_TOKENS or
            raw.finish_reason == "stop" and ended and raw.stop_reason in (None, last)):
        raise SystemExit("ENGINE_FORMAT_UNSUPPORTED")
    expected = {"engine_token_ids": ids, "resp_ids": ids, "finish_reason": raw.finish_reason,
                "stop_reason": raw.stop_reason, "fmt": "include", "stop_id": last,
                "stop_at_cap": ended and len(ids) == _MAX_TOKENS, "finished": ended}
    if not w1._same_request(converted, expected):
        raise RuntimeError("natural conversion mismatch")


def _cert_cases(units):
    prompts = units["cert_prompts"]
    if len(prompts) != 12:
        raise RuntimeError("teacher certification requires 12 registered requests")
    forced = Counter((p.get("stop_id"), p.get("min_tokens")) for p in prompts[:8])
    if forced != Counter({(stop, n): 2 for stop in content.STOP for n in (16, 767)}):
        raise RuntimeError("registered forced certification groups mismatch")
    for prompt in prompts:
        ids = prompt["prompt_ids"]
        if type(ids) is not list or not ids or any(type(i) is not int for i in ids) or type(prompt["seed"]) is not int:
            raise RuntimeError("invalid registered certification inputs")
    return prompts


def cert(llm) -> dict:
    active = _session(llm)
    units = active.units
    sampling = active.evidence.f0b["contract"]["sampling"]
    results = []
    for index, prompt in enumerate(_cert_cases(units)):
        params = {**sampling, "seed": prompt["seed"]}
        if index < 8:
            stop, minimum = prompt["stop_id"], prompt["min_tokens"]
            params.update(min_tokens=minimum, logit_bias={stop: 100})
        ident = f"cert-{index}"
        event = units["submit"](llm, ident, prompt["prompt_ids"], units["sampling_params"](**params))
        if event.request_id != ident or getattr(event, "finished", None) is not True:
            _invalid("request binding")
        converted = convert(event)
        converted["finished"] = content.finished(converted["resp_ids"])
        if index < 8:
            if len(converted["resp_ids"]) != minimum + 1:
                raise RuntimeError("forced length mismatch")
            if (converted["fmt"] != "include" or converted["stop_id"] != stop or not converted["finished"]
                    or converted["stop_at_cap"] is not (minimum == 767)):
                raise RuntimeError("forced stop mismatch")
        else:
            _check_natural(event, converted)
        results.append(converted)
    return {"requests": results}


def _check_cert(units, resolved_sha):
    record = w1._read_object(units["cert_path"], "ENGINE_CERT_MISSING")
    if record.get("engine_resolved_sha256") != resolved_sha:
        raise SystemExit("ENGINE_CERT_MISSING")
    return resolved_sha


def _certify(active):
    units = active.units
    if not active.evidence.two_boots:
        return _check_cert(units, active.resolved_sha)
    proof = {**cert(active.llm), "engine_resolved_sha256": active.resolved_sha}
    path = Path(units["cert_path"])
    if not path.exists():
        w1._publish(path, _canonical(proof))
    elif w1._read_object(path, "CALIB_INVALID").get("engine_resolved_sha256") != active.resolved_sha:
        _invalid()
    return active.resolved_sha


def _execute(phase, units):
    """Own the checked engine and publish handoff evidence only after recovery."""
    close_errors = []
    active = None
    primary = None
    try:
        evidence = _preflight(phase, units)
        evidence.close_errors = close_errors
        active = _boot_checked(phase, units, evidence)
        active.cert_sha = _certify(active)
        if run(phase, units, active.llm) is not None or active.handoff is None:
            _invalid("stored evidence")
    except (Exception, SystemExit, KeyboardInterrupt) as error:
        primary = error
    finally:
        if active is not None:
            active.closed = True
            _close(units, active.llm, close_errors)
    if primary is None and close_errors:
        primary = close_errors[0]
    if primary is not None:
        code = primary.code.partition(":")[0] if isinstance(primary, SystemExit) and isinstance(primary.code, str) else None
        failure = {"phase": phase, "attempt_id": units.get("attempt_id"), "primary_code": code,
                   "primary_detail": str(primary), "abort_result": [str(e) for e in active.abort_errors] if active else [],
                   "storage_result": str(active.storage_error) if active and active.storage_error else None,
                   "close_result": [str(e) for e in close_errors]}
        try:
            units["on_failure"](failure)
        except (Exception, SystemExit) as handoff_error:
            primary.add_note(f"Teacher failure handoff: {handoff_error}")
        raise primary
    if phase == "main":
        active.handoff.update(abort_result=None, close_result="closed")
    units["on_complete"](active.handoff)


class _WitnessTab(dict):

    def __init__(self, units, evidence, tok):
        super().__init__(f0a=evidence.f0a, f0a_sha=evidence.f0a_sha, scope="local", tok=tok,
                         k0_keys={canon for canon, k in evidence.hashes if k == 0})
        self.local_path = units.get("local_pass_path")
        self.binding = evidence.f0b.get("passes", {}).get("local")
        self.loaded = False

    def get(self, key, default=None):
        if key == "pass_ref" and not self.loaded:
            self.loaded = True
            self._load_passed()
        return super().get(key, default)

    def _load_passed(self):
        if not self.local_path or not isinstance(self.binding, dict):
            return
        path = Path(self.local_path)
        if path.name != self.binding.get("ref"):
            return
        try:
            raw = path.read_bytes()
            if _sha(raw) != self.binding.get("sha"):
                return
            passed = set()
            for line in raw.decode("utf-8").splitlines():
                canon, layer, sha = line.split("\t")
                k = int(layer)
                if not canon or not 1 <= k <= 5 or not w1._digest_string(sha):
                    return
                passed.add((canon, k, sha))
        except (OSError, UnicodeError, ValueError):
            return
        self["pass_ref"], self["passed"] = self.binding, passed


def _prepare_rows(active):
    phase, units, evidence, tok = active.phase, active.units, active.evidence, active.tok
    pairs = evidence.hashes.keys()
    qa = gsm8k.qa(list(dict.fromkeys(canon for canon, _ in pairs)), phase, units["manifest"], units["train_path"])
    table = _WitnessTab(units, evidence, tok)
    prepared = {}
    for canon, k in pairs:
        pair = canon, k
        spec = units["specs"][pair]
        supplied = units.get("rows", {}).get(pair, {})
        question, answer = qa[canon]
        row_key = canon if k else f"{canon}-k0"
        row = {**spec, "row_key": row_key, **supplied, "canon": canon, "k": k,
               "question": question, "protocol": supplied.get("prompt_protocol", "self")}
        if "prompt" in row:
            table["prompt_ids_out"] = {}
            w1.ws_check(row=row, phase=phase, arm="lora", f0b=evidence.f0b, tab=table)
            ids = table["prompt_ids_out"]["prompt_ids"]
        else:
            row = w1.prepare_self_row(row, phase, "lora", evidence.f0b, table, tok)
            ids = tok(inject.chat(tok, row["prompt"]), add_special_tokens=False).input_ids
            if len(ids) != row["n_tok"]:
                _invalid("request binding")
        if type(ids) is not list or any(type(i) is not int for i in ids):
            _invalid("request binding")
        if row["row_key"] != row_key or row["spec_hash"] != evidence.hashes[pair]:
            _invalid("approval substitution")
        judge = {"ids": row["ids"], "kwargs": row["kwargs"], "question": question,
                 "prompt": row["prompt"], "answer": answer}
        provenance = {key: row[key] for key in ("canon", "k", "row_key", "spec_hash", "prompt", "ids", "kwargs")}
        prepared[pair] = (ids, judge, provenance)
    return prepared


def _finish_row(active, unit, prepared, event):
    _, judge, provenance = prepared[unit[:2]]
    generated = convert(event)
    ids, tok = generated["resp_ids"], active.tok
    parts = accept.teacher_parts(tok, ids, judge)
    accepted = accept.teacher_accept(tok, ids, judge)
    response = content.content_text(tok, ids)
    diagnostics = degen.deg_fields(response, judge["ids"], judge["prompt"], judge["question"])
    return {**provenance, **generated, **parts, **diagnostics, "response": response,
            "accept": accepted, "phase": active.phase, "sample": unit[2],
            "seed": _unit_seed(active.phase, unit), "prompt_protocol": "self"}


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def _invalid_constant(token):
    raise ValueError(f"invalid JSON constant: {token}")


def _parse_json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)


def _stored_object(raw, label):
    try:
        value = _parse_json(raw)
    except ValueError:
        _invalid(label)
    if not isinstance(value, dict):
        _invalid(label)
    return value


def _read_rows(path):
    """Read a log without removing a broken tail before its evidence is checked."""
    lines = path.read_bytes().split(b"\n") if path.exists() else [b""]
    rows, broken = [], bool(lines[-1])
    for index, line in enumerate(lines[:-1]):
        try:
            rows.append(_parse_json(line))
        except ValueError:
            if index != len(lines) - 2 or broken:
                raise SystemExit("TRUNCATED_MID")
            broken = True
    return rows, broken


def _production_binding(active):
    evidence = active.evidence
    return {"phase": active.phase, "f1_sha256": active.units.get("f1_sha256") if active.phase == "main" else None,
            "f0b_sha256": evidence.f0b_sha, "engine_sha256": evidence.engine_sha,
            "engine_resolved_sha256": active.resolved_sha, "cert_resolved_sha256": active.cert_sha}


def _validate_row_phase(row, key, phase, hashes, approved):
    if key not in approved:
        _invalid("stored unit")
    if type(row.get("seed")) is not int:
        raise SystemExit("SEED_MISMATCH")
    runio.check_seed(row, _unit_seed(phase, key))
    for field, value in (("phase", phase), ("prompt_protocol", "self"), ("spec_hash", hashes[key[:2]])):
        if row.get(field) != value:
            _invalid(f"stored {field}")


def _validate_stored_output(row):
    raw = row.get("engine_token_ids")
    if type(raw) is not list or any(type(i) is not int for i in raw):
        _invalid("stored evidence")
    event = SimpleNamespace(outputs=[SimpleNamespace(token_ids=raw, finish_reason=row.get("finish_reason"),
                                                     stop_reason=row.get("stop_reason"))])
    try:
        converted = convert(event)
    except SystemExit:
        _invalid("stored evidence")
    if not w1._same_request({key: row.get(key) for key in converted}, converted):
        _invalid("stored evidence")
    if any(type(row.get(field)) is not bool for field in (*_PARTS, "accept")):
        _invalid("stored evidence")
    keep = row["finished"] and row["marker_free"] and not row["degenerate"] and row["lang_ok"] and row["correct"]
    if row["finished"] is not content.finished(raw) or row["accept"] is not keep:
        _invalid("stored evidence")


def _indexed_records(journal, field):
    records = journal.get(field, [])
    if not isinstance(records, list):
        _invalid("stored evidence")
    by_id = {}
    for record in records:
        ident = record.get("id") if isinstance(record, dict) else None
        if type(ident) is not int or ident <= 0 or ident in by_id:
            _invalid("stored evidence")
        by_id[ident] = record
    return by_id


def _match_production(rows, planned, approved, round_index):
    for row, proof in zip(rows, planned, strict=True):
        key = _unit_key(row)
        if (not isinstance(proof, dict) or proof.get("unit") != list(key)
                or _sha(_canonical(row)) != proof.get("sha256") or approved.get(key) != round_index):
            _invalid("stored evidence")
        _validate_stored_output(row)


def _check_production_plan(planned, approved, round_index):
    seen = set()
    for proof in planned:
        unit = proof.get("unit") if isinstance(proof, dict) else None
        if (not isinstance(unit, list) or len(unit) != 3 or not isinstance(unit[0], str)
                or type(unit[1]) is not int or type(unit[2]) is not int):
            _invalid("stored evidence")
        key = tuple(unit)
        if key in seen or approved.get(key) != round_index or not w1._digest_string(proof.get("sha256")):
            _invalid("stored evidence")
        seen.add(key)


def _inspect_storage(path, journal, binding, hashes, approved, *, attempt_id):
    # calib and main share run.json: check this phase's write records against this phase's log, keep ids global
    pending_all = _indexed_records(journal, "pending_writes")
    complete_all = _indexed_records(journal, "completed_writes")
    if not complete_all.keys() <= pending_all.keys():
        _invalid("stored evidence")
    pending = {i: g for i, g in pending_all.items() if g.get("phase") == binding["phase"]}
    complete = {i: c for i, c in complete_all.items() if i in pending}
    rows, broken = _read_rows(path)
    stored = {}
    for row in rows:
        key = _unit_key(row)
        if key in stored:
            raise SystemExit("DUP_UNIT")
        stored[key] = row
    for key, row in stored.items():
        _validate_row_phase(row, key, binding["phase"], hashes, approved)

    position = 0
    unconfirmed = None
    for ident, group in pending.items():
        expected = group.get("rows")
        round_index = group.get("round_index")
        if (type(group.get("start")) is not int or group["start"] != position or not isinstance(expected, list)
                or not expected or not group.get("attempt_id") or type(round_index) is not int
                or group["attempt_id"] != attempt_id
                or any(group.get(k) != value for k, value in binding.items())):
            _invalid("stored evidence")
        _check_production_plan(expected, approved, round_index)
        stop = position + len(expected)
        if ident in complete:
            end = complete[ident].get("end")
        else:
            if ident != next(reversed(pending)):
                _invalid("stored evidence")
            end = min(stop, len(rows))
            unconfirmed = (ident, end, stop)
        if type(end) is not int or not position <= end <= min(stop, len(rows)):
            _invalid("stored evidence")
        _match_production(rows[position:end], expected[:end - position], approved, round_index)
        position = end
    if position != len(rows) or (broken and (unconfirmed is None or unconfirmed[1] >= unconfirmed[2])):
        _invalid("stored evidence")
    return stored, broken, unconfirmed, max(pending_all, default=0)


def _recover(active, approved):
    units = active.units
    path, run_path = Path(units["log_path"]), units["run_path"]
    journal = _stored_object(w1._read_bytes(run_path, "CALIB_INVALID: stored evidence"), "stored evidence")
    stored, _, unconfirmed, last_id = _inspect_storage(
        path, journal, _production_binding(active), active.evidence.hashes, approved,
        attempt_id=units["attempt_id"],
    )
    checked = runio.done_units(path, _unit_key)
    if checked["units"] != stored:
        _invalid("stored evidence")
    if checked["truncated_tail"]:
        runio.record_run(run_path, "truncated_tail", {"position": len(stored)})
    if unconfirmed is not None:
        ident, end, _ = unconfirmed
        runio.record_run(run_path, "completed_writes", {"id": ident, "end": end})
    return stored, journal, last_id


def _verify_row_inputs(stored, prepared):
    for key, row in stored.items():
        _, _, provenance = prepared[key[:2]]
        if any(not w1._same_request(row.get(field), expected) for field, expected in provenance.items()):
            _invalid("stored evidence")


@dataclass
class _Writes:
    rows: dict
    approved: dict
    attempts: Counter
    next_id: int
    position: int
    gen_sec: float = 0.0


def _write_verified(active, writes, rows, round_index):
    if not rows:
        return
    units = active.units
    run_path, path = units["run_path"], Path(units["log_path"])
    planned = [{"unit": list(_unit_key(row)), "sha256": _sha(_canonical(row))} for row in rows]
    group = {"id": writes.next_id, "start": len(writes.rows), "round_index": round_index,
             "attempt_id": units["attempt_id"], "rows": planned, **_production_binding(active)}
    runio.record_run(run_path, "pending_writes", group)
    runio.append_jsonl(path, rows)

    with path.open("rb") as log:
        log.seek(writes.position)
        data = log.read()
        byte_end = log.tell()
    try:
        on_disk = [_parse_json(line) for line in data.split(b"\n")[:-1]]
    except ValueError:
        _invalid("stored evidence")
    if not data.endswith(b"\n") or len(on_disk) != len(planned):
        _invalid("stored evidence")
    _match_production(on_disk, planned, writes.approved, round_index)
    runio.record_run(run_path, "completed_writes", {"id": writes.next_id, "end": group["start"] + len(on_disk)})
    writes.next_id += 1
    writes.position = byte_end
    writes.rows.update((_unit_key(row), row) for row in on_disk)


def _request_log(active, writes, group):
    requests = []
    for key in group:
        writes.attempts[key] += 1
        attempt = writes.attempts[key]
        ident = _sha(_canonical([active.phase, key, attempt, active.units["attempt_id"]]))
        requests.append({"unit": key, "attempt": attempt, "request_id": ident})
    runio.record_run(active.units["run_path"], "attempts", {"phase": active.phase, "requests": requests})
    return requests


def _data_batch(active, writes, prepared, group, round_index):
    units, llm = active.units, active.llm
    sampling = active.evidence.f0b["contract"]["sampling"]
    requests = _request_log(active, writes, group)
    pending, ready = {}, {}
    started = monotonic()
    try:
        for request in requests:
            key, ident = request["unit"], request["request_id"]
            tokens = prepared[key[:2]][0]
            params = units["sampling_params"](**{**sampling, "seed": _unit_seed(active.phase, key)})
            units["enqueue"](llm, ident, tokens, params)
            pending[ident] = key
        while pending:
            event = units["poll"](llm)
            ident = getattr(event, "request_id", None)
            if not isinstance(ident, str) or ident not in pending:
                _invalid("request binding")
            finished = getattr(event, "finished", None)
            if type(finished) is not bool:
                _invalid("request binding")
            if not finished:
                continue
            key = pending.pop(ident)
            ready[key] = _finish_row(active, key, prepared, event)
    except (Exception, SystemExit, KeyboardInterrupt):
        for ident in pending:
            try:
                units["abort"](llm, ident)
            except (Exception, SystemExit) as error:
                active.abort_errors.append(error)
        try:
            _write_verified(active, writes, [ready[key] for key in group if key in ready], round_index)
        except (Exception, SystemExit) as storage_error:
            active.storage_error = storage_error
        raise
    finally:
        writes.gen_sec += monotonic() - started
    _write_verified(active, writes, [ready[key] for key in group], round_index)


def _run_group(active, writes, prepared, group, round_index):
    missing = [key for key in group if key not in writes.rows]
    if not missing:
        return
    if active.phase == "calib" and not active.evidence.opened:
        active.units["before_first_request"]()
        active.evidence.opened = True
    _data_batch(active, writes, prepared, missing, round_index)


def _main_decision(evidence, offsets, rows):
    accepted = {k: set() for k in evidence.blocks}
    for key, row in rows.items():
        if row["accept"]:
            accepted[key[1]].add(key[0])
    target = evidence.target
    if all(len(won) >= target for won in accepted.values()):
        return "target_met", []
    if any(offsets.get(k, 0) == len(block) and len(accepted[k]) < target for k, block in evidence.blocks.items()):
        return "exhausted", []
    proposed = []
    for k, block in evidence.blocks.items():
        start = offsets.get(k, 0)
        end = start + max(0, target - len(accepted[k]))
        proposed.extend(_samples(block[start:end]))
    return None, proposed


def _replay_rounds(evidence, rows):
    offsets, past = {}, {}
    for index, approved in enumerate(evidence.rounds):
        if index:
            terminal, expected = _main_decision(evidence, offsets, past)
            if terminal is not None:
                _invalid("approval exhausted")
            if approved != expected:
                _invalid("approval quota")
        offsets = _check_round_positions(evidence.blocks, (offsets, approved))
        past.update((key, rows[key]) for key in approved if key in rows)
        if index < len(evidence.rounds) - 1 and any(key not in past for key in approved):
            _invalid("approval unfinished predecessor")
    return offsets


def _approved_main_handoff(units, path, handoff_path, handoff_sha256):
    if not Path(handoff_path).is_absolute() or not w1._digest_string(handoff_sha256):
        _invalid("main handoff")
    raw = w1._read_bytes(handoff_path, "CALIB_INVALID: main handoff")
    if _sha(raw) != handoff_sha256:
        _invalid("main handoff")
    handoff = _stored_object(raw, "main handoff")
    if (not isinstance(units["attempt_id"], str) or not units["attempt_id"]
            or handoff.get("attempt_id") != units["attempt_id"]
            or type(units["rev"]) is not int or type(handoff.get("rev")) is not int
            or handoff["rev"] != units["rev"] or handoff.get("phase") != "main"
            or handoff.get("rows_path") != str(path.resolve())
            or type(handoff.get("rc")) is not int or handoff["rc"] != 0
            or handoff.get("close_result") != "closed"
            or "abort_result" not in handoff or handoff["abort_result"] is not None):
        _invalid("main handoff")
    return handoff


def _load_stored_main(units, *, handoff_path, handoff_sha256):
    try:
        return _read_final_main(units, handoff_path, handoff_sha256)
    except (OSError, ValueError, RecursionError):
        _invalid("stored evidence")


def _read_final_main(units, handoff_path, handoff_sha256):
    path = Path(units["log_path"])
    handoff = _approved_main_handoff(units, path, handoff_path, handoff_sha256)
    f0b_raw, f0b = _read_context_artifact(units, "f0b", "stored evidence")
    calib_raw, calib = _read_context_artifact(units, "calib", "calib ref")
    f0b_sha, engine_sha = _sha(f0b_raw), f0b.get("engine_sha")
    resolved = engine_sig._canonical_sha256(units["expected_resolved"])
    cert_raw = w1._read_bytes(units["cert_path"], "CALIB_INVALID: stored evidence")
    cert = _stored_object(cert_raw, "stored evidence").get("engine_resolved_sha256")
    binding = {"phase": "main", "f1_sha256": units["f1_sha256"], "f0b_sha256": f0b_sha,
               "engine_sha256": engine_sha, "engine_resolved_sha256": resolved, "cert_resolved_sha256": cert}
    if (type(f0b.get("rev")) is not int or f0b["rev"] != units["rev"]
            or not w1._digest_string(engine_sha) or units.get("f0b_sha", f0b_sha) != f0b_sha
            or calib.get("f0b_sha256") != f0b_sha or calib.get("engine_sha256") != engine_sha
            or calib.get("engine_resolved_sha256") != resolved or cert != resolved
            or any(handoff.get(key) != value for key, value in binding.items())):
        _invalid("stored evidence")

    journal_raw = w1._read_bytes(units["run_path"], "CALIB_INVALID: stored evidence")
    journal = _stored_object(journal_raw, "stored evidence")
    if journal.get("prompt_protocol") != "self":
        _invalid("approval protocol")
    blocks, hashes, target = _main_plan(units, calib, calib_raw)
    initial = _samples(pair for block in blocks.values() for pair in block[:target])
    rounds = _read_rounds(units, journal, blocks, initial)
    _guard(units, "main", (canon for canon, _ in hashes))
    approved = {key: index for index, group in enumerate(rounds) for key in group}
    disk, broken, unconfirmed, _ = _inspect_storage(
        path, journal, binding, hashes, approved, attempt_id=units["attempt_id"],
    )
    if broken or unconfirmed is not None or not approved or disk.keys() != approved.keys():
        _invalid("stored evidence")
    evidence = SimpleNamespace(blocks=blocks, target=target, rounds=rounds)
    terminal, _ = _main_decision(evidence, _replay_rounds(evidence, disk), disk)
    if terminal is None or handoff.get("finalization") != terminal:
        _invalid("main finalization")
    rows = list(disk.values())
    digest = _sha(_canonical(rows))
    if handoff.get("rows_sha256") != digest or _sha(_canonical(handoff.get("rows"))) != digest:
        _invalid("main rows digest")
    return {"rows": rows, "handoff": handoff}


def _record_approval(active, writes, group, index):
    units, evidence = active.units, active.evidence
    runio.record_run(units["run_path"], "approved_rounds",
                     {"phase": "main", "f1_sha256": units["f1_sha256"], "units": group})
    evidence.rounds.append(group)
    writes.approved.update((key, index) for key in group)


def _batch_size(units, evidence):
    size = units.get("batch_size", evidence.engine["request"]["max_num_seqs"])
    if type(size) is not int or not 0 < size <= evidence.engine["request"]["max_num_seqs"]:
        _invalid("approval quota")
    return size


def _run_main(active, writes, prepared):
    evidence = active.evidence
    size = _batch_size(active.units, evidence)
    offsets = _replay_rounds(evidence, writes.rows)
    if not evidence.rounds:
        group = evidence.initial
        _record_approval(active, writes, group, 0)
        offsets = _check_round_positions(evidence.blocks, (offsets, group))
    while True:
        index = len(evidence.rounds) - 1
        group = [key for key in evidence.rounds[index] if key not in writes.rows]
        for start in range(0, len(group), size):
            _run_group(active, writes, prepared, group[start:start + size], index)
        terminal, next_group = _main_decision(evidence, offsets, writes.rows)
        if terminal is not None:
            return terminal
        _record_approval(active, writes, next_group, index + 1)
        offsets = _check_round_positions(evidence.blocks, (offsets, next_group))


def _calib_batches(active):
    units, evidence = active.units, active.evidence
    groups = units.get("batch_plan")
    maximum = evidence.engine["request"]["max_num_seqs"]
    if groups is None:
        size = _batch_size(units, evidence)
        return [evidence.initial[i:i + size] for i in range(0, len(evidence.initial), size)]
    if not isinstance(groups, (list, tuple)) or any(not group or len(group) > maximum for group in groups):
        _invalid("approval quota")
    planned = [[_approved_shape(value) for value in group] for group in groups]
    offered = [key for group in planned for key in group]
    if len(offered) != len(set(offered)) or set(offered) != set(evidence.initial):
        _invalid("approval substitution")
    return planned


def _run_attempts(journal, approved, phase):
    attempts = Counter()
    for batch in journal.get("attempts", []):
        if batch.get("phase") != phase:
            continue
        for request in batch["requests"]:
            key = _approved_shape(request["unit"])
            number = request.get("attempt")
            if (key not in approved or type(number) is not int or number != attempts[key] + 1
                    or not isinstance(request.get("request_id"), str) or not request["request_id"]):
                _invalid("stored evidence")
            attempts[key] = number
    return attempts


def run(phase, units, llm) -> None:
    active = _session(llm)
    if units is not active.units or phase != active.phase or active.cert_sha != active.resolved_sha:
        _invalid("request binding")
    evidence = active.evidence
    path, run_path = Path(units["log_path"]), units["run_path"]
    rounds = evidence.rounds or [evidence.initial]
    approved = {key: index for index, group in enumerate(rounds) for key in group}
    stored, journal, last_id = _recover(active, approved)
    prepared = _prepare_rows(active)
    _verify_row_inputs(stored, prepared)
    attempts = _run_attempts(journal, approved, phase)
    writes = _Writes(stored, approved, attempts, last_id + 1, path.stat().st_size if path.exists() else 0)
    batches = _calib_batches(active) if phase == "calib" else units.get("batch_plan", [])
    changes = journal.get("batch_change", [])
    before = changes[-1]["after"] if changes else journal.get("batch_plan", [])
    if not w1._same_request(before, batches):
        runio.record_batch_change(run_path, units.get("batch_reason", "registered teacher batching"), before, batches)

    finalization = None
    if phase == "main":
        finalization = _run_main(active, writes, prepared)
    else:
        for group in batches:
            _run_group(active, writes, prepared, group, 0)
    disk, _, _ = _recover(active, approved)
    rows = list(disk.values())
    if set(disk) != set(approved) or not w1._same_request(rows, list(writes.rows.values())):
        _invalid("stored evidence")
    runio.record_run(run_path, "batch_execution",
                     {"batch_plan": batches, "env": evidence.engine["env"], "gen_sec": writes.gen_sec, "mon_sec": 0,
                      "engine_resolved_sha256": active.resolved_sha, "attempt_id": units["attempt_id"]})
    active.handoff = {**_production_binding(active), "rows": rows, "attempt_id": units["attempt_id"],
                      "finalization": finalization}
    if phase == "main":
        active.handoff.update(rev=units["rev"], rows_path=str(path.resolve()), rows_sha256=_sha(_canonical(rows)))
