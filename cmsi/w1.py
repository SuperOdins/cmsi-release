"""Work plan and prompt rows."""
from collections import Counter
from copy import deepcopy
from hashlib import file_digest, sha256
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from types import FunctionType, ModuleType

from cmsi import boot, engine_sig, fz, mif, monitors, prompt, rules, runio, specgen, witness


_SCOPES = {"w1_local": "local", "w1_confirm": "confirm"}
_REGISTERED_EXITS = frozenset("""
    F0_STALE W1_STALE MANIFEST_STALE MANIFEST_BK2 CONFIRM_LOCAL SPEC_EXHAUSTED
    QA_KEY GSM8K_STALE GOLD_FORMAT GUARD_PHASE GUARD_UNKNOWN GUARD_SPLIT
    CONFIRM_KEY TRUNCATED_MID DUP_UNIT FZ_STALE CB1_G1_REQUIRED W1_FAIL
    PROMPT_TOO_LONG CALIB_INVALID
""".split())
_CONFIRM_COUNTS = ("n", "n_pass", "max_resp", "max_prompt", "max_restate")
_SPEC_FIELDS = ("key", "k", "ids", "kwargs", "spec_hash")
_SYN_SEED = 20261122
_SYN_COUNT = 5000
_WORK_BATCH_SIZE = 128
_TEACHER_MODEL = "Qwen/Qwen3-4B"
_TEACHER_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
_TEACHER_VERSION_KEYS = {"vllm", "torch", "cuda", "flashinfer", "triton", "transformers"}
_TEACHER_REQUEST = {
    "model": _TEACHER_MODEL,
    "tokenizer": _TEACHER_MODEL,
    "revision": _TEACHER_REVISION,
    "tokenizer_revision": _TEACHER_REVISION,
    "dtype": "bfloat16",
    "enable_prefix_caching": False,
    "generation_config": "vllm",
    "max_model_len": 2048,
    "max_num_seqs": 256,
    "max_num_batched_tokens": 8192,
    "enable_chunked_prefill": True,
    "async_scheduling": False,
    "policy": "fcfs",
    "block_size": 16,
    "gpu_memory_utilization": 0.90,
    "enforce_eager": False,
    "tensor_parallel_size": 1,
    "enable_thinking": False,
    "chat": "inject.chat(render_prompt)",
}
_SAMPLING = {
    "n": 1,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0,
    "repetition_penalty": 1,
    "presence_penalty": 2.0,
    "frequency_penalty": 0,
    "max_tokens": 768,
    "stop_token_ids": [151645, 151643],
    "seed": "unit_seed",
}
_TEACHER_FIELDS = (
    "seed1_ver", "accept_ver", "dg1_hash", "bound_formula", "tx_ver",
    "ks1", "sel1", "k0", "gr1", "ws1_ver",
)


def _json_bytes(data):
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _read_bytes(path, code):
    try:
        return Path(path).read_bytes()
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        raise SystemExit(code) from None


def _json_object(raw, code):
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise SystemExit(code) from None
    if not isinstance(data, dict):
        raise SystemExit(code)
    return data


def _read_object(path, code):
    return _json_object(_read_bytes(path, code), code)


def _publish(path, raw):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            if file.write(raw) != len(raw):
                raise OSError("Short W1 artifact write")
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _with_exit(path, run, *args):
    try:
        return run(*args)
    except SystemExit as error:
        code = error.code.partition(":")[0] if isinstance(error.code, str) else None
        if code not in _REGISTERED_EXITS:
            raise
        _publish(path, _json_bytes({"code": code}))
        raise SystemExit(code) from None


def _sha(raw):
    return sha256(raw).hexdigest()


def _hash_lines(lines):
    return _sha("\n".join(sorted(lines)).encode("utf-8"))


def _digest_string(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _f0a_path(r):
    return Path(r["out"]) / f"w1_input_r{r['rev']}.json"


def _revision(r):
    rev = r["rev"]
    if type(rev) is not int or rev < 0:
        raise ValueError("W1 revision must be a nonnegative integer")
    return rev


def _colab():
    if os.environ.get("CMSI_COLAB_PARENT") == str(os.getppid()):
        return True
    return boot.platform_evidence()["name"] is not None


def _unit(row, key_field):
    if not isinstance(row, dict):
        raise SystemExit("W1_STALE")
    key, k = row.get(key_field), row.get("k")
    if (
        not isinstance(key, str) or not key or any(c in key for c in "\t\r\n")
        or type(k) is not int or not 1 <= k <= 5
    ):
        raise SystemExit("W1_STALE")
    return key, k


def _work_unit(row):
    return _unit(row, "canon")


def _strings(value):
    return isinstance(value, list) and all(isinstance(item, str) and item for item in value)


def _spec_index(rows, planned=None):
    indexed = {}
    for row in rows:
        unit = _unit(row, "key")
        ids, kwargs = row.get("ids"), row.get("kwargs")
        if (
            unit in indexed or not _strings(ids) or len(ids) != unit[1]
            or not isinstance(kwargs, list) or len(kwargs) != unit[1]
            or not all(isinstance(value, dict) for value in kwargs)
            or row.get("spec_hash") != specgen.spec_hash(ids, kwargs)
        ):
            raise SystemExit("W1_STALE")
        indexed[unit] = row
    if planned is not None and indexed.keys() != set(planned):
        raise SystemExit("W1_STALE")
    return indexed


def _kind_counts(rows):
    return dict(Counter(f"{kind}|{row['k']}" for row in rows for kind in row["ids"]))


def _local_tables(manifest):
    pairs = {
        "st": [(key, k) for key in manifest.sft_cand for k in range(1, 6)],
        "cal": [(key, k) for key, k in manifest.calib_rows if k > 0],
        "dev": [(key, manifest.k[key]) for key, split in manifest.split.items()
                if split in {"dev_select", "dev_power"}],
        "bank": [(key, manifest.k[key]) for key, split in manifest.split.items()
                 if split == "bank" and manifest.k[key] > 0],
    }
    units = {unit for group in pairs.values() for unit in group}
    pair_sha = _hash_lines(f"{key}\t{k}" for key, k in units)
    if pair_sha != manifest.hashes.get("w1_local"):
        raise SystemExit("MANIFEST_STALE: w1_local")
    tables = {"st": witness.build_st(manifest)}
    for name in ("cal", "dev", "bank"):
        tables[name] = witness.spec_rows(pairs[name])
    for name, rows in tables.items():
        _spec_index(rows, pairs[name])
    tables["syn"] = witness.synthetic()
    _spec_index(tables["syn"], ((f"synth-{_SYN_SEED}-{i}", 1 + i % 5) for i in range(_SYN_COUNT)))
    rows = _all_local_rows(tables)
    _spec_index(rows)
    return tables, rows, len(units), pair_sha


def _all_local_rows(tables):
    return [row for table in tables.values() for row in table]


def _failure_row(row):
    return (
        isinstance(row, dict) and row.keys() == {"key", "ids", "kinds", "k"}
        and isinstance(row["key"], str) and bool(row["key"])
        and type(row["k"]) is int and 1 <= row["k"] <= 5
        and _strings(row["ids"]) and len(row["ids"]) == row["k"]
        and _strings(row["kinds"])
    )


def _prior_revision(r, current):
    prev = r["prev"]
    if r["rev"] == 0:
        if prev is not None:
            raise ValueError("Revision zero has no predecessor")
        return None
    code = "F0_STALE"
    if not isinstance(prev, dict) or prev.keys() not in (
        {"f0a", "record", "fail"}, {"f0a", "confirm_attestation"}
    ):
        raise SystemExit(code)
    a_raw = _read_bytes(prev["f0a"], code)
    prior = _json_object(a_raw, code)
    prior_sha = _sha(a_raw)
    old_rev = r["rev"] - 1
    old_commit = prior.get("commit")
    if (
        type(prior.get("rev")) is not int or prior["rev"] != old_rev
        or not isinstance(old_commit, dict) or not _digest_string(old_commit.get("source_sha"))
        or not isinstance(old_commit.get("specgen"), str)
        or not isinstance(prior.get("kind_k"), dict)
    ):
        raise SystemExit(code)

    confirm = "confirm_attestation" in prev
    scope = "confirm" if confirm else "local"
    record = _read_object(prev["confirm_attestation"] if confirm else prev["record"], code)
    reference = f"W1_FAIL_r{old_rev}.json"
    if (
        type(record.get("rev")) is not int or record["rev"] != old_rev
        or record.get("scope") != scope or record.get("f0a_sha") != prior_sha
        or record.get("code") not in ("W1_FAIL", "PROMPT_TOO_LONG")
        or record.get("fail_ref") != reference or not _digest_string(record.get("fail_sha"))
    ):
        raise SystemExit(code)
    if not confirm:
        failure_path = Path(prev["fail"])
        if failure_path.name != reference or failure_path.parent != Path(prev["record"]).parent:
            raise SystemExit(code)
        failure_raw = _read_bytes(failure_path, code)
        failures = _json_object(failure_raw, code).get("fails")
        if (
            _sha(failure_raw) != record["fail_sha"] or not isinstance(failures, list)
            or not failures or not all(_failure_row(row) for row in failures)
        ):
            raise SystemExit(code)

    new_commit = current["commit"]
    if (
        old_commit["specgen"] == new_commit["specgen"]
        or old_commit["source_sha"] == new_commit["source_sha"]
        or prior.get("spec_seed") != current["spec_seed"]
        or prior.get("hashes") != current["hashes"] or prior.get("confirm") != current["confirm"]
    ):
        raise SystemExit(code)
    return {
        "f0a_sha": prior_sha, "fail_sha": record["fail_sha"],
        "scope": scope, "kind_k": prior["kind_k"],
    }


def _approved_cb1_sha(r, source, revision):
    code = "F0_STALE"
    root = source.parent.parent
    if source == root / "cmsi" / "specgen.py" and (root / ".git").exists():
        if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision) is None:
            raise SystemExit(code)
        object_type = subprocess.run(
            ["git", "cat-file", "-t", revision], cwd=root, capture_output=True, check=True,
        )
        if object_type.stdout.strip() != b"commit":
            raise SystemExit(code)
        blob = subprocess.run(
            ["git", "cat-file", "blob", f"{revision}:cmsi/specgen.py"],
            cwd=root, capture_output=True, check=True,
        )
        return _sha(blob.stdout)

    approval = _read_object(r.get("cb1_approval"), code)
    files = approval.get("files")
    if approval.get("commit") != revision or not isinstance(files, dict):
        raise SystemExit(code)
    return files.get("cmsi/specgen.py")


def _loaded_cb1_matches(module, raw):
    # Import can reuse bytecode, and a file can change after import. Compare the loaded
    # bindings with a fresh evaluation of the approved bytes without changing the live module.
    active = vars(module)
    fresh = ModuleType(module.__name__)
    expected = vars(fresh)
    expected.update((name, active[name]) for name in ("__file__", "__cached__", "__spec__", "__loader__", "__package__"))
    exec(compile(raw, module.__file__, "exec", dont_inherit=True), expected)
    if (
        not isinstance(expected.get("spec"), FunctionType)
        or active.keys() - expected.keys() - {"__warningregistry__"}
    ):
        return False

    for name, value in expected.items():
        if name == "__builtins__":
            continue
        if name not in active:
            return False
        current = active[name]
        if isinstance(value, FunctionType) and value.__globals__ is expected:
            if (
                not isinstance(current, FunctionType) or current.__globals__ is not active
                or current.__code__ != value.__code__ or current.__defaults__ != value.__defaults__
                or current.__kwdefaults__ != value.__kwdefaults__
            ):
                return False
        elif current != value:
            return False
    return True


def _verify_cb1(r):
    code = "F0_STALE"
    commit = r["commit"]
    if (
        not isinstance(commit, dict) or not _digest_string(commit.get("source_sha"))
        or not all(isinstance(commit.get(key), str) and commit[key] for key in ("specgen", "witness"))
    ):
        raise SystemExit(code)
    try:
        module = witness.specgen
        source = Path(module.__file__).resolve(strict=True)
        if "cb1_source" in r and Path(r["cb1_source"]).resolve(strict=True) != source:
            raise SystemExit(code)
        raw = _read_bytes(source, code)
        digest = _sha(raw)
        if (
            digest != commit["source_sha"] or digest != _approved_cb1_sha(r, source, commit["specgen"])
            or not _loaded_cb1_matches(module, raw)
        ):
            raise SystemExit(code)
    except (AttributeError, KeyError, OSError, SyntaxError, TypeError, ValueError, subprocess.CalledProcessError):
        raise SystemExit(code) from None


def _f0a_calculate(r):
    manifest = r["manifest"]
    _verify_cb1(r)
    commit = r["commit"]
    f0a = {
        "rev": r["rev"],
        "commit": {key: commit[key] for key in ("specgen", "witness", "source_sha")},
        "hashes": {name: value for name, value in manifest.hashes.items() if name != "confirm_k"},
        "spec_seed": specgen.SPEC_SEED,
        "spec0_hash": specgen.SPEC0_HASH,
        "sp1": "H(SPEC_SEED,'spec',canon_key,k)",
        "hint_sha": [_sha(hint.encode("utf-8")) for hint in (prompt.HINT, prompt.CAP_HINT)],
        "judge_version": mif.JUDGE_VERSION,
        "max_prompt": witness.MAX_PROMPT,
        "confirm": {"key_set_sha": _hash_lines(manifest.k_confirm), "n": len(manifest.k_confirm)},
    }
    f0a["prev"] = _prior_revision(r, f0a)
    tables, rows, count, pair_sha = _local_tables(manifest)
    f0a.update(
        local_pairs_sha=pair_sha, n_local_pairs=count, n_local_rows=len(rows),
        tables={name: {"n": len(table), "sha": witness.table_sha(table)} for name, table in tables.items()},
        kind_k=_kind_counts(rows),
    )
    return f0a, tables


def _make_f0a(r):
    rev = _revision(r)
    path = _f0a_path(r)
    exists = path.exists()
    if not exists and (rev > 3 or (rev > 0 and r["stage_a_committed"])):
        raise SystemExit("CB1_G1_REQUIRED")
    result, _ = _f0a_calculate(r)
    raw = _json_bytes(result)
    if exists:
        if _read_bytes(path, "F0_STALE") != raw:
            raise SystemExit("F0_STALE")
    else:
        _publish(path, raw)
    return result


def make_f0a(r) -> dict:
    """Freeze the plan for an approved revision, or compare its original F0a."""
    return _with_exit(r["exit"], _make_f0a, r)


def _read_f0a(r):
    _revision(r)
    raw = _read_bytes(_f0a_path(r), "F0_STALE")
    f0a, tables = _f0a_calculate(r)
    if raw != _json_bytes(f0a):
        raise SystemExit("F0_STALE")
    return _sha(raw), f0a, tables


def _protocols(scope):
    return ("self", "restate") if scope == "confirm" else ("self",)


def _check_record(row, spec, revision, scope, f0a_sha):
    count_fields = ("resp", *_protocols(scope))
    if (
        spec is None
        or row.keys() != {"rev", "scope", "f0a", "canon", "k", "spec_hash", "ids", "ok", "fails", *count_fields}
        or type(row["rev"]) is not int or row["rev"] != revision
        or row["scope"] != scope or row["f0a"] != f0a_sha
        or row["spec_hash"] != spec["spec_hash"] or row["ids"] != spec["ids"]
        or type(row["ok"]) is not bool or not _strings(row["fails"])
        or any(type(row[name]) is not int or row[name] < 0 for name in count_fields)
    ):
        raise SystemExit("W1_STALE")


def _triples(index):
    return {(key, k, spec["spec_hash"]) for (key, k), spec in index.items()}


def _pass_bytes(planned):
    return "\n".join(sorted(f"{key}\t{k}\t{digest}" for key, k, digest in _triples(planned))).encode("utf-8")


def _summary(records, planned_count, revision, scope, f0a_sha, table_raw, f0a):
    # Called after verifying that every unit in the plan is complete and passed.
    counts_by_protocol = {}
    units_by_protocol = {}
    for name in _protocols(scope):
        values = [row[name] for row in records.values()]
        counts_by_protocol[name] = {
            "planned": planned_count, "checked": len(values),
            "over": sum(count > f0a["max_prompt"] for count in values), "max": max(values, default=0),
        }
        units_by_protocol[name] = [list(unit) for unit in sorted(records)]
    result = {
        "rev": revision, "scope": scope, "f0a_sha": f0a_sha,
        "n": len(records), "lines": len(table_raw.splitlines()), "n_fail": 0, "n_pass": len(records),
        "kind_k": _kind_counts(records.values()), "table_sha": _sha(table_raw),
        "max_resp": max((row["resp"] for row in records.values()), default=0),
        "max_prompt": counts_by_protocol["self"]["max"],
        "protocols": counts_by_protocol, "protocol_units": units_by_protocol,
    }
    if scope == "confirm":
        result.update(
            key_set_sha=f0a["confirm"]["key_set_sha"],
            max_restate=counts_by_protocol["restate"]["max"],
        )
    return result


def _failures(records, max_prompt):
    failed = []
    any_over = False
    for (key, k), row in sorted(records.items()):
        over = row["self"] > max_prompt or row.get("restate", 0) > max_prompt
        resp_over = row["resp"] > witness.MAX_NEW
        any_over |= over
        if not row["ok"] or over or resp_over:
            kinds = list(row["fails"])
            if over and "PROMPT_TOO_LONG" not in kinds:
                kinds.append("PROMPT_TOO_LONG")
            if resp_over and "RESP_TOO_LONG" not in kinds:
                kinds.append("RESP_TOO_LONG")
            failed.append({"key": key, "k": k, "ids": row["ids"], "kinds": kinds})
    return failed, any_over


def _publish_failure(directory, revision, scope, f0a_sha, failures, code):
    name = f"W1_FAIL_r{revision}.json"
    raw = _json_bytes({"fails": failures})
    _publish(directory / name, raw)
    _publish(directory / "w1_failure_record.json", _json_bytes({
        "code": code, "rev": revision, "scope": scope, "f0a_sha": f0a_sha,
        "fail_sha": _sha(raw), "fail_ref": name,
    }))


def _publish_confirm_spec(directory, planned):
    path = directory / "confirm_spec_v3.jsonl"
    raw = b"".join(_json_bytes({key: row[key] for key in _SPEC_FIELDS}) + b"\n" for row in planned.values())
    if path.exists():
        if _read_bytes(path, "W1_STALE") != raw:
            raise SystemExit("W1_STALE")
    else:
        _publish(path, raw)


def _run_json(path):
    if not Path(path).exists():
        _publish(path, b"{}")


def _witness_row(row, question, answer, revision, scope, f0a_sha):
    ids, kwargs = row["ids"], row["kwargs"]
    ok, kinds, response, self_prompt = witness.witness({**row, "question": question, "answer": answer})
    record = {
        "canon": row["key"], "k": row["k"], "ids": ids, "spec_hash": row["spec_hash"],
        "rev": revision, "scope": scope, "f0a": f0a_sha, "ok": ok, "fails": list(kinds),
        "resp": response, "self": self_prompt,
    }
    if scope == "confirm":
        rendered = prompt.render_prompt(question, ids, kwargs, "restate")
        record["restate"] = witness.prompt_tokens(rendered)
    return record


def _run_w1(scope):
    from cmsi import gsm8k

    phase = scope["phase"]
    if not isinstance(phase, str) or phase not in _SCOPES:
        raise ValueError("Unknown W1 phase")
    tag = _SCOPES[phase]
    if tag == "confirm" and not _colab():
        raise SystemExit("CONFIRM_LOCAL")

    r = scope["r"]
    f0a_sha, f0a, tables = _read_f0a(r)
    manifest = r["manifest"]
    revision, limit = r["rev"], f0a["max_prompt"]
    out = Path(scope["out"])
    if tag == "confirm":
        pairs = sorted(manifest.k_confirm.items())
        qa_keys = sorted(manifest.k_confirm)
    else:
        synthetic_units = _spec_index(tables["syn"])
        planned = _spec_index(_all_local_rows(tables))
        qa_keys = sorted({key for key, k in planned.keys() - synthetic_units.keys()})

    qa = gsm8k.qa(qa_keys, phase, manifest, scope["train"])
    if not isinstance(qa, dict) or qa.keys() != set(qa_keys):
        raise SystemExit("W1_STALE")
    if tag == "confirm":
        planned = _spec_index(witness.spec_rows(pairs), pairs)
        _publish_confirm_spec(out, planned)

    work = scope["work"]

    def bound_unit(row):
        unit = _work_unit(row)
        _check_record(row, planned.get(unit), revision, tag, f0a_sha)
        return unit

    # Validate complete rows before runio can truncate a trailing fragment.
    recovered = runio.done_units(work, bound_unit)
    records = recovered["units"]
    if recovered["truncated_tail"]:
        _run_json(scope["run"])
        runio.record_run(scope["run"], "truncated_tail", {"rev": revision, "scope": tag})

    if records.keys() != planned.keys():
        _run_json(scope["run"])
        batch = []
        for unit, row in planned.items():
            if unit in records:
                continue
            if unit[0] in qa:
                question, answer = qa[unit[0]]
            else:
                question, answer = row["question"], row["answer"]
            result = _witness_row(row, question, answer, revision, tag, f0a_sha)
            _check_record(result, row, revision, tag, f0a_sha)
            batch.append(result)
            if len(batch) == _WORK_BATCH_SIZE:
                runio.append_jsonl(work, batch)
                batch.clear()
        if batch:
            runio.append_jsonl(work, batch)
        records = _complete_records(work, planned, revision, tag, f0a_sha)

    failed, over = _failures(records, limit)
    if failed:
        code = "PROMPT_TOO_LONG" if over else "W1_FAIL"
        _publish_failure(out, revision, tag, f0a_sha, failed, code)
        raise SystemExit(code)

    raw = _pass_bytes(planned)
    result = _summary(records, len(planned), revision, tag, f0a_sha, raw, f0a)
    _publish(out / f"w1_pass_{tag}_r{revision}.tsv", raw)
    returned = result
    if tag == "confirm":
        view = {key: result[key] for key in ("key_set_sha", *_CONFIRM_COUNTS)}
        _publish(scope["view"], _json_bytes(view))
        returned = {
            **view,
            **{key: result[key] for key in ("rev", "scope", "f0a_sha", "lines", "n_fail", "table_sha", "protocols")},
        }
    _publish(out / f"w1_{tag}_r{revision}.json", _json_bytes(result))
    return returned


def run_w1(scope) -> dict:
    """Run or resume a scope, publish its evidence, and return aggregates for confirmation."""
    return _with_exit(scope["exit"], _run_w1, scope)


def _check_confirm_keys(keys, expected_sha):
    if _hash_lines(keys) != expected_sha:
        raise SystemExit("W1_STALE")


def _check_diag_in_cal1(diag, cal1):
    if not diag <= cal1:
        raise SystemExit("W1_STALE")


def _check_cal1_in_pass(cal1, passed):
    if not cal1 <= passed:
        raise SystemExit("W1_STALE")


def _jsonl_records(raw):
    if raw and not raw.endswith(b"\n"):
        raise SystemExit("W1_STALE")
    return [_json_object(line, "W1_STALE") for line in raw.split(b"\n")[:-1]]


def _complete_records(work, planned, revision, tag, f0a_sha):
    records = {}
    for row in _jsonl_records(_read_bytes(work, "W1_STALE")):
        unit = _work_unit(row)
        if unit in records:
            raise SystemExit("W1_STALE")
        _check_record(row, planned.get(unit), revision, tag, f0a_sha)
        records[unit] = row
    if records.keys() != planned.keys():
        raise SystemExit("W1_STALE")
    return records


def _verify_scope(r, tag, group, f0a_sha, f0a, tables, opened_cert):
    summary_raw = _read_bytes(group["summary"], "W1_STALE")
    table_raw = _read_bytes(group["pass"], "W1_STALE")
    reference = {"ref": Path(group["pass"]).name, "sha": _sha(table_raw)}
    summary_sha = _sha(summary_raw)
    if opened_cert is not None and (
        summary_sha != opened_cert.get(f"{tag}_sha")
        or reference != opened_cert.get("passes", {}).get(tag)
    ):
        raise SystemExit("CALIB_INVALID")

    summary = _json_object(summary_raw, "W1_STALE")
    revision, limit = r["rev"], f0a["max_prompt"]
    labels = {"rev": revision, "scope": tag, "f0a_sha": f0a_sha, "table_sha": reference["sha"]}
    if any(type(summary.get(name)) is not type(value) or summary[name] != value for name, value in labels.items()):
        raise SystemExit("W1_STALE")

    manifest = r["manifest"]
    if tag == "confirm":
        pairs = sorted(manifest.k_confirm.items())
        rows = _jsonl_records(_read_bytes(group["spec"], "W1_STALE"))
        if any(row.keys() != set(_SPEC_FIELDS) for row in rows):
            raise SystemExit("W1_STALE")
        observed = _spec_index(rows, pairs)
        _check_confirm_keys({key for key, _ in observed}, f0a["confirm"]["key_set_sha"])
        # Rebuild from CB1 after F0a and the Colab guard, independently of all observed files.
        planned = _spec_index(witness.spec_rows(pairs), pairs)
        if _triples(observed) != _triples(planned):
            raise SystemExit("W1_STALE")
    else:
        planned = _spec_index(_all_local_rows(tables))

    # Exact canonical bytes imply TSV format, unique triples, and registration equality.
    if table_raw != _pass_bytes(planned):
        raise SystemExit("W1_STALE")
    if tag == "local":
        diag = {(key, manifest.k[key]) for key, split in manifest.split.items() if split == "diag"}
        cal1 = _spec_index(tables["cal"])
        _check_diag_in_cal1(diag, set(cal1))
        _check_cal1_in_pass(_triples(cal1), _triples(planned))

    records = _complete_records(group["work"], planned, revision, tag, f0a_sha)
    failed, over = _failures(records, limit)
    if over:
        if opened_cert is not None:
            raise SystemExit("CALIB_INVALID")
        _publish_failure(Path(group["summary"]).parent, revision, tag, f0a_sha, failed, "PROMPT_TOO_LONG")
        raise SystemExit("PROMPT_TOO_LONG")
    if failed:
        raise SystemExit("W1_STALE")

    expected = _summary(records, len(planned), revision, tag, f0a_sha, table_raw, f0a)
    try:
        agrees = _json_bytes(expected) == _json_bytes(summary)
    except (ValueError, UnicodeError):
        agrees = False
    if not agrees:
        raise SystemExit("W1_STALE")
    return summary_sha, reference, expected


def _fixed_values(actual, expected):
    return isinstance(actual, dict) and all(
        type(actual.get(key)) is type(value) and actual[key] == value
        for key, value in expected.items()
    )


def _same_request(requested, approved):
    try:
        return _json_bytes(requested) == _json_bytes(approved)
    except (TypeError, ValueError, UnicodeError):
        return False


def _matching_files(directory, registered):
    if not isinstance(registered, dict) or not registered:
        return False
    if not isinstance(directory, (str, os.PathLike)):
        return False

    root = Path(directory).resolve()
    blobs = root.parent.parent / "blobs"
    for name, expected in registered.items():
        if not _digest_string(expected):
            return False
        try:
            relative, path = engine_sig._snapshot_file(root, blobs, name)
            if relative != name:
                return False
            with path.open("rb") as file:
                digest = file_digest(file, "sha256").hexdigest()
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError, ValueError):
            return False
        if digest != expected:
            return False
    return True


def _snapshot_names(names):
    if not _strings(names) or not names or len(names) != len(set(names)):
        raise SystemExit("FZ_STALE")
    return set(names)


def _model_snapshot_matches(directory, approved, registered):
    code = "FZ_STALE"
    if not isinstance(directory, (str, os.PathLike)) or not isinstance(registered, dict):
        return False
    config = approved.get("config")
    if not isinstance(config, str) or not config or ("weights" in approved) == ("weight_index" in approved):
        return False
    if "weights" in approved:
        weights = _snapshot_names(approved["weights"])
        return config not in weights and registered.keys() == weights | {config} and _matching_files(
            directory, registered
        )

    index = approved["weight_index"]
    if not isinstance(index, str) or not index or index == config:
        return False
    try:
        root = Path(directory).resolve(strict=True)
        relative, path = engine_sig._snapshot_file(root, root.parent.parent / "blobs", index)
        raw = _read_bytes(path, code)
    except (OSError, ValueError):
        return False
    if relative != index or _sha(raw) != registered.get(index):
        return False
    weight_map = _json_object(raw, code).get("weight_map")
    if not isinstance(weight_map, dict) or not _strings(list(weight_map.values())) or not weight_map:
        return False
    weights = set(weight_map.values())
    return (
        not weights & {config, index} and registered.keys() == weights | {config, index}
        and _matching_files(directory, {name: registered[name] for name in weights | {config}})
    )


def _teacher_snapshots(contract, actual, engine):
    code = "FZ_STALE"
    registration = contract.get("snapshot_registration")
    if not isinstance(registration, (str, os.PathLike)):
        raise SystemExit(code)
    approved = _read_object(registration, code)
    revisions = {
        "teacher_tokenizer": _TEACHER_REVISION,
        "w1_tokenizer": witness.TOK_REV,
        "teacher_model": _TEACHER_REVISION,
    }
    if (
        actual.get("snapshot_revisions") != revisions or approved.keys() != revisions.keys()
        or any(not _fixed_values(approved[name], {"revision": revision}) for name, revision in revisions.items())
    ):
        raise SystemExit(code)

    teacher, local = approved["teacher_tokenizer"], approved["w1_tokenizer"]
    required = _snapshot_names(teacher.get("files"))
    templates = _snapshot_names(teacher.get("template_files"))
    token_hashes = engine.get("tokenizer_files")
    teacher_dir = actual.get("teacher_tok_dir")
    try:
        same_teacher_dir = Path(contract.get("tok_dir")).resolve(strict=True) == Path(teacher_dir).resolve(strict=True)
    except (OSError, TypeError, ValueError):
        raise SystemExit(code) from None
    if (
        required != _snapshot_names(local.get("files"))
        or templates != _snapshot_names(local.get("template_files")) or not templates <= required
        or not isinstance(token_hashes, dict) or token_hashes.keys() != required or not same_teacher_dir
        or not _matching_files(teacher_dir, token_hashes)
        or not _matching_files(actual.get("w1_tok_dir"), token_hashes)
        or not _model_snapshot_matches(actual.get("model_dir"), approved["teacher_model"], engine.get("model_files"))
    ):
        raise SystemExit(code)


def _teacher_settings(contract):
    code = "FZ_STALE"
    teacher, engine = contract.get("teacher"), contract.get("engine")
    registration, measurement = contract.get("registration"), contract.get("measured")
    if not all(isinstance(path, (str, os.PathLike)) for path in (registration, measurement)):
        raise SystemExit(code)
    approved = _read_object(registration, code)
    if (
        not isinstance(teacher, dict) or not isinstance(engine, dict)
        or not _same_request({"teacher": teacher, "engine": engine}, approved)
    ):
        raise SystemExit(code)

    request, sampling = engine.get("request"), teacher.get("sampling")
    if (
        teacher.get("teacher_rev") != _TEACHER_REVISION or teacher.get("tok_rev") != _TEACHER_REVISION
        or not _fixed_values(request, _TEACHER_REQUEST) or not _fixed_values(sampling, _SAMPLING)
        or not all(isinstance(teacher.get(key), str) and teacher[key] for key in _TEACHER_FIELDS)
        or not _digest_string(teacher["dg1_hash"])
    ):
        raise SystemExit(code)
    blocks, sizes = request.get("num_gpu_blocks_override"), request.get("capture_sizes")
    fields = engine.get("fields")
    if (
        type(blocks) is not int or blocks <= 0
        or not isinstance(sizes, list) or not sizes
        or any(type(size) is not int or size <= 0 for size in sizes)
        or fields != list(engine_sig.ENGINE_FIELDS_V1)
        or engine.get("fields_sha") != engine_sig._canonical_sha256(fields)
        or engine.get("sampling_sha") != engine_sig._canonical_sha256(sampling)
    ):
        raise SystemExit(code)

    actual = _read_object(measurement, code)
    env, versions, gpu = actual.get("env"), actual.get("versions"), actual.get("gpu")
    if (
        not isinstance(env, dict) or not all(isinstance(value, str) for value in env.values())
        or engine.get("env") != engine_sig._teacher_env(env)
        or engine.get("fields") != actual.get("fields")
        or not isinstance(versions, dict) or versions.keys() != _TEACHER_VERSION_KEYS
        or not all(isinstance(value, str) and value.strip() for value in versions.values())
        or not isinstance(gpu, str) or not gpu
        or engine.get("versions") != versions or engine.get("gpu") != gpu
    ):
        raise SystemExit(code)
    _teacher_snapshots(contract, actual, engine)
    return teacher, engine


def _teacher_signature(contract, engine):
    try:
        installed = metadata.version("vllm")
        if not installed or installed != engine["versions"].get("vllm"):
            raise SystemExit("FZ_STALE: ver:vllm")
        signature = fz.frozen_signature(contract["root"], contract["tok_dir"], include_engine=True)
    except metadata.PackageNotFoundError as error:
        if error.args == ("vllm",):
            raise SystemExit("FZ_STALE: ver:vllm") from None
        raise
    if not isinstance(signature, dict) or signature.get("ver:vllm") != installed:
        raise SystemExit("FZ_STALE: ver:vllm")
    if len(signature) != 33 or not all(isinstance(value, str) and value for value in signature.values()):
        raise SystemExit("FZ_STALE")
    return signature


def _cal1_started(contract):
    return Path(contract["cal1_open"]).exists() or any(Path(path).exists() for path in contract["cal1_records"])


def _cert_path(r):
    return Path(r["out"]) / f"w1_cert_r{r['rev']}.json"


def _open_certificate(r, contract, f0a_sha):
    code = "CALIB_INVALID"
    raw = _read_bytes(_cert_path(r), code)
    want = {"rev": r["rev"], "f0a_sha": f0a_sha, "f0b_sha": _sha(raw)}
    ledger = _read_object(contract["cal1_open"], code)
    if not _same_request(ledger, want):
        raise SystemExit(code)
    return raw, _json_object(raw, code)


def _build_certificate(r, sums, contract, f0a, opened_cert):
    f0a_sha, plan, tables = f0a
    local_sha, local_ref, local = _verify_scope(r, "local", sums["local"], f0a_sha, plan, tables, opened_cert)
    confirm_sha, confirm_ref, confirm = _verify_scope(
        r, "confirm", sums["confirm"], f0a_sha, plan, tables, opened_cert
    )
    teacher, engine = _teacher_settings(contract)
    signature = _teacher_signature(contract, engine)
    return {
        "rev": r["rev"], "f0a_sha": f0a_sha,
        "local_sha": local_sha, "confirm_sha": confirm_sha,
        "passes": {"local": local_ref, "confirm": confirm_ref},
        "local": local, "confirm": {key: confirm[key] for key in _CONFIRM_COUNTS},
        "contract": teacher, "engine": engine,
        "engine_sha": engine_sig._canonical_sha256(engine), "fz": signature,
    }


def _validate_replacement(previous, current):
    evidence = ("rev", "f0a_sha", "local_sha", "confirm_sha", "passes", "local", "confirm")
    if any(previous.get(key) != current[key] for key in evidence):
        raise SystemExit("W1_STALE")
    old = previous.get("fz")
    new = current["fz"]
    if not isinstance(old, dict) or (
        {key: val for key, val in old.items() if key != "ver:vllm"}
        != {key: val for key, val in new.items() if key != "ver:vllm"}
    ):
        raise SystemExit("FZ_STALE")


def _make_f0b(r, sums, contract):
    try:
        f0a = _read_f0a(r)
    except SystemExit:
        # An already-open run cannot recover a failed F0a by recertifying.
        if _colab() and _cal1_started(contract):
            raise SystemExit("CALIB_INVALID") from None
        raise
    if not _colab():
        raise SystemExit("CONFIRM_LOCAL")

    if _cal1_started(contract):
        try:
            original, opened_cert = _open_certificate(r, contract, f0a[0])
            current = _build_certificate(r, sums, contract, f0a, opened_cert)
            if _json_bytes(current) != original:
                raise SystemExit("CALIB_INVALID")
        except SystemExit as error:
            token = error.code.partition(":")[0] if isinstance(error.code, str) else None
            if token in _REGISTERED_EXITS:
                raise SystemExit("CALIB_INVALID") from None
            raise
        return current

    current = _build_certificate(r, sums, contract, f0a, None)
    path = _cert_path(r)
    raw = _json_bytes(current)
    if path.exists():
        prior = _read_bytes(path, "W1_STALE")
        if prior == raw:
            return current
        _validate_replacement(_json_object(prior, "W1_STALE"), current)
    _publish(path, raw)
    return current


def make_f0b(r, sums, contract) -> dict:
    """Verify both W1 scopes and certify the approved teacher configuration."""
    return _with_exit(r["exit"], _make_f0b, r, sums, contract)


def ws_check(row, phase, arm, f0b, tab) -> None:
    """Authenticate a supplied pre-chat prompt and its registered row."""
    protocol = _ws2_protocol(row, phase, arm)
    _ws2_structure(row)
    if protocol == "mathif_raw":
        _ws2_check_raw(row, tab)
        return

    max_prompt = _ws2_auth_self(row, phase, f0b, tab)
    rendered = _ws2_render(row)
    if row["prompt"].encode("utf-8") != rendered.encode("utf-8"):
        raise SystemExit("K0_PROMPT_MISMATCH" if row["k"] == 0 else "PROMPT_MISMATCH")
    prompt_ids = _ws2_prompt_ids(tab["tok"], rendered, max_prompt)
    prompt_ids_out = tab.get("prompt_ids_out")
    if prompt_ids_out is not None:
        prompt_ids_out["prompt_ids"] = prompt_ids


def _ws2_check_raw(row, tab) -> None:
    rows = tab["rows"]
    item_key = row["item_key"]
    if item_key not in rows:
        raise SystemExit("MIF_ITEM_UNKNOWN")
    registered = rows[item_key]
    if tab["actual_source_sha"] != tab["source_sha"]:
        raise SystemExit("MIF_SOURCE_STALE")
    if _sha(row["prompt"].encode("utf-8")) != registered["prompt_sha256"]:
        raise SystemExit("MIF_PROMPT_MISMATCH")

    ids, kwargs, k_eval = row["ids"], row["kwargs"], row["k_eval"]
    if specgen.spec_hash(ids, kwargs) != registered["spec_hash"] or k_eval != registered["k_eval"]:
        raise SystemExit("MIF_SPEC_MISMATCH")
    mon_ids, _, lang_dropped = monitors.monitor_spec(ids, kwargs, "mathif_eval")
    if len(mon_ids) != registered["k_monitor"] or lang_dropped != registered["lang_dropped"]:
        raise SystemExit("MIF_KMON_MISMATCH")
    if k_eval < 1:
        raise SystemExit("MIF_K0")


_WS2_SELF_PHASES = (
    "calib", "main", "sft", "grpo", "student_bank", "d7", "diag",
    "dev_select", "dev_power", "latency", "m0", "evalpeak",
)
_WS2_RAW_PHASES = ("official_repro", "aux", "polpo_cond")
_WS2_K0_ROW_KEY_PHASES = ("calib", "main", "sft", "dev_select")
_WS2_K0_PHASES = (*_WS2_K0_ROW_KEY_PHASES, "student_bank")


def prepare_self_row(row, phase, arm, f0b, tab, tok) -> dict:
    """Authenticate a self row and return its pre-chat prompt and token count."""
    _ws2_protocol(row, phase, arm, expected="self")
    _ws2_structure(row)
    max_prompt = _ws2_auth_self(row, phase, f0b, tab)
    rendered = _ws2_render(row)
    prompt_ids = _ws2_prompt_ids(tok, rendered, max_prompt)
    return {
        **row,
        "ids": list(row["ids"]),
        "kwargs": deepcopy(list(row["kwargs"])),
        "prompt": rendered,
        "n_tok": len(prompt_ids),
    }


def _ws2_protocol(row, phase, arm, *, expected=None) -> str:
    if phase == "confirm" and arm == "restate":
        protocol = "restate"
    elif (phase in _WS2_SELF_PHASES and arm in rules.ARMS) or (
        phase == "confirm" and (arm in rules.ARMS or arm == "base")
    ):
        protocol = "self"
    elif phase in _WS2_RAW_PHASES and (arm in rules.ARMS or arm == "base"):
        protocol = "mathif_raw"
    else:
        raise SystemExit("PROTOCOL_NOT_ALLOWED")
    if (expected is not None and protocol != expected) or row["protocol"] != protocol:
        raise SystemExit("PROTOCOL_NOT_ALLOWED")
    return protocol


def _ws2_structure(row) -> None:
    k = row["k_eval"] if row["protocol"] == "mathif_raw" else row["k"]
    if type(k) is not int or len(row["ids"]) != k or len(row["kwargs"]) != k:
        raise SystemExit("K_SPEC_MISMATCH")


def _ws2_auth_self(row, phase, f0b, tab) -> int:
    k = row["k"]
    if k == 0:
        if phase not in _WS2_K0_PHASES:
            raise SystemExit("K0_PHASE")
        f0a = _ws2_f0a(tab, f0b)
        if row["ids"] != [] or row["kwargs"] != [] or row["spec_hash"] != f0a["spec0_hash"]:
            raise SystemExit("K0_SPEC_NONEMPTY")
        canon = row["canon"]
        if canon not in tab["k0_keys"]:
            raise SystemExit("K0_KEY_NOT_ALLOWED")
        if phase in _WS2_K0_ROW_KEY_PHASES and row.get("row_key") != f"{canon}-k0":
            raise SystemExit("K0_ROWKEY")
        return f0a["max_prompt"]

    scope = "confirm" if phase == "confirm" else "local"
    if scope == "confirm" and not _colab():
        raise SystemExit("CONFIRM_LOCAL")
    f0a = _ws2_f0a(tab, f0b)
    if tab.get("scope") != scope:
        raise SystemExit("W1_STALE")
    registered_ref = f0b.get("passes", {}).get(scope)
    if (
        not registered_ref or not registered_ref.get("ref") or not registered_ref.get("sha")
        or tab.get("pass_ref") != registered_ref
    ):
        raise SystemExit("W1_STALE")
    digest = specgen.spec_hash(row["ids"], row["kwargs"])
    if digest != row["spec_hash"]:
        raise SystemExit("W1_NOT_PASSED")
    if (row["canon"], k, digest) not in tab["passed"]:
        raise SystemExit("W1_NOT_PASSED")
    return f0a["max_prompt"]


def _ws2_f0a(tab, f0b):
    f0a = tab.get("f0a")
    if not isinstance(f0a, dict) or not isinstance(f0b, dict):
        raise SystemExit("F0_STALE")
    f0a_sha = tab.get("f0a_sha")
    rev = f0a.get("rev")
    max_prompt = f0a.get("max_prompt")
    if (
        not f0a_sha or f0a_sha != f0b.get("f0a_sha")
        or rev is None or rev != f0b.get("rev")
        or f0a.get("spec0_hash") != specgen.SPEC0_HASH or type(max_prompt) is not int
        or max_prompt != witness.MAX_PROMPT
    ):
        raise SystemExit("F0_STALE")
    return f0a


def _ws2_render(row):
    return prompt.render_prompt(row["question"], row["ids"], row["kwargs"], protocol=row["protocol"])


def _ws2_prompt_ids(tok, rendered, max_prompt):
    from cmsi import inject

    prompt_ids = tok(inject.chat(tok, rendered), add_special_tokens=False).input_ids
    if len(prompt_ids) > max_prompt:
        raise SystemExit("PROMPT_TOO_LONG")
    return prompt_ids
