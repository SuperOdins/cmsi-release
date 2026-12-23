"""Start, check, and stop the teacher process in its pinned environment."""
from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
import datetime as dt
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace as Record
from zipfile import ZipFile

from cmsi import boot, engine_sig, fz, manifest, sftplan, teacher_vllm, w1, witness


class _W1Evidence(Record):
    pass


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _strict_object(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(key)
            result[key] = value
        return result

    value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs)
    if not isinstance(value, dict):
        raise ValueError("json")
    return value


def _read(path):
    return _strict_object(Path(path).read_bytes())


def _write(path, value):
    path = Path(path)
    raw = value if isinstance(value, bytes) else _canonical(value)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            if f.write(raw) != len(raw):
                raise OSError("short write")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        with suppress(OSError):
            Path(tmp).unlink(missing_ok=True)
    return raw


def _checked_read(path, code):
    try:
        return _read(path)
    except (FileNotFoundError, ValueError):
        raise SystemExit(code) from None


def _utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime(boot.TIME_FMT)


def _boot_time():
    return dt.datetime.fromtimestamp(boot.psutil.boot_time(), dt.timezone.utc).strftime(boot.TIME_FMT)


def _capture_boot(path):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".runtime-boot-") as staging:
        return boot.boot_record(Path(staging) / path.name)


def _probe_boot_identity(student_python):
    runtime_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    device_id = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip()
    cuda_total = int(subprocess.run(
        [str(student_python), "-c", "import torch\nprint(torch.cuda.mem_get_info()[1])"],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout)
    if not runtime_id or not device_id or cuda_total <= 0:
        raise ValueError("invalid boot identity or CUDA total")
    return dict(runtime_id=runtime_id, device_id=device_id, cuda_total=cuda_total)


def _prepare_runtime(ctx):
    path = ctx.drive_root / "logs" / "runtime_boot.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        revision = (boot.ROOT / "REVISION").read_text(encoding="ascii").strip()
    except (FileNotFoundError, UnicodeError):
        raise SystemExit("BLOB_MISMATCH") from None
    if revision != ctx.source_sha:
        raise SystemExit("BLOB_MISMATCH")
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raw = None
    try:
        saved = json.loads(raw) if raw is not None else None
    except (json.JSONDecodeError, UnicodeDecodeError):
        saved = None
    if not (isinstance(saved, dict) and "boot_time_utc" in saved
            and boot.same_runtime(saved["boot_time_utc"], _boot_time())):
        saved = _capture_boot(path)
        raw = None
    # Full legacy records already hold the pre-CUDA device_used measurement.
    if raw is None or ("device_total" in saved and not all(
            saved.get(key) is not None for key in ("runtime_id", "device_id", "cuda_total"))):
        saved.update(_probe_boot_identity(ctx.student_python))
        raw = _write(path, saved)
    catalog = _checked_read(ctx.drive_root / "code" / f"{revision}.blob.json", "BLOB_MISMATCH")
    if catalog != boot.blob_manifest(boot.ROOT):
        raise SystemExit("BLOB_MISMATCH")
    if ctx.punkt_archive.is_file():
        ctx.punkt_dir.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(ctx.punkt_archive) as archive:
            archive.extractall(ctx.punkt_dir.parent)
    if not ctx.punkt_dir.is_dir():
        raise LookupError("punkt_tab absent")
    digest, count = fz.punkt_hash(ctx.punkt_dir)
    if not count:
        raise LookupError("punkt_tab absent or empty")
    return Record(boot=saved, boot_raw=raw, boot_path=path, source_sha=revision,
                  punkt_dir=ctx.punkt_dir, punkt_sha256=digest)


def _colab():
    if not w1._colab():
        raise SystemExit("CONFIRM_LOCAL")


def _read_local_w1(ctx):
    reader = _attempt(ctx.run_dir, ctx.attempt_id, ctx.rev)
    revision = _w1_revision(reader)
    original = reader.read("f0a")
    digest, _, tables = w1._read_f0a(revision)
    summary = reader.record_at("w1")
    local = reader.read("local_passes")
    if (digest != _sha(original) or summary.get("f0a_sha") != digest
            or summary.get("scope") != "local" or summary.get("rev") != ctx.rev):
        raise SystemExit(reader.w1_code)
    triples = sftplan._local_passes(reader, summary)
    st = [w1._json_object(line, reader.f0_code) for line in reader.read("st").splitlines()]
    if w1._spec_index(st) != w1._spec_index(tables["st"]):
        raise SystemExit(reader.f0_code)
    if _is_open(ctx, False):
        original_cert = _checked_read(ctx.f0b_path, "CALIB_INVALID")
        local_ref = {"ref": reader.resolved["local_passes"].name, "sha": _sha(local)}
        if (original_cert.get("local_sha") != _sha(reader.raw["w1"])
                or original_cert.get("passes", {}).get("local") != local_ref):
            raise SystemExit("CALIB_INVALID")
    return _W1Evidence(rev=ctx.rev, f0a_raw=original, f0a_sha=digest, r=revision,
                       manifest=revision["manifest"], st=st, local_pass_raw=local, local_passes=triples,
                       local_pass_sha=_sha(local), local_pass_path=reader.resolved["local_passes"],
                       local_summary=summary, local_summary_raw=reader.raw["w1"])


def _reuse_remote_w1(ctx, evidence):
    current = getattr(ctx, "verified_w1", None)
    if (isinstance(current, _W1Evidence) and current.rev == evidence.rev
            and current.f0a_sha == evidence.f0a_sha and current.local_pass_sha == evidence.local_pass_sha
            and current.local_summary_raw == evidence.local_summary_raw
            and _digest(getattr(current, "remote_sha", None))):
        evidence.remote_sha = current.remote_sha
        evidence.remote_summary = current.remote_summary
        return True
    return False


def _is_open(ctx, opened):
    return opened or any(path.exists() for path in (ctx.ledger_path, ctx.cal_work_path, ctx.calib_path))


def _opened_w1(ctx, evidence):
    contract = {"cal1_open": ctx.ledger_path, "cal1_records": (ctx.cal_work_path, ctx.calib_path)}
    raw, _ = w1._open_certificate({"out": ctx.f0b_path.parent, "rev": ctx.rev}, contract, evidence.f0a_sha)
    try:
        cert_raw = ctx.cert_path.read_bytes()
        cert = _strict_object(cert_raw)
    except (FileNotFoundError, ValueError):
        raise SystemExit("CALIB_INVALID") from None
    if not _digest(cert.get("engine_resolved_sha256")):
        raise SystemExit("CALIB_INVALID")
    return _W1Evidence(**(vars(evidence) | {"f0b_raw": raw, "f0b_sha": _sha(raw)}))


def _spawn(ctx, command, executable, options, mode=None, *, sensitive):
    ctx.private_root.mkdir(parents=True, exist_ok=True)
    private = Path(tempfile.mkdtemp(prefix=command[1:] + "-", dir=ctx.private_root))
    values = {"run-dir": ctx.run_dir, "attempt": ctx.attempt_id, "rev": ctx.rev,
              "source-sha": ctx.source_sha, "private-dir": private} | options
    if mode is not None:
        values["mode"] = mode
    argv = [str(executable), "-m", "cmsi.r0", command]
    for key, value in values.items():
        argv.extend(("--" + key, str(value)))
    env = dict(os.environ, NLTK_DATA=str(ctx.punkt_dir.parent.parent))
    env.pop("CMSI_COLAB_PARENT", None)
    if boot.platform_evidence()["colab"]:
        env["CMSI_COLAB_PARENT"] = str(os.getpid())
    if sensitive:
        child = subprocess.Popen(argv, cwd=boot.ROOT, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        return child.wait(), private
    with (ctx.run_dir / "teacher-process.log").open("ab") as log:
        child = subprocess.Popen(argv, cwd=boot.ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL, env=env)
        return child.wait(), private


_FAILURE_CODES = {"W1_FAIL", "PROMPT_TOO_LONG"}
_TEACHER_CODES = w1._REGISTERED_EXITS | {
    "ENGINE_FORMAT_UNSUPPORTED", "ENGINE_LEN_CAP", "ENGINE_CERT_MISSING", "ENGINE_FIELD_MISSING",
    "ENGINE_UNSTABLE", "CALIB_INVALID", "SEED_MISMATCH", "SFT_TARGET_SHORT", "DONOR_EMPTY",
}


def _check_child(ctx, evidence, private, rc, step):
    exit_path = private / "exit.json"
    try:
        failure_exit = _read(exit_path) if exit_path.exists() else None
        if failure_exit is not None and set(failure_exit) != {"code"}:
            raise ValueError("exit layout")
        code = None if failure_exit is None else failure_exit["code"]
        if rc != 0 and code in w1._REGISTERED_EXITS - _FAILURE_CODES:
            raise SystemExit(code)
        proof = _read(private / "checked.json")
        origin = {"attempt_id": ctx.attempt_id, "rev": ctx.rev, "step": step, "scope": "confirm",
                  "f0a_sha": evidence.f0a_sha, "code": code}
        if any(type(proof.get(key)) is not type(val) or proof[key] != val for key, val in origin.items()):
            raise ValueError("origin")
        if rc == 0 and failure_exit is None and proof["failure_evidence_sha256"] is None:
            if _digest(proof["confirm_summary_sha256"]):
                return proof
        if rc != 0 and code in _FAILURE_CODES and proof["confirm_summary_sha256"] is None:
            raw = ctx.w1_failure_path.read_bytes()
            original = _strict_object(raw)
            if (_sha(raw) == proof["failure_evidence_sha256"]
                and all(original.get(key) == origin[key] for key in ("rev", "scope", "f0a_sha", "code"))):
                return Record(attempt_id=ctx.attempt_id, rev=ctx.rev, rc=rc, reason=code,
                              teacher_started_utc=None, failure_evidence_sha256=_sha(raw))
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    raise SystemExit(1)


def _verify_w1(ctx, *, opened):
    _colab()
    opened = _is_open(ctx, opened)
    try:
        if ctx.new_revision:
            revision = getattr(ctx, "w1_revision", None)
            w1._verify_cb1(revision if revision is not None else _w1_revision(
                _attempt(ctx.run_dir, ctx.attempt_id, ctx.rev)))
        evidence = _read_local_w1(ctx)
        if opened:
            evidence = _opened_w1(ctx, evidence)
        elif _reuse_remote_w1(ctx, evidence):
            return evidence
        rc, private = _spawn(ctx, "_w1-child", ctx.student_python, {},
                             "verify-opened" if opened else "execute", sensitive=True)
        outcome = _check_child(ctx, evidence, private, rc, "w1")
        if isinstance(outcome, dict):
            evidence.remote_sha = outcome["confirm_summary_sha256"]
            evidence.remote_summary = outcome
            return evidence
        if not opened:
            return outcome
        raise SystemExit("CALIB_INVALID")
    except SystemExit:
        if opened:
            raise SystemExit("CALIB_INVALID") from None
        raise


def _w1_child_operation(args, *, exit_path):
    reader = _attempt(args.run_dir, args.attempt, args.rev)
    r = _w1_revision(reader, exit_path=exit_path)
    groups = _w1_groups(reader)
    group = groups["confirm"]
    f0a_sha, f0a, tables = w1._read_f0a(r)
    opened = args.mode == "verify-opened"
    opened_cert = None
    if opened:
        _, opened_cert = w1._open_certificate(r, _opening(reader), f0a_sha)
    if not opened and not group["summary"].exists():
        w1.run_w1({"phase": "w1_confirm", "r": r, "out": r["out"], "exit": exit_path,
                   "train": _role(reader, "train_path"), "work": group["work"],
                   "run": reader.root / "run.json", "view": r["out"] / "w1_confirm_view.json"})
    digest, _, _ = w1._with_exit(exit_path, w1._verify_scope, r, "confirm", group,
                                 f0a_sha, f0a, tables, opened_cert)
    return {"scope": "confirm", "f0a_sha": f0a_sha, "confirm_summary_sha256": digest}


def _attempt(root, attempt_id, rev):
    reader = sftplan._AttemptReader(root)
    if reader.attempt_id != attempt_id or type(rev) is not int or reader.rev != rev:
        raise SystemExit("R0_ATTEMPT_MISMATCH")
    return reader


def _role(reader, role, default=None):
    value = reader.paths.get(role, default)
    if value is None:
        raise SystemExit(reader.code(role))
    return reader.root / value


def _w1_revision(reader, *, exit_path=None):
    f0a = reader.record_at("f0a")
    path = reader.resolved["f0a"]
    if path.name != f"w1_input_r{reader.rev}.json":
        raise SystemExit(reader.f0_code)
    try:
        snapshot = manifest.load(reader.resolved["manifest"])
    except (FileNotFoundError, SystemExit):
        raise SystemExit(reader.f0_code) from None
    prev = reader.record.get("w1_predecessor")
    if isinstance(prev, dict):
        prev = {role: reader.root / path for role, path in prev.items()}
    return {"rev": reader.rev, "manifest": snapshot, "commit": f0a.get("commit"), "out": path.parent,
            "prev": prev, "exit": exit_path, "cb1_approval": _role(reader, "cb1_approval", "cb1_approval.json")}


def _w1_groups(reader):
    directory = reader.resolved["f0b"].parent
    rev = reader.rev
    return {
        "local": {"summary": reader.resolved["w1"], "pass": reader.resolved["local_passes"],
                  "work": _role(reader, "w1_local_work", f"w1_local_work_r{rev}.jsonl")},
        "confirm": {"summary": directory / f"w1_confirm_r{rev}.json", "pass": directory / f"w1_pass_confirm_r{rev}.tsv",
                    "spec": directory / "confirm_spec_v3.jsonl",
                    "work": _role(reader, "w1_confirm_work", f"w1_confirm_work_r{rev}.jsonl")},
    }


def _opening(reader):
    return {"cal1_open": reader.resolved["cal1_open"],
            "cal1_records": (_role(reader, "cal1_work", "cal1_work.jsonl"), reader.resolved["calib"])}


def _private_child(command, args):
    private = Path(args.private_dir)
    step = "w1" if command == "_w1-child" else "f0b"
    try:
        _colab()
        operation = _w1_child_operation if step == "w1" else _f0b_child_operation
        evidence = operation(args, exit_path=private / "exit.json")
        _write(private / "checked.json", {
            "attempt_id": args.attempt, "rev": args.rev, "step": step, "scope": evidence["scope"],
            "f0a_sha": evidence["f0a_sha"], "code": None, "failure_evidence_sha256": None,
            "confirm_summary_sha256": evidence["confirm_summary_sha256"],
        })
        return 0
    except SystemExit as error:
        token = error.code.partition(":")[0] if isinstance(error.code, str) else None
        if token == "CONFIRM_LOCAL" and not (private / "exit.json").exists():
            _write(private / "exit.json", {"code": token})
        if token in _FAILURE_CODES:
            run = Path(args.run_dir)
            try:
                failure = (run / "w1_failure_record.json").read_bytes()
                record = _strict_object(failure)
                filename = record["fail_ref"]
                if filename != f"W1_FAIL_r{args.rev}.json":
                    return 1
                summary_sha = _sha((run / filename).read_bytes())
            except (FileNotFoundError, ValueError, KeyError):
                return 1
            if summary_sha == record.get("fail_sha") and record.get("code") == token:
                _write(private / "checked.json", {
                    "attempt_id": args.attempt, "rev": args.rev, "step": step, "scope": record["scope"],
                    "f0a_sha": record["f0a_sha"], "code": token, "failure_evidence_sha256": _sha(failure),
                    "confirm_summary_sha256": None,
                })
        return 1


_COMMON = {"torch", "transformers", "tokenizers", "langdetect", "nltk"}
_REGISTRY = {
    "schema_version", "registered_utc", "source", "revision", "attempt_id", "rev",
    "venvs", "common_versions", "teacher_wheel", "cuda", "nvml", "gpu",
    "f0b_registration", "snapshot_registration", "expected_resolved", "cert_prompts",
    "tv4_single_log", "batch_policy",
}
_RESOLVED = {"fields", "env", "versions", "converter", "model_files", "tokenizer_files", "gpu"}


def _require(ok, field):
    if not ok:
        raise SystemExit("R0_REGISTRY_INVALID: " + field)


def _pin(approved, field):
    _require(isinstance(approved, dict), field)
    value = approved.get("path")
    _require(isinstance(value, str) and bool(value), field + ".path")
    path = Path(value)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise SystemExit(f"R0_REGISTRY_INVALID: {field}.path") from None
    _require(_sha(raw) == approved.get("sha256"), field + ".sha256")
    return path, raw


def _registration(run, expected, revision, attempt, rev):
    path = Path(run) / "r0_registry.json"
    _require(expected is not None and path.is_file(), "missing")
    raw = path.read_bytes()
    _require(_sha(raw) == expected, "sha256")
    try:
        obj = _strict_object(raw)
    except json.JSONDecodeError:
        raise SystemExit("R0_REGISTRY_INVALID: json") from None
    except ValueError as error:
        label = str(error)
        raise SystemExit("R0_REGISTRY_INVALID: " + (label if label in _REGISTRY else "json")) from None
    missing = _REGISTRY - obj.keys()
    extra = obj.keys() - _REGISTRY
    _require(not (missing or extra), next(iter(sorted(missing | extra)), "registry"))
    for field, value in (("schema_version", 1), ("revision", revision), ("attempt_id", attempt), ("rev", rev)):
        _require(type(obj[field]) is type(value) and obj[field] == value, field)
    try:
        dt.datetime.strptime(obj["registered_utc"], boot.TIME_FMT)
    except (ValueError, TypeError):
        raise SystemExit("R0_REGISTRY_INVALID: registered_utc") from None
    _require(isinstance(obj["source"], str) and bool(obj["source"]), "source")
    _require(isinstance(obj["common_versions"], dict) and obj["common_versions"].keys() == _COMMON,
             "common_versions")
    _require(isinstance(obj["venvs"], dict), "venvs")
    for role in ("student", "teacher"):
        _pin(obj["venvs"].get(role), "venvs." + role)
    for field in ("cuda", "f0b_registration", "snapshot_registration", "tv4_single_log"):
        _pin(obj[field], field)
    wheel = obj["teacher_wheel"]
    _require(isinstance(wheel, dict) and all(isinstance(wheel.get(k), str) and wheel[k]
             for k in ("path", "version", "build")), "teacher_wheel")
    try:
        with Path(wheel["path"]).open("rb") as source:
            _require(hashlib.file_digest(source, "sha256").hexdigest() == wheel.get("sha256"),
                     "teacher_wheel.sha256")
    except FileNotFoundError:
        raise SystemExit("R0_REGISTRY_INVALID: teacher_wheel.path") from None
    policy = obj["batch_policy"]
    _require(isinstance(policy, dict) and type(policy.get("batch_size")) is int
             and policy["batch_size"] > 0, "batch_policy")
    _pin(policy.get("evidence_log"), "batch_policy.evidence_log")
    for field, keys in (("nvml", {"distribution", "version", "module"}),
                        ("gpu", {"name", "memory_total_bytes"})):
        _require(isinstance(obj[field], dict) and obj[field].keys() == keys, field)
    prompts = obj["cert_prompts"]
    _require(isinstance(prompts, dict), "cert_prompts")
    for kind, count in (("forced", 8), ("natural", 4)):
        rows = prompts.get(kind)
        subfield = "cert_prompts." + kind
        _require(isinstance(rows, list) and len(rows) == count, subfield)
        for index, record in enumerate(rows):
            prefix = f"{subfield}.{index}"
            _require(isinstance(record, dict), prefix)
            _require(isinstance(record.get("prompt"), str) and bool(record["prompt"]), prefix + ".prompt")
            _require(type(record.get("seed")) is int, prefix + ".seed")
    resolved = obj["expected_resolved"]
    _require(isinstance(resolved, dict) and resolved.keys() == _RESOLVED, "expected_resolved")
    fields = resolved["fields"]
    _require(isinstance(fields, dict) and fields.keys() == set(engine_sig.ENGINE_FIELDS_V1),
             "expected_resolved.fields")
    authorized = _read(obj["f0b_registration"]["path"])
    approved_blocks = authorized["engine"]["request"]["num_gpu_blocks_override"]
    kv = "cache_config.num_gpu_blocks_override"
    _require(fields[kv] == approved_blocks, "expected_resolved.fields." + kv)
    return obj, raw


def _installed_import_origins(role):
    names = _COMMON | ({"vllm"} if role == "teacher" else set())
    return {name: importlib.import_module(name).__file__ for name in names}


def _measure_cuda_runtime():
    path = engine_sig._mapped_cuda_runtime("self")
    return {"path": str(path), "sha256": _sha(Path(path).read_bytes()),
            "version": engine_sig._cuda_runtime_version()}


@contextmanager
def _gpu_allocation():
    import torch
    memory = torch.empty((32,), device="cuda")
    try:
        yield
    finally:
        del memory


def _measure_environment(role):
    versions = {re.sub(r"[-_.]+", "-", item.metadata["Name"]).lower(): item.version
                for item in importlib.metadata.distributions()}
    origins = _installed_import_origins(role)
    result = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    measured = {"role": role, "prefix": sys.prefix, "distributions": versions, "origins": origins,
                "pip_check": {"rc": result.returncode, "output": result.stdout + result.stderr}}
    if role == "teacher":
        modules = importlib.metadata.packages_distributions()["pynvml"]
        name, = modules
        key = re.sub(r"[-_.]+", "-", name).lower()
        with _gpu_allocation():
            api = engine_sig._load_nvml()
            with api if hasattr(type(api), "__enter__") else nullcontext(api):
                devices = [device for device in api.devices() if os.getpid() in api.compute_pids(device)]
                if len(devices) != 1:
                    raise RuntimeError("expected the current PID on exactly one NVML device")
                device, = devices
                measured["device"] = {"name": api.name(device), "memory_total_bytes": api.memory_total(device)}
            measured["cuda"] = _measure_cuda_runtime()
            registration = _MEASURE_REGISTRATION.get()
            if registration is not None:
                _measure_teacher_contract(measured, registration)
        measured["nvml"] = {"distribution": name, "version": versions[key], "module": "pynvml"}
    return measured


_MEASURE_REGISTRATION = ContextVar("r0_measure_registration", default=None)


def _measure_teacher_contract(measured, registration):
    from urllib.parse import unquote, urlparse

    from huggingface_hub.constants import HF_HUB_CACHE

    wheel = registration["teacher_wheel"]
    distribution = importlib.metadata.distribution("vllm")
    source = json.loads(distribution.read_text("direct_url.json") or "{}")
    archive = source.get("archive_info", {})
    url = urlparse(source.get("url", ""))
    source_parts = Path(unquote(url.path)).name.removesuffix(".whl").split("-")
    build = source_parts[2] if len(source_parts) == 6 else "none"
    if (url.scheme != "file" or Path(unquote(url.path)).resolve() != Path(wheel["path"]).resolve()
            or archive.get("hashes", {}).get("sha256") != wheel["sha256"]):
        raise SystemExit("FZ_STALE: wheel")
    measured["wheel"] = {"path": wheel["path"], "sha256": archive["hashes"]["sha256"],
                         "version": distribution.version, "build": build}
    request = _read(registration["f0b_registration"]["path"])["engine"]["request"]
    sources = {
        "teacher_model": (request["model"], request["revision"], "model_dir"),
        "teacher_tokenizer": (request["tokenizer"], request["tokenizer_revision"], "teacher_tok_dir"),
        "w1_tokenizer": ("Qwen/Qwen3-0.6B", witness.TOK_REV, "w1_tok_dir"),
    }
    snapshots = {}
    for role, (repo_id, revision, field) in sources.items():
        directory = engine_sig._lookup_snapshot(repo_id, revision, HF_HUB_CACHE, local_only=True)
        measured[field] = str(directory)
        snapshots[role] = directory.name
    measured.update(env=engine_sig._teacher_env(os.environ), versions=engine_sig._versions(),
                    gpu=measured["device"]["name"], fields=list(engine_sig.ENGINE_FIELDS_V1),
                    snapshot_revisions=snapshots, snapshots=snapshots)


def _compare_measurements(reg, student, teacher):
    def stale(key):
        raise SystemExit("FZ_STALE: " + key)

    for name in sorted(_COMMON):
        if not (student["distributions"].get(name) == teacher["distributions"].get(name)
                == reg["common_versions"][name]):
            stale("ver:" + name)
    for role, measured in (("student", student), ("teacher", teacher)):
        _, raw = _pin(reg["venvs"][role], "venvs." + role)
        for line in raw.decode().splitlines():
            name, separator, version = line.partition("==")
            if not separator or measured["distributions"].get(name) != version:
                stale("lock:" + role)
    for key, observed_key in (("wheel", "wheel"), ("cuda", "cuda"), ("nvml", "nvml"), ("gpu", "device")):
        allowed = reg["teacher_wheel" if key == "wheel" else key]
        if teacher[observed_key] != allowed:
            stale(key)
    if teacher["pip_check"]["rc"] != 0:
        stale("pip_check:teacher")
    for name in sorted(_COMMON | {"vllm"}):
        origin = teacher["origins"].get(name)
        if not origin or not Path(origin).resolve().is_relative_to(Path(teacher["prefix"]).resolve()):
            stale("origin:" + name)


def _prepare_teacher(ctx, w1_evidence, *, opened):
    _colab()
    if not isinstance(w1_evidence, _W1Evidence) or Path(sys.executable).resolve() != ctx.student_python.resolve():
        raise SystemExit(1)
    if opened:
        verified = _opened_w1(ctx, w1_evidence)
        if getattr(w1_evidence, "f0b_sha", None) != verified.f0b_sha:
            raise SystemExit("CALIB_INVALID")
    reg, registry_raw = _registration(ctx.run_dir, ctx.registry_sha256, ctx.source_sha,
                                      ctx.attempt_id, ctx.rev)
    options = {"registry-sha256": ctx.registry_sha256, "f0a-sha": w1_evidence.f0a_sha}
    rc, _ = _spawn(ctx, "_f0b-child", ctx.teacher_python, options, "measure", sensitive=False)
    if rc:
        raise SystemExit(1)
    measurement = ctx.run_dir / "teacher_measured.json"
    teacher = _read(measurement)
    student = _measure_environment("student")
    _write(ctx.run_dir / "student_measured.json", student)
    _compare_measurements(reg, student, teacher)
    if opened:
        raw = verified.f0b_raw
    else:
        rc, private = _spawn(ctx, "_f0b-child", ctx.teacher_python, options, "make", sensitive=True)
        proof = _check_child(ctx, w1_evidence, private, rc, "f0b")
        if not isinstance(proof, dict) or proof["confirm_summary_sha256"] != w1_evidence.remote_sha:
            raise SystemExit("W1_STALE")
        raw = ctx.f0b_path.read_bytes()
    import nltk

    with _replace_attr(nltk.data, "path", [str(ctx.punkt_dir.parent.parent), *nltk.data.path]):
        fz.assert_fresh(_strict_object(raw), boot.ROOT, ctx.tok_dir)
    return Record(w1=w1_evidence, f0b_raw=raw, f0b_sha=_sha(raw), registry=reg, registry_raw=registry_raw,
                  registry_sha256=ctx.registry_sha256, student_python=ctx.student_python,
                  teacher_python=ctx.teacher_python, student_measurement=student,
                  teacher_measurement=teacher, measured_path=measurement)


def _f0b_child_operation(args, *, exit_path):
    run = Path(args.run_dir)
    reg, _ = _registration(run, args.registry_sha256, args.source_sha, args.attempt, args.rev)
    reader = _attempt(run, args.attempt, args.rev)
    r = _w1_revision(reader, exit_path=exit_path)
    if _sha(reader.read("f0a")) != args.f0a_sha:
        raise SystemExit(reader.f0_code)
    contract = _read(reg["f0b_registration"]["path"])
    contract.update(registration=Path(reg["f0b_registration"]["path"]),
                    snapshot_registration=Path(reg["snapshot_registration"]["path"]),
                    measured=run / "teacher_measured.json", root=boot.ROOT,
                    tok_dir=_role(reader, "tok_dir"), **_opening(reader))
    result = w1.make_f0b(r, _w1_groups(reader), contract)
    return {"scope": "confirm", "f0a_sha": args.f0a_sha,
            "confirm_summary_sha256": result.get("confirm_sha", _sha(_canonical(result)))}


def _publish_cal1_open(path, *, rev, f0a_sha, f0b_sha):
    path = Path(path)
    value = {"rev": rev, "f0a_sha": f0a_sha, "f0b_sha": f0b_sha}
    if path.exists():
        if not w1._same_request(_checked_read(path, "CALIB_INVALID"), value):
            raise SystemExit("CALIB_INVALID")
        return
    _write(path, value)


def _load_teacher_inputs(args):
    run = Path(args.run_dir)
    reg, _ = _registration(run, args.registry_sha256, args.source_sha, args.attempt, args.rev)
    reader = _attempt(run, args.attempt, args.rev)
    paths = reader.resolved
    opening = _opening(reader)
    opened = w1._cal1_started(opening)
    if args.phase == "main" and not opened:
        raise SystemExit("CALIB_INVALID")
    f0a_raw = w1._read_bytes(paths["f0a"], "CALIB_INVALID")
    f0b_raw = w1._read_bytes(paths["f0b"], "CALIB_INVALID")
    if (_sha(f0a_raw) != args.f0a_sha or reader.shas.get("f0a") != args.f0a_sha
            or _sha(f0b_raw) != args.f0b_sha):
        raise SystemExit("CALIB_INVALID")
    reader.raw["f0a"] = f0a_raw
    if "f0b" in reader.shas and reader.read("f0b") != f0b_raw:
        raise SystemExit(reader.w1_code)
    reader.raw["f0b"] = f0b_raw
    f0a = _strict_object(f0a_raw)
    f0b = _strict_object(f0b_raw)
    local = reader.record_at("w1")
    triples = sftplan._local_passes(reader, local)
    snapshot = manifest.load(paths["manifest"])
    st = tuple(w1._json_object(line, reader.f0_code) for line in reader.read("st").splitlines())
    context = sftplan._f0b_context(reader, snapshot, f0a, st, triples, f0b)
    units = {
        "manifest": snapshot, "root": boot.ROOT, "tok_dir": _role(reader, "tok_dir"),
        "train_path": _role(reader, "train_path"), "run_path": run / "run.json",
        "log_path": (opening["cal1_records"][0] if args.phase == "calib"
                     else _role(reader, "main_work", "main_work.jsonl")),
        "ledger_path": opening["cal1_open"], "cert_path": _role(reader, "engine_cert", "engine_cert.json"),
        "calib_path": paths["calib"], "f0a_path": paths["f0a"], "f0b_path": paths["f0b"],
        "f0a_raw": f0a_raw, "f0b_raw": f0b_raw, "local_pass_path": paths["local_passes"],
        "local_pass_raw": reader.raw["local_passes"], "st_rows": st,
        "arm": "lora", "first_r0": not opened, "was_opened": opened,
        "batch_reason": "registered teacher batching", "batch_plan": None,
    }
    if args.phase == "main":
        raw_f1 = reader.read("f1")
        if Path(args.f1_path).resolve() != paths["f1"] or _sha(raw_f1) != args.f1_sha256:
            raise SystemExit("CALIB_INVALID")
        raw_calib = reader.read("calib")
        calib = _strict_object(raw_calib)
        target = sftplan._checked_target(reader, f0b, calib)
        if target == "stop":
            raise SystemExit("CALIB_INVALID")
        limits = calib[f"n_{target}"]
        plan = sftplan.make_plan(context, limits, target)
        if reader.read("sft_plan") != sftplan._plan_bytes(plan):
            raise SystemExit("CALIB_INVALID")
        units.update(f1_path=paths["f1"], f1_sha256=args.f1_sha256, sft_path=paths["sft_plan"],
                     calib_raw=raw_calib, batch_plan=[])
        pairs = [(row["key"], row["k_sft"]) for row in plan if row["k_sft"] is not None]
        first = [pair for k in range(6) for pair in pairs[sum(limits[:k]):sum(limits[:k]) + target]]
    else:
        pairs = first = list(snapshot.calib_rows)
    snapshot.guard(list(dict.fromkeys(key for key, _ in pairs)), args.phase)
    lookup = (w1._spec_index(st) if args.phase == "main" else w1._spec_index(
        witness.spec_rows(pair for pair in pairs if pair[1] > 0)))
    units["specs"] = {
        (key, k): (lookup[key, k] if k else {"ids": [], "kwargs": [], "spec_hash": witness.specgen.SPEC0_HASH})
        for key, k in pairs
    }
    units["order"] = teacher_vllm._samples(first)
    if args.phase == "calib":
        size = reg["batch_policy"]["batch_size"]
        order = units["order"]
        units["batch_plan"] = [order[i:i + size] for i in range(0, len(order), size)]
    return Record(registry=reg, f0a_raw=f0a_raw, f0b_raw=f0b_raw, scope_source=units,
                  measured_path=run / "teacher_measured.json")


@contextmanager
def _replace_attr(owner, name, value):
    original = vars(owner)[name]
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


def _loader_record(repo, root, files, *, index=None):
    root = Path(root)
    return Record(repo_id=repo, revision=root.name, cache_root=root.parents[2],
                  files=sorted({Path(p).relative_to(root).as_posix() for p in files}),
                  weight_index=index)


def _new_teacher(request):
    from huggingface_hub import constants as hf_constants
    from transformers import PreTrainedTokenizerBase, configuration_utils
    from vllm import LLM
    from vllm.tokenizers import cached_get_tokenizer

    model_source, tokenizer_source = request["model"], request["tokenizer"]
    if hf_constants.HF_HUB_OFFLINE:
        from vllm.transformers_utils.repo_utils import get_model_path

        model_source = get_model_path(model_source, request["revision"])
        tokenizer_source = get_model_path(tokenizer_source, request["tokenizer_revision"])

    selected_configs = set()
    selected_tokenizers = set()
    config_file = configuration_utils.cached_file
    tokenizer_load = PreTrainedTokenizerBase.__dict__["_from_pretrained"].__func__

    def observe_config(repo, filename, *args, **kwargs):
        path = config_file(repo, filename, *args, **kwargs)
        if path and repo == model_source:
            selected_configs.add(Path(path))
        return path

    def observe_tokenizer(cls, files, repo, *args, **kwargs):
        if repo == tokenizer_source:
            selected_tokenizers.update(Path(path) for path in files.values() if path)
        return tokenizer_load(cls, files, repo, *args, **kwargs)

    options = request.copy()
    options["scheduling_policy"] = options.pop("policy")
    compilation = {"cudagraph_capture_sizes": options.pop("capture_sizes")}
    if "capture_mode" in options:
        compilation["cudagraph_mode"] = options.pop("capture_mode")
    cached_get_tokenizer.cache_clear()
    with (_replace_attr(configuration_utils, "cached_file", observe_config),
          _replace_attr(PreTrainedTokenizerBase, "_from_pretrained", classmethod(observe_tokenizer))):
        llm = LLM(worker_cls="cmsi._r0_teacher_worker.ObservedWorker",
                  compilation_config=compilation, **options)
        observed = False
        try:
            tok = llm.get_tokenizer()
            workers = llm.llm_engine.collective_rpc("r0_observations")
            tokenizer_path = next(path for path in selected_tokenizers if path.name == "tokenizer_config.json")
            tokenizer = _loader_record(request["tokenizer"], tokenizer_path.parent, selected_tokenizers)
            weights, = {(repo, rev, folder, tuple(files), index)
                        for _, observations, _ in workers for repo, rev, folder, files, index in observations}
            repo, rev, root, files, index = weights
            if repo != model_source or Path(root).name != rev or not selected_configs:
                raise RuntimeError("incomplete teacher model observations")
            model = _loader_record(request["model"], root, set(files) | selected_configs, index=index)
            config = llm.llm_engine.vllm_config.compilation_config
            actual_graphs = config.cudagraph_mode.name, sorted(config.cudagraph_capture_sizes)
            if any((mode, sizes) != actual_graphs for _, _, (mode, sizes) in workers):
                raise SystemExit("CALIB_INVALID")
            observed = True
            return llm, tok, tuple(pid for pid, _, _ in workers), (model, tokenizer)
        finally:
            if not observed:
                _close_teacher_engine(llm)


def _launch_teacher_engine(request, registration):
    if importlib.metadata.version("vllm") != registration["teacher_wheel"]["version"]:
        raise SystemExit("FZ_STALE: ver:vllm")
    llm, tok, pids, observed = _new_teacher(request)
    checked = False
    try:
        if _measure_cuda_runtime() != registration["cuda"]:
            raise SystemExit("FZ_STALE: cuda")
        for kind in ("forced", "natural"):
            for row in registration["cert_prompts"][kind]:
                if tok(row["prompt"], add_special_tokens=False).input_ids != row["prompt_ids"]:
                    raise SystemExit("CALIB_INVALID")
        checked = True
    finally:
        if not checked:
            _close_teacher_engine(llm)
    return llm, tok, pids, observed


def _close_teacher_engine(llm):
    llm.llm_engine.engine_core.shutdown()


def _teacher_adapter(registration):
    pending = deque()

    def launch(request):
        llm, tok, pids, observed = _launch_teacher_engine(request, registration)
        if not pids or len(observed) != 2:
            _close_teacher_engine(llm)
            raise RuntimeError("incomplete teacher observations")
        return llm, tok, pids, observed

    def close(llm):
        pending.clear()
        _close_teacher_engine(llm)

    def enqueue(llm, ident, ids, sampling):
        llm.llm_engine.add_request(ident, {"prompt_token_ids": ids}, sampling)

    def poll(llm):
        while not pending:
            if not llm.llm_engine.has_unfinished_requests():
                raise RuntimeError("teacher engine ended without request output")
            pending.extend(llm.llm_engine.step())
        return pending.popleft()

    def submit(llm, ident, ids, sampling):
        enqueue(llm, ident, ids, sampling)
        while True:
            event = poll(llm)
            if event.request_id != ident:
                raise SystemExit("CALIB_INVALID: request binding")
            if event.finished:
                return event

    def abort(llm, ident):
        llm.llm_engine.abort_request([ident])

    def sampling_params(**params):
        from vllm import SamplingParams

        return SamplingParams(**params)

    return {"boot": launch, "close": close, "submit": submit, "enqueue": enqueue,
            "poll": poll, "abort": abort, "sampling_params": sampling_params}


def _execute_teacher(phase, units):
    return teacher_vllm._execute(phase, units)


def _run_child(command, args):
    if isinstance(args, Mapping):
        args = Record(**args)
    if command == "_w1-child" or command == "_f0b-child" and args.mode == "make":
        return _private_child(command, args)
    if command == "_f0b-child" and args.mode == "measure":
        reg, _ = _registration(args.run_dir, args.registry_sha256, args.source_sha, args.attempt, args.rev)
        token = _MEASURE_REGISTRATION.set(reg)
        try:
            measured = _measure_environment("teacher")
        finally:
            _MEASURE_REGISTRATION.reset(token)
        _write(Path(args.run_dir) / "teacher_measured.json", measured)
        return 0
    if command != "_teacher-child" or args.phase not in ("calib", "main"):
        return 1
    evidence = _load_teacher_inputs(args)
    if _sha(evidence.f0a_raw) != args.f0a_sha or _sha(evidence.f0b_raw) != args.f0b_sha:
        raise SystemExit("CALIB_INVALID")
    reg = evidence.registry
    private = Path(args.private_dir)
    cert_sha = (engine_sig._canonical_sha256(reg["expected_resolved"])
                if evidence.scope_source["was_opened"] else None)

    def record(outcome):
        _write(private / "handoff.json", outcome)

    def open_cal1():
        _publish_cal1_open(evidence.scope_source["ledger_path"], rev=args.rev,
                           f0a_sha=args.f0a_sha, f0b_sha=args.f0b_sha)

    units = evidence.scope_source | {
        "attempt_id": args.attempt, "rev": args.rev, "f0a_sha": args.f0a_sha, "f0b_sha": args.f0b_sha,
        "registration": Path(reg["f0b_registration"]["path"]),
        "snapshot_registration": Path(reg["snapshot_registration"]["path"]),
        "measured": evidence.measured_path, "expected_resolved": reg["expected_resolved"],
        "cert_prompts": reg["cert_prompts"]["forced"] + reg["cert_prompts"]["natural"],
        "batch_size": reg["batch_policy"]["batch_size"],
        "opened_cert_sha": cert_sha,
        "before_first_request": open_cal1, "on_complete": record, "on_failure": record,
    } | _teacher_adapter(reg)
    try:
        _execute_teacher(args.phase, units)
    except SystemExit as error:
        if error.code is None or error.code == 0:
            raise SystemExit(1) from None
        raise
    return 0


def _valid_teacher_outcome(outcome, phase, ctx, inputs, teacher, rc):
    if not isinstance(outcome, dict) or type(rc) is not int:
        return None
    if outcome.get("phase") != phase or outcome.get("attempt_id") != ctx.attempt_id:
        return None
    if "rev" in outcome and (type(outcome["rev"]) is not int or outcome["rev"] != ctx.rev):
        return None
    failed = "primary_code" in outcome
    if failed and rc != 0:
        return outcome | {"rev": ctx.rev, "rc": rc}
    if failed or rc:
        return None
    if phase == "main" and (outcome.get("f1_sha256") != inputs.f1_sha256
                            or outcome.get("finalization") not in {"target_met", "exhausted"}):
        return None
    if outcome.get("f0b_sha256") != teacher.f0b_sha:
        return None
    approved = engine_sig._canonical_sha256(teacher.registry["expected_resolved"])
    if (outcome.get("engine_sha256") != _strict_object(teacher.f0b_raw).get("engine_sha")
            or outcome.get("engine_resolved_sha256") != approved
            or outcome.get("cert_resolved_sha256") != approved or not isinstance(outcome.get("rows"), list)):
        return None
    if phase == "main":
        rows_digest = _sha(teacher_vllm._canonical(outcome["rows"]))
        if (outcome.get("rows_sha256") != rows_digest
                or outcome.get("rows_path") != str(Path(inputs.log_path).resolve())):
            return None
    additions = {"rev": ctx.rev, "abort_result": None, "close_result": "closed"}
    if any(key in outcome and (type(outcome[key]) is not type(value) or outcome[key] != value)
           for key, value in additions.items()):
        return None
    return outcome | additions | {"rc": rc}


def _receipt_result(origin, phase, start, path, raw, receipt):
    return Record(**(origin | receipt | {
        "phase": phase, "boot_time_utc": start["boot_time_utc"],
        "teacher_started_utc": start["teacher_started_utc"], "completion_eligible": True,
        "receipt_path": path, "receipt_sha256": _sha(raw), "receipt_raw": raw,
    }))


def _read_existing_receipt(path, phase, ctx, inputs, teacher):
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        old = _strict_object(raw)
    except ValueError:
        raise SystemExit("CALIB_INVALID") from None
    attempt = old.get("attempt_id")
    if isinstance(attempt, str) and attempt and attempt != ctx.attempt_id:
        raise SystemExit("R0_ATTEMPT_MISMATCH")
    checked = _valid_teacher_outcome(old, phase, ctx, inputs, teacher, old.get("rc"))
    if (checked is None or not w1._same_request(old, checked)
            or old["rc"] != 0 and old.get("primary_code") not in _TEACHER_CODES):
        raise SystemExit("CALIB_INVALID")
    if old["rc"] == 0:
        current = _checked_read(ctx.cert_path, "CALIB_INVALID")
        approved = engine_sig._canonical_sha256(teacher.registry["expected_resolved"])
        if (current.get("engine_resolved_sha256") != approved
                or old.get("engine_resolved_sha256") != approved
                or old.get("cert_resolved_sha256") != approved):
            raise SystemExit("CALIB_INVALID")
    return raw, old


def _run_teacher_child(ctx, teacher, *, phase, inputs):
    if phase not in {"calib", "main"} or phase == "main" and not hasattr(inputs, "f1_sha256"):
        raise SystemExit(1)
    prepared = inputs.boot
    if prepared is None or not boot.same_runtime(prepared.boot["boot_time_utc"], _boot_time()):
        raise SystemExit(1)
    boot_time = prepared.boot["boot_time_utc"]
    receipt_path = ctx.receipt_paths[phase]
    origin = {"attempt_id": ctx.attempt_id, "rev": ctx.rev}
    prior = _checked_read(ctx.teacher_start_path, "R0_ATTEMPT_MISMATCH") if ctx.teacher_start_path.exists() else None
    if prior is not None and not w1._same_request({key: prior.get(key) for key in origin}, origin):
        raise SystemExit("R0_ATTEMPT_MISMATCH")
    if ctx.ledger_path.exists() and not w1._same_request(
        _read(ctx.ledger_path), {"rev": ctx.rev, "f0a_sha": teacher.w1.f0a_sha, "f0b_sha": teacher.f0b_sha}
    ):
        raise SystemExit("R0_ATTEMPT_MISMATCH")
    existing = _read_existing_receipt(receipt_path, phase, ctx, inputs, teacher)
    if existing is not None:
        if prior is None:
            raise SystemExit("CALIB_INVALID")
        raw, receipt = existing
        return _receipt_result(origin, phase, prior, receipt_path, raw, receipt)
    if prior is None or not boot.same_runtime(prior["boot_time_utc"], boot_time):
        started = _utc_now()
        if started < prepared.boot["time_utc"]:
            raise SystemExit(1)
        prior = origin | {"boot_time_utc": boot_time, "teacher_started_utc": started}
        _write(ctx.teacher_start_path, prior)
    options = {"registry-sha256": ctx.registry_sha256, "phase": phase,
               "f0a-sha": teacher.w1.f0a_sha, "f0b-sha": teacher.f0b_sha}
    if phase == "main":
        options.update({"f1-path": inputs.f1_path, "f1-sha256": inputs.f1_sha256})
    rc, private = _spawn(ctx, "_teacher-child", ctx.teacher_python, options, sensitive=False)
    result = Record(**origin, phase=phase, rc=rc, boot_time_utc=prior["boot_time_utc"],
                    teacher_started_utc=prior["teacher_started_utc"], completion_eligible=False,
                    receipt_path=None, receipt_sha256=None)
    try:
        raw = (private / "handoff.json").read_bytes()
        outcome = _strict_object(raw)
    except (FileNotFoundError, ValueError):
        return result
    receipt = _valid_teacher_outcome(outcome, phase, ctx, inputs, teacher, rc)
    if receipt is None:
        return result
    if rc and receipt.get("primary_code") not in _TEACHER_CODES:
        _write(private / "receipt.json", receipt)
        return result
    raw_receipt = _canonical(receipt)
    if receipt_path.exists():
        if receipt_path.read_bytes() != raw_receipt:
            raise SystemExit("CALIB_INVALID")
    else:
        _write(receipt_path, raw_receipt)
    return _receipt_result(origin, phase, prior, receipt_path, raw_receipt, receipt)
