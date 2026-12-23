"""Teacher generation stage."""
import hashlib
import json
import os
import pathlib
import re
import sys
import tempfile
import uuid

from types import SimpleNamespace

from cmsi import _r0_runtime, barrier, boot, calib, m0, sftplan, teacher_vllm, w1
from cmsi.boot import TIME_FMT

HEX = re.compile(r"[0-9a-f]{64}\Z")
SAFE = re.compile(r"[A-Za-z0-9._-]+\Z")
PUBLIC = ("teacher", "barrier", "handoff")
INTERNAL = ("_w1-child", "_f0b-child", "_teacher-child")
F2_ROLES = ("selection", "teacher_bank", "used_keys", "grpo_rows")
RB1 = {"CALIB_INVALID", "ENGINE_FORMAT_UNSUPPORTED", "ENGINE_CERT_MISSING", "W1_FAIL", "PROMPT_TOO_LONG",
       "ENGINE_FIELD_MISSING", "ENGINE_UNSTABLE", "DG1_STOP", "TG_STOP", "SFT_TARGET_SHORT", "DONOR_EMPTY"}
PRESTART = {"W1_FAIL", "PROMPT_TOO_LONG"}
EXIT_ONLY = set("""F0_STALE W1_STALE MANIFEST_STALE MANIFEST_BK2 CONFIRM_LOCAL SPEC_EXHAUSTED QA_KEY GSM8K_STALE
GOLD_FORMAT GUARD_PHASE GUARD_UNKNOWN GUARD_SPLIT CONFIRM_KEY TRUNCATED_MID DUP_UNIT FZ_STALE CB1_G1_REQUIRED
ENGINE_LEN_CAP SEED_MISMATCH BLOB_MISMATCH BOOT_AFTER_TEACHER BANK_STALE""".split())
M0_TOKENS = {"M0_SCHEMA", "M0_RULE_VERSION", "M0_DEVICE_MISMATCH", "M0_ORDER", "M0_INCOMPLETE", "M0_FAIL",
             "M0_WORK_MISMATCH", "M0_RESIDUAL", "EVAL_MEM_EXCEEDED", "PROMPT_TOO_LONG", "EVAL_MEM_BUDGET",
             "MARKER_SAMPLED", "CACHE_LEAK", "ALLOC_CONF_MISMATCH", "FRACTION_MISMATCH", "GROUP_OVERLAP", "EVAL_DEVICE_MISMATCH"}


def _adapters():
    return SimpleNamespace(
        prepare_runtime=_r0_runtime._prepare_runtime,
        verify_w1=_r0_runtime._verify_w1,
        prepare_teacher=_r0_runtime._prepare_teacher,
        run_teacher_child=_r0_runtime._run_teacher_child,
        run_child=_r0_runtime._run_child,
        chain_snapshot=sftplan._chain_snapshot,
        verify_f2_snapshot=sftplan._verify_f2_snapshot,
        make_plan=sftplan.make_plan,
        plan_bytes=sftplan._plan_bytes,
        select_used=sftplan.select_used,
        selection_artifacts=sftplan._selection_artifacts,
        grpo_rows=sftplan.grpo_rows,
        grpo_bytes=sftplan._grpo_bytes,
        register_f1=lambda root, shas: _record_attempt(root, shas=shas),
        register_f2=lambda root, shas: _record_attempt(root, shas=shas),
        attempt_reader=sftplan._AttemptReader,
        local_tables=lambda evidence: w1._read_f0a(evidence.r)[2],
        main_units=_assemble_main_units,
        load_stored_main=_stored_main,
        approval=_stage_a_approval,
        external_m0=_m0_hardware,
        barrier=barrier.r0_barrier,
        RULE_VERSION=m0.RULE_VERSION,
    )


def _record_attempt(root, *, shas=None, remote_w1_sha=None, resolved_engine_sha=None):
    reader = sftplan._AttemptReader(root)
    record = reader.record
    changed = False
    for pocket, values in (
        (record, {"verified_remote_w1_sha256": remote_w1_sha, "engine_resolved_sha256": resolved_engine_sha}),
        (record["shas"], shas or {}),
    ):
        for key, value in values.items():
            if value is None:
                continue
            if not sftplan._digest(value) or pocket.get(key, value) != value:
                _bad("CALIB_INVALID")
            if key not in pocket:
                pocket[key] = value
                changed = True
    if changed:
        _write_atomic(reader.root / "attempt.json", _jb(record))


def _w1_failure(ctx, stage_a, outcome):
    if (outcome.attempt_id != ctx.attempt_id or type(outcome.rev) is not int or outcome.rev != ctx.rev
            or type(outcome.rc) is not int or outcome.rc == 0 or outcome.teacher_started_utc is not None
            or outcome.reason not in PRESTART):
        _bad("CALIB_INVALID")
    original = ctx.w1_failure_path.read_bytes()
    record = _strict_json(original)
    if (_sha(original) != outcome.failure_evidence_sha256 or record.get("rev") != ctx.rev
            or record.get("scope") != "confirm" or record.get("code") != outcome.reason):
        _bad("CALIB_INVALID")
    return {"attempt_id": ctx.attempt_id, "rev": ctx.rev, "path": str(ctx.w1_failure_path.relative_to(ctx.run_dir)),
            "sha256": outcome.failure_evidence_sha256, "child_rc": outcome.rc, "prestart": True,
            "boot_time_utc": stage_a.boot["boot_time_utc"], "source_f0a_sha": record["f0a_sha"]}


def _receipt_success(receipt):
    return (receipt.completion_eligible is True and type(receipt.rc) is int and receipt.rc == 0
            and getattr(receipt, "primary_code", None) is None)


def _load_main_receipt(units, receipt_path, receipt_sha256):
    return teacher_vllm._load_stored_main(units, handoff_path=receipt_path, handoff_sha256=receipt_sha256)


def _read_f2_children(reader, f2):
    for role in sftplan._F2_ROWS:
        sftplan._reference_path(f2, role, reader.paths)
    return {role: reader.read(role) for role in sftplan._F2_ROWS}


def _approved_r0(root, approval):
    cfg = approval["cfg"]
    if _sha(_jb(cfg)) != approval["stage_a_sha256"]:
        _bad("CALIB_INVALID")
    fx = cfg["m0"]["fixture_ref"]
    if fx["sha256"] != cfg["m0"]["fixture_sha256"]:
        _bad("CALIB_INVALID")
    fixture_path = sftplan._path_under(root, fx["path"], "CALIB_INVALID")
    fixture_raw = _read(fixture_path)
    if _sha(fixture_raw) != fx["sha256"]:
        _bad("CALIB_INVALID")
    reg = _strict_json(fixture_raw)["reg"]
    launch_ref = cfg["r0"]["launch_plan"]
    plan_raw = _read(sftplan._path_under(root, launch_ref["path"], "CALIB_INVALID"))
    if _sha(plan_raw) != launch_ref["sha256"]:
        _bad("CALIB_INVALID")
    plan = _strict_json(plan_raw)
    return {"m0_measurement": {"path": str(fixture_path), "sha256": fx["sha256"]},
            "launch_plan": plan, "reg": reg}


def _measure_current(*, ops, rb1, run_dir, runtime, registration, reg, boot_baseline, done_raw, rb1_raw, cuda_probe):
    from cmsi import m0run

    done = _strict_json(done_raw)
    adapter = m0run._R0RuntimeAdapter(
        ops, run_dir=run_dir, attempt_id=done["attempt_id"], rev=done["rev"],
        rb1_sha256=_sha(rb1_raw), teacher_done_sha256=_sha(done_raw), boot_baseline=boot_baseline,
        runtime_id=runtime["runtime_id"], device_id=runtime["device_id"],
        fixture_ref=registration["m0_measurement"], cuda_probe=cuda_probe,
    )
    decision = m0run._run_m0(_ops=adapter, rb1=rb1, run_dir=run_dir, runtime=runtime,
                             registration=registration, reg=reg)
    parsed = _strict_json(decision)
    if (decision != _read(run_dir / "m0_decision.json") or parsed.get("rule_version") != m0.RULE_VERSION
            or parsed.get("evalpeak") != "pass" or _read(run_dir / "teacher_done.json") != done_raw
            or _read(run_dir / "r0_barrier.json") != rb1_raw):
        _bad("M0_ORDER")
    return decision


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _bad(code):
    raise SystemExit(code)


def _no_dup(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    return dict(pairs)


def _strict_json(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup)
    except (UnicodeDecodeError, ValueError) as exc:  # json.JSONDecodeError is a ValueError
        raise ValueError("strict json") from exc


def _read(path):
    return pathlib.Path(path).read_bytes()


def _jb(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _write_atomic(path, data):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    first = None
    open_fd = True
    try:
        n = os.write(fd, data)
        if n != len(data):
            raise OSError("short write")
        os.fsync(fd)
        os.close(fd)
        open_fd = False
        os.replace(tmp, path)
    except OSError as exc:
        first = exc
    if first is not None:
        if open_fd:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise first
    return _sha(data)


def _parse(argv):
    if not argv or argv[0] not in PUBLIC + INTERNAL:
        raise ValueError("R0_USAGE")
    cmd, rest = argv[0], list(argv[1:])
    if len(rest) % 2 or any(not a.startswith("--") for a in rest[0::2]):
        raise ValueError("R0_USAGE")
    opts = dict(zip(rest[0::2], rest[1::2]))
    if len(opts) != len(rest) // 2:
        raise ValueError("R0_USAGE")
    if cmd in INTERNAL:
        args = {key.removeprefix("--").replace("-", "_"): value for key, value in opts.items()}
        required = {"run_dir", "attempt", "rev", "source_sha", "private_dir"}
        if cmd == "_w1-child":
            required |= {"mode"}
            valid = args.get("mode") in {"execute", "verify-opened"}
        elif cmd == "_f0b-child":
            required |= {"registry_sha256", "f0a_sha", "mode"}
            valid = args.get("mode") in {"measure", "make"}
        else:
            required |= {"registry_sha256", "f0a_sha", "f0b_sha", "phase"}
            valid = args.get("phase") in {"calib", "main"}
            if args.get("phase") == "main":
                required |= {"f1_path", "f1_sha256"}
        if (not valid or args.keys() != required or args["rev"] not in {"0", "1", "2", "3"}
                or any(not os.path.isabs(args[key]) for key in required & {"run_dir", "private_dir", "f1_path"})):
            raise ValueError("R0_USAGE")
        args["rev"] = int(args["rev"])
        return {"command": cmd, "args": args}
    need = {"--run-dir", "--drive-root", "--rev", "--attempt", "--registry-sha256"}
    if cmd != "teacher":
        need |= {"--stage-a-path", "--stage-a-sha256"}
    optional = {"--registry-sha256"} if cmd == "teacher" else set()
    if not need - optional <= set(opts) <= need:
        raise ValueError("R0_USAGE")
    if not (os.path.isabs(opts["--run-dir"]) and os.path.isabs(opts["--drive-root"])):
        raise ValueError("R0_USAGE")
    if not (opts["--rev"] in {"0", "1", "2", "3"} and SAFE.match(opts["--attempt"])) or ("--registry-sha256" in opts and not HEX.match(opts["--registry-sha256"])):
        raise ValueError("R0_USAGE")
    ns = {"command": cmd, "run_dir": pathlib.Path(opts["--run-dir"]), "drive_root": pathlib.Path(opts["--drive-root"]),
          "rev": int(opts["--rev"]), "attempt": opts["--attempt"], "registry_sha256": opts.get("--registry-sha256")}
    if cmd != "teacher":
        name, digest = opts["--stage-a-path"], opts["--stage-a-sha256"]
        spelling = pathlib.PureWindowsPath(name)
        if not name or spelling.anchor or ".." in spelling.parts or not HEX.fullmatch(digest):
            raise ValueError("R0_USAGE")
        ns["stage_a_ref"] = {"path": name, "sha256": digest}
    return ns


def _check_registry(ctx):
    if ctx["registry_sha256"] is None:
        _bad("R0_REGISTRY")
    try:
        raw = _read(ctx["run_dir"] / "r0_registry.json")
        reg = _strict_json(raw)
    except (OSError, ValueError):
        _bad("R0_REGISTRY")
    if _sha(raw) != ctx["registry_sha256"] or not isinstance(reg, dict) or reg.get("attempt_id") != ctx["attempt"] \
            or reg.get("rev") != ctx["rev"]:
        _bad("R0_REGISTRY")
    return reg


def _acquire_writer(root, ctx):
    token = uuid.uuid4().hex
    try:
        fd = os.open(root / "r0.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        _bad("R0_WRITER_BUSY")
    import psutil
    body = _jb({"token": token, "attempt_id": ctx["attempt"], "rev": ctx["rev"], "pid": os.getpid(),
                "process_create_time": psutil.Process().create_time(), "boot_time_utc": _boot_time()})
    first = None
    try:
        if os.write(fd, body) != len(body):
            raise OSError("short write")
        os.fsync(fd)
    except OSError as exc:
        first = exc
    try:
        os.close(fd)
    except OSError as exc:
        first = first or exc
    if first is not None:
        try:
            os.unlink(root / "r0.lock")
        except OSError:
            pass
        raise first
    return token


def _boot_time():
    import datetime
    import psutil
    return datetime.datetime.fromtimestamp(psutil.boot_time(), datetime.timezone.utc).strftime(TIME_FMT)


def _release_writer(root, token):
    try:
        rec = _strict_json(_read(root / "r0.lock"))
    except (OSError, ValueError):
        return
    if rec.get("token") == token:
        (root / "r0.lock").unlink()


def _token(code):
    if type(code) is not str:
        return None
    t = code.split(":", 1)[0]
    return t if re.fullmatch(r"[A-Z0-9_]+", t) else None


def _classify(code):
    t = _token(code)
    if t in RB1:
        return "rb1"
    if t in EXIT_ONLY or t in w1._REGISTERED_EXITS:
        return "exit_only"
    return "unregistered"


def _time_ok(s):
    import datetime
    if type(s) is not str or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", s):
        return False
    try:
        datetime.datetime.strptime(s, TIME_FMT)
    except ValueError:
        return False
    return True


def _exact_int(x):
    return type(x) is int


def _verdict(rec):
    """returns t or raises SystemExit; order: shape, passed recompute, DG1 stop, TG recompute."""
    if not isinstance(rec, dict):
        _bad("CALIB_INVALID")
    N, D, x = rec.get("N_k"), rec.get("D_k"), rec.get("x_k")
    for v in (N, D, x):
        if type(v) is not list or len(v) != 6 or any(not _exact_int(i) for i in v):
            _bad("CALIB_INVALID")
    if any(not 0 <= d <= n <= 800 for n, d in zip(N, D)) or any(not 0 <= i <= 200 for i in x):
        _bad("CALIB_INVALID")
    if type(rec.get("passed")) is not bool:
        _bad("CALIB_INVALID")
    if rec["passed"] != all(n > 0 and 50 * d <= n for n, d in zip(N, D)):
        _bad("CALIB_INVALID")
    if not rec["passed"]:
        if rec.get("t") != "stop" or any(rec.get(k, 0) is not None for k in ("n_200", "n_150", "S_200", "S_150")) \
                or any(k not in rec for k in ("n_200", "n_150", "S_200", "S_150")):
            _bad("CALIB_INVALID")
        _bad("DG1_STOP")
    exp = calib.t_of_x(x)
    for k in ("n_200", "n_150", "S_200", "S_150", "t"):
        if k not in rec or not _same(rec[k], exp[k]):
            _bad("CALIB_INVALID")
    if rec["t"] == "stop":
        _bad("TG_STOP")
    return rec["t"]


def _same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(i, j) for i, j in zip(a, b))
    return a == b


def _evidence_file(root, token, ev, ctx):
    """returns failure_evidence_sha256 or None."""
    if not isinstance(ev, dict) or ev.get("attempt_id") != ctx["attempt"] or ev.get("rev") != ctx["rev"]:
        return None
    if token in PRESTART:
        p = ev.get("path")
        if p != "w1_failure_record.json" or ev.get("prestart") is not True or type(ev.get("child_rc")) is not int \
                or ev["child_rc"] == 0 or not _time_ok(ev.get("boot_time_utc")):
            return None
        try:
            raw = _read(root / p)
            rec = _strict_json(raw)
        except (OSError, ValueError):
            return None
        if not isinstance(rec, dict) or rec.get("rev") != ctx["rev"] or rec.get("code") != token:
            return None
        if "source_f0a_sha" in ev:
            if rec.get("scope") != "confirm" or rec.get("f0a_sha") != ev["source_f0a_sha"]:
                return None
        elif rec.get("attempt_id") != ctx["attempt"]:
            return None
        return _sha(raw) if ev.get("sha256") == _sha(raw) else None
    if token in ("DG1_STOP", "TG_STOP"):
        try:
            raw = _read(sftplan._AttemptReader(root).resolved["calib"])
            rec = _strict_json(raw)
            _verdict(rec)
        except SystemExit as e:
            return _sha(raw) if e.code == token else None
        except (OSError, ValueError):
            return None
        return None
    child_rc = ev.get("child_rc")
    if ev.get("origin") == "parent":
        if child_rc != 0 or ev.get("close_result") is None:
            return None
    elif type(child_rc) is not int or child_rc == 0:
        return None
    body = {"attempt_id": ctx["attempt"], "rev": ctx["rev"], "phase": ev.get("phase"), "code": token,
            "child_rc": child_rc, "abort_result": ev.get("abort_result"), "close_result": ev.get("close_result")}
    data = _jb(body)
    _write_atomic(root / "teacher_failure.json", data)
    return _sha(data)


def _start_evidence(root, token, ev, ctx):
    if token in PRESTART:
        return ev["boot_time_utc"], None
    try:
        rec = _strict_json(_read(root / "teacher_start.json"))
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or not _time_ok(rec.get("boot_time_utc")) or not _time_ok(rec.get("teacher_started_utc")):
        return None
    return rec["boot_time_utc"], rec["teacher_started_utc"]


def _finish(ctx, code, evidence=None):
    kind = _classify(code)
    if kind == "unregistered":
        return 1
    root, token = ctx["run_dir"], _token(code)
    _write_atomic(root / "teacher" / "exit.json", _jb({"code": token}))
    if kind == "exit_only":
        return 1
    sha = _evidence_file(root, token, evidence, ctx)
    if sha is None:
        return 1
    start = _start_evidence(root, token, evidence, ctx)
    if start is None:
        return 1
    body = {"exit_code": 1, "boot_time_utc": start[0], "teacher_started_utc": start[1], "attempt_id": ctx["attempt"],
            "rev": ctx["rev"], "reason": token, "failure_evidence_sha256": sha}
    _write_atomic(root / "teacher_done.json", _jb(body))
    return 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        ns = _parse(argv)
    except ValueError:
        return 2
    if ns["command"] in INTERNAL:
        return int(_adapters().run_child(ns["command"], ns["args"]))
    ctx = {"run_dir": ns["run_dir"], "drive_root": ns["drive_root"], "rev": ns["rev"], "attempt": ns["attempt"],
           "registry_sha256": ns["registry_sha256"]}
    if "stage_a_ref" in ns:
        ctx["stage_a_ref"] = ns["stage_a_ref"]
    try:
        if ns["command"] != "teacher" or ctx["registry_sha256"] is not None:
            _check_registry(ctx)
        token = _acquire_writer(ctx["run_dir"], ctx)
    except SystemExit:
        return 1
    try:
        return {"teacher": _teacher_cmd, "barrier": _barrier_cmd, "handoff": _handoff_cmd}[ns["command"]](ctx)
    finally:
        _release_writer(ctx["run_dir"], token)


# ------------------------------------------------------------------ teacher
def _teacher_cmd(ctx):
    ad = _adapters()
    try:
        return _teacher(ctx, ad)
    except SystemExit as e:
        return _finish(ctx, e.code, getattr(e, "evidence", None))


def _parent_evidence(ctx, phase, ho):
    ho = ho if isinstance(ho, dict) else {}
    return {"attempt_id": ctx["attempt"], "rev": ctx["rev"], "origin": "parent", "phase": phase, "child_rc": 0,
            "abort_result": ho.get("abort_result"), "close_result": ho.get("close_result")}


def _parent_fail(ctx, code, phase, ho=None):
    e = SystemExit(code)
    e.evidence = _parent_evidence(ctx, phase, ho)
    raise e


def _run_json(root):
    try:
        rec = _strict_json(_read(root / "run.json"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        _bad("CALIB_INVALID")
    if not isinstance(rec, dict):
        _bad("CALIB_INVALID")
    return rec


def _update_run(root, fn):
    rec = _run_json(root)
    fn(rec)
    _write_atomic(root / "run.json", json.dumps(rec, ensure_ascii=False, indent=1).encode("utf-8"))


def _traces(root, reader):
    if reader.resolved["f2"].exists():
        return True
    try:
        return "completion" in _strict_json(_read(root / "run.json"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True


def _runtime_context(ctx, reader):
    root = ctx["run_dir"]
    revision = boot.ROOT / "REVISION"
    try:
        source_sha = revision.read_text(encoding="ascii").strip()
    except (FileNotFoundError, UnicodeError):
        _bad("BLOB_MISMATCH")
    python = _r0_runtime._role(reader, "teacher_python") if "teacher_python" in reader.paths else None
    nltk_root = pathlib.Path(os.environ.get("NLTK_DATA", str(pathlib.Path.home() / "nltk_data")).split(os.pathsep)[0])
    punkt_dir = (reader.root / reader.paths["punkt_dir"] if "punkt_dir" in reader.paths
                 else nltk_root / "tokenizers" / "punkt_tab")
    return SimpleNamespace(**ctx, attempt_id=ctx["attempt"], new_revision=reader.record.get("new_revision", False),
                           source_sha=source_sha, student_python=pathlib.Path(sys.executable).resolve(),
                           teacher_python=python, private_root=root / "r0_private",
                           punkt_archive=_r0_runtime._role(reader, "punkt_archive", "punkt_tab.zip"),
                           punkt_dir=punkt_dir, f0a_path=reader.resolved["f0a"],
                           tok_dir=root / reader.paths["tok_dir"] if "tok_dir" in reader.paths else None,
                           train_path=root / reader.paths["train_path"] if "train_path" in reader.paths else None,
                           ledger_path=reader.resolved["cal1_open"], calib_path=reader.resolved["calib"],
                           cal_work_path=_r0_runtime._role(reader, "cal1_work", "cal1_work.jsonl"),
                           main_work_path=_r0_runtime._role(reader, "main_work", "main_work.jsonl"),
                           f0b_path=reader.resolved["f0b"], teacher_start_path=root / "teacher_start.json",
                           cert_path=_r0_runtime._role(reader, "engine_cert", "engine_cert.json"),
                           receipt_paths={p: root / f"teacher_{p}_receipt.json" for p in ("calib", "main")},
                           w1_failure_path=root / "w1_failure_record.json")


def _opened(ctx, reader):
    return reader.opened or _r0_runtime._is_open(ctx, False)


def _assemble_main_units(ctx, teacher, f1_raw):
    reader = sftplan._AttemptReader(ctx.run_dir)
    args = SimpleNamespace(
        run_dir=ctx.run_dir, registry_sha256=ctx.registry_sha256, source_sha=ctx.source_sha,
        attempt=ctx.attempt_id, rev=ctx.rev, f0a_sha=teacher.w1.f0a_sha, f0b_sha=teacher.f0b_sha,
        phase="main", f1_path=reader.resolved["f1"], f1_sha256=_sha(f1_raw))
    payload = _r0_runtime._load_teacher_inputs(args)
    return payload.scope_source | {"attempt_id": ctx.attempt_id, "rev": ctx.rev,
                                   "expected_resolved": payload.registry["expected_resolved"]}


def _stored_main(ctx):
    reader = sftplan._AttemptReader(ctx["run_dir"])
    current = _runtime_context(ctx, reader)
    f0b_raw, f1_raw = reader.read("f0b"), reader.read("f1")
    teacher = SimpleNamespace(
        w1=SimpleNamespace(f0a_sha=_sha(reader.read("f0a"))),
        f0b_sha=_sha(f0b_raw), f0b_raw=f0b_raw)
    units = _assemble_main_units(current, teacher, f1_raw)
    teacher.registry = {"expected_resolved": units["expected_resolved"]}
    inputs = SimpleNamespace(f1_sha256=_sha(f1_raw), log_path=units["log_path"])
    path = current.receipt_paths["main"]
    recovered = _r0_runtime._read_existing_receipt(path, "main", current, inputs, teacher)
    if recovered is None:
        _bad("CALIB_INVALID")
    original, _ = recovered
    return _load_main_receipt(units, path, _sha(original))


def _stage_a_approval(record_ref, root):
    from cmsi import prereg_bind

    return prereg_bind._verify_approval(record_ref, root)


def _m0_hardware(ctx):
    from cmsi import m0ops

    return m0ops.r0_adapter(ctx)


def _teacher(ctx, ad):
    root = ctx["run_dir"]
    reader = ad.attempt_reader(root)
    args = _runtime_context(ctx, reader)
    prepared = ad.prepare_runtime(args)
    opened = _opened(args, reader)
    b = ad.verify_w1(args, opened=opened)
    if not isinstance(b, _r0_runtime._W1Evidence):
        return _finish(ctx, b.reason, _w1_failure(args, prepared, b))
    if ctx["registry_sha256"] is None:
        _bad("R0_REGISTRY_INVALID")
    tables = ad.local_tables(b)
    specs = tables["cal"]
    positive = {(row["key"], row["k"], row["spec_hash"]) for rows in tables.values()
                for row in rows if row["k"] > 0}
    if not positive <= b.local_passes:
        _bad("CALIB_INVALID")
    _record_attempt(root, remote_w1_sha=b.remote_sha)
    if _traces(root, reader):
        phase, context, raw = ad.chain_snapshot(root, through_f1=True)
        return _recover(ctx, ad, context, raw)
    phase, context, raw = ad.chain_snapshot(root)
    teacher = None
    if phase in ("F0a", "W1", "F0b", "calib"):
        if args.teacher_python is None:
            _bad("R0_REGISTRY_INVALID: teacher_python")
        teacher = ad.prepare_teacher(args, b, opened=opened)
        _record_attempt(root, shas={"f0b": teacher.f0b_sha})
        if phase != "calib":
            phase, context, raw = ad.chain_snapshot(root)
    if phase == "calib":
        ho = ad.run_teacher_child(args, teacher, phase="calib", inputs=SimpleNamespace(boot=prepared))
        _check_handoff(ctx, ho, "calib")
        ledger = _read(args.ledger_path)
        parts = dict(r=b.rev, cal1_open=_strict_json(ledger), f0a_raw=b.f0a_raw, f0b_raw=teacher.f0b_raw,
                     local_pass_raw=b.local_pass_raw, manifest=b.manifest, cal1_specs=specs, rows=ho.rows,
                     engine_sha256=ho.engine_sha256, engine_resolved_sha256=ho.engine_resolved_sha256,
                     cert_resolved_sha256=ho.cert_resolved_sha256)
        try:
            calib.write_calib(args.calib_path, **parts)
        except SystemExit as error:
            if getattr(error, "evidence", None) is None:
                error.evidence = _parent_evidence(ctx, "calib", vars(ho))
            raise
        _record_attempt(root, shas={"cal1_open": _sha(ledger), "calib": _sha(_read(args.calib_path))},
                        resolved_engine_sha=ho.engine_resolved_sha256)
        phase, context, raw = ad.chain_snapshot(root)
    if phase in ("calib", "stop", "F1"):
        f1_raw = _publish_f1(ctx, ad, context, phase)
        phase, context, raw = ad.chain_snapshot(root)
    else:
        f1_raw = raw["f1"]
    if teacher is None:
        if args.teacher_python is None:
            _bad("R0_REGISTRY_INVALID: teacher_python")
        teacher = ad.prepare_teacher(args, b, opened=opened)
        _record_attempt(root, shas={"f0b": teacher.f0b_sha})
    f1 = _strict_json(f1_raw)
    ho = ad.run_teacher_child(args, teacher, phase="main", inputs=SimpleNamespace(
        boot=prepared, f1_sha256=_sha(f1_raw), f1_path=reader.resolved["f1"], log_path=args.main_work_path))
    _check_handoff(ctx, ho, "main", f1_raw)
    units = ad.main_units(args, teacher, f1_raw)
    stored = _load_main_receipt(units, ho.receipt_path, ho.receipt_sha256)
    return _main_to_f2(ctx, ad, context, f1, f1_raw, stored["rows"], stored["handoff"])


def _check_handoff(ctx, ho, phase, f1_raw=None):
    if (ho.completion_eligible is False and type(ho.rc) is int and ho.rc != 0
            and getattr(ho, "primary_code", None) is None):
        raise SystemExit(1)
    if (ho.completion_eligible and type(ho.rc) is int and ho.rc != 0 and
            getattr(ho, "primary_code", None) is not None):
        error = SystemExit(ho.primary_code)
        error.evidence = {**_parent_evidence(ctx, phase, vars(ho)), "origin": "child", "child_rc": ho.rc}
        raise error
    ok = (_receipt_success(ho) and ho.phase == phase and ho.attempt_id == ctx["attempt"]
          and ho.rev == ctx["rev"] and type(getattr(ho, "rows", None)) is list
          and getattr(ho, "close_result", None) is not None and hasattr(ho, "abort_result"))
    if ok and phase == "calib":
        ok = all(type(getattr(ho, key, None)) is str and HEX.match(getattr(ho, key))
                 for key in ("engine_sha256", "engine_resolved_sha256", "cert_resolved_sha256"))
    if ok and phase == "main":
        ok = (ho.f1_sha256 == _sha(f1_raw) and getattr(ho, "finalization", None) in ("target_met", "exhausted")
              and getattr(ho, "rows_sha256", None) == _sha(_jb(ho.rows)))
    if not ok:
        _parent_fail(ctx, "CALIB_INVALID", phase, vars(ho))


def _publish_f1(ctx, ad, context, phase):
    root = ctx["run_dir"]
    reader = ad.attempt_reader(root)
    paths = reader.paths
    calib_raw = _read(reader.resolved["calib"])
    rec = _strict_json(calib_raw)
    try:
        t = _verdict(rec)
    except SystemExit as e:
        if e.code in ("DG1_STOP", "TG_STOP"):
            e.evidence = {"attempt_id": ctx["attempt"], "rev": ctx["rev"]}
        raise
    if phase == "F1" and _approved(root):
        _bad("CALIB_INVALID")
    n_k = rec["n_200"] if t == 200 else rec["n_150"]
    plan = ad.make_plan(context, n_k, t)
    tsv = ad.plan_bytes(plan)
    f1 = {"calib": {"path": paths["calib"], "sha256": _sha(calib_raw)}, "sft_plan": {"path": paths["sft_plan"], "sha256": _sha(tsv)},
          "n_k": n_k, "t": t}
    f1_raw = _jb(f1)
    for role, data in (("sft_plan", tsv), ("f1", f1_raw)):
        path = reader.resolved[role]
        if path.exists() and _read(path) != data:
            _bad("CALIB_INVALID")
    _publish_same(reader.resolved["sft_plan"], tsv)
    _publish_same(reader.resolved["f1"], f1_raw)
    ad.register_f1(root, {"sft_plan": _sha(tsv), "f1": _sha(f1_raw)})
    if ad.chain_snapshot(root)[0] != "main":
        _bad("CALIB_INVALID")
    return f1_raw


def _approved(root):
    try:
        return bool(_strict_json(_read(root / "run.json")).get("approved_rounds"))
    except (OSError, ValueError):
        return True


def _publish_same(path, data):
    if path.exists():
        if _read(path) != data:
            _bad("CALIB_INVALID")
        return
    _write_atomic(path, data)


def _main_to_f2(ctx, ad, context, f1, f1_raw, results, ho):
    root = ctx["run_dir"]
    reader = ad.attempt_reader(root)
    plan = ([dict(row) for row in context.plan] if hasattr(context, "plan")
            else ad.make_plan(context, f1["n_k"], _strict_json(_read(reader.resolved["calib"]))["t"]))
    try:
        used = ad.select_used(plan, results)
    except SystemExit as e:
        if e.code in ("SFT_TARGET_SHORT", "DONOR_EMPTY"):
            e.evidence = _parent_evidence(ctx, "main", ho)
        raise
    art = ad.selection_artifacts(used)
    anchor = {"attempt_id": ctx["attempt"], "rev": ctx["rev"], "f1_sha256": _sha(f1_raw),
              "selection_sha256": _sha(art["selected_rows.json"])}
    grpo = ad.grpo_rows(context, [r["canon"] for r in used])
    files = _bundle_bytes(ad, reader.paths, f1_raw, art, grpo, used)
    start = _start_pair(root)
    _pin_anchor(root, anchor)
    _publish_bundle(ctx, ad, reader, files)
    return _register_and_done(ctx, ad, start)


def _pin_anchor(root, anchor):
    rec = _run_json(root)
    if "completion" in rec:
        got = {k: rec["completion"].get(k) for k in anchor}
        if got != anchor:
            _bad("CALIB_INVALID")
        return
    _update_run(root, lambda r: r.__setitem__("completion", dict(anchor)))


def _bundle_bytes(ad, paths, f1_raw, art, grpo, used):
    if any(type(r["k"]) is not int or not 0 <= r["k"] <= 5 for r in used) or \
            any(type(r["k_grpo"]) is not int or not 1 <= r["k_grpo"] <= 5 for r in grpo):
        _bad("CALIB_INVALID")
    files = {"selection": art["selected_rows.json"], "teacher_bank": art["teacher_bank.jsonl"],
             "used_keys": art["used_keys_v3.json"], "grpo_rows": ad.grpo_bytes(grpo)}
    counts = {str(k): 0 for k in range(1, 6)}
    for r in grpo:
        counts[str(r["k_grpo"])] += 1
    f2 = {role: {"path": paths[role], "sha256": _sha(data)} for role, data in files.items()}
    f2.update(f1={"path": paths["f1"], "sha256": _sha(f1_raw)}, k_counts=counts)
    files["f2"] = _jb(f2)
    return files


def _publish_bundle(ctx, ad, reader, files):
    for role, data in files.items():
        path = reader.resolved[role]
        if path.exists() and _read(path) != data:
            _bad("CALIB_INVALID")
    for role in F2_ROLES:
        path = reader.resolved[role]
        if not path.exists():
            _write_atomic(path, files[role])
    ad.register_f2(ctx["run_dir"], {role: _sha(files[role]) for role in F2_ROLES})
    f2_path = reader.resolved["f2"]
    if not f2_path.exists():
        _write_atomic(f2_path, files["f2"])
    if _read(f2_path) != files["f2"]:
        _bad("CALIB_INVALID")


def _start_pair(root):
    try:
        rec = _strict_json(_read(root / "teacher_start.json"))
    except (OSError, ValueError):
        _bad("CALIB_INVALID")
    if not isinstance(rec, dict) or not _time_ok(rec.get("boot_time_utc")) or not _time_ok(rec.get("teacher_started_utc")):
        _bad("CALIB_INVALID")
    return rec["boot_time_utc"], rec["teacher_started_utc"]


def _done_body(ctx, start, f2_sha):
    return _jb({"exit_code": 0, "boot_time_utc": start[0], "teacher_started_utc": start[1], "attempt_id": ctx["attempt"],
                "rev": ctx["rev"], "f2_sha256": f2_sha})


def _register_and_done(ctx, ad, start):
    root = ctx["run_dir"]
    f2_sha = _sha(_read(ad.attempt_reader(root).resolved["f2"]))
    body = _done_body(ctx, start, f2_sha)
    done = root / "teacher_done.json"
    if done.exists() and _read(done) != body:
        _bad("CALIB_INVALID")
    rec = _run_json(root)
    comp = rec["completion"]
    if "f2_sha256" not in comp:
        _update_run(root, lambda r: r["completion"].__setitem__("f2_sha256", f2_sha))
    elif comp["f2_sha256"] != f2_sha:
        _bad("CALIB_INVALID")
    if ad.chain_snapshot(root)[0] != "done":
        _bad("CALIB_INVALID")
    _publish_same(done, body)
    return 0


def _recover(ctx, ad, context, raw):
    root = ctx["run_dir"]
    reader = ad.attempt_reader(root)
    rec = _run_json(root)
    comp = rec.get("completion")
    f1_raw = raw["f1"]
    f2p = reader.resolved["f2"]
    if comp is None or not isinstance(comp, dict):
        _bad("CALIB_INVALID")
    keys = {"attempt_id", "rev", "f1_sha256", "selection_sha256"}
    if not (keys <= set(comp) <= keys | {"f2_sha256"}):
        _bad("CALIB_INVALID")
    if comp["attempt_id"] != ctx["attempt"] or comp["rev"] != ctx["rev"] or comp["f1_sha256"] != _sha(f1_raw):
        _bad("CALIB_INVALID")
    hexes = ["f1_sha256", "selection_sha256"] + (["f2_sha256"] if "f2_sha256" in comp else [])
    if any(type(comp[k]) is not str or not HEX.match(comp[k]) for k in hexes):
        _bad("CALIB_INVALID")
    if not f2p.exists() and "f2_sha256" in comp:
        _bad("CALIB_INVALID")
    f1 = _strict_json(f1_raw)
    if f2p.exists():
        f2raw = _read(f2p)
        f2 = _strict_json(f2raw)
        if f2["selection"]["sha256"] != comp["selection_sha256"] or f2["f1"]["sha256"] != comp["f1_sha256"]:
            _bad("CALIB_INVALID")
        subs = {"f1": f1_raw, "f2": f2raw}
        subs.update(_read_f2_children(reader, f2))
        ad.verify_f2_snapshot(context, subs, comp)
    stored = ad.load_stored_main(ctx)
    ho = stored["handoff"] if isinstance(stored, dict) else None
    if not (isinstance(ho, dict) and ho.get("attempt_id") == ctx["attempt"] and ho.get("rev") == ctx["rev"]
            and type(ho.get("rc")) is int and ho["rc"] == 0 and ho.get("f1_sha256") == comp["f1_sha256"]
            and ho.get("finalization") in ("target_met", "exhausted") and ho.get("close_result") is not None):
        _bad("CALIB_INVALID")
    if ho.get("rows_sha256") != _sha(_jb(stored["rows"])):
        _bad("CALIB_INVALID")
    start = _start_pair(root)
    done = root / "teacher_done.json"
    if done.exists():
        f2_expected = comp.get("f2_sha256") or (_sha(_read(f2p)) if f2p.exists() else None)
        if f2_expected is None or _read(done) != _done_body(ctx, start, f2_expected):
            _bad("CALIB_INVALID")
    plan = ([dict(row) for row in context.plan] if hasattr(context, "plan")
            else ad.make_plan(context, f1["n_k"], _strict_json(_read(reader.resolved["calib"]))["t"]))
    used = ad.select_used(plan, stored["rows"])
    art = ad.selection_artifacts(used)
    if _sha(art["selected_rows.json"]) != comp["selection_sha256"]:
        _bad("CALIB_INVALID")
    grpo = ad.grpo_rows(context, [r["canon"] for r in used])
    files = _bundle_bytes(ad, reader.paths, f1_raw, art, grpo, used)
    _publish_bundle(ctx, ad, reader, files)
    return _register_and_done(ctx, ad, start)


# ------------------------------------------------------------------ barrier / handoff
def _status(root):
    return _strict_json(_read(root / "launch_status.json"))


def _registry(ctx):
    ad = _adapters()
    root = ctx["drive_root"]
    approved = _approved_r0(root, ad.approval(ctx["stage_a_ref"], root))
    reader = ad.attempt_reader(ctx["run_dir"])
    if approved["reg"]["max_prompt"] != reader.record_at("f0a")["max_prompt"]:
        _bad("CALIB_INVALID")
    plan = approved["launch_plan"]
    if pathlib.Path(plan["run_dir"]) != ctx["run_dir"]:
        raise ValueError("plan run_dir")
    group, = [group for group in plan["groups"] if group["name"] == "r0"]
    proc, = [proc for proc in group["procs"] if proc["arm"] == "teacher"]
    for name in ("argv", "resume_argv"):
        argv = proc[name]
        if argv[1:3] != ["-m", "cmsi.r0"]:
            raise ValueError("argv")
        parsed = _parse(argv[3:])
        if parsed["command"] != "teacher" or any(
            parsed[key] != ctx[key] for key in ("run_dir", "drive_root", "rev", "attempt", "registry_sha256")
        ):
            raise ValueError("argv")
    return approved


def _teacher_evidence(ctx, ad, reads=None):
    root = ctx["run_dir"]
    done_raw = _read(root / "teacher_done.json")
    rec = _strict_json(done_raw)
    ls = _status(root)
    st = ls["r0"]["teacher"]
    if not isinstance(rec, dict) or type(rec.get("exit_code")) is not int or type(st.get("exit")) is not int \
            or st["exit"] != rec["exit_code"] or rec.get("attempt_id") != ctx["attempt"] \
            or rec.get("rev") != ctx["rev"] or not _time_ok(rec.get("boot_time_utc")):
        raise ValueError("done")
    if rec["exit_code"] == 0:
        f2raw = _read(ad.attempt_reader(root).resolved["f2"])
        if ls.get("done") != ["r0"] or ls.get("stopped") is not None or not _time_ok(rec.get("teacher_started_utc")):
            raise ValueError("launcher")
        if rec.get("f2_sha256") != _sha(f2raw) or st.get("stop_code") is not None or set(rec) & {"reason", "failure_evidence_sha256"}:
            raise ValueError("f2")
        comp = _run_json(root).get("completion", {})
        if comp.get("f2_sha256") != _sha(f2raw) or ad.chain_snapshot(root)[0] != "done":
            raise ValueError("chain")
    else:
        reason = rec.get("reason")
        ex = _strict_json(_read(root / "teacher" / "exit.json"))
        if ls.get("stopped") != {"group": "r0", "failed": ["teacher"]} or "r0" in ls.get("done", []):
            raise ValueError("launcher")
        if reason not in RB1 or st.get("stop_code") != reason or ex != {"code": reason} or "f2_sha256" in rec:
            raise ValueError("reason")
        if rec.get("teacher_started_utc") is None and reason not in PRESTART:
            raise ValueError("start")
        if rec.get("teacher_started_utc") is not None and not _time_ok(rec["teacher_started_utc"]):
            raise ValueError("start")
        if type(rec.get("failure_evidence_sha256")) is not str or not HEX.match(rec["failure_evidence_sha256"]):
            raise ValueError("evidence")
        sha = _recheck_evidence(root, reason, ctx)
        if sha != rec["failure_evidence_sha256"]:
            raise ValueError("evidence sha")
    return done_raw, rec


def _recheck_evidence(root, reason, ctx):
    if reason in PRESTART:
        raw = _read(root / "w1_failure_record.json")
        rec = _strict_json(raw)
        f0a = sftplan._AttemptReader(root).read("f0a")
        if rec.get("rev") != ctx["rev"] or rec.get("code") != reason or rec.get("scope") != "confirm" \
                or rec.get("f0a_sha") != _sha(f0a):
            return None
        return _sha(raw)
    if reason in ("DG1_STOP", "TG_STOP"):
        raw = _read(sftplan._AttemptReader(root).resolved["calib"])
        try:
            _verdict(_strict_json(raw))
        except SystemExit as e:
            return _sha(raw) if e.code == reason else None
        return None
    raw = _read(root / "teacher_failure.json")
    rec = _strict_json(raw)
    if rec.get("attempt_id") != ctx["attempt"] or rec.get("rev") != ctx["rev"] or rec.get("code") != reason:
        return None
    return _sha(raw)


def _measure_ok(ctx, root, done_raw):
    rec = _run_json(root).get("r0_measurement")
    if not isinstance(rec, dict) or rec.get("attempt_id") != ctx["attempt"] or rec.get("rev") != ctx["rev"]:
        return None
    cur = {"teacher_done_sha256": _sha(done_raw), "barrier_sha256": _sha(_read(root / "r0_barrier.json")),
           "m0_decision_sha256": _sha(_read(root / "m0_decision.json"))}
    return rec if all(rec.get(k) == v for k, v in cur.items()) else False


def _publish_exit_token(root, token):
    try:
        _write_atomic(root / "barrier" / "exit.json", _jb({"code": token}))
    except OSError as werr:
        raise SystemExit(token) from werr


def _barrier_cmd(ctx):
    ad = _adapters()
    root = ctx["run_dir"]
    try:
        reg = _registry(ctx)
        done_raw, rec = _teacher_evidence(ctx, ad)
        existing = _run_json(root).get("r0_measurement")
    except (OSError, ValueError, KeyError, SystemExit):
        return 1
    if existing is not None:
        try:
            return 0 if _measure_ok(ctx, root, done_raw) else 1
        except OSError:
            return 1
    try:
        boot_raw = _read(ctx["drive_root"] / "logs" / "runtime_boot.txt")
        boot_p = _strict_json(boot_raw)
    except (OSError, ValueError):
        return 1
    try:
        res = ad.barrier(boot_p, root / "teacher_done.json", None, None, 120)
    except SystemExit as e:
        if _token(e.code) == "BOOT_AFTER_TEACHER":
            _publish_exit_token(root, "BOOT_AFTER_TEACHER")
        return 1
    try:
        bar_raw = _read(root / "r0_barrier.json")
        pub = _strict_json(bar_raw)
    except (OSError, ValueError):
        return 1
    t = res.get("teacher", {}) if isinstance(res, dict) else {}
    if not (res.get("m0_allowed") is True and t.get("done_sha256") == _sha(done_raw) and t.get("exit_code") == rec["exit_code"]
            and t.get("reason") == rec.get("reason") and t.get("f2_sha256") == rec.get("f2_sha256")
            and res.get("r1_teacher_ok") is (rec["exit_code"] == 0) and pub == res):
        return 1
    if res["r1_teacher_ok"] is False:
        g1 = {"attempt_id": ctx["attempt"], "rev": ctx["rev"], "reason": rec["reason"], "exit_code": rec["exit_code"],
              "done_sha256": _sha(done_raw), "measurement_only": True}
        _write_atomic(root / "g1_report.json", _jb(g1))
        _write_atomic(root / "g1_report.txt", ("%s %s %s exit=%s done=%s measurement_only\n" % (
            ctx["attempt"], ctx["rev"], rec["reason"], rec["exit_code"], _sha(done_raw))).encode("utf-8"))
    try:
        ops, cuda_probe, startup = ad.external_m0(ctx)
        runtime = {key: boot_p[key] for key in ("runtime_id", "device_id", "revision", "cuda_total", "device_total")}
        registration = {**startup, "m0_measurement": reg["m0_measurement"]}
        work = reg["reg"]
        m0_raw = _measure_current(ops=ops, rb1=res, run_dir=root, runtime=runtime, registration=registration,
                                  reg=work, boot_baseline=boot_p, done_raw=done_raw, rb1_raw=bar_raw,
                                  cuda_probe=cuda_probe)
    except SystemExit as e:
        if _token(e.code) in M0_TOKENS:
            _publish_exit_token(root, _token(e.code))
        return 1
    except (OSError, ValueError, KeyError):
        return 1
    _update_run(root, lambda r: r.__setitem__("r0_measurement", {
        "attempt_id": ctx["attempt"], "rev": ctx["rev"], "teacher_done_sha256": _sha(done_raw),
        "barrier_sha256": _sha(bar_raw), "m0_decision_sha256": _sha(m0_raw)}))
    return 0


def _handoff_cmd(ctx):
    ad = _adapters()
    root = ctx["run_dir"]
    try:
        _registry(ctx)
        done_raw, rec = _teacher_evidence(ctx, ad)
        run = _run_json(root).get("r0_measurement")
        bar_raw, m0_raw = _read(root / "r0_barrier.json"), _read(root / "m0_decision.json")
        if not isinstance(run, dict) or run.get("attempt_id") != ctx["attempt"] or run.get("rev") != ctx["rev"] \
                or run.get("teacher_done_sha256") != _sha(done_raw) or run.get("barrier_sha256") != _sha(bar_raw) \
                or run.get("m0_decision_sha256") != _sha(m0_raw) or rec["exit_code"] != 0:
            return 1
        bar, dec = _strict_json(bar_raw), _strict_json(m0_raw)
        if bar.get("m0_allowed") is not True or bar.get("r1_teacher_ok") is not True \
                or bar["teacher"].get("done_sha256") != _sha(done_raw) or bar["teacher"].get("f2_sha256") != rec.get("f2_sha256") \
                or dec.get("rule_version") != ad.RULE_VERSION or dec.get("evalpeak") != "pass":
            return 1
        out = _jb({k: run[k] for k in ("teacher_done_sha256", "barrier_sha256", "m0_decision_sha256")})
        path = root / "r0_r1_handoff.json"
        if path.exists():
            return 0 if _read(path) == out else 1
        _write_atomic(path, out)
    except (OSError, ValueError, KeyError, TypeError, SystemExit):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
