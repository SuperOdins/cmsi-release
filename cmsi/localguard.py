"""Guard against reading evaluation questions outside their phase."""
import atexit
import base64
from contextlib import suppress
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
from queue import Empty, Queue
import site
import subprocess
import sys
import tempfile
import threading
import time
from uuid import uuid4

if __name__ != "_wg11_bootstrap":
    from cmsi.rules import ARMS, BANK_PRODUCER


_OR2 = {"official_repro", "aux", "polpo_cond"}
_LOCAL = {"sft", "student_bank", "grpo", "d7", "dev_select"}
_CONFIRM = {"w1_confirm", "confirm"}
_DENIED_OPEN = "CONFIRM_PATH_OPENED"
_HOOK_ERROR = "AUDIT_HOOK_ERROR"
_UNFINISHED = "CHILD_UNFINISHED"
_INVALID = "LOCAL_EVIDENCE_INVALID"
_BOOT = "startup.py"
_BINDING = "attempt.json"
_SNAPSHOT = "paths.json"
_LDCONFIG = "ldconfig.txt"
_READY_EVENT = "cmsi.localguard.ready"
_PROCESS_EVENTS = {
    "subprocess.Popen", "_winapi.CreateProcess", "_posixsubprocess.fork_exec",
    "os.exec", "os.fork", "os.forkpty", "os.posix_spawn", "os.spawn",
    "os.startfile", "os.startfile/2", "os.system",
}
_CONTROL_ENV = {"CMSI_ATTEMPT_ID", "CMSI_BOOTSTRAP", "CMSI_CONFIRM_LIST", "CMSI_EVIDENCE",
                "CMSI_AUDIT_ROLE", "CMSI_LAUNCH_ID", "CMSI_BOOT_BINDING"}


def _guard_or2_precheck(arm, protocol, phase, items) -> None:
    if phase in _CONFIRM:
        raise SystemExit("CONFIRM_LOCAL")

    manifest, keys = items["manifest"], list(items["keys"])
    if any(manifest.split.get(key.removesuffix("-k0")) == "confirm" for key in keys):
        raise SystemExit("CONFIRM_KEY")
    if phase in _OR2:
        if protocol != "mathif_raw":
            raise SystemExit("PROTOCOL_NOT_ALLOWED")
        if arm != "base":
            raise SystemExit("OR2_ARM_NOT_ALLOWED")


def guard_local(arm, protocol, phase, items) -> None:
    """Check the full request before callers look up work rows."""
    _guard_or2_precheck(arm, protocol, phase, items)
    manifest, keys = items["manifest"], list(items["keys"])
    if phase in _OR2:
        table = items.get("mathif_tab")
        if table is None:
            raise SystemExit("MIF_SOURCE_STALE")
        if any(key.endswith("-k0") or key not in table for key in keys):
            raise SystemExit("MIF_ITEM_UNKNOWN")
        if any(key not in manifest.split and not key.startswith("mathif-") for key in keys):
            raise SystemExit("GUARD_SPLIT")
        manifest.guard(keys, "mathif")
        return

    if phase not in _LOCAL:
        raise SystemExit("GUARD_PHASE")
    if protocol != "self":
        raise SystemExit("PROTOCOL_NOT_ALLOWED")
    if phase == "student_bank":
        if arm != BANK_PRODUCER:
            raise SystemExit("BANK_ARM_NOT_ALLOWED")
    elif arm not in ARMS:
        raise SystemExit("LOCAL_ARM_NOT_ALLOWED")
    manifest.guard(keys, phase)


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _atomic(path, data):
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        try:
            stream_context = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream_context as stream:
            if stream.write(data) != len(data):
                raise OSError("short write")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        with suppress(OSError):
            Path(name).unlink(missing_ok=True)


def _write(path, value):
    _atomic(path, _json_bytes(value))


def _read(path):
    return json.loads(path.read_bytes())


def _dict_or_none(path):
    try:
        value = _read(path)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _failure(root, stage, error, code=None):
    with suppress(OSError):
        _write(root / "pre-failure.json", {"stage": stage, "error": type(error).__name__})
    if code is not None:
        raise SystemExit(code) from None


def _load_inputs(root):
    from cmsi import manifest
    from tools import fix_samples

    local = Path(os.environ.get("CMSI_LOCAL") or fix_samples.ROOT / ".local").absolute()
    drive = Path(os.environ.get("CMSI_DRIVE") or local / "drive").absolute()
    prestart = Path(os.environ.get("CMSI_PRESTART") or fix_samples.ROOT_DEFAULT["PRESTART"])
    try:
        registry = fix_samples.load_registry(prestart / "confirm_paths.txt", local, drive)
    except OSError as error:
        _failure(root, "registry-read", error, "SOURCE_STALE")
    except (UnicodeError, SystemExit) as error:
        _failure(root, "registry-format", error, "CONFIRM_PATHS_INVALID")
    if registry["sha256"] != fix_samples.CONFIRM_PATHS_SHA:
        _failure(root, "registry-pin", ValueError(), "SOURCE_STALE")

    try:
        checked = manifest.load(drive)
    except (OSError, ValueError) as error:
        _failure(root, "manifest", error, "MANIFEST_STALE")
    except SystemExit as error:
        _failure(root, "manifest", error)
        raise
    return registry, checked


def _selftest(root, manifest):
    key = next((key for key, split in manifest.split.items() if split == "confirm"), None)
    probes = (("grpo", "CONFIRM_KEY", "confirm_key_rejected"),
              ("w1_confirm", "CONFIRM_LOCAL", "w1_confirm_rejected"),
              ("confirm", "CONFIRM_LOCAL", "confirm_phase_rejected"))
    if key is None:
        _failure(root, "selftest", ValueError(), "SELFTEST_FAILED")
    result = {}
    for phase, expected, field in probes:
        try:
            guard_local(arm="lora", protocol="self", phase=phase,
                        items={"manifest": manifest, "keys": [key]})
        except SystemExit as error:
            if error.code == expected:
                result[field] = True
                continue
        _failure(root, "selftest", ValueError(), "SELFTEST_FAILED")
    return result


def _boot_env(root, binding):
    return {"CMSI_ATTEMPT_ID": binding["attempt_id"],
            "CMSI_BOOTSTRAP": str(root / "boot" / _BOOT),
            "CMSI_CONFIRM_LIST": str(root / "boot" / _SNAPSHOT),
            "CMSI_EVIDENCE": str(root / "children"),
            "CMSI_BOOT_BINDING": _json_bytes(binding).decode("ascii").strip()}


def evidence_pre(path) -> dict:
    """Reserve a fresh attempt and atomically publish PREPARED last."""
    path = Path(path)
    root = path.parent
    if not path.is_absolute():
        raise SystemExit(_INVALID)
    try:
        root.mkdir()
    except OSError:
        raise SystemExit(_INVALID) from None

    registry, manifest = _load_inputs(root)
    pre = {"status": "PREPARED", "attempt_id": uuid4().hex,
           "manifest_sha256": manifest.hashes["manifest"],
           "registered": {key: registry[key] for key in ("sha256", "rows", "per_category")},
           "selftest": _selftest(root, manifest)}
    boot = root / "boot"
    try:
        boot.mkdir()
        (root / "children").mkdir()
        source = Path(__file__).read_bytes()
        snapshot = _json_bytes(registry["paths"])
        binding = {"attempt_id": pre["attempt_id"], "pre_sha256": _sha(_json_bytes(pre)),
                   "manifest_sha256": pre["manifest_sha256"], "registered_sha256": registry["sha256"],
                   "bootstrap_sha256": _sha(source), "snapshot_sha256": _sha(snapshot)}
        _atomic(boot / _BOOT, source)
        _atomic(boot / _SNAPSHOT, snapshot)
        if os.path.exists("/sbin/ldconfig"):
            # Audited processes start no process; ctypes.util.find_library reads this supervisor snapshot.
            _atomic(boot / _LDCONFIG, subprocess.run(
                ["/sbin/ldconfig", "-p"], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                stdout=subprocess.PIPE, env={"LC_ALL": "C", "LANG": "C"}, check=True).stdout)
        _write(boot / _BINDING, binding)
    except OSError as error:
        _failure(root, "bootstrap", error, _HOOK_ERROR)
    try:
        _write(path, {"pre": pre})
    except OSError as error:
        _failure(root, "publish-pre", error)
        raise
    env = dict(os.environ)
    env.update(_boot_env(root, binding))
    return {"pre": pre, "env": env}


def _read_pre(path):
    try:
        pre = _read(path)["pre"]
        binding = _read(path.parent / "boot" / _BINDING)
        if (pre["status"] == "PREPARED" and pre["attempt_id"] == binding["attempt_id"]
                and pre["manifest_sha256"] == binding["manifest_sha256"]
                and pre["registered"]["sha256"] == binding["registered_sha256"]
                and _sha(_json_bytes(pre)) == binding["pre_sha256"]):
            return pre, binding
    except (OSError, ValueError, TypeError, KeyError):
        pass
    raise SystemExit(_INVALID)


def _matches(record, identity):
    return record is not None and all(record.get(key) == value for key, value in identity.items())


def _counters(record):
    return (all(type(record.get(key)) is int and record[key] >= 0
                for key in ("hits", "errors", "event_count"))
            and type(record.get("lost")) is bool
            and record["event_count"] <= record["hits"] + record["errors"])


def _valid_launch_id(value):
    return isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value)


def _live_records(path, identity):
    totals = {"hits": 0, "errors": 0}
    valid = True
    size = 0
    try:
        with path.open("rb") as stream:
            for size, line in enumerate(stream, 1):
                try:
                    record = json.loads(line)
                except ValueError:
                    valid = False
                    continue
                if (not line.endswith(b"\n") or not isinstance(record, dict)
                        or not _matches(record, identity) or not _counters(record)
                        or not record["event_count"]):
                    valid = False
                    continue
                if (record["event_count"] != size or record["lost"]
                        or any(record[key] < totals[key] for key in totals)
                        or all(record[key] == totals[key] for key in totals)):
                    valid = False
                # Retain an identity-bound positive even if other frames are missing.
                totals = {key: max(total, record[key]) for key, total in totals.items()}
    except OSError:
        valid = False
    return valid, size, totals


def _process_evidence(root, process, attempt_id):
    launch_id, pid = process["launch_id"], process["pid"]
    if not _valid_launch_id(launch_id) or (pid is not None and (type(pid) is not int or pid <= 0)):
        raise ValueError("invalid process identity")
    stem = root / "children" / launch_id
    identity = {"attempt_id": attempt_id, "launch_id": launch_id, "pid": pid}
    start, end = (_dict_or_none(stem.with_suffix(suffix)) for suffix in (".start", ".json"))
    authorized = process["ready"] and process["go"]
    started = authorized and _matches(start, identity)
    verified_end = authorized and process["reaped"] and _matches(end, identity) and _counters(end)
    intact, count, totals = _live_records(stem.with_suffix(".events"), identity)
    clean = (started and verified_end and not end["lost"] and intact
             and count == end["event_count"] and all(end[key] >= total for key, total in totals.items())
             and (count > 0 or not any(end[key] for key in totals)))
    finished = clean and not process.get("incomplete", False)
    # A bound end snapshot can prove a positive even if the live transport failed.
    # Zero requires both channels to agree with the launch ledger.
    observed = {key: max(total, end[key] if verified_end else 0) or (0 if clean else None)
                for key, total in totals.items()}
    return started, finished, observed


def _aggregate(groups, key):
    def count(records):
        values = [row[key] for row in records]
        positives = sum(v for v in values if v is not None)
        return positives or (None if None in values else 0)

    return {"parent": count(groups[0]), "children": count(groups[1]),
            "total": count(groups[0] + groups[1])}


def evidence_post(path) -> dict:
    """Validate all receipts and publish the result or an ordered diagnosis."""
    path = Path(path)
    root = path.parent
    pre, _ = _read_pre(path)
    attempt_id = pre["attempt_id"]
    ledger = _dict_or_none(root / "launch-ledger.json") or {}
    processes = ledger.get("processes", []) if ledger.get("attempt_id") == attempt_id else []
    if not isinstance(processes, list) or any(not isinstance(p, dict) for p in processes):
        processes = []
    launch = _dict_or_none(root / "launch.json")
    work = _dict_or_none(root / "work.json")
    parents = [p for p in processes if p.get("role") == "parent"]
    parent = parents[0] if len(parents) == 1 else {}
    identity = {"attempt_id": attempt_id, "pid": parent.get("pid")}
    launch_ids = [p.get("launch_id") for p in processes]
    ledger_ids = {value for value in launch_ids if _valid_launch_id(value)}
    unexpected = {p.stem for p in (root / "children").glob("*")
                  if p.suffix in {".start", ".json", ".events"}} - ledger_ids
    launch_evidence = {key: ledger.get(key) for key in ("processes", "exit_code", "reason")}
    valid_receipts = (_matches(launch, identity) and _matches(launch, launch_evidence)
                      and type(ledger.get("exit_code")) is int and _matches(work, identity)
                      and parent.get("pid") is not None and len(launch_ids) == len(ledger_ids)
                      and not unexpected)
    if valid_receipts and work.get("units_complete") is True:
        children = work.get("children")
        valid_receipts = (isinstance(children, list) and all(_valid_launch_id(child) for child in children)
                          and len(children) == len(ledger_ids) - 1
                          and set(children) == ledger_ids - {parent["launch_id"]})
    observed = ([], [])
    started = finished = 0
    for process in processes:
        try:
            did_start, did_finish, counts = _process_evidence(root, process, attempt_id)
        except (KeyError, TypeError, ValueError):
            did_start = did_finish = False
            counts = {"hits": None, "errors": None}
        is_parent = process.get("role") == "parent"
        started += int(did_start)
        finished += int(did_finish and (not is_parent or valid_receipts))
        observed[0 if is_parent else 1].append(counts)
    if not processes:
        observed[0].append({"hits": None, "errors": None})
    missing = max(len(processes) - finished, int(not valid_receipts))
    hits, errors = (_aggregate(observed, key) for key in ("hits", "errors"))
    code, reason = ledger.get("exit_code"), ledger.get("reason")
    work = work or {}
    complete, unit_reason = work.get("units_complete"), work.get("units_reason")
    failure = None
    if hits["total"]:
        failure = _DENIED_OPEN
    elif missing:
        failure = _UNFINISHED
    elif errors["total"]:
        failure = _HOOK_ERROR
    elif code:
        failure = reason if reason and reason != "OK" else code
    elif complete is not True:
        failure = unit_reason if unit_reason and unit_reason != "OK" else "UNITS_INCOMPLETE"
    post = {"status": "OK" if failure is None else failure, "confirm_opens": hits, "hook_errors": errors,
            "processes": {"started": started, "finished": finished, "unfinished": missing},
            "execution": {"exit_code": code, "reason": reason, "units_complete": complete,
                          "units_reason": unit_reason}}
    result = {"pre": pre, "post": post}
    _write(path, result)
    if failure is not None:
        raise SystemExit(failure)
    return result


# Bootstrap and work channels. The copied source is executed under -I -S -B
# before any repository imports. Only the trusted supervisor sends GO.
_BOOT_COMMAND = """
import hashlib, json, os, sys
from pathlib import Path

attempt_id = os.environ["CMSI_ATTEMPT_ID"]
launch_id = os.environ["CMSI_LAUNCH_ID"]
print(json.dumps({"kind": "start", "attempt_id": attempt_id, "launch_id": launch_id,
                  "pid": os.getpid(), "ppid": os.getppid()}), flush=True)
try:
    incoming = json.loads(sys.stdin.readline())
    if incoming != {"kind": "start-accepted"}:
        raise ValueError("START was not accepted")
    binding = json.loads(os.environ["CMSI_BOOT_BINDING"])
    boot = Path(os.environ["CMSI_BOOTSTRAP"])
    registry = Path(os.environ["CMSI_CONFIRM_LIST"])
    if not boot.is_absolute() or not registry.is_absolute():
        raise ValueError("expected absolute bootstrap paths")
    if (binding.get("attempt_id") != attempt_id or boot.name != "startup.py"
            or registry != boot.with_name("paths.json")
            or json.loads(boot.with_name("attempt.json").read_bytes()) != binding):
        raise ValueError("bootstrap binding")
    source, paths = boot.read_bytes(), registry.read_bytes()
    if (hashlib.sha256(source).hexdigest() != binding["bootstrap_sha256"]
            or hashlib.sha256(paths).hexdigest() != binding["snapshot_sha256"]):
        raise ValueError("bootstrap digest")
    scope = {"__name__": "_wg11_bootstrap", "__file__": str(boot)}
    exec(compile(source, str(boot), "exec"), scope)
    scope["_boot"](json.loads(paths), sys.stdin, sys.stdout)
except Exception:
    print(json.dumps({"kind": "fault", "reason": "AUDIT_HOOK_ERROR"}), flush=True)
    raise SystemExit(1)
"""


def _normalize(path):
    path = os.fsdecode(path)
    try:
        return os.path.normcase(os.path.realpath(path, strict=True))
    except FileNotFoundError:
        # New paths still need their existing ancestors resolved, including
        # aliases of a protected directory.
        return os.path.normcase(os.path.realpath(path))


def _deny_relative_dir_fd(deny):
    native_open = os.open
    if native_open not in os.supports_dir_fd:
        return
    import posix

    def audited_open(path, flags, mode=0o777, *, dir_fd=None):
        if dir_fd is not None:
            # The native "open" event omits dir_fd. Freeze a PathLike value
            # before checking it so the native call sees the same path.
            try:
                path = os.fspath(path)
            except (TypeError, ValueError, OSError):
                deny()
            if not os.path.isabs(path):
                deny()
        return native_open(path, flags, mode, dir_fd=dir_fd)

    os.supports_dir_fd.discard(native_open)
    os.open = posix.open = audited_open


def _install_audit(identity, stem, registry):
    directories = tuple(_normalize(path).rstrip("/\\") + os.sep
                        for path in registry if path.endswith(("/", "\\")))
    files = {_normalize(path) for path in registry if not path.endswith(("/", "\\"))}
    fd = os.open(stem.with_suffix(".events"), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o600)
    counts = {"hits": 0, "errors": 0, "event_count": 0, "lost": False}
    lock = threading.RLock()
    writing = threading.local()
    acknowledged = False

    def record(key):
        with lock:
            counts[key] += 1
            if getattr(writing, "active", False):
                return
            writing.active = True
            try:
                counts["event_count"] += 1
                event = _json_bytes({**identity, **counts})
                if os.write(fd, event) != len(event):
                    raise OSError("short audit event write")
                os.fsync(fd)
            except Exception:
                counts["lost"] = True
            finally:
                writing.active = False

    def deny_unclassified():
        record("errors")
        raise SystemExit(_HOOK_ERROR) from None

    def hook(event, args):
        nonlocal acknowledged
        if event == _READY_EVENT and args == (identity["launch_id"],):
            acknowledged = True
        if event in _PROCESS_EVENTS:
            # Only the supervisor launches children. It is outside this hook.
            deny_unclassified()
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        try:
            normalized = _normalize(args[0])
        except Exception:
            deny_unclassified()
        if normalized in files or normalized + os.sep in directories or normalized.startswith(directories):
            record("hits")
            raise SystemExit(_DENIED_OPEN)

    def finish():
        with lock:
            try:
                _write(stem.with_suffix(".json"), {**identity, **counts})
            finally:
                os.close(fd)

    try:
        sys.addaudithook(hook)
        sys.audit(_READY_EVENT, identity["launch_id"])
        if not acknowledged:
            raise RuntimeError("audit hook did not acknowledge installation")
        _deny_relative_dir_fd(deny_unclassified)
        _write(stem.with_suffix(".start"), identity)
    except BaseException:
        os.close(fd)
        raise
    atexit.register(finish)


def _send(stream, kind, **fields):
    stream.write(json.dumps({"kind": kind, **fields}) + "\n")
    stream.flush()


def _receive(stream):
    line = stream.readline()
    if not line:
        raise EOFError
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("invalid audit message")
    return value


def _pack(value):
    # Private channel between trusted processes. Values are decoded only after GO.
    return base64.b64encode(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)).decode("ascii")


def _unpack(value):
    return pickle.loads(base64.b64decode(value, validate=True))


def _entry(target):
    if target is None or isinstance(target, str):
        return target
    if "<" in target.__qualname__ or target.__module__ == "__main__":
        raise ValueError("audit targets must be importable functions")
    return (target.__module__, target.__qualname__)


def _resolve(target, work):
    if isinstance(target, str):
        return getattr(work, target)
    module, name = target
    obj = importlib.import_module(module)
    for token in name.split("."):
        obj = getattr(obj, token)
    return obj


def _module(source):
    if source is None:
        return None
    spec = importlib.util.spec_from_file_location("_wg11_work", source)
    if spec is None or spec.loader is None:
        raise ImportError("invalid audited work entry")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _exit_reason(error):
    return error.code if isinstance(error.code, str) else None


_UNSET = object()


class _AttemptClient:
    def __init__(self, incoming, outgoing, receipt_path, identity):
        self._incoming, self._outgoing = incoming, outgoing
        self._path = receipt_path
        self._work = {"attempt_id": identity["attempt_id"], "pid": identity["pid"],
                      "units_complete": False, "units_reason": None, "children": []}
        _write(self._path, self._work)

    def _request(self, kind, **fields):
        _send(self._outgoing, kind, **fields)
        message = _receive(self._incoming)
        if message.get("error") is not None:
            raise SystemExit(message["error"])
        if message.get("kind") != "answer":
            raise ValueError("expected supervisor reply")
        if message.get("children"):
            self._work["children"].extend(message["children"])
            _write(self._path, self._work)
        return message.get("value")

    def call(self, role, target, *args, timeout=None, env=None):
        """Run and recover an audited Python child such as a golden check."""
        value = self._request("call", role=role, target=_entry(target),
                              arguments=_pack(args), timeout=timeout, env=env)
        return _unpack(value)

    def pool(self, target=None, initializer=None, config=_UNSET, *, processes, initargs=()):
        if config is not _UNSET:
            initargs = (config,)
        self._request("pool", target=_entry(target), initializer=_entry(initializer),
                      arguments=_pack(initargs), processes=processes)
        return _AuditPool(self, processes)

    def complete(self, complete, reason):
        self._work.update(units_complete=complete is True, units_reason=reason)
        _write(self._path, self._work)


class _AuditPool:
    def __init__(self, client, workers):
        self._client, self._workers = client, workers

    def map(self, target_or_items, iterable=_UNSET, chunksize=None):
        target, iterable = (None, target_or_items) if iterable is _UNSET else (_entry(target_or_items), iterable)
        items = list(iterable)
        if chunksize is None:
            chunksize = max(1, (len(items) + self._workers * 4 - 1) // (self._workers * 4))
        if type(chunksize) is not int or chunksize < 1:
            raise ValueError("chunksize must be a positive integer")
        chunks = [_pack(items[i:i + chunksize]) for i in range(0, len(items), chunksize)]
        result = self._client._request("map", target=target, chunks=chunks)
        return [item for chunk in result for item in _unpack(chunk)]

    def close(self):
        self._client._request("close")

    def join(self):
        self._client._request("join")


def _work_loop(incoming, outgoing, command, work):
    if command["initializer"] is not None:
        _resolve(command["initializer"], work)(*_unpack(command["arguments"]))
    _send(outgoing, "initialized")
    while True:
        request = _receive(incoming)
        if request["kind"] == "close":
            return
        if request["kind"] != "job":
            raise ValueError("expected pool job")
        target = _resolve(request["target"] or command["target"], work)
        result = [target(item) for item in _unpack(request["items"])]
        _send(outgoing, "result", value=_pack(result))


def _ldconfig_snapshot(path):
    """Serve ctypes.util's ldconfig -p lookup (import torch on Linux) from the supervisor snapshot,
    with the same regex as CPython ctypes/util.py _findSoname_ldconfig."""
    if not path.exists():
        return
    import ctypes.util
    import re
    import struct
    text = path.read_bytes()
    machine = os.uname().machine + ("-32" if struct.calcsize("l") == 4 else "-64")
    abi = {"x86_64-64": "libc6,x86-64", "ppc64-64": "libc6,64bit", "sparc64-64": "libc6,64bit",
           "s390x-64": "libc6,64bit", "ia64-64": "libc6,IA-64"}.get(machine, "libc6")

    def lookup(name):
        found = re.search(os.fsencode(r"\s+(lib%s\.[^\s]+)\s+\(%s" % (re.escape(name), abi)), text)
        return os.fsdecode(found.group(1)) if found else None

    ctypes.util._findSoname_ldconfig = lookup


def _boot(registry, incoming, outgoing):
    _ldconfig_snapshot(Path(os.environ["CMSI_BOOTSTRAP"]).with_name(_LDCONFIG))
    identity = {"attempt_id": os.environ["CMSI_ATTEMPT_ID"], "launch_id": os.environ["CMSI_LAUNCH_ID"],
                "pid": os.getpid()}
    stem = Path(os.environ["CMSI_EVIDENCE"]) / identity["launch_id"]
    try:
        _install_audit(identity, stem, registry)
    except Exception:
        _send(outgoing, "fault", reason=_HOOK_ERROR)
        raise SystemExit(1) from None
    _send(outgoing, "ready", **identity)
    try:
        command = _receive(incoming)
    except EOFError:
        raise SystemExit(1) from None
    if command.get("kind") != "go":
        raise SystemExit(1)

    # Keep the control pipe separate from user stdout, including .pth output.
    sys.stdout = sys.stderr
    role = os.environ["CMSI_AUDIT_ROLE"]
    try:
        site.main()
        sys.path[:0] = command["import_paths"]
        work = _module(command["module"])
        if role == "parent":
            client = _AttemptClient(incoming, outgoing, stem.parent.parent / "work.json", identity)
            _resolve(command["target"], work)(client, _unpack(command["arguments"]))
            _send(outgoing, "return", reason=None)
        elif role == "pool":
            _work_loop(incoming, outgoing, command, work)
        else:
            result = _resolve(command["target"], work)(*_unpack(command["arguments"]))
            _send(outgoing, "result", value=_pack(result))
    except SystemExit as error:
        kind = "return" if role == "parent" else "fault"
        _send(outgoing, kind, reason=_exit_reason(error))
        raise
    except EOFError:
        raise SystemExit(1) from None
    except Exception as error:
        # Diagnostic reason is a type, not a path, key or task argument.
        kind = "return" if role == "parent" else "fault"
        _send(outgoing, kind, reason=type(error).__name__)
        raise SystemExit(1) from None


# OS identity and bounded supervision. POSIX uses a directly owned Python
# process. The Windows venv launcher can own a separate Python process.
if os.name == "nt" and __name__ != "_wg11_bootstrap":
    import ctypes
    from ctypes import wintypes

    _KERNEL = ctypes.WinDLL("kernel32", use_last_error=True)

    class _ProcessEntry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD),
                    ("pid", wintypes.DWORD), ("heap_id", ctypes.c_size_t),
                    ("module_id", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("ppid", wintypes.DWORD), ("priority", wintypes.LONG),
                    ("flags", wintypes.DWORD), ("exe", wintypes.WCHAR * 260)]

    _KERNEL.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _KERNEL.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _KERNEL.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry))
    _KERNEL.Process32NextW.argtypes = _KERNEL.Process32FirstW.argtypes
    _KERNEL.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _KERNEL.OpenProcess.restype = wintypes.HANDLE
    _KERNEL.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    _KERNEL.CloseHandle.argtypes = (wintypes.HANDLE,)
    _KERNEL.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _KERNEL.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _KERNEL.WaitForSingleObject.restype = wintypes.DWORD
    _KERNEL.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))

    def _windows_parents():
        snapshot = _KERNEL.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
        if snapshot == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            entry = _ProcessEntry()
            entry.size = ctypes.sizeof(entry)
            found = _KERNEL.Process32FirstW(snapshot, ctypes.byref(entry))
            result = {}
            while found:
                result[int(entry.pid)] = int(entry.ppid)
                found = _KERNEL.Process32NextW(snapshot, ctypes.byref(entry))
            return result
        finally:
            _KERNEL.CloseHandle(snapshot)

    class _WindowsProcess:
        def __init__(self, pid):
            # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE
            self.handle = _KERNEL.OpenProcess(0x00101001, False, pid)
            if not self.handle:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                self.ppid = _windows_parents()[pid]
                times = [wintypes.FILETIME() for _ in range(4)]
                if not _KERNEL.GetProcessTimes(self.handle, *(ctypes.byref(value) for value in times)):
                    raise ctypes.WinError(ctypes.get_last_error())
                self.created = times[0].dwHighDateTime << 32 | times[0].dwLowDateTime
            except BaseException:
                self.close()
                raise

        def wait(self, timeout):
            status = _KERNEL.WaitForSingleObject(self.handle, min(int(timeout * 1000 + 0.999), 0xFFFFFFFE))
            if status == 258:  # WAIT_TIMEOUT
                raise subprocess.TimeoutExpired("audit Python process", timeout)
            result = wintypes.DWORD()
            if status != 0 or not _KERNEL.GetExitCodeProcess(self.handle, ctypes.byref(result)):
                raise ctypes.WinError(ctypes.get_last_error())
            return result.value

        def terminate(self):
            if not _KERNEL.TerminateProcess(self.handle, 1):
                self.wait(0)

        def close(self):
            _KERNEL.CloseHandle(self.handle)

else:
    def _linux_identity(pid):
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()
        return int(fields[1]), int(fields[19])  # parent PID and kernel start time


def _remaining(deadline):
    return max(0, deadline - time.monotonic())


class _AttemptFailure(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _require_time(deadline):
    if not (left := _remaining(deadline)):
        raise _AttemptFailure(_UNFINISHED)
    return left


class _Child:
    def __init__(self, role):
        self.process = self.launcher = self.actual = None
        self.reader = self.writer = None
        self.ready_deadline = None
        self.incoming, self.outgoing = Queue(), Queue()
        self.record = {"role": role, "launch_id": uuid4().hex, "launcher_pid": None, "pid": None,
                       "ppid": None, "identity": None, "launcher_identity": None, "ready": False,
                       "go": False, "reaped": False, "exit_code": None, "launcher_exit_code": None,
                       "reason": None, "incomplete": False}

    def start(self, python, cwd, env, root):
        role, launch_id = self.record["role"], self.record["launch_id"]
        env = {**env, "CMSI_AUDIT_ROLE": role, "CMSI_LAUNCH_ID": launch_id}
        with (root / f"stderr-{launch_id}.txt").open("wb") as diagnostic:
            self.process = subprocess.Popen(
                [python, "-I", "-S", "-B", "-c", _BOOT_COMMAND], cwd=cwd, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=diagnostic,
                encoding="ascii", text=True,
            )
        self.record["launcher_pid"] = self.process.pid
        self.reader = threading.Thread(target=self._read_messages, name=f"audit-read-{role}", daemon=True)
        self.writer = threading.Thread(target=self._write_messages, name=f"audit-write-{role}", daemon=True)
        self.reader.start()
        self.writer.start()
        if os.name == "nt":
            self.launcher = _WindowsProcess(self.process.pid)
            self.record["launcher_identity"] = self.launcher.created
        else:
            _, self.record["launcher_identity"] = _linux_identity(self.process.pid)

    def _read_messages(self):
        with self.process.stdout:
            try:
                while True:
                    self.incoming.put(_receive(self.process.stdout))
            except (EOFError, ValueError, OSError):
                self.incoming.put({"kind": "closed"})

    def _write_messages(self):
        try:
            with self.process.stdin:
                while (message := self.outgoing.get()) is not None:
                    kind, fields = message
                    _send(self.process.stdin, kind, **fields)
        except OSError:
            self.incoming.put({"kind": "closed"})

    def receive(self, deadline):
        try:
            message = self.incoming.get(timeout=_require_time(deadline))
        except Empty:
            raise _AttemptFailure(_UNFINISHED) from None
        _require_time(deadline)
        return message

    def send(self, kind, **fields):
        self.outgoing.put((kind, fields))

    def identify(self, start):
        pid = start.get("pid")
        launcher_pid = self.record["launcher_pid"]
        if type(pid) is not int or pid <= 0 or self.process.poll() is not None:
            raise ValueError("invalid Python PID")
        if os.name == "nt":
            actual = self.launcher if pid == launcher_pid else _WindowsProcess(pid)
            if pid != launcher_pid and (actual.ppid != launcher_pid or actual.created < self.launcher.created):
                actual.close()
                raise ValueError("Python is not a launcher child")
            self.actual = actual
            ppid, created = actual.ppid, actual.created
        else:
            if pid != launcher_pid:
                raise ValueError("unexpected Linux launcher")
            ppid, created = _linux_identity(pid)
            if created != self.record["launcher_identity"]:
                raise ValueError("changed Python process identity")
        self.record.update(pid=pid, ppid=ppid, identity=created)
        if start.get("ppid") != ppid:
            raise ValueError("contradictory PPID")

    def poll(self):
        return self.process.poll()

    def collect(self, deadline):
        if self.process is None or self.record["reaped"]:
            return
        launcher_code = self.process.wait(_remaining(deadline))
        actual_code = self.actual.wait(_remaining(deadline)) if self.actual is not None else launcher_code
        self.record.update(reaped=True, exit_code=actual_code, launcher_exit_code=launcher_code)

    def stop(self, *, force):
        if self.process is None or self.record["reaped"]:
            return
        if os.name == "nt" and self.actual is None and self.launcher is not None:
            # A redirector may outlive a failed START, so establish ownership
            # from the OS before reaping a child that never sent its PID.
            for pid, ppid in _windows_parents().items():
                if ppid != self.process.pid:
                    continue
                with suppress(OSError, KeyError):
                    child = _WindowsProcess(pid)
                    if child.ppid == self.process.pid and child.created >= self.launcher.created:
                        self.actual = child
                        break
                    child.close()
        if self.actual is not None:
            with suppress(OSError, subprocess.TimeoutExpired):
                self.actual.terminate()
        if force or self.actual is None:
            with suppress(ProcessLookupError):
                if force:
                    self.process.kill()
                else:
                    self.process.terminate()

    def close(self, deadline):
        self.outgoing.put(None)
        for thread in (self.reader, self.writer):
            if thread is not None:
                thread.join(timeout=_remaining(deadline))
        if self.actual is not None and self.actual is not self.launcher:
            self.actual.close()
        if self.launcher is not None:
            self.launcher.close()


def _stage_bound(deadline, seconds):
    if not isinstance(seconds, (int, float)) or not 0 < seconds < float("inf"):
        raise ValueError("audit deadline must be finite and positive")
    return min(deadline, time.monotonic() + seconds)


class _Supervisor:
    def __init__(self, root, env, module, *, python, cwd, import_paths,
                 deadline, ready_timeout, cleanup_timeout):
        self.root, self.env, self.module = root, env, module
        self.python, self.cwd, self.import_paths = python, cwd, import_paths
        self.deadline, self.ready_timeout, self.cleanup_timeout = deadline, ready_timeout, cleanup_timeout
        self.attempt_id = env["CMSI_ATTEMPT_ID"]
        self.children, self.pool = [], []
        self.pool_closing = False
        self.parent = None

    def _ledger(self, reason=None):
        parent = self.children[0].record if self.children else {}
        return {"attempt_id": self.attempt_id, "pid": parent.get("pid"),
                "exit_code": parent.get("exit_code"), "reason": reason,
                "processes": [child.record for child in self.children]}

    def _save_ledger(self):
        _write(self.root / "launch-ledger.json", self._ledger())

    def spawn(self, role, *, env=None, deadline=None):
        deadline = self.deadline if deadline is None else deadline
        bound = _stage_bound(deadline, self.ready_timeout)
        child = _Child(role)
        child.ready_deadline = bound
        self.children.append(child)
        self._save_ledger()
        child_env = dict(self.env)
        if env:
            if _CONTROL_ENV.intersection(env):
                raise _AttemptFailure(_HOOK_ERROR)
            child_env.update(env)
        if role == "golden":
            child_env["CUDA_VISIBLE_DEVICES"] = "-1"
            child_env.setdefault("NLTK_DATA", str(self.root / "nltk"))
            if not Path(child_env["NLTK_DATA"]).is_absolute():
                raise _AttemptFailure(_HOOK_ERROR)
        try:
            _require_time(bound)
            child.start(self.python, self.cwd, child_env, self.root)
            self._save_ledger()
            start = child.receive(bound)
            identity = {"attempt_id": self.attempt_id, "launch_id": child.record["launch_id"]}
            if start.get("kind") != "start" or not _matches(start, identity):
                raise ValueError("invalid START")
            child.identify(start)
            identity["pid"] = child.record["pid"]
            _require_time(bound)
            child.send("start-accepted")
            ready = child.receive(bound)
            record = Path(self.env["CMSI_EVIDENCE"], identity["launch_id"] + ".start")
            if ready.get("kind") != "ready" or not _matches(ready, identity) or _read(record) != identity:
                raise ValueError("invalid READY")
            _require_time(bound)
        except (OSError, KeyError, ValueError, _AttemptFailure):
            child.record.update(reason=_HOOK_ERROR, incomplete=True)
            raise _AttemptFailure(_HOOK_ERROR) from None
        child.record["ready"] = True
        self._save_ledger()
        return child

    def go(self, child, target, arguments, *, initializer=None, deadline=None):
        deadline = self.deadline if deadline is None else deadline
        deadline = min(deadline, child.ready_deadline)
        child.record["go"] = True
        try:
            self._save_ledger()
            _require_time(deadline)
        except (OSError, _AttemptFailure):
            child.record["go"] = False
            raise
        child.send("go", module=self.module, import_paths=self.import_paths, target=target,
                   initializer=initializer, arguments=arguments)

    @staticmethod
    def expect(child, kind, deadline):
        message = child.receive(deadline)
        _require_time(deadline)
        if message.get("kind") != kind:
            reason = message.get("reason") or _UNFINISHED
            child.record.update(reason=reason, incomplete=reason == _UNFINISHED)
            raise _AttemptFailure(reason)
        return message

    def map(self, chunks, target):
        if not self.pool or self.pool_closing:
            raise _AttemptFailure(_UNFINISHED)
        pending = iter(enumerate(chunks))
        results, scheduled = [None] * len(chunks), {}

        def dispatch(child):
            job = next(pending, None)
            if job is not None:
                _require_time(self.deadline)
                index, items = job
                scheduled[child] = index
                child.send("job", target=target, items=items)

        for child in self.pool:
            dispatch(child)
        while scheduled:
            if not _remaining(self.deadline) or self.parent.poll() is not None:
                raise _AttemptFailure(_UNFINISHED)
            finished = []
            for child in self.pool:
                try:
                    message = child.incoming.get_nowait()
                except Empty:
                    continue
                _require_time(self.deadline)
                if message.get("kind") != "result" or child not in scheduled:
                    reason = message.get("reason") or _UNFINISHED
                    child.record.update(reason=reason, incomplete=True)
                    raise _AttemptFailure(reason)
                results[scheduled.pop(child)] = message["value"]
                finished.append(child)
            for child in finished:
                dispatch(child)
            if not finished:
                time.sleep(min(0.005, _remaining(self.deadline)))
        return results

    def _call(self, message):
        role = message["role"]
        if not isinstance(role, str) or not role or role in {"parent", "pool"}:
            raise _AttemptFailure(_UNFINISHED)
        timeout = message.get("timeout")
        deadline = self.deadline if timeout is None else _stage_bound(self.deadline, timeout)
        child = self.spawn(role, env=message.get("env"), deadline=deadline)
        self.go(child, message["target"], message["arguments"], deadline=deadline)
        result = self.expect(child, "result", deadline)
        child.collect(deadline)
        if child.record["exit_code"]:
            raise _AttemptFailure(child.record["exit_code"])
        return result["value"], [child.record["launch_id"]]

    def _start_pool(self, message):
        count = message["processes"]
        if self.pool or type(count) is not int or count < 1:
            raise _AttemptFailure(_UNFINISHED)
        self.pool = [self.spawn("pool") for _ in range(count)]
        for child in self.pool:
            self.go(child, message["target"], message["arguments"], initializer=message["initializer"])
        for child in self.pool:
            self.expect(child, "initialized", self.deadline)
        return [child.record["launch_id"] for child in self.pool]

    def _handle(self, message):
        kind = message.get("kind")
        if kind == "call":
            value, children = self._call(message)
            return {"value": value, "children": children}
        if kind == "pool":
            return {"children": self._start_pool(message)}
        if kind == "map":
            return {"value": self.map(message["chunks"], message["target"])}
        if kind == "close" and self.pool and not self.pool_closing:
            self.pool_closing = True
            for child in self.pool:
                child.send("close")
            return {}
        if kind == "join" and self.pool_closing:
            for child in self.pool:
                child.collect(self.deadline)
                if child.record["exit_code"]:
                    raise _AttemptFailure(child.record["exit_code"])
            self.pool.clear()
            self.pool_closing = False
            return {}
        raise _AttemptFailure(_UNFINISHED)

    def _recover(self):
        remaining = [child for child in reversed(self.children)
                     if child.process is not None and not child.record["reaped"]]
        for force in (False, True):
            if not remaining:
                break
            for child in remaining:
                with suppress(OSError, KeyError):
                    child.stop(force=force)
            bound = time.monotonic() + self.cleanup_timeout
            for child in remaining:
                with suppress(OSError, subprocess.TimeoutExpired):
                    child.collect(bound)
            remaining = [child for child in remaining if not child.record["reaped"]]
        end = time.monotonic() + self.cleanup_timeout
        for child in self.children:
            if not child.record["reaped"]:
                child.record.update(incomplete=True, reason=child.record["reason"] or _UNFINISHED)
            child.close(end)

    def run(self, target, arguments):
        reason = None
        interrupted = False
        try:
            self.parent = self.spawn("parent")
            self.go(self.parent, target, arguments)
            while True:
                message = self.parent.receive(self.deadline)
                _require_time(self.deadline)
                if message.get("kind") == "return":
                    reason = message.get("reason")
                    self.parent.collect(self.deadline)
                    if self.pool:
                        for child in self.pool:
                            child.record["incomplete"] = True
                    break
                self.parent.send("answer", **self._handle(message))
        except (_AttemptFailure, OSError, subprocess.TimeoutExpired, ValueError, KeyError) as error:
            interrupted = True
            reason = error.reason if isinstance(error, _AttemptFailure) else _UNFINISHED
            if self.parent is not None and self.parent.poll() is None:
                self.parent.send("answer", error=reason)
                with suppress(OSError, subprocess.TimeoutExpired):
                    self.parent.collect(_stage_bound(self.deadline, min(0.5, self.cleanup_timeout)))
        finally:
            self._recover()
        if interrupted and self.parent is not None:
            parent = self.parent.record
            if reason == _UNFINISHED or parent["exit_code"] == 0:
                parent["incomplete"] = True
        launch = self._ledger(reason)
        _write(self.root / "launch-ledger.json", launch)
        _write(self.root / "launch.json", launch)
        return launch


def _run_attempt(path, env, entry, config, *, timeout, python=None, cwd=None,
                 ready_timeout=120, cleanup_timeout=5, import_paths=()):
    """Supervise a single audited CPU entry point and leave its staged receipts."""
    path = Path(path)
    _, binding = _read_pre(path)
    root = path.parent
    if any(env.get(key) != value for key, value in _boot_env(root, binding).items()):
        raise SystemExit(_INVALID)
    deadline = _stage_bound(float("inf"), timeout)
    _stage_bound(deadline, ready_timeout)
    _stage_bound(deadline, cleanup_timeout)
    if ready_timeout > 120 or cleanup_timeout > 5:
        raise ValueError("audit stage deadlines exceed the contract limits")
    if isinstance(entry, tuple):
        module, target = entry
        module = str(Path(module).resolve())
    else:
        module, target = None, _entry(entry)
    paths = [str(Path(__file__).resolve().parents[1]), *(str(Path(p).resolve()) for p in import_paths)]
    try:
        (root / "run.reserved").touch(exist_ok=False)
    except OSError:
        raise SystemExit(_INVALID) from None
    supervisor = _Supervisor(root, dict(env), module, python=str(python or sys.executable),
                             cwd=cwd, import_paths=paths, deadline=deadline,
                             ready_timeout=ready_timeout, cleanup_timeout=cleanup_timeout)
    return supervisor.run(target, _pack(config))
