"""Bank of student monitor states used as donor states."""
import argparse
import io
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np
import torch

from cmsi import batchplan, boot, content, devsel, donor, fz, gsm8k, inject, m0, manifest, monitors, rules, runio, specgen, statesrc, w1
from cmsi.inject import StateSource
from cmsi.seed import H, SEED1


_TEACHER_NEW = 768  # teacher responses stay 768 (cmsi/teacher_vllm.py _MAX_TOKENS)
_STUDENT_NEW_MAX = 2048  # run-time ceiling of the registered student cap config grpo.max_new (gen_cap_2048 C5)
_SYNTH_LEN = 768
_SAMPLING = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
# donor v2 B1: the fixed monitor SFT export produces the student bank. Consumers read these three names only.
PRODUCER = rules.BANK_PRODUCER
SFT_DONE = f"{PRODUCER}/sft_done.json"
STATES = f"{PRODUCER}/student_bank/states.npz"
_BASE = "Qwen/Qwen3-0.6B"
_BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
_CODES = frozenset({
    "ALLOC_CONF_MISMATCH", "BANK_ARM_NOT_ALLOWED", "BANK_PHASE", "BANK_STALE", "BK3_STUDENT", "BK3_TEACHER",
    "CACHE_LEAK", "CONFIRM_KEY", "CONFIRM_LOCAL", "DONOR_EMPTY", "DONOR_SLOT", "DUP_UNIT", "EVAL_MEM_BUDGET",
    "EVAL_MEM_EXCEEDED", "F0_STALE", "FRACTION_MISMATCH", "FZ_STALE", "GOLD_FORMAT", "GSM8K_STALE", "GUARD_SPLIT",
    "GUARD_PHASE", "GUARD_UNKNOWN", "K0_KEY_NOT_ALLOWED", "K0_PHASE", "K0_PROMPT_MISMATCH", "K0_ROWKEY",
    "K0_SPEC_NONEMPTY",
    "K_SPEC_MISMATCH", "MANIFEST_BK2", "MANIFEST_STALE", "MARKER_SAMPLED", "PROMPT_MISMATCH", "PROMPT_TOO_LONG",
    "PROTOCOL_NOT_ALLOWED", "QA_KEY", "SEED_MISMATCH", "SPEC_EXHAUSTED", "TOKEN_MISMATCH", "TRUNCATED_MID",
    "W1_NOT_PASSED", "W1_STALE",
})
_SIGNATURE_FIELDS = ("device", "software", "batch", "engine")


def _sha(raw):
    return sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _stale(detail):
    raise SystemExit(f"BANK_STALE: {detail}")


def _read_bytes(path):
    try:
        return path.read_bytes()
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError) as exc:
        raise SystemExit(f"BANK_STALE: {path.name}: {exc.strerror}") from exc


def _json_value(raw, name):
    def pairs(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError("duplicate JSON key")
        return value

    def nonfinite(token):
        raise ValueError(f"invalid JSON value {token}")

    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)
    except ValueError as exc:
        raise SystemExit(f"BANK_STALE: {name}: {exc}") from exc


def _object(raw, name):
    value = _json_value(raw, name)
    if not isinstance(value, dict):
        _stale(f"{name}: expected an object")
    return value


def _array(raw, name):
    value = _json_value(raw, name)
    if not isinstance(value, list):
        _stale(f"{name}: expected an array")
    return value


def _record(path):
    return _object(_read_bytes(path), path.name)


def _atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            if stream.write(data) != len(data):
                raise OSError(f"{path.name}: short write")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _registered_path(root, text, name, *, relative=False):
    if type(text) is not str or not text or "\0" in text:
        _stale(f"{name}: missing or invalid path")
    path = Path(text)
    if relative and (path.anchor or ".." in path.parts or path == Path(".")):
        _stale(f"{name}: expected a registered relative path")
    return root / path


def _bound(root, binding, name, *, relative=False):
    if not isinstance(binding, dict):
        _stale(f"{name}: missing binding")
    path = _registered_path(root, binding.get("path"), name, relative=relative)
    raw = _read_bytes(path)
    if binding.get("sha256") != _sha(raw):
        _stale(f"{name}: digest mismatch")
    return path, raw


def _response_ids(value, cap):
    return (isinstance(value, list) and len(value) <= cap
            and all(type(token) is int and token >= 0 for token in value))


def _trajectory(tok, row, question):
    ids, kwargs = row["ids"], specgen.bind_question(row["ids"], row["kwargs"], question)
    ids, kwargs, _ = monitors.monitor_spec(ids, kwargs, "train")
    monitor = monitors.Monitors(ids, kwargs)
    # Rows reach here only after their own cap check (teacher 768, student max_new), so the prefix limit is the ceiling.
    prefixes = monitors.prefixes(tok, row["resp_ids"], limit=_STUDENT_NEW_MAX)
    counters, features = zip(*(monitor(text) for text in prefixes), strict=True)
    return (
        np.asarray(counters, dtype=np.float32),
        np.asarray(features, dtype=np.float32).reshape(len(counters), len(ids), monitors.N_FEAT),
        np.asarray(monitor.types, dtype=np.int64),
        np.ones(len(ids), dtype=np.float32),
    )


def _state_bytes(kind, rows, tok, questions):
    keys = sorted(rows)
    trajectories = [_trajectory(tok, rows[canon], questions[canon]) for canon in keys]
    counters, features, types, masks = zip(*trajectories, strict=True)
    k = np.asarray([len(row) for row in types], dtype=np.int64)
    length = np.asarray([len(row) - 1 for row in counters], dtype=np.int64)
    offset = np.append(0, np.cumsum(length + 1))
    slot_offset = np.append(0, np.cumsum(k * (length + 1)))
    stream = io.BytesIO()
    np.savez(stream, kind=np.asarray(kind), canon=np.asarray(keys), k=k, length=length, offset=offset,
             slot_offset=slot_offset, C=np.concatenate(counters),
             Fm=np.concatenate([row.reshape(-1, monitors.N_FEAT) for row in features]),
             types=np.concatenate(types), mmask=np.concatenate(masks))
    return stream.getvalue()


def _state_arrays(path, raw):
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            return {name: archive[name] for name in
                    ("kind", "canon", "k", "length", "offset", "slot_offset", "C", "Fm", "types", "mmask")}
    except (KeyError, ValueError, TypeError, AttributeError, BadZipFile, EOFError) as exc:
        raise SystemExit(f"BANK_STALE: {path.name}: {exc}") from exc


def load_bank(path):
    """Check the completed state snapshot and return its donor index and canon trajectories."""
    path = Path(path)
    complete = _record(path.with_name("complete.json"))
    return _read_published_state(path, complete)


def _read_published_state(path, complete, table_raw=None):
    raw = _read_bytes(path)
    if complete.get("state_sha256") != _sha(raw):
        _stale("state sha256 mismatch")
    arrays = _state_arrays(path, raw)
    kind, canon = arrays["kind"], arrays["canon"]
    if kind.shape != () or kind.dtype.kind != "U" or kind.item() not in {"teacher", "student"}:
        _stale("kind")
    if kind.item() == "teacher":
        if table_raw is None:
            table_raw = _read_bytes(path.with_name("sft_donors.json"))
        if complete.get("sft_donors_sha256") != _sha(table_raw):
            _stale("teacher donor table digest")
    if canon.ndim != 1 or canon.dtype.kind != "U" or not len(canon):
        _stale("canon shape or dtype")
    keys = canon.tolist()
    if not all(keys) or keys != sorted(set(keys)):
        _stale("canon ordering or uniqueness")

    k, length, offset, slots = (arrays[name] for name in ("k", "length", "offset", "slot_offset"))
    n = len(keys)
    if k.shape != (n,) or k.dtype != np.int64 or np.any((k < 0) | (k > 5)):
        _stale("k rows, dtype or range")
    cap = _TEACHER_NEW if kind.item() == "teacher" else _STUDENT_NEW_MAX
    if length.shape != (n,) or length.dtype != np.int64 or np.any((length < 0) | (length > cap)):
        _stale("length rows, dtype or range")
    if offset.dtype != np.int64 or not np.array_equal(offset, np.append(0, np.cumsum(length + 1))):
        _stale("offset positions")
    if slots.dtype != np.int64 or not np.array_equal(slots, np.append(0, np.cumsum((length + 1) * k))):
        _stale("slot_offset")
    C, Fm, types, mask = (arrays[name] for name in ("C", "Fm", "types", "mmask"))
    ticks = np.append(0, np.cumsum(k))
    if C.dtype != np.float32 or C.shape != (offset[-1], monitors.N_COUNTER):
        _stale("C dtype, width or rows")
    if Fm.dtype != np.float32 or Fm.shape != (slots[-1], monitors.N_FEAT):
        _stale("Fm dtype, width or rows")
    if (types.dtype != np.int64 or types.shape != (ticks[-1],)
            or np.any((types < 0) | (types >= len(monitors.TYPES)))):
        _stale("types dtype, rows or values")
    if mask.dtype != np.float32 or mask.shape != (ticks[-1],) or np.any(mask != 1):
        _stale("mmask dtype, rows or values")

    index = {"kind": kind.item(), "k": dict(zip(keys, map(int, k), strict=True))}
    trajectories = {
        key: (C[offset[i]:offset[i + 1]], Fm[slots[i]:slots[i + 1]].reshape(length[i] + 1, k[i], monitors.N_FEAT),
              types[ticks[i]:ticks[i + 1]], mask[ticks[i]:ticks[i + 1]])
        for i, key in enumerate(keys)
    }
    return index, trajectories


class DonorSource(StateSource):
    """Replay approved donor trajectories in original batch order."""

    def __init__(self, bank, table):
        table = tuple(table)
        missing = set(table).difference(bank)
        if missing:
            raise ValueError(f"unknown donor canon: {', '.join(sorted(missing))}")
        self._rows = [tuple(torch.from_numpy(array) for array in bank[key]) for key in table]
        self._width = max((len(row[2]) for row in self._rows), default=0)
        self.donor_canons = list(table)
        self.fixed_counts = [0] * len(table)
        self.live_counts = [0] * len(table)

    def types_mask(self):
        shape = (len(self._rows), self._width)
        types = torch.zeros(shape, dtype=torch.int64, device="cpu")
        mask = torch.zeros(shape, dtype=torch.float32, device="cpu")
        for i, (_, _, row_types, row_mask) in enumerate(self._rows):
            types[i, :len(row_types)] = row_types
            mask[i, :len(row_mask)] = row_mask
        return types, mask

    def step(self, live, out_ids):
        size = len(self._rows)
        C = torch.zeros((size, monitors.N_COUNTER), dtype=torch.float32, device="cpu")
        Fm = torch.zeros((size, self._width, monitors.N_FEAT), dtype=torch.float32, device="cpu")
        for i in live:
            counters, features, types, _ = self._rows[i]
            t, end = len(out_ids[i]), len(counters) - 1
            position = min(t, end)
            C[i] = counters[position]
            Fm[i, :len(types)] = features[position]
            self.fixed_counts[i] += t > end
            self.live_counts[i] += 1
        return C, Fm


def synthetic_states(k_mon, seed=20261215) -> tuple:
    """The registered local CPU generator draws C before Fm."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    options = {"generator": rng, "dtype": torch.float32, "device": "cpu"}
    C = torch.randn((_SYNTH_LEN, monitors.N_COUNTER), **options)
    Fm = torch.randn((_SYNTH_LEN, k_mon, monitors.N_FEAT), **options)
    return C, Fm


def _config(run_dir):
    path = run_dir / "config.json"
    raw = _read_bytes(path)
    config = _object(raw, path.name)
    if type(config.get("attempt_id")) is not str or not config["attempt_id"]:
        _stale("config attempt_id")
    return config, _sha(raw)


def _student_config(config):
    student = config.get("student_bank")
    if not isinstance(student, dict) or "arm" not in student:
        _stale("student_bank configuration")
    if student["arm"] != PRODUCER:
        raise SystemExit("BANK_ARM_NOT_ALLOWED")
    if (student.get("sft_done") != SFT_DONE
            or _canonical(student.get("sampling")) != _canonical(_SAMPLING)):
        _stale("student_bank completion path or sampling")
    return student


def _file_sha(path):
    digest = sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as exc:
        raise SystemExit(f"BANK_STALE: {path.name}: {exc.strerror}") from exc
    return digest.hexdigest()


def _sft_checkpoint(run_dir, config, config_sha):
    raw = _read_bytes(run_dir / SFT_DONE)
    record = _object(raw, SFT_DONE)
    if (record.get("attempt_id"), record.get("arm"), record.get("config_sha256")) != (
        config["attempt_id"], PRODUCER, config_sha
    ):
        _stale("SFT completion attempt, producer or config digest")
    checkpoint = _registered_path(run_dir, record.get("checkpoint"), "SFT checkpoint", relative=True)
    if not checkpoint.is_dir():
        _stale("SFT checkpoint directory")
    paths = sorted((p for p in checkpoint.rglob("*") if p.is_file()), key=lambda p: p.relative_to(checkpoint).as_posix())
    files = record.get("files")
    names = [p.relative_to(checkpoint).as_posix() for p in paths]
    if (not names or not isinstance(files, list)
            or any(not isinstance(item, dict) or set(item) != {"path", "sha256"} for item in files)
            or [item["path"] for item in files] != names):
        _stale("SFT checkpoint file set")
    if "modulators.pt" not in names:
        _stale("SFT checkpoint modulators")
    for path, item in zip(paths, files, strict=True):
        if item["sha256"] != _file_sha(path):
            _stale(f"SFT checkpoint file digest: {item['path']}")
    return checkpoint, _sha(raw)


def _common_inputs(run_dir, config, config_sha):
    source = config.get("inputs")
    if not isinstance(source, dict):
        _stale("config inputs")
    f0b_path, f0b_raw = _bound(run_dir, source.get("f0b"), "F0b")
    f0b = _object(f0b_raw, f0b_path.name)
    drive_root = _registered_path(run_dir, source.get("drive_root"), "manifest drive root")
    train_path = _registered_path(run_dir, source.get("train_path"), "registered train")
    tok_dir = _registered_path(run_dir, source.get("tokenizer_dir"), "tokenizer")
    return SimpleNamespace(
        root=boot.ROOT, config_sha=config_sha, source=source, m=manifest.load(drive_root),
        f0b_path=f0b_path, f0b=f0b, f0b_sha=_sha(f0b_raw), tok_dir=tok_dir, train_path=train_path,
    )


def _read_teacher_inputs(run_dir):
    config, config_sha = _config(run_dir)
    inputs = _common_inputs(run_dir, config, config_sha)
    inputs.out = run_dir / "teacher_bank"
    return inputs


def _load_student_tokenizer(inputs):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(inputs.tok_dir, local_files_only=True)


def _load_student_model(inputs):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        _BASE, revision=_BASE_REVISION, dtype=torch.bfloat16, attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(model, inputs.checkpoint).merge_and_unload().to("cuda").eval()
    # Same loader as the evaluation export path (cmsi/evalrun.py _load_model).
    mods = inject.Modulators(model).to("cuda").eval()
    mods.load_state_dict(torch.load(inputs.checkpoint / "modulators.pt", map_location="cpu", weights_only=True), strict=True)
    return model, mods


def _read_student_inputs(run_dir):
    config, config_sha = _config(run_dir)
    student = _student_config(config)
    inputs = _common_inputs(run_dir, config, config_sha)
    decision_path, decision_raw = _bound(run_dir, inputs.source.get("m0_decision"), "M0 decision")
    try:
        decision = m0._read_decision(decision_raw)
    except (AssertionError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"BANK_STALE: {decision_path.name}: {exc}") from exc
    locked_m0 = config.get("m0")
    expected_m0 = {key: decision[key] for key in ("form", "sft", "gen_bs", "tokens", "B_eval")}
    if locked_m0 != {**expected_m0, "decision_sha256": _sha(decision_raw)}:
        _stale("launch M0 decision binding")

    _, f0a_raw = _bound(run_dir, {"path": inputs.source.get("f0a"), "sha256": inputs.f0b.get("f0a_sha")}, "F0a")
    f0a = _object(f0a_raw, "F0a")
    f0a_sha = _sha(f0a_raw)
    cap = f0a.get("max_prompt")
    if type(cap) is not int or cap <= 0:
        _stale("F0a max_prompt")

    # Only the local W1 table is a student input. Pass its authenticated snapshot
    # to the owning verifier instead of inspecting the other F0b scopes.
    passes = inputs.f0b.get("passes")
    local = passes.get("local") if isinstance(passes, dict) else None
    if not isinstance(local, dict):
        _stale("local W1 table binding")
    _, tab_raw = _bound(inputs.f0b_path.parent, {"path": local.get("ref"), "sha256": local.get("sha")},
                       "local W1 table", relative=True)
    passed = _w1_table(tab_raw)
    hashes = f0a.get("hashes")
    if not isinstance(hashes, dict) or hashes.get("bank_k0") != inputs.m.hashes["bank_k0"]:
        raise SystemExit("F0_STALE: bank_k0")

    mode = student.get("scope", "R1")
    if mode not in ("R1", "L"):
        _stale("student_bank scope")
    rtx_keys = _rtx_keys(inputs.root) if mode == "L" else None
    inputs.arm = student["arm"]
    inputs.scope = mode
    inputs.tab = {"f0a": f0a, "f0a_sha": f0a_sha, "scope": "local", "pass_ref": local,
                  "passed": passed, "k0_keys": inputs.m.bank_k0}
    inputs.rtx_keys = rtx_keys
    inputs.max_prompt = cap
    inputs.max_new = _student_cap(config)
    inputs.decision = decision
    inputs.sampling = student["sampling"]
    inputs.signature = None
    inputs.bindings = {"config_sha256": config_sha, "f0b_sha256": inputs.f0b_sha, "f0a_sha256": f0a_sha,
                       "w1_local_sha256": _sha(tab_raw), "manifest_sha256": inputs.m.hashes["manifest"],
                       "train_sha256": gsm8k.TRAIN_SHA, "m0_sha256": _sha(decision_raw), "scope": mode,
                       "sampling_sha256": _sha(_canonical(inputs.sampling))}
    return inputs


def _student_cap(config):
    """The registered student cap (launch config grpo.max_new, from train.grpo.max_new) bounds bank generation and rows."""
    grpo = config.get("grpo")
    max_new = grpo.get("max_new") if isinstance(grpo, dict) else None
    if type(max_new) is not int or not 0 < max_new <= _STUDENT_NEW_MAX:
        _stale("config grpo.max_new")
    return max_new


def _w1_table(raw):
    try:
        lines = raw.decode("utf-8").splitlines()
        entries = [(canon, int(k), digest) for canon, k, digest in (line.split("\t") for line in lines)]
    except (UnicodeDecodeError, ValueError) as exc:
        raise SystemExit("BANK_STALE: local W1 table") from exc
    if (not entries or len(set(entries)) != len(entries)
            or any(not canon or not 1 <= k <= 5 or not re.fullmatch("[0-9a-f]{64}", digest)
                   for canon, k, digest in entries)):
        _stale("local W1 table entries")
    return frozenset(entries)


def _rtx_keys(root):
    fixture = _record(root / "tests" / "fixtures_v3.json")["samples"]["RTX_local_48"]
    units = fixture["units"]
    if (_sha("\n".join(units).encode("utf-8")) != fixture["unit_hash"]
            or fixture["bank_k0_sha256"] != manifest.HASH["bank_k0"]):
        _stale("registered local bank fixture")
    return [unit.split("\t", 1)[0] for unit in units if unit.endswith("\t0")]


def _select_student_keys(m, inputs):
    if inputs.rtx_keys is not None:
        keys = sorted(m.bank_k0, key=lambda key: (_sha(f"20261225|{key}".encode("utf-8")), key))[:8]
        if len(keys) != 8 or inputs.rtx_keys != keys:
            _stale("local bank k=0 reservation")
        return keys
    counts = {key: m.k.get(key) for key, split in m.split.items() if split == "bank"}
    if (any(type(k) is not int for k in counts.values())
            or Counter(counts.values()) != dict.fromkeys(range(6), 200)):
        _stale("operating bank reservation")
    return sorted(counts)


def _teacher_response(f2_path, f2):
    return _bound(f2_path.parent, f2.get("teacher_bank"), "teacher_bank", relative=True)


def teacher_bank(f2) -> str:
    """Return the registered original response path after verifying its bytes."""
    path = Path(f2)
    response, _ = _teacher_response(path, _record(path))
    return str(response)


def _read_sft_plan(f2_path, f2, f0b_sha):
    f1_path, f1_raw = _bound(f2_path.parent, f2.get("f1"), "F1", relative=True)
    f1 = _object(f1_raw, f1_path.name)
    _, calib_raw = _bound(f1_path.parent, f1.get("calib"), "calib", relative=True)
    if (type(f0b_sha) is not str or not re.fullmatch(r"[0-9a-f]{64}", f0b_sha)
            or _object(calib_raw, "calib").get("f0b_sha256") != f0b_sha):
        _stale("F1 calibration/F0b binding")
    _, plan_raw = _bound(f1_path.parent, f1.get("sft_plan"), "sft_plan.tsv", relative=True)
    try:
        lines = [line.split("\t") for line in plan_raw.decode("utf-8").splitlines()]
        if lines and lines[0] == ["key", "pos", "k_sft", "k_grpo", "spec_sft", "spec_grpo"]:
            lines = lines[1:]
        data = [(key, None if k_sft == "-" else int(k_sft))
                for key, _pos, k_sft, _k_grpo, _spec_sft, _spec_grpo in lines]
    except (ValueError, UnicodeDecodeError) as exc:
        raise SystemExit("BANK_STALE: sft_plan.tsv format") from exc
    if not data or len(dict(data)) != len(data) or any(not key for key, _ in data):
        _stale("sft_plan.tsv empty or duplicate canon")
    if any(k is not None and not 0 <= k <= 5 for _, k in data):
        _stale("sft_plan.tsv k_sft range")
    return dict(data), {"f1_sha256": _sha(f1_raw), "calib_sha256": _sha(calib_raw),
                        "sft_plan_sha256": _sha(plan_raw)}


def _used_keys(raw):
    keys = _array(raw, "used_keys")
    if any(type(key) is not str or not key for key in keys) or len(set(keys)) != len(keys):
        _stale("used_keys format")
    return set(keys)


def _teacher_rows(raw, evidence, used, sft_plan):
    by_canon, projection = {}, {}
    row_keys = set()
    for line in raw.splitlines():
        row = _object(line, "teacher response row")
        canon, key, k, sample = (row.get(name) for name in ("canon", "row_key", "k", "sample"))
        ids, kwargs, tokens = (row.get(name) for name in ("ids", "kwargs", "resp_ids"))
        if (type(canon) is not str or not canon or type(key) is not str or not key
                or type(k) is not int or not 0 <= k <= 5 or type(sample) is not int or not 0 <= sample <= 3
                or not _response_ids(tokens, _TEACHER_NEW)):
            _stale("teacher selection row fields")
        if canon in by_canon:
            _stale("teacher selection duplicate canon")
        if key in row_keys:
            _stale("teacher selection duplicate row_key")
        row_keys.add(key)
        if not isinstance(ids, list) or not isinstance(kwargs, list):
            _stale("teacher selection spec format")
        by_canon[canon] = row
        projection[canon] = {"canon": canon, "row_key": key, "k": k, "sample": sample,
                             "resp_ids_sha256": _sha(_canonical(tokens)), "spec_hash": specgen.spec_hash(ids, kwargs)}
    if not by_canon or set(by_canon) != used:
        _stale("teacher used_keys canon set")
    if any(sft_plan.get(canon) != row["k"] for canon, row in by_canon.items()):
        _stale("teacher sft_plan k_sft")
    if any(row["k"] == 0 and row["row_key"] != f"{canon}-k0" for canon, row in by_canon.items()):
        _stale("teacher k=0 row_key")
    if any(row["k"] > 0 and row["row_key"] != canon for canon, row in by_canon.items()):
        _stale("teacher positive-k row_key")
    if _canonical([projection[canon] for canon in sorted(projection)]) != _canonical(evidence):
        _stale("teacher selection projection")
    if any(len(row["ids"]) != row["k"] or len(row["kwargs"]) != row["k"]
           or any(type(iid) is not str or iid not in monitors.SPEC for iid in row["ids"])
           or any(not isinstance(kw, dict) for kw in row["kwargs"]) for row in by_canon.values()):
        _stale("teacher selection spec structure")
    return {proof["canon"]: by_canon[proof["canon"]] for proof in evidence}


def _read_adopted_rows(f2_path, f2, sft_plan, expected_used=None):
    _, responses = _teacher_response(f2_path, f2)
    _, selected_raw = _bound(f2_path.parent, f2.get("selection"), "selection", relative=True)
    _, used_raw = _bound(f2_path.parent, f2.get("used_keys"), "used_keys", relative=True)
    used = _used_keys(used_raw)
    if expected_used is not None and expected_used != used:
        _stale("teacher used_keys binding")
    rows = _teacher_rows(responses, _array(selected_raw, "selection"), used, sft_plan)
    return rows, {"teacher_bank_sha256": _sha(responses), "selection_sha256": _sha(selected_raw),
                  "used_keys_sha256": _sha(used_raw)}


def _read_sft_snapshot(f2_path, f2_raw, f0b_sha256):
    f2 = _object(f2_raw, f2_path.name)
    sft_plan, plan_shas = _read_sft_plan(f2_path, f2, f0b_sha256)
    rows, adoption_shas = _read_adopted_rows(f2_path, f2, sft_plan)
    k0_keys = frozenset(key for key, k in sft_plan.items() if k == 0)
    return rows, k0_keys, {"f2_sha256": _sha(f2_raw), "f0b_sha256": f0b_sha256, **plan_shas, **adoption_shas}


def read_sft_inputs(f2_path, f0b_sha256):
    """Return original adopted SFT rows, all planned k=0 keys, and verified input digests."""
    path = Path(f2_path)
    rows, k0_keys, bindings = _read_sft_snapshot(path, _read_bytes(path), f0b_sha256)
    return list(rows.values()), k0_keys, bindings


def _teacher_publication_bindings(bindings, m, config_sha):
    # F2 seals the F1, calibration and plan digests transitively; keep the existing on-disk fields.
    keys = ("f2_sha256", "f0b_sha256", "teacher_bank_sha256", "selection_sha256", "used_keys_sha256")
    published = {key: bindings[key] for key in keys}
    published.update(train_sha256=gsm8k.TRAIN_SHA, manifest_sha256=m.hashes["manifest"])
    if config_sha is not None:
        published["config_sha256"] = config_sha
    return published


def _read_teacher_publication(out, bindings, rows, clusters):
    complete = _record(out / "complete.json")
    if complete.get("bindings") != bindings:
        _stale("published teacher binding")
    table_raw = _read_bytes(out / "sft_donors.json")
    index, trajectories = _read_published_state(out / "states.npz", complete, table_raw)
    k_by_canon = {canon: row["k"] for canon, row in rows.items()}
    if index != {"kind": "teacher", "k": k_by_canon}:
        _stale("published teacher index")
    table = _object(table_raw, "sft_donors.json")
    if table.keys() != {row["row_key"] for row in rows.values()}:
        _stale("published teacher receiver keys")
    for canon, row in rows.items():
        if len(trajectories[canon][0]) != len(row["resp_ids"]) + 1:
            _stale("published teacher trajectory length")
        source = table[row["row_key"]]
        if type(source) is not str or k_by_canon.get(source) != row["k"]:
            _stale("published teacher donor canon or k")
        if canon not in clusters or source not in clusters or clusters[canon] == clusters[source]:
            _stale("published teacher donor cluster")
    return index, trajectories, table, complete


def read_prepared_teacher(run_dir, bindings, config_sha256):
    """Read a verified teacher publication for the exact approved inputs and config."""
    run_dir = Path(run_dir)
    config, config_sha = _config(run_dir)
    if config_sha != config_sha256:
        _stale("teacher config digest")
    try:
        inputs = _common_inputs(run_dir, config, config_sha)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError) as exc:
        raise SystemExit(f"BANK_STALE: teacher manifest: {exc.strerror}") from exc
    except SystemExit as exc:
        if str(exc).startswith(("MANIFEST_STALE:", "MANIFEST_BK2")):
            raise SystemExit(f"BANK_STALE: teacher manifest: {exc}") from exc
        raise
    f2_path, f2_raw = _bound(run_dir, inputs.source.get("f2"), "F2")
    rows, _, actual_bindings = _read_sft_snapshot(f2_path, f2_raw, inputs.f0b_sha)
    if bindings != actual_bindings:
        _stale("teacher SFT input bindings")
    expected = _teacher_publication_bindings(actual_bindings, inputs.m, config_sha)
    return _read_teacher_publication(run_dir / "teacher_bank", expected, rows, inputs.m.cluster)


def _prepare_teacher(run_dir):
    inputs = _read_teacher_inputs(run_dir)
    fz.assert_fresh(inputs.f0b, inputs.root, inputs.tok_dir)
    if hasattr(inputs, "source"):
        f2_path, f2_raw = _bound(run_dir, inputs.source.get("f2"), "F2")
        rows, _, input_bindings = _read_sft_snapshot(f2_path, f2_raw, inputs.f0b_sha)
    else:
        f2_path = inputs.f2
        f0b_sha = _sha(_read_bytes(inputs.f0b_path))
        f2_raw = _read_bytes(f2_path)
        f2 = _object(f2_raw, f2_path.name)
        rows, adoption_shas = _read_adopted_rows(f2_path, f2, inputs.sft_plan, getattr(inputs, "used_keys", None))
        input_bindings = {"f2_sha256": _sha(f2_raw), "f0b_sha256": f0b_sha, **adoption_shas}

    out = inputs.out
    states, table_path, complete = (out / name for name in ("states.npz", "sft_donors.json", "complete.json"))
    bindings = _teacher_publication_bindings(input_bindings, inputs.m, getattr(inputs, "config_sha", None))
    if complete.exists():
        _read_teacher_publication(out, bindings, rows, inputs.m.cluster)
        return

    tok = _load_student_tokenizer(inputs) if hasattr(inputs, "source") else inputs.tok
    index = {"kind": "teacher", "k": {canon: row["k"] for canon, row in rows.items()}}
    questions = {canon: value[0] for canon, value in
                 gsm8k.qa(sorted(rows), "sft", inputs.m, inputs.train_path).items()}
    profiles = {canon: donor.slot_profile(row["ids"], row["kwargs"]) for canon, row in rows.items()}
    table = {}
    for canon in sorted(rows):
        row = rows[canon]
        candidates = donor.balance(donor.candidates(index, row["k"], inputs.m.cluster[canon], "sft", inputs.m),
                                   profiles[canon], profiles)
        table[row["row_key"]] = donor.pick(
            SEED1["donor_seed"], "sft", row["row_key"], row["sample"], "sft", row["k"], candidates,
        )
    print(json.dumps({"donor_usage": donor.usage(("sft", row["k"], table[row["row_key"]]) for row in rows.values())},
                     sort_keys=True))
    state_raw = _state_bytes("teacher", rows, tok, questions)
    table_raw = _canonical(table)
    _atomic_bytes(states, state_raw)
    _atomic_bytes(table_path, table_raw)
    _atomic_bytes(complete, _canonical({"bindings": bindings, "state_sha256": _sha(state_raw),
                                        "sft_donors_sha256": _sha(table_raw)}))


def _unit_seed(canon, k, sample):
    return H(SEED1["bank"], "bank", canon, k, sample)


def _unit_of(row):
    if not isinstance(row, dict):
        _stale("response row must be an object")
    canon, k, sample = (row.get(key) for key in ("canon", "k", "sample"))
    if type(canon) is not str or type(k) is not int or type(sample) is not int:
        _stale("response unit fields")
    return canon, k, sample


def _approved_batches(raw, expected):
    if not isinstance(raw, list) or any(not isinstance(group, list) or not group for group in raw):
        _stale("batch plan structure")
    plan = []
    for group in raw:
        units = []
        for entry in group:
            if (not isinstance(entry, list) or len(entry) != 3 or type(entry[0]) is not str
                    or type(entry[1]) is not int or type(entry[2]) is not int):
                _stale("batch plan unit")
            units.append(tuple(entry))
        plan.append(units)
    flat = [unit for group in plan for unit in group]
    if len(flat) != len(expected) or set(flat) != expected:
        _stale("batch plan unit set")
    return plan


def _approved_plan(record, expected):
    original = record.get("plan")
    plan = _approved_batches(original, expected)
    if record.get("plan_sha256") != _sha(_canonical(original)):
        _stale("initial plan SHA")
    changes = record.get("batch_change", [])
    if not isinstance(changes, list):
        _stale("batch_change structure")
    previous = original
    for change in changes:
        if (not isinstance(change, dict) or change.get("before") != previous
                or type(change.get("reason")) is not str or not change["reason"]):
            _stale("batch_change binding")
        previous = change.get("after")
        plan = _approved_batches(previous, expected)
    return plan


def _signature_entries(record):
    entries = record.get("batch_execution")
    if not isinstance(entries, list):
        _stale("batch_execution structure")
    origins = {}
    for entry in entries:
        if not isinstance(entry, dict) or any(key not in entry for key in _SIGNATURE_FIELDS):
            _stale("batch_execution signature fields")
        signature = {key: entry[key] for key in _SIGNATURE_FIELDS}
        digest = entry.get("signature_sha256")
        if type(digest) is not str or digest != _sha(_canonical(signature)):
            _stale("batch_execution signature digest")
        if not isinstance(signature["batch"], list) or not signature["batch"]:
            _stale("batch_execution batch structure")
        approved = {}
        for slot in signature["batch"]:
            if not isinstance(slot, dict):
                _stale("batch_execution slot structure")
            unit, n_tok = slot.get("unit"), slot.get("n_tok")
            if (not isinstance(unit, list) or len(unit) != 3 or type(unit[0]) is not str
                    or type(unit[1]) is not int or type(unit[2]) is not int
                    or type(n_tok) is not int or n_tok < 1 or tuple(unit) in approved):
                _stale("batch_execution slot unit or n_tok")
            approved[tuple(unit)] = n_tok
        origins[digest] = (signature, approved)
    return origins


def _check_rows(units, expected, origins, cap):
    for unit, row in units.items():
        if unit not in expected:
            _stale("saved response unit outside reservation")
        runio.check_seed(row, _unit_seed(*unit))
        planned = expected[unit]
        if (row.get("prompt_protocol") != "self" or type(row.get("response")) is not str
                or not _response_ids(row.get("resp_ids"), cap) or row.get("ids") != planned["ids"]
                or row.get("kwargs") != planned["kwargs"] or row.get("spec_hash") != planned["spec_hash"]
                or row.get("finished") is not content.finished(row["resp_ids"])):
            _stale("saved response or specification")
        digest = row.get("signature_sha256")
        origin = origins.get(digest) if type(digest) is str else None
        if origin is None or origin[1].get(unit) != planned["n_tok"]:
            _stale("saved response signature unit or n_tok reference")


def _resume_units(log, run_json, expected, origins, cap):
    if not log.exists():
        return runio.done_units(log, _unit_of)["units"]
    # done_units may cut the tail before returning. Validate the surviving
    # rows on a private copy before replacing the response log.
    with tempfile.TemporaryDirectory(prefix="resume-", dir=log.parent) as directory:
        staged = Path(directory) / log.name
        shutil.copyfile(log, staged)
        try:
            progress = runio.done_units(staged, _unit_of)
        except SystemExit as exc:
            if isinstance(exc.code, str) and str(staged) in exc.code:
                raise SystemExit(exc.code.replace(str(staged), str(log), 1)) from exc
            raise
        units = progress["units"]
        _check_rows(units, expected, origins, cap)
        if progress["truncated_tail"]:
            # Bind the recovery record to the source snapshot before the cut.
            # Retrying a failed replacement reuses the same durable record.
            entry = {"count": progress["truncated_tail"], "source_sha256": _file_sha(log)}
            history = _record(run_json).get("truncated_tail")
            last = history[-1] if isinstance(history, list) and history else None
            if not isinstance(last, dict) or last.get("source_sha256") != entry["source_sha256"]:
                runio.record_run(run_json, "truncated_tail", entry)
            os.replace(staged, log)
        return units


def _complete_rows(raw, expected, origins, cap):
    rows = [_object(line, "responses.jsonl") for line in raw.splitlines()]
    units = {_unit_of(row): row for row in rows}
    if not raw.endswith(b"\n") or len(rows) != len(units) or set(units) != expected.keys():
        _stale("published response unit set")
    _check_rows(units, expected, origins, cap)
    return units


def _verified_published(out, bindings, expected, origins, raw, cap):
    states, complete = (out / name for name in ("states.npz", "complete.json"))
    record = _record(complete)
    index, _ = load_bank(states)
    if (record.get("bindings") != bindings or record.get("log_sha256") != _sha(raw)
            or index != {"kind": "student", "k": {canon: k for canon, k, _ in expected}}):
        _stale("published student binding")
    _complete_rows(raw, expected, origins, cap)


def _runtime_signature(inputs, model):
    if inputs.signature is not None:
        return inputs.signature
    from cmsi import grpo  # grpo imports this module.

    # The registered environment has one device. NVML opens it in this process
    # by the CUDA UUID, so the audited parent starts no nvidia-smi.
    cuda_index = torch.cuda.current_device()
    device = torch.device("cuda", cuda_index)
    props = torch.cuda.get_device_properties(device)
    with devsel._bound_nvml(device) as (identity, _):
        pass
    driver = grpo._cuda_driver_version(device, props)
    placed = torch.device(model.device)
    if torch.cuda.device_count() != 1 or cuda_index != 0 or placed.type != "cuda" or placed.index not in (None, 0):
        _stale("CUDA/NVML device mismatch")
    rev = inputs.root / "REVISION"
    revision = (rev.read_text(encoding="utf-8").strip() if rev.is_file() else
                subprocess.run(["git", "rev-parse", "HEAD"], cwd=inputs.root, check=True,
                               capture_output=True, text=True).stdout.strip())
    backend = model.config._attn_implementation
    if backend != "eager":
        _stale("student generation backend")
    software = {package: version(package) for package in ("torch", "transformers", "tokenizers", "peft")}
    software.update(revision=revision, python=platform.python_version(), cuda=torch.version.cuda,
                    driver=driver, dtype=str(model.dtype), backend=backend)
    return {"device": identity, "software": software, "engine": "hf_eager"}


def _generation_failed(exc, run_json, batch, nvml_before, measure):
    code = str(exc.code).partition(":")[0]
    if code == "MARKER_SAMPLED" and hasattr(exc, "sampled_rows"):
        runio.record_run(run_json, "marker_sampled", {"rows": [
            {"unit": batch[i], "resp_ids": tokens} for i, tokens in exc.sampled_rows.items()
        ]})
    if code == "CACHE_LEAK" and hasattr(exc, "alloc_before"):
        metrics = measure()
        runio.record_run(run_json, "cache_leak", {
            "alloc_before": exc.alloc_before, "alloc_after": exc.alloc_after,
            "device_used_before": nvml_before["device_used"], "device_used": metrics["used"],
            "device_total": metrics["total"],
        })


def _generate_batch(model, mods, tok, batch, expected, inputs, run_json, f, total, pool):
    timing = {}
    rows = [expected[unit] for unit in batch]
    prompts = [row["prompt"] for row in rows]
    seeds = [_unit_seed(*unit) for unit in batch]
    # The producer's own prefix state, built from the same specification as _trajectory.
    specs = [monitors.monitor_spec(row["ids"], specgen.bind_question(row["ids"], row["kwargs"], row["question"]),
                                   "train")[:2] for row in rows]
    source = statesrc.MonitorSource(specs, tok, pool=pool)
    # NVML in this process: the audited parent starts no nvidia-smi.
    with devsel._bound_nvml(torch.device("cuda", 0)) as (_, measure):
        nvml_before = {"device_used": measure()["used"]}
        try:
            texts, ids = inject.generate(
                model, tok, prompts, source=source, mods=mods, max_new_tokens=inputs.max_new,
                sampling=inputs.sampling, unit_seeds=seeds, timing=timing,
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise _oom(exc) from exc
        except SystemExit as exc:
            _generation_failed(exc, run_json, batch, nvml_before, measure)
            raise
        metrics = measure()
    if (not isinstance(texts, list) or not isinstance(ids, list)
            or len(texts) != len(batch) or len(ids) != len(batch)
            or any(type(text) is not str for text in texts) or any(not _response_ids(row, inputs.max_new) for row in ids)):
        _stale("generation result lists")
    used, device_total = metrics["used"], metrics["total"]
    if type(used) is not int or type(device_total) is not int or not 0 <= used <= device_total or device_total == 0:
        raise OSError("invalid NVML device memory accounting")
    reserved = torch.cuda.max_memory_reserved()
    try:
        batchplan.check_reserved(reserved, f, total, used, device_total=device_total)
    except SystemExit as exc:
        if exc.code == "EVAL_MEM_EXCEEDED":
            exc.data = {"oom": False, "reserved": reserved, "device_used": used, "device_total": device_total,
                        "total": total, "f": f}
        raise
    timing.update(peak_allocated=torch.cuda.max_memory_allocated(), cuda_total=total)
    return texts, ids, seeds, timing


def _oom(exc):
    err = SystemExit(f"EVAL_MEM_EXCEEDED: {exc}")
    err.data = {"oom": True, "exception": type(exc).__name__}
    return err


def _regenerate_remaining(plan, units, expected, origins, run_json, log, loader, tok, inputs, f, total, pool):
    model = mods = runtime = None
    for batch in plan:
        if all(unit in units for unit in batch):
            continue
        torch.cuda.reset_peak_memory_stats()
        if model is None:
            try:
                model, mods = loader()
            except torch.cuda.OutOfMemoryError as exc:
                raise _oom(exc) from exc
            runtime = _runtime_signature(inputs, model)
        texts, ids, seeds, timing = _generate_batch(model, mods, tok, batch, expected, inputs, run_json, f, total, pool)
        signature = {**runtime, "batch": [{"unit": list(unit), "n_tok": expected[unit]["n_tok"]} for unit in batch]}
        digest = _sha(_canonical(signature))
        regenerated = dict(zip(batch, ids, strict=True))
        groups = defaultdict(dict)
        for unit in batch:
            if unit in units:
                old = units[unit]
                groups[old["signature_sha256"]][unit] = old["resp_ids"]
        differences = []
        for before, stored in groups.items():
            delta = runio.verify_batch(stored, regenerated, before == digest)
            if delta:
                differences.append({"before": origins[before][0], "after": signature, "units": delta})
        append = {}
        for unit, text, response_ids, seed in zip(batch, texts, ids, seeds, strict=True):
            if unit in units:
                continue
            prepared = expected[unit]
            append[unit] = {
                "canon": unit[0], "k": unit[1], "sample": unit[2], "seed": seed,
                "response": text, "resp_ids": response_ids, "finished": content.finished(response_ids),
                "prompt_protocol": "self", "signature_sha256": digest,
                "ids": prepared["ids"], "kwargs": prepared["kwargs"], "spec_hash": prepared["spec_hash"],
            }
        for diff in differences:
            runio.record_run(run_json, "resume_token_mismatch", diff)
        runio.record_run(run_json, "batch_execution", {**signature, "signature_sha256": digest, "timing": timing})
        runio.append_jsonl(log, append.values())
        units.update(append)


def _publish_student(out, units, expected, tok, questions, bindings):
    log, run, state, complete = (out / name for name in ("responses.jsonl", "run.json", "states.npz", "complete.json"))
    if units.keys() != expected.keys():
        _stale("incomplete reservation")
    binding = {"log_sha256": _sha(_read_bytes(log)), "bindings": bindings}
    if state.exists():
        binding["state_sha256"] = _sha(_read_bytes(state))
        pending = _record(run).get("publication", [])
        if (not isinstance(pending, list) or not pending or not isinstance(pending[-1], dict)
                or any(pending[-1].get(key) != value for key, value in binding.items())):
            _stale("pending student publication")
    else:
        raw = _state_bytes("student", {unit[0]: row for unit, row in units.items()}, tok, questions)
        binding["state_sha256"] = _sha(raw)
        runio.record_run(run, "publication", binding)
        _atomic_bytes(state, raw)
    _atomic_bytes(complete, _canonical(binding))
    return str(state)


def _prepare_student_rows(inputs, tok, keys, questions):
    prepare = getattr(w1, "prepare_self_row", None)
    if prepare is None:
        raise NotImplementedError("prepare_self_row")
    rows = {}
    for canon in keys:
        k = inputs.m.k[canon]
        ids, kwargs = specgen.spec(canon, k) if k else ([], [])
        row = {"canon": canon, "k": k, "sample": 0, "question": questions[canon], "protocol": "self",
               "ids": ids, "kwargs": kwargs, "spec_hash": specgen.spec_hash(ids, kwargs)}
        prepared = prepare(row, "student_bank", PRODUCER, inputs.f0b, inputs.tab, tok)
        if (not isinstance(prepared, dict) or type(prepared.get("prompt")) is not str
                or type(prepared.get("n_tok")) is not int or prepared["n_tok"] < 1):
            _stale("WS2 prepared row")
        rows[(canon, k, 0)] = {**row, "prompt": prepared["prompt"], "n_tok": prepared["n_tok"]}
    return rows


def _run_student(loader, tokenizer, inputs, out, sft_sha, audit=None):
    if audit is not None:
        from cmsi import mathif_eval
        mathif_eval._fresh_audited(inputs.f0b, inputs.root, inputs.tok_dir, audit)
    else:
        fz.assert_fresh(inputs.f0b, inputs.root, inputs.tok_dir)
    torch.set_num_threads(2)
    try:
        f = float(os.environ["CMSI_F"])
        group, active = os.environ["CMSI_GROUP"], int(os.environ["CMSI_N_ALIVE"])
        procs = int(os.environ["CMSI_PROCS"])  # launch sets 0 without a monitor pool
    except (KeyError, ValueError) as exc:
        raise SystemExit("FRACTION_MISMATCH: missing or invalid launch environment") from exc
    boot.assert_fraction(group, active, f)
    if group != "G_bank" or active != 1:
        raise SystemExit("FRACTION_MISMATCH: student bank requires G_bank and one arm")
    if procs and audit is None and os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("FRACTION_MISMATCH: monitor pool requires OMP_NUM_THREADS=1")
    boot.assert_alloc_conf()
    torch.cuda.set_per_process_memory_fraction(f)

    keys = _select_student_keys(inputs.m, inputs)
    questions = {canon: value[0] for canon, value in
                 gsm8k.qa(keys, "student_bank", inputs.m, inputs.train_path).items()}
    tok = tokenizer()
    expected = _prepare_student_rows(inputs, tok, keys, questions)
    if any(row["n_tok"] > inputs.max_prompt for row in expected.values()):
        raise SystemExit("PROMPT_TOO_LONG")
    log, run_json, complete = (out / name for name in ("responses.jsonl", "run.json", "complete.json"))
    bindings = {**inputs.bindings, "sft_done_sha256": sft_sha}
    total = torch.cuda.mem_get_info()[1]
    if not run_json.exists():
        if complete.exists() or log.exists() or (out / "states.npz").exists():
            _stale("missing initial plan for existing state")
        decision = inputs.decision
        plan, digest = batchplan.plan_eval(list(expected.values()), decision["phases"]["student_bank"]["f_plan"],
                                          total, 0, decision["B_eval"], inputs.max_prompt, inputs.max_new)
        _atomic_bytes(run_json, _canonical({"plan": plan, "plan_sha256": digest, "bindings": bindings,
                                           "alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
                                           "prompt_protocol": "self", "sampling": inputs.sampling,
                                           "batch_execution": []}))

    record = _record(run_json)
    if record.get("bindings") != bindings or record.get("sampling") != inputs.sampling:
        _stale("student run input binding")
    plan = _approved_plan(record, set(expected))
    origins = _signature_entries(record)
    if complete.exists():
        _verified_published(out, bindings, expected, origins, _read_bytes(log), inputs.max_new)
        return str(out / "states.npz")
    if (out / "states.npz").exists():
        # A durable state candidate can only follow a complete log. Recover
        # the completion marker without truncating or replaying that log.
        units = _complete_rows(_read_bytes(log), expected, origins, inputs.max_new)
        return _publish_student(out, units, expected, tok, questions, bindings)
    units = _resume_units(log, run_json, expected, origins, inputs.max_new)
    # Monitor pool lifetime as in cmsi/evalrun.py _execution; the audited L parent supplies its own pool (grpo).
    pool = None
    if procs:
        if audit is not None:
            from cmsi import grpo  # grpo imports this module.
            pool = grpo._managed_monitor_pool(audit, procs, initializer=statesrc._init_worker, initargs=(tok,))
        else:
            pool = statesrc._make_monitor_pool(procs, tok)
    try:
        _regenerate_remaining(plan, units, expected, origins, run_json, log, loader, tok, inputs, f, total, pool)
    except BaseException:
        if pool:
            # The audited L pool has close/join only (grpo._close_audit_pool); keep the original error.
            getattr(pool, "terminate", pool.close)()
        raise
    else:
        if pool:
            pool.close()
    finally:
        if pool:
            pool.join()
    return _publish_student(out, units, expected, tok, questions, bindings)


def _student_invocation(run_dir):
    config, config_sha = _config(run_dir)
    _student_config(config)
    checkpoint, sft_sha = _sft_checkpoint(run_dir, config, config_sha)
    inputs = _read_student_inputs(run_dir)
    if getattr(inputs, "config_sha", config_sha) != config_sha:
        _stale("config changed while opening the student bank")
    inputs.checkpoint = checkpoint
    return inputs, sft_sha


def build_student_bank(model, mods, tok, m, out, audit=None) -> str:
    """Build or validate the registered student bank using a loaded producer model, its modulators and tokenizer."""
    out = Path(out).absolute()
    root = next((path for path in out.parents if (path / "config.json").is_file()), None)
    if root is None:
        _stale("student bank config.json not found")
    inputs, sft_sha = _student_invocation(root)
    if inputs.m.hashes != m.hashes:
        _stale("student bank manifest binding")
    if m is not inputs.m and m.bank_k0 != inputs.tab["k0_keys"]:
        raise SystemExit("F0_STALE: bank_k0")
    inputs.m = m
    return _run_student(lambda: (model, mods), lambda: tok, inputs, out, sft_sha, audit)


def _main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m cmsi.bank")
    parser.add_argument("action", choices=("prepare-teacher", "student"))
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.run_dir
    if not root.is_absolute():
        parser.error("--run-dir must be absolute")
    teacher = args.action == "prepare-teacher"
    exit_path = root / ("teacher_bank" if teacher else PRODUCER) / "exit.json"
    if exit_path.exists():
        return 1
    try:
        if teacher:
            _prepare_teacher(root)
        else:
            inputs, sft_sha = _student_invocation(root)
            _run_student(lambda: _load_student_model(inputs), lambda: _load_student_tokenizer(inputs),
                         inputs, (root / STATES).parent, sft_sha)
    except SystemExit as exc:
        code, _, detail = str(exc.code).partition(":")
        if code not in _CODES:
            raise
        info = {"code": code, "detail": detail.lstrip(), **getattr(exc, "data", {})}
        _atomic_bytes(exit_path, _canonical(info))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
