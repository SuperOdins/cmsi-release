"""Selection of teacher responses for supervised fine-tuning."""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from itertools import accumulate
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType

from cmsi import calib, content, engine_sig, manifest, specgen, witness


_INVALID = "CALIB_INVALID"
_LAYERS = range(6)
_POSITIVE = range(1, 6)
_SAMPLES = range(4)
_F2_ROWS = ("selection", "used_keys", "teacher_bank", "grpo_rows")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _require(condition, code=_INVALID):
    if not condition:
        raise SystemExit(code)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(value):
    return type(value) is str and _DIGEST.fullmatch(value) is not None


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _key(value):
    return type(value) is str and bool(value) and not any(char in value for char in "\0\t\r\n")


def _canon(value):
    return _key(value) and not value.endswith("-k0")


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _jsonl(rows):
    return b"".join(_canonical(row) + b"\n" for row in rows)


def _candidates(m):
    keys = tuple(m.sft_cand)
    _require(all(map(_key, keys)))
    m.guard(keys, "main")
    _require(all(map(_canon, keys)) and len(set(keys)) == len(keys))
    _require(list(keys) == sorted(keys, key=lambda key: (_sha(f"20261128|{key}".encode()), key)))
    for pos, key in enumerate(keys):
        k_grpo = m.k_grpo.get(key)
        _require(m.split.get(key) == "sft_cand" and _key(m.cluster.get(key)))
        _require(type(k_grpo) is int and k_grpo == 1 + pos % 5)
    return keys


def _spec_shape(ids, kwargs, k):
    return (type(ids) is list and type(kwargs) is list and len(ids) == k == len(kwargs)
            and all(type(name) is str for name in ids) and all(type(arg) is dict for arg in kwargs))


def _st_lookup(keys, rows, f0a, code=_INVALID):
    _require(type(f0a) is dict, code)
    tables = f0a.get("tables")
    table = tables.get("st") if type(tables) is dict else None
    _require(type(table) is dict and type(table.get("n")) is int and table["n"] == len(rows), code)
    _require(f0a.get("spec0_hash") == specgen.SPEC0_HASH, code)
    index = {}
    for row in rows:
        _require(type(row) is dict, code)
        key, k = row.get("key"), row.get("k")
        _require(_canon(key) and _integer(k, 1, 5) and _digest(row.get("spec_hash")), code)
        _require(_spec_shape(row.get("ids"), row.get("kwargs"), k), code)
        index[key, k] = row["spec_hash"]
    _require(index.keys() == {(key, k) for key in keys for k in _POSITIVE}, code)
    try:
        digest = witness.table_sha(rows)
    except (TypeError, ValueError):
        raise SystemExit(code) from None
    _require(table.get("sha") == digest, code)
    return index


def _w2(m, table, key, k):
    digest = table[key, k]
    _require((key, k, digest) in m.local_passes)
    return digest


def make_plan(m, n_k, t) -> list:
    """Reserve consecutive blocks and retain every candidate's original GRPO position."""
    _require(type(t) is int and t in (150, 200))
    _require(isinstance(n_k, Sequence) and len(n_k) == 6
             and all(type(n) is int and n >= t for n in n_k) and sum(n_k) <= len(m.sft_cand))
    keys = _candidates(m)
    table = _st_lookup(keys, m.st_rows, m.f0a)
    ends = tuple(accumulate(n_k))
    plan = []
    for pos, key in enumerate(keys):
        k_sft = next((k for k, end in enumerate(ends) if pos < end), None)
        k_grpo = m.k_grpo[key]
        if k_sft in _POSITIVE:
            spec_sft = _w2(m, table, key, k_sft)
        else:
            spec_sft = specgen.SPEC0_HASH if k_sft == 0 else "-"
        plan.append({"key": key, "pos": pos, "k_sft": k_sft, "k_grpo": k_grpo,
                     "spec_sft": spec_sft, "spec_grpo": _w2(m, table, key, k_grpo),
                     "t": t, "cluster": m.cluster[key]})
    return plan


def _plan_blocks(plan):
    _require(type(plan) is list and bool(plan) and type(plan[0]) is dict)
    t = plan[0].get("t")
    _require(type(t) is int and t in (150, 200))
    blocks = [[] for _ in _LAYERS]
    seen = set()
    prev = 0
    for pos, row in enumerate(plan):
        _require(type(row) is dict and "k_sft" in row)
        key, k = row.get("key"), row["k_sft"]
        _require(_canon(key) and key not in seen and _key(row.get("cluster")))
        _require(type(row.get("pos")) is int and row["pos"] == pos
                 and type(row.get("t")) is int and row["t"] == t)
        _require(type(row.get("k_grpo")) is int and row["k_grpo"] == 1 + pos % 5
                 and _digest(row.get("spec_grpo")))
        _require(k is None or _integer(k, 0, 5))
        layer = 6 if k is None else k
        _require(prev <= layer)
        prev = layer
        seen.add(key)
        spec = row.get("spec_sft")
        if k in _POSITIVE:
            _require(_digest(spec))
        else:
            _require(spec == ("-" if k is None else specgen.SPEC0_HASH))
        if k is not None:
            blocks[k].append(row)
    _require(all(len(block) >= t for block in blocks))
    return blocks, t


def _main_unit(row, assigned):
    _require(type(row) is dict and row.get("phase") == "main" and _canon(row.get("canon")))
    plan_row = assigned.get(row["canon"])
    _require(plan_row is not None and _integer(row.get("k"), 0, 5)
             and row["k"] == plan_row["k_sft"] and _integer(row.get("sample"), 0, 3))
    return plan_row


def _check_saved_row(row, plan_row):
    key, k = row["canon"], row["k"]
    _require(row.get("row_key") == (f"{key}-k0" if k == 0 else key))
    ids, kwargs, declared = row.get("ids"), row.get("kwargs"), row.get("spec_hash")
    _require(_spec_shape(ids, kwargs, k))
    try:
        computed = specgen.spec_hash(ids, kwargs)
    except (ValueError, TypeError):
        raise SystemExit(_INVALID) from None
    _require(declared == computed and computed == plan_row["spec_sft"])
    accepted, tokens = row.get("accept"), row.get("resp_ids")
    _require(type(accepted) is bool and type(row.get("prompt")) is str
             and row.get("prompt_protocol") == "self")
    _require(type(tokens) is list and 1 <= len(tokens) <= 768
             and all(type(token) is int and token >= 0 for token in tokens))
    _require(content.finished(tokens) or (not accepted and len(tokens) == 768))


def _passed_layers(plan, results):
    """Validate saved units, then list each layer's first acceptable samples over its processed prefix."""
    blocks, t = _plan_blocks(plan)
    _require(type(results) is list)
    assigned = {row["key"]: row for block in blocks for row in block}
    for row in results:
        _main_unit(row, assigned)

    units = defaultdict(dict)
    for row in results:
        samples = units[row["canon"]]
        _require(row["sample"] not in samples, "DUP_UNIT")
        samples[row["sample"]] = row
    for row in results:
        _check_saved_row(row, assigned[row["canon"]])

    layers = []
    for block in blocks:
        complete = sum(row["key"] in units for row in block)
        passed = []
        for plan_row in block[:complete]:
            samples = units.get(plan_row["key"])
            _require(samples is not None and samples.keys() == set(_SAMPLES))
            first = next((samples[i] for i in _SAMPLES if samples[i]["accept"]), None)
            if first is not None:
                passed.append(first)
        layers.append((complete == len(block), passed))
    return assigned, t, layers


def _two_pass(passed, caps, t):
    _require(isinstance(caps, Mapping))
    counts = Counter()
    first = []
    for row in passed:
        names = set(row["ids"])
        _require(all(type(caps.get(name)) is int for name in names))
        if len(first) < t and all(counts[name] < caps[name] for name in names):
            first.append(row)
            counts.update(names)
    taken = {id(row) for row in first}
    second = [row for row in passed if id(row) not in taken][:t - len(first)]
    return first, second


def select_used(plan, results, *, caps=None) -> list:
    """Select the first acceptable sample of the first t acceptable canons per layer.

    caps ({k: {type: cap}}, k=1..5) applies the registered two-pass rule to fully processed layers
    and returns each layer in plan position order. k=0 keeps the first-t rule. None is the prior rule.
    """
    assigned, t, layers = _passed_layers(plan, results)
    selected = []
    short = []
    for k, (complete, passed) in enumerate(layers):
        if caps is None or k == 0:
            chosen = passed[:t]
        else:
            _require(complete and isinstance(caps, Mapping))
            first, second = _two_pass(passed, caps.get(k), t)
            taken = {id(row) for row in first + second}
            chosen = [row for row in passed if id(row) in taken]
        if len(chosen) < t:
            short.append(complete)
        selected.append(chosen)
    if short:
        raise SystemExit("SFT_TARGET_SHORT" if any(short) else _INVALID)
    for chosen in selected:
        _require(len({assigned[row["canon"]]["cluster"] for row in chosen}) >= 2, "DONOR_EMPTY")
    return [row for chosen in selected for row in chosen]


def type_caps(context, t) -> dict:
    """k=1..5 type caps ceil(t*c/N): c counts sft_cand keys whose k spec contains the type, N = |sft_cand|."""
    _require(type(t) is int and t in (150, 200))
    keys = _candidates(context)
    rows = context.st_rows
    _st_lookup(keys, rows, context.f0a)
    counts = {k: Counter() for k in _POSITIVE}
    for row in rows:
        counts[row["k"]].update(set(row["ids"]))
    names = sorted(set().union(*counts.values()))
    n = len(keys)
    return {"N": n, "t": t,
            "counts": {k: {name: counts[k][name] for name in names} for k in _POSITIVE},
            "caps": {k: {name: -(-t * counts[k][name] // n) for name in names} for k in _POSITIVE}}


def cap_report(plan, results, caps) -> dict:
    """Per layer: first- and second-pass counts, type cap, selected count and excess over the cap."""
    _, t, layers = _passed_layers(plan, results)
    report = {"N": caps["N"], "t": caps["t"], "layers": {}}
    for k in _POSITIVE:
        first, second = _two_pass(layers[k][1], caps["caps"][k], t)
        selected = Counter(name for row in first + second for name in set(row["ids"]))
        report["layers"][str(k)] = {
            "first": len(first), "second": len(second),
            "second_keys": sorted(row["canon"] for row in second),
            "types": {name: {"count": caps["counts"][k][name], "cap": cap, "selected": selected[name],
                             "over": max(0, selected[name] - cap)}
                      for name, cap in caps["caps"][k].items()},
        }
    return report


def grpo_rows(m, used) -> list:
    """Return the exact candidate complement, in original position order."""
    _require(type(used) is list and all(map(_key, used)))
    keys = _candidates(m)
    m.guard(used, "main")
    adopted = set(used)
    _require(len(adopted) == len(used) and adopted.issubset(keys))
    table = _st_lookup(keys, m.st_rows, m.f0a)
    result = []
    for key in keys:
        if key not in adopted:
            k = m.k_grpo[key]
            result.append({"key": key, "k_grpo": k, "spec_hash": _w2(m, table, key, k)})
    return result


def _plan_bytes(plan):
    _plan_blocks(plan)
    return "\n".join(
        f"{row['key']}\t{row['pos']}\t{'-' if row['k_sft'] is None else row['k_sft']}\t"
        f"{row['k_grpo']}\t{row['spec_sft']}\t{row['spec_grpo']}"
        for row in plan
    ).encode("utf-8")


def _selection_artifacts(used_rows):
    ordered = sorted(used_rows, key=lambda row: row["canon"])
    evidence = [
        {**{field: row[field] for field in ("canon", "row_key", "k", "sample", "spec_hash")},
         "resp_ids_sha256": _sha(_canonical(row["resp_ids"]))}
        for row in ordered
    ]
    return {"selected_rows.json": _canonical(evidence),
            "used_keys_v3.json": _canonical([row["canon"] for row in ordered]),
            "teacher_bank.jsonl": _jsonl(used_rows)}


def _grpo_bytes(rows):
    return _jsonl(rows)


@dataclass(frozen=True)
class _PlanContext:
    sft_cand: tuple
    split: Mapping
    cluster: Mapping
    k_grpo: Mapping
    guard: Callable[[Sequence[str], str], None]
    local_passes: frozenset
    _st_rows: tuple
    _f0a: dict
    attempt_id: str
    rev: int
    paths: Mapping
    f1_sha256: str | None = None
    plan: tuple = ()
    target: int | None = None

    @property
    def st_rows(self):
        return deepcopy(self._st_rows)

    @property
    def f0a(self):
        return deepcopy(self._f0a)


def _json_value(raw, kind, code=_INVALID):
    def pairs(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("duplicate JSON member")
        return obj

    def nonfinite(_token):
        raise ValueError("nonfinite JSON token")

    def finite_float(token):
        value = float(token)
        if not math.isfinite(value):
            nonfinite(token)
        return value

    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=nonfinite,
                           parse_float=finite_float)
    except (AttributeError, ValueError, RecursionError):
        raise SystemExit(code) from None
    _require(type(value) is kind, code)
    return value


def _path_under(root, spelling, code, *, base=None):
    """Resolve a registered relative spelling, retaining the attempt root boundary."""
    _require(type(spelling) is str and bool(spelling) and "\0" not in spelling, code)
    for path in (PureWindowsPath(spelling), PurePosixPath(spelling)):
        _require(not path.anchor, code)
        _require(path.parts and ".." not in path.parts, code)
        _require(not any(part.endswith((".", " ")) for part in path.parts), code)
    try:
        resolved = ((root if base is None else base) / spelling).resolve()
    except (ValueError, RuntimeError):
        raise SystemExit(code) from None
    _require(resolved != root and resolved.is_relative_to(root), code)
    return resolved


def _read(path, code):
    try:
        return path.read_bytes()
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        raise SystemExit(code) from None


class _AttemptReader:
    """Read local roles from a single registration snapshot. Remote references stay opaque."""

    _stages = ("f0a", "w1", "f0b", "calib", "f1", "f2")
    _children = ("st", "local_passes", "cal1_open", "sft_plan", *_F2_ROWS)
    _opening = ("cal1_open", "calib", "f1", "f2")

    def __init__(self, root):
        self.root = Path(root).resolve()
        attempt_path = _path_under(self.root, "attempt.json", _INVALID)
        self.raw = {"attempt": _read(attempt_path, _INVALID)}
        self.record = _json_value(self.raw["attempt"], dict)
        self.rev = self.record.get("rev")
        self.attempt_id = self.record.get("attempt_id")
        _require(_integer(self.rev, 0, 3) and _key(self.attempt_id))
        self.paths = self.record.get("paths")
        self.shas = self.record.get("shas")
        _require(type(self.paths) is dict and type(self.shas) is dict)

        self.resolved = {role: _path_under(self.root, self.paths.get(role), _INVALID)
                         for role in self._opening}
        self.existing = {role for role, path in self.resolved.items() if path.exists()}
        # Completion of F2 is authorized by run.json, never by the envelope.
        registered = self.shas.keys() - {"f2"}
        self.opened = bool((self.existing | registered).intersection(self._opening))
        self.f0_code = _INVALID if self.opened else "F0_STALE"
        self.w1_code = _INVALID if self.opened else "W1_STALE"

        for role in ("manifest", *self._stages, *self._children):
            if role not in self.resolved:
                path = _path_under(self.root, self.paths.get(role), self.code(role))
                self.resolved[role] = path
                if role != "manifest" and path.exists():
                    self.existing.add(role)
        _require(len(self.resolved) == len(set(self.resolved.values())))
        _require(attempt_path not in self.resolved.values())
        self.evidence = self.existing | registered

    def code(self, role):
        if role in ("manifest", "f0a", "st"):
            return self.f0_code
        if role in ("w1", "local_passes", "f0b"):
            return self.w1_code
        return _INVALID

    def missing(self, role, later):
        if role in self.evidence:
            _require(role in self.existing and role in self.shas, self.code(role))
            return False
        _require(not self.evidence.intersection(later))
        return True

    def read(self, role):
        if role not in self.raw:
            code = self.code(role)
            digest = self.shas.get(role)
            _require(_digest(digest), code)
            data = _read(self.resolved[role], code)
            _require(_sha(data) == digest, code)
            self.raw[role] = data
        return self.raw[role]

    def record_at(self, role):
        return _json_value(self.read(role), dict, self.code(role))

    def completion(self):
        path = _path_under(self.root, "run.json", _INVALID)
        _require(path not in self.resolved.values())
        if not path.exists():
            return None
        self.raw["run"] = _read(path, _INVALID)
        run = _json_value(self.raw["run"], dict)
        if "completion" not in run:
            return None
        value = run["completion"]
        _require(type(value) is dict and run.get("attempt_id", self.attempt_id) == self.attempt_id)
        return value

    def result(self, phase, context):
        return phase, context, MappingProxyType(self.raw)


def _local_passes(reader, w1):
    raw = reader.read("local_passes")
    code = reader.w1_code
    _require(w1.get("table_sha") == _sha(raw), code)
    try:
        lines = raw.decode("utf-8").split("\n") if raw else []
    except UnicodeError:
        raise SystemExit(code) from None
    _require(lines == sorted(set(lines)), code)
    triples = set()
    for line in lines:
        fields = line.split("\t")
        _require(len(fields) == 3, code)
        key, k, digest = fields
        _require(_canon(key) and k in ("1", "2", "3", "4", "5") and _digest(digest), code)
        triples.add((key, int(k), digest))
    for name, count in (("n", len(triples)), ("lines", len(triples)),
                        ("n_pass", len(triples)), ("n_fail", 0)):
        _require(type(w1.get(name)) is int and w1[name] == count, code)
    return frozenset(triples)


def _f0b_context(reader, m, f0a, st, triples, f0b):
    code = reader.w1_code
    passes = f0b.get("passes")
    local = passes.get("local") if type(passes) is dict else None
    _require(type(local) is dict, code)
    # W1 writes a basename and bank interprets it relative to the certificate.
    f0b_parent = (reader.root / reader.paths["f0b"]).parent
    local_path = _path_under(reader.root, local.get("ref"), code, base=f0b_parent)
    _require(local_path == reader.resolved["local_passes"], code)
    _require(local.get("sha") == _sha(reader.raw["local_passes"]), code)
    _require(f0b.get("local_sha") == _sha(reader.raw["w1"]), code)
    remote_sha = reader.record.get("verified_remote_w1_sha256")
    _require(_digest(remote_sha) and f0b.get("confirm_sha") == remote_sha, code)
    engine = f0b.get("engine")
    _require(type(engine) is dict, code)
    try:
        engine_sha = engine_sig._canonical_sha256(engine)
    except ValueError:
        raise SystemExit(code) from None
    _require(f0b.get("engine_sha") == engine_sha, code)
    guarded = copy(m)
    guarded.split = MappingProxyType(dict(m.split))
    return _PlanContext(
        tuple(m.sft_cand), guarded.split, MappingProxyType(dict(m.cluster)),
        MappingProxyType(dict(m.k_grpo)), guarded.guard, triples, st, f0a,
        reader.attempt_id, reader.rev, MappingProxyType(dict(reader.paths)),
    )


def _has_rev(record, rev):
    return type(record.get("rev")) is int and record["rev"] == rev


def _dg_vector(record, field, maximum):
    values = record.get(field)
    _require(type(values) is list and len(values) == 6
             and all(_integer(value, 0, maximum) for value in values))
    return values


def _exact_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _exact_value(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def _checked_target(reader, f0b, record):
    resolved_sha = reader.record.get("engine_resolved_sha256")
    _require(record.get("f0b_sha256") == _sha(reader.raw["f0b"]))
    _require(record.get("engine_sha256") == f0b["engine_sha"])
    _require(_digest(resolved_sha) and record.get("engine_resolved_sha256") == resolved_sha)
    n = _dg_vector(record, "N_k", 800)
    d = _dg_vector(record, "D_k", 800)
    x = _dg_vector(record, "x_k", 200)
    _require(all(d_k <= n_k for n_k, d_k in zip(n, d)))
    passed = all(n_k > 0 and 50 * d_k <= n_k for n_k, d_k in zip(n, d))
    _require(type(record.get("passed")) is bool and record["passed"] == passed)
    if passed:
        expected = calib.t_of_x(x)
    else:
        expected = dict(t="stop", n_200=None, n_150=None, S_200=None, S_150=None)
    _require(all(key in record and _exact_value(record[key], value) for key, value in expected.items()))
    return record["t"]


def _reference_path(record, role, paths):
    ref = record.get(role)
    _require(type(ref) is dict and ref.get("path") == paths[role])
    return ref


def _reference(record, role, paths, raw):
    ref = _reference_path(record, role, paths)
    _require(ref.get("sha256") == _sha(raw))


def _through_f1(reader):
    if reader.missing("f0a", ("st", "w1", "local_passes", "f0b", "cal1_open",
                             "calib", "f1", "sft_plan", "f2", *_F2_ROWS)):
        return "F0a", None
    f0a = reader.record_at("f0a")
    manifest_dir = reader.resolved["manifest"]
    _path_under(manifest_dir, "manifest_v3.tsv", reader.f0_code)
    try:
        m = manifest.load(manifest_dir)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError, SystemExit):
        raise SystemExit(reader.f0_code) from None
    manifest_hashes = {name: digest for name, digest in m.hashes.items() if name != "confirm_k"}
    _require(_has_rev(f0a, reader.rev) and f0a.get("hashes") == manifest_hashes, reader.f0_code)
    st = tuple(_json_value(line, dict, reader.f0_code) for line in reader.read("st").splitlines())
    _st_lookup(m.sft_cand, st, f0a, reader.f0_code)

    if reader.missing("w1", ("local_passes", "f0b", "cal1_open", "calib", "f1",
                            "sft_plan", "f2", *_F2_ROWS)):
        return "W1", None
    w1 = reader.record_at("w1")
    f0a_sha = _sha(reader.raw["f0a"])
    _require(_has_rev(w1, reader.rev) and w1.get("scope") == "local", reader.w1_code)
    _require(w1.get("f0a_sha") == f0a_sha, reader.w1_code)
    triples = _local_passes(reader, w1)

    if reader.missing("f0b", ("cal1_open", "calib", "f1", "sft_plan", "f2", *_F2_ROWS)):
        return "F0b", None
    f0b = reader.record_at("f0b")
    _require(_has_rev(f0b, reader.rev) and f0b.get("f0a_sha") == f0a_sha, reader.w1_code)
    context = _f0b_context(reader, m, f0a, st, triples, f0b)
    if reader.opened:
        ledger = reader.record_at("cal1_open")
        _require(_has_rev(ledger, reader.rev) and ledger.get("f0a_sha") == f0a_sha)
        _require(ledger.get("f0b_sha") == _sha(reader.raw["f0b"]))
    after_calib = ("f1", "sft_plan", "f2", *_F2_ROWS)
    if reader.missing("calib", after_calib):
        return "calib", context
    record = reader.record_at("calib")
    t = _checked_target(reader, f0b, record)
    if t == "stop":
        _require(not reader.evidence.intersection(after_calib))
        return "stop", context

    caps = record[f"n_{t}"]
    plan = make_plan(context, caps, t)
    if reader.missing("f1", ("sft_plan", "f2", *_F2_ROWS)):
        return "F1", context
    f1 = reader.record_at("f1")
    _reference(f1, "calib", reader.paths, reader.raw["calib"])
    _reference_path(f1, "sft_plan", reader.paths)
    plan_raw = reader.read("sft_plan")
    _reference(f1, "sft_plan", reader.paths, plan_raw)
    _require(_exact_value(f1.get("n_k"), caps) and plan_raw == _plan_bytes(plan))
    return "main", replace(context, f1_sha256=_sha(reader.raw["f1"]),
                           plan=tuple(MappingProxyType(row) for row in plan), target=t)


def _check_completion(context, completion):
    _require(type(completion) is dict and completion.get("attempt_id") == context.attempt_id)
    _require(_has_rev(completion, context.rev) and _digest(completion.get("f1_sha256"))
             and completion["f1_sha256"] == context.f1_sha256)
    _require(_digest(completion.get("selection_sha256")))


def _verify_f2_snapshot(context, raw_by_role, completion):
    """Verify F2 against the F1 snapshot and the independent initial selection."""
    _check_completion(context, completion)
    roles = ("f1", "f2", *_F2_ROWS)
    _require(all(type(raw_by_role.get(role)) is bytes for role in roles))
    _require(_sha(raw_by_role["f1"]) == context.f1_sha256)
    f2 = _json_value(raw_by_role["f2"], dict)
    for role in ("f1", *_F2_ROWS):
        _reference(f2, role, context.paths, raw_by_role[role])
    _require(_sha(raw_by_role["selection"]) == completion["selection_sha256"])

    teachers = [_json_value(line, dict) for line in raw_by_role["teacher_bank"].splitlines()]
    assigned = {row["key"]: row for row in context.plan}
    counts = Counter()
    clusters = defaultdict(set)
    prev = -1
    for row in teachers:
        assignment = _main_unit(row, assigned)
        _check_saved_row(row, assignment)
        _require(row["accept"])
        _require(assignment["pos"] > prev)
        prev = assignment["pos"]
        counts[row["k"]] += 1
        clusters[row["k"]].add(assignment["cluster"])
    for k in _LAYERS:
        _require(counts[k] == context.target)
        _require(len(clusters[k]) >= 2)

    projected = _selection_artifacts(teachers)
    _require(raw_by_role["selection"] == projected["selected_rows.json"])
    _require(raw_by_role["used_keys"] == projected["used_keys_v3.json"])
    _require(raw_by_role["teacher_bank"] == projected["teacher_bank.jsonl"])
    used = _json_value(raw_by_role["used_keys"], list)
    remaining = grpo_rows(context, used)
    _require(raw_by_role["grpo_rows"] == _grpo_bytes(remaining))
    counts = Counter(row["k_grpo"] for row in remaining)
    registered = f2.get("k_counts")
    _require(type(registered) is dict and registered.keys() == {str(k) for k in _POSITIVE})
    _require(all(type(registered[str(k)]) is int and registered[str(k)] == counts[k] for k in _POSITIVE))
    return raw_by_role


def _chain_snapshot(root, *, through_f1=False):
    """Return the phase, shared planning context, and validated original bytes."""
    reader = _AttemptReader(root)
    phase, context = _through_f1(reader)
    if phase != "main":
        _require(reader.completion() is None)
        return reader.result(phase, context)
    if through_f1:
        return reader.result(phase, context)

    completion = reader.completion()
    if completion is not None:
        _check_completion(context, completion)
    registered = completion is not None and "f2_sha256" in completion
    _require(registered == ("f2" in reader.existing))
    if not registered:
        return reader.result("main", context)

    digest = completion["f2_sha256"]
    _require(_digest(digest))
    raw = _read(reader.resolved["f2"], _INVALID)
    _require(_sha(raw) == digest)
    reader.raw["f2"] = raw
    f2 = _json_value(raw, dict)
    for role in _F2_ROWS:
        _reference_path(f2, role, reader.paths)
        reader.read(role)
    _verify_f2_snapshot(context, reader.raw, completion)
    return reader.result("done", context)


def chain_check(root) -> str:
    """Return the current phase after validating the registered attempt."""
    return _chain_snapshot(root)[0]
