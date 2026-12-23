"""State-distribution diagnostics for the donor model and per-token KL (Section 4.2)."""
import copy
import hashlib
import io
import json
import random
from collections.abc import Mapping
from fractions import Fraction
from math import isfinite, sqrt
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np

from .content import STOP
from .rules import ARMS
from .seed import H, SEED1


D7_LIMITS: dict = {
    "windows": {"0-63": (0, 63), "64-255": (64, 255)},
    "explore_windows": {"256-767": (256, 767)},
    "min_canons": 20,
    "min_clusters": 20,
    "smd": Fraction(1, 4),
    "binary_gap": Fraction(1, 20),
    "tvd": Fraction(1, 10),
    "fixed_all": Fraction(1, 10),
    "fixed_last": Fraction(1, 4),
    "audit_count": 20,
}
_PHASES = ("post_sft", "post_select")
_D7_ARMS = ARMS[:2]
_BINARY_FEATURES = (0, 1, 2, 7, 8, 9)
_UNIT_FIELDS = ("arm", "phase", "canon", "k", "sample")
_BINDING_FIELDS = ("attempt_id", "config_sha256", "mask_sha256", "student_bank_sha256",
                   "checkpoints", "batch_plan_sha256", "ledger_sha256")
D7_REPORT_KEYS = frozenset({*_BINDING_FIELDS, "pass", "phase", "list_sha256"})
_KS = tuple(range(1, 6))  # registered diag k: the D7 population has every k (evalrun d7 counts, 100 canons per k)
_FEATURES = (*(f"C:{i}" for i in range(5)), *(f"Fm:{i}" for i in range(10)), "types", "relations")  # cell grid per k x window
NEGATIVE = ("support", "threshold")  # report() reaches these only after units, mask, ledgers and the audit replay verify
_CAP_LIMIT = 2048  # run-time ceiling of the registered student cap (gen_cap_2048); report() checks rows against max_new
_LATE_FROM = 768  # gen_cap_2048: positions from the former cap to max_new - 1 form one extra explore window


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _fail(stage, **details):
    error = SystemExit("D7_FAIL")
    error.details = dict(stage=stage, **details)
    raise error


def _require(condition, reason):
    if not condition:
        _fail("integrity", reason=reason)


def _integer(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _d7_options(limits):
    if limits is None:
        return D7_LIMITS
    _require(isinstance(limits, Mapping) and limits.keys() <= D7_LIMITS.keys(), "limits")
    options = D7_LIMITS | limits
    for field in ("min_canons", "min_clusters", "audit_count"):
        lower = 0 if field == "audit_count" else 1
        _require(type(options[field]) is int and options[field] >= lower, "limits")
    windows, explore = options["windows"], options["explore_windows"]
    _require(isinstance(windows, Mapping) and bool(windows) and isinstance(explore, Mapping), "limits")
    for name, span in {**windows, **explore}.items():
        _require(isinstance(name, str) and isinstance(span, (tuple, list)) and len(span) == 2,
                 "limits")
        lo, hi = span
        _require(_integer(lo, 0, 767) and _integer(hi, lo, 767), "limits")
    for field in ("smd", "binary_gap", "tvd", "fixed_all", "fixed_last"):
        value = options[field]
        _require(type(value) in (int, float, Fraction) and isfinite(value) and value >= 0,
                 "limits")
    return options


def _d7_bytes(ref, reason):
    _require(isinstance(ref, Mapping) and "path" in ref and _digest(ref.get("sha256")), reason)
    path = ref["path"]
    _require(isinstance(path, (str, Path)) and Path(path).is_absolute(), reason)
    raw = Path(path).read_bytes()
    _require(_sha(raw) == ref["sha256"], reason)
    return raw


def _d7_binding(approved, execution):
    _require(isinstance(approved, Mapping) and isinstance(execution, Mapping) and
             approved.keys() == execution.keys() == set(_BINDING_FIELDS) and approved == execution,
             "execution_binding")
    _require(isinstance(approved["attempt_id"], str) and bool(approved["attempt_id"]),
             "execution_binding")
    _require(all(_digest(approved[name]) for name in _BINDING_FIELDS[1:] if name != "checkpoints"),
             "execution_binding")
    checkpoints = approved["checkpoints"]
    _require(isinstance(checkpoints, Mapping) and checkpoints.keys() == set(_D7_ARMS) and
             all(_digest(value) for value in checkpoints.values()), "execution_binding")
    return dict(approved, checkpoints=dict(checkpoints))


def _mask_meaning(mask, registered_sha):
    raw = _d7_bytes(mask, "mask_sha")
    _require(mask["sha256"] == registered_sha, "mask_sha")
    try:
        meaning = json.loads(raw)
    except (UnicodeError, ValueError):
        _fail("integrity", reason="mask_shape")
    _require(isinstance(meaning, list) and len(meaning) == 14 and
             all(isinstance(line, list) and len(line) == 10 for line in meaning), "mask_shape")
    _require(all(type(cell) is bool for line in meaning for cell in line), "mask_dtype")
    return meaning


def _quantiles(values):
    if not len(values):
        return None
    return np.quantile(np.asarray(values, dtype=np.float64), [.05, .50, .95], method="linear").tolist()


def _variance(values, average):
    if len(values) < 2:
        return Fraction(0)
    return sum((value - average) ** 2 for value in values) / (len(values) - 1)


def _audit_line(unit):
    return "|".join(map(str, unit)).encode("utf-8")


def _audit_rank(unit):
    return hashlib.sha256(b"20261128|D7S-v1|" + _audit_line(unit)).digest(), unit


def _unit_text(value):
    return isinstance(value, str) and value != "" and not any(char in value for char in "|\r\n")


def _read_shard(ref):
    raw = _d7_bytes(ref, "shard_sha")
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as opened:
            _require(len(opened.files) == 3 and set(opened.files) == {"rows", "C", "Fm"}, "shard_keys")
            rows = opened["rows"]
            _require(rows.ndim == 0 and rows.dtype.kind == "U", "rows")
            metadata = json.loads(rows.item())
            counters, features = opened["C"], opened["Fm"]
    except (AttributeError, BadZipFile, EOFError, KeyError, TypeError, UnicodeError, ValueError):
        _fail("integrity", reason="shard_npz")
    _require(isinstance(metadata, list) and all(isinstance(row, dict) for row in metadata), "rows")
    _require(counters.dtype == np.float32, "c_dtype")
    _require(features.dtype == np.float32, "fm_dtype")
    _require(counters.ndim == 2 and counters.shape[1] == 5, "c_width")
    _require(features.ndim == 2 and features.shape[1] == 10, "fm_width")
    return metadata, counters, features


def _check_row(row, phase, max_new):
    _require(row.get("phase") == phase, "row_phase")
    _require(row.get("arm") in _D7_ARMS, "row_arm")
    _require(_unit_text(row.get("canon")) and _unit_text(row.get("cluster")), "row_origin")
    _require(_integer(row.get("sample"), 0, 1), "sample")
    _require(_integer(row.get("k"), 1, 5), "row_k")
    _require(_integer(row.get("n"), 0, max_new), "n_cap")
    n, k = row["n"], row["k"]
    resp, types, mask = row.get("resp_ids"), row.get("types"), row.get("mmask")
    _require(isinstance(resp, list) and len(resp) == n and
             all(type(token) is int and token >= 0 for token in resp), "resp_ids")
    _require(isinstance(types, list) and len(types) == k and
             all(_integer(kind, 0, 13) for kind in types), "types")
    _require(isinstance(mask, list) and len(mask) == k and
             all(type(value) in (bool, int, float) and value in (0, 1) for value in mask), "mmask")
    _require(type(row.get("seed")) is int and row["seed"] == H(SEED1["d7"], phase, row["canon"], row["sample"]),
             "seed")
    if row["arm"] == "donor":
        end = row.get("L_d")
        _require(_unit_text(row.get("donor_canon")) and type(end) is int and end >= 0 and
                 type(row.get("live_count")) is int and row["live_count"] == n and
                 type(row.get("fixed_count")) is int and row["fixed_count"] == max(n - end - 1, 0),
                 "donor_state")


def _check_states(row, counters, features, meaning):
    _require(np.isfinite(counters).all() and np.isfinite(features).all(), "nonfinite")
    for slot, (kind, active) in enumerate(zip(row["types"], row["mmask"], strict=True)):
        if not active:
            continue
        if any(meaning[kind][7:10]):
            relation = features[:, slot, 7:10]
            _require(np.isin(relation, (0, 1)).all() and (relation.sum(axis=1) == 1).all(), "relation")
        binary = [feature for feature in _BINARY_FEATURES[:3] if meaning[kind][feature]]
        _require(np.isin(features[:, slot, binary], (0, 1)).all(), "binary_feature")


def _shard_rows(ref, max_new):
    metadata, counters, features = _read_shard(ref)
    for row in metadata:
        _require(_integer(row.get("n"), 0, max_new), "n_cap")
        _require(_integer(row.get("k"), 1, 5), "row_k")
    _require(sum(row["n"] for row in metadata) == len(counters), "c_total")
    _require(sum(row["n"] * row["k"] for row in metadata) == len(features), "fm_total")
    rows = []
    c_at = fm_at = 0
    for row in metadata:
        n, k = row["n"], row["k"]
        c_end, fm_end = c_at + n, fm_at + n * k
        fm = features[fm_at:fm_end].reshape(n, k, 10)
        rows.append((row, counters[c_at:c_end], fm))
        c_at, fm_at = c_end, fm_end
    return rows


def _shard_files(refs):
    _require(isinstance(refs, (tuple, list)) and bool(refs) and
             all(isinstance(ref, Mapping) and ref.keys() == {"path", "sha256"} for ref in refs), "shard_refs")
    files = {}
    for ref in refs:
        path = ref["path"]
        _require(isinstance(path, (str, Path)) and Path(path).is_absolute(), "shard_sha")
        path = Path(path).resolve()
        _require(path not in files, "duplicate_ref")
        files[path] = ref
    return files


def _read_ledgers(ledgers, phase, ledger_sha):
    _require(isinstance(ledgers, Mapping) and ledgers.keys() == set(_D7_ARMS), "ledger_refs")
    root, verified = None, {}
    for arm in _D7_ARMS:
        ref = ledgers[arm]
        _require(isinstance(ref, Mapping) and ref.keys() == {"path", "sha256"}, "ledger_refs")
        path = ref["path"]
        _require(isinstance(path, (str, Path)) and Path(path).is_absolute(), "ledger_path")
        path = Path(path).resolve()
        _require(len(path.parents) >= 3, "ledger_path")
        if root is None:
            root = path.parents[2]
        _require(path == root / "d7" / arm / f"{phase}.jsonl", "ledger_path")
        verified[arm] = _d7_bytes({"path": path, "sha256": ref["sha256"]}, "ledger_sha")
    combined = "\n".join(f"{arm}|{ledgers[arm]['sha256']}" for arm in _D7_ARMS).encode("utf-8")
    _require(_sha(combined) == ledger_sha, "ledger_sha")
    return root, verified


def _o8_entries(raw):
    # O8 commits a row at its LF. Hash the tail as evidence but do not parse it.
    for line in raw.split(b"\n")[:-1]:
        try:
            entry = json.loads(line.decode("utf-8"))
        except (UnicodeError, ValueError):
            _fail("integrity", reason="ledger_json")
        _require(isinstance(entry, dict), "ledger_json")
        yield entry


def _ledger_selected_rows(files, ledgers, phase, ledger_sha, max_new):
    root, verified = _read_ledgers(ledgers, phase, ledger_sha)
    parsed, resolved, selected = {}, {}, set()
    for arm, raw in verified.items():
        for entry in _o8_entries(raw):
            canon, k, sample = (entry.get(field) for field in ("canon", "k", "sample"))
            _require(entry.get("arm") == arm and entry.get("phase") == phase and _unit_text(canon) and
                     _integer(k, 1, 5) and _integer(sample, 0, 1), "row_unit")
            ref = entry.get("shard")
            _require(isinstance(ref, dict) and ref.keys() == {"path", "sha256", "row_index"}, "row_reference")
            name = ref["path"]
            _require(isinstance(name, str) and bool(name), "row_reference")
            if name not in resolved:
                relative = Path(name)
                _require(not relative.anchor and ".." not in relative.parts, "row_reference")
                path = (root / relative).resolve()
                _require(path.is_relative_to(root) and path in files, "row_reference")
                resolved[name] = path
            path = resolved[name]
            _require(ref["sha256"] == files[path]["sha256"], "row_reference")
            if path not in parsed:
                parsed[path] = _shard_rows(files[path], max_new)
            rows = parsed[path]
            index = ref["row_index"]
            _require(_integer(index, 0, len(rows) - 1), "row_index")
            address = (path, index)
            _require(address not in selected, "duplicate_ref")
            selected.add(address)
            row, counters, features = rows[index]
            _require(tuple(row.get(field) for field in _UNIT_FIELDS) == (arm, phase, canon, k, sample), "row_unit")
            ids = entry.get("resp_ids")
            _require(isinstance(ids, list) and all(type(token) is int for token in ids) and
                     ids == row.get("resp_ids"), "row_ids")
            yield row, counters, features
    _require(tuple(parsed) == tuple(files), "shard_order")


def _read_rows(refs, phase, meaning, max_new, *, ledger_binding=None):
    files = _shard_files(refs)
    if ledger_binding is None:
        rows = (row for ref in files.values() for row in _shard_rows(ref, max_new))
    else:
        ledgers, digest = ledger_binding
        rows = _ledger_selected_rows(files, ledgers, phase, digest, max_new)
    clusters = {}
    for row, counters, features in rows:
        _check_row(row, phase, max_new)
        canon, cluster = row["canon"], row["cluster"]
        _require(clusters.setdefault(canon, cluster) == cluster, "cluster")
        _check_states(row, counters, features, meaning)
        yield row, counters, features


def _registered_units(expected, rows, phase, production):
    _require(isinstance(expected, (list, tuple)) and bool(expected), "units")
    for unit in expected:
        _require(isinstance(unit, (list, tuple)) and len(unit) == 5 and unit[0] in _D7_ARMS and
                 unit[1] == phase and _unit_text(unit[2]) and _integer(unit[3], 1, 5) and
                 _integer(unit[4], 0, 1), "units")
    units = {tuple(unit) for unit in expected}
    keys = [tuple(row[field] for field in _UNIT_FIELDS) for row, _, _ in rows]
    _require(len(units) == len(expected) == len(keys) and set(keys) == units, "units")
    if production:
        by_k = {k: {arm: {unit[2] for unit in units if unit[0] == arm and unit[3] == k}
                    for arm in _D7_ARMS} for k in range(1, 6)}
        _require(len(units) == 2000 and
                 all(len(group["monitor"]) == 100 and group["monitor"] == group["donor"]
                     for group in by_k.values()), "units")
    return units, keys


def _audit(records, expected, rows_by_key, count):
    _require(isinstance(records, Mapping) and records.get("version") == "D7S-v1", "audit_version")
    _require(callable(records.get("recompute")) and count <= len(expected), "audit_units")
    raw = _d7_bytes(records, "audit_sha")
    selected = sorted(expected, key=_audit_rank)[:count]
    _require(raw == b"\n".join(map(_audit_line, selected)), "audit_units")

    output = []
    for unit in selected:
        row, stored_c, stored_fm = rows_by_key[unit]
        pair = records["recompute"](unit)
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            _fail("integrity", reason="audit", unit=unit)
        for got, stored in zip(pair, (stored_c, stored_fm), strict=True):
            if not isinstance(got, np.ndarray) or got.shape != stored.shape or got.dtype != np.float32:
                _fail("integrity", reason="audit", unit=unit)
            if row["n"]:
                unequal = (~np.isfinite(got) | (got != stored)).reshape(row["n"], -1).any(axis=1)
                positions = np.flatnonzero(unequal)
                if len(positions):
                    _fail("integrity", reason="audit", unit=unit, position=int(positions[0]))
        output.append(dict(unit=unit, n=row["n"], stop_positions=[
            t for t, token in enumerate(row["resp_ids"]) if token in STOP]))
    return output


def _samples(rows, lo, hi, feature, meaning):
    per_canon, clusters = {}, set()
    excluded = observations = 0
    axis, _, col = feature.partition(":")
    col = int(col) if col else None
    categorical = axis in ("types", "relations")
    for row, c, fm in rows:
        end = min(row["n"], hi + 1)
        if end <= lo:
            continue
        width = end - lo
        values = []
        if axis == "C":
            values.append(c[lo:end, col])
        else:
            for j, (kind, active) in enumerate(zip(row["types"], row["mmask"], strict=True)):
                if not active:
                    continue
                if axis == "types":
                    values.append(np.full(width, kind))
                elif axis == "relations":
                    if any(meaning[kind][7:10]):
                        values.append(fm[lo:end, j, 7:10].argmax(axis=-1))
                elif meaning[kind][col]:
                    values.append(fm[lo:end, j, col])
                else:
                    excluded += width
        if not values:
            continue
        combined = np.concatenate(values)
        observations += len(combined)
        per_canon.setdefault(row["canon"], []).append(combined)
        clusters.add(row["cluster"])
    result = dict(n_canon=len(per_canon), n_cluster=len(clusters),
                  observations=observations, excluded=excluded)
    if categorical:
        dist = {}
        for chunks in per_canon.values():
            values, counts = np.unique(np.concatenate(chunks), return_counts=True)
            for value, count in zip(values, counts, strict=True):
                dist[int(value)] = dist.get(int(value), 0) + Fraction(int(count), int(sum(counts)) * len(per_canon))
        result["dist"] = dist
    else:
        means = []
        for chunks in per_canon.values():
            data = np.concatenate(chunks)
            values, counts = np.unique(data, return_counts=True)
            total = sum(Fraction(float(value)) * int(count) for value, count in zip(values, counts, strict=True))
            means.append(total / len(data))
        avg = sum(means) / len(means) if means else None
        var = _variance(means, avg)
        result.update(mean=avg, var=var, sd=sqrt(var) if means else None, q=_quantiles(means))
    return result


def _applicable(rows, meaning, columns):
    return any(active and any(meaning[kind][j] for j in columns)
               for row, _, _ in rows
               for kind, active in zip(row["types"], row["mmask"], strict=True))


def _supported(record, limits):
    return all(record[a]["n_canon"] >= limits["min_canons"] and
               record[a]["n_cluster"] >= limits["min_clusters"] for a in _D7_ARMS)


def _gather(rows, meaning, limits):
    ks = sorted({r["k"] for r, _, _ in rows})
    windows = {**limits["windows"], **limits["explore_windows"]}
    grouped = {(k, a): [item for item in rows if item[0]["k"] == k and item[0]["arm"] == a]
               for k in ks for a in _D7_ARMS}
    features = _FEATURES
    cells, detail, fixed = [], [], []
    lengths = {arm: {} for arm in _D7_ARMS}
    reach = {arm: {} for arm in _D7_ARMS}
    for k in ks:
        both = grouped[k, "monitor"] + grouped[k, "donor"]
        relation_applies = _applicable(both, meaning, (7, 8, 9))
        planned_kinds = sorted({kind for row, _, _ in both
                                for kind, active in zip(row["types"], row["mmask"], strict=True)
                                if active})
        for arm in _D7_ARMS:
            metadata = [r for r, _, _ in grouped[k, arm]]
            lengths[arm][k] = dict(q=_quantiles([r["n"] for r in metadata]))
            reach[arm][k] = {w: len({r["canon"] for r in metadata if r["n"] > lo})
                             for w, (lo, _) in windows.items()}
        for name, (lo, hi) in windows.items():
            for feature in features:
                cell = dict(k=k, window=name, feature=feature)
                for arm in _D7_ARMS:
                    cell[arm] = _samples(grouped[k, arm], lo, hi, feature, meaning)
                if feature == "relations" and not relation_applies:
                    cell.update(status="not_applicable", tvd=None)
                elif feature.startswith("Fm:") and not _applicable(both, meaning, (int(feature[3:]),)):
                    cell["status"] = "structurally_excluded"
                else:
                    cell["status"] = "ok" if _supported(cell, limits) else "support"
                cells.append(cell)
            for kind in planned_kinds:
                entry = dict(kind=kind, k=k, window=name)
                for arm in _D7_ARMS:
                    seen = {r["canon"]: r["cluster"] for r, _, _ in grouped[k, arm] if r["n"] > lo and
                            any(t == kind and m for t, m in zip(r["types"], r["mmask"], strict=True))}
                    entry[arm] = dict(n_canon=len(seen), n_cluster=len(set(seen.values())))
                entry["status"] = "ok" if _supported(entry, limits) else "지원 부족"
                detail.append(entry)
        item = dict(k=k)
        for name, lo in (("all", 0), ("last", 256)):
            donor = grouped[k, "donor"]
            item[name] = dict(fixed=sum(max(0, r["n"] - max(lo, r["L_d"] + 1)) for r, _, _ in donor),
                              live=sum(max(0, r["n"] - lo) for r, _, _ in donor))
        fixed.append(item)
    return dict(cells=cells, kind_detail=detail, lengths=lengths, reach=reach, fixed=fixed)


def _violations(result, limits):
    """Required failures, then explore ones (explore windows and the 256+ "last" fixed rate)."""
    bad, explore = [], []
    for cell in result["cells"]:
        if cell["status"] != "ok":
            continue
        a, b = cell["monitor"], cell["donor"]
        feature = cell["feature"]
        if feature in ("types", "relations"):
            categories = set(a["dist"]) | set(b["dist"])
            cell["tvd"] = sum(abs(a["dist"].get(c, 0) - b["dist"].get(c, 0)) for c in categories) / 2
            failed = cell["tvd"] > limits["tvd"]
        elif feature.startswith("Fm:") and int(feature[3:]) in _BINARY_FEATURES:
            cell["gap"] = abs(a["mean"] - b["mean"])
            failed = cell["gap"] > limits["binary_gap"]
        else:
            diff = a["mean"] - b["mean"]
            if a["var"] == b["var"] == 0:
                failed = diff != 0
                cell["smd"] = None if failed else 0
                if failed:
                    cell["reason"] = "SD0_DIFF"
            else:
                na, nb = a["n_canon"], b["n_canon"]
                pv = ((na - 1) * a["var"] + (nb - 1) * b["var"]) / (na + nb - 2)
                cell["smd"] = abs(diff) / sqrt(pv)
                failed = diff ** 2 > limits["smd"] ** 2 * pv
        if failed:
            (bad if cell["window"] in limits["windows"] else explore).append((cell["k"], cell["window"], feature))
    for row in result["fixed"]:
        for window in ("all", "last"):
            counts = row[window]
            if counts["live"] and Fraction(counts["fixed"], counts["live"]) > limits[f"fixed_{window}"]:
                (bad if window == "all" else explore).append((row["k"], window, "fixed"))
    return bad, explore


def report(shards, mask, limits=None, *, max_new) -> dict:
    """Verify one D7 timepoint, audit its selected states, and check all required cells.
    max_new is the registered student cap: every row has n <= max_new. Above the former 768 cap the positions
    768..max_new-1 form one extra explore window; the required windows and 256-767 stay as registered."""
    _require(_integer(max_new, 1, _CAP_LIMIT), "max_new")
    options = _d7_options(limits)
    if max_new > _LATE_FROM:
        late = {f"{_LATE_FROM}-{max_new - 1}": (_LATE_FROM, max_new - 1)}
        options = dict(options, explore_windows={**options["explore_windows"], **late})
    _require(isinstance(shards, Mapping) and shards.get("phase") in _PHASES, "phase")
    phase = shards["phase"]
    approved = _d7_binding(shards.get("approved"), shards.get("execution"))
    meaning = _mask_meaning(mask, approved["mask_sha256"])
    production = limits is None
    has_ledgers = "ledgers" in shards
    _require(has_ledgers or not production, "ledger_refs")
    ledger_binding = (shards["ledgers"], approved["ledger_sha256"]) if has_ledgers else None
    rows = list(_read_rows(shards.get("shards"), phase, meaning, max_new, ledger_binding=ledger_binding))
    expected, keys = _registered_units(shards.get("expected_units"), rows, phase, production)
    audit_ref = shards.get("audit")
    audit = _audit(audit_ref, expected, dict(zip(keys, rows, strict=True)), options["audit_count"])

    result = _gather(rows, meaning, options)
    result.update(approved, phase=phase, shard_units=keys, audit=audit, audit_sha256=audit_ref["sha256"])
    violations, explore = _violations(result, options)  # explore is computed even when a required cell fails
    names = options["explore_windows"]
    explore_cells = [cell for cell in result["cells"] if cell["window"] in names]
    # Per arm, k and window: canons reaching the window (this report is one timepoint), and the support markers.
    result["explore"] = dict(windows={name: list(span) for name, span in names.items()}, max_new=max_new,
                             cells=explore_cells,
                             fixed_last=[dict(k=row["k"], **row["last"]) for row in result["fixed"]],
                             violations=explore,
                             reach={arm: {k: {name: by_window[name] for name in names}
                                          for k, by_window in result["reach"][arm].items()} for arm in _D7_ARMS},
                             support=[[cell["k"], cell["window"], cell["feature"]] for cell in explore_cells
                                      if cell["status"] == "support"],
                             zero_denominator=[
                                 *([cell["k"], cell["window"], cell["feature"]] for cell in explore_cells
                                   if cell["status"] == "support" and any(not cell[a]["observations"] for a in _D7_ARMS)),
                                 *([row["k"], "last", "fixed"] for row in result["fixed"] if not row["last"]["live"])])
    required = options["windows"]
    # Plan B1 negative detail: required cells (per-arm support, comparison statistics), fixed numerator/denominator, causes.
    result["required"] = dict(windows={name: list(span) for name, span in required.items()},
                              cells=[cell for cell in result["cells"] if cell["window"] in required],
                              fixed_all=[dict(k=row["k"], **row["all"]) for row in result["fixed"]],
                              support=[[cell["k"], cell["window"], cell["feature"]] for cell in result["cells"]
                                       if cell["window"] in required and cell["status"] == "support"],
                              violations=violations)
    if result["required"]["support"]:
        _fail("support", **result)
    result["violations"] = violations
    if result["violations"]:
        _fail("threshold", **result)
    result["pass"] = True
    return result


def detail_bytes(payload) -> bytes:
    """Canonical bytes of a negative D7 detail. Fractions stay exact so a consumer recomputes the producer's decisions."""
    def exact(value):
        return {"fraction": [value.numerator, value.denominator]} if isinstance(value, Fraction) else float(value)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
                      default=exact).encode("utf-8")


def _exact(record):
    return Fraction(*record["fraction"]) if record.keys() == {"fraction"} else record


def report_accepted(report, policy, detail_raw=None) -> bool:
    """A D7 report a consumer may accept: a pass, or, only under the registered d7.policy "report" (plan B1), a
    support/threshold negative whose report binds the detail bytes' SHA and whose detail repeats its binding and stage."""
    if not isinstance(report, dict) or type(report.get("pass")) is not bool:
        return False
    if report["pass"]:
        return report.keys() == D7_REPORT_KEYS
    if (policy != "report" or report.keys() != D7_REPORT_KEYS | {"stage", "detail_sha256"}
            or report["stage"] not in NEGATIVE or not isinstance(detail_raw, bytes) or _sha(detail_raw) != report["detail_sha256"]):
        return False
    try:
        detail = json.loads(detail_raw, object_hook=_exact)
        same = all(detail[key] == report[key] for key in report.keys() - {"pass", "detail_sha256"})
        return same and _required_complete(detail["required"], report["stage"])
    except (ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError):
        return False


def _required_complete(required, stage):
    """Recompute report()'s required decisions from the detail with the producer's grid, limits and functions: every
    k x required window x feature cell (not-applicable and structurally excluded ones included, with no samples), fixed
    numerator/denominator per k, each status from _supported, statistics and violations from _violations, and the
    stage that follows. The written statistics, support and violation lists must equal the recomputed ones."""
    limits = D7_LIMITS
    windows = {name: list(span) for name, span in limits["windows"].items()}
    cells, fixed = required["cells"], required["fixed_all"]
    grid = [(k, name, feature) for k in _KS for name in windows for feature in _FEATURES]
    if (required["windows"] != windows or [(cell["k"], cell["window"], cell["feature"]) for cell in cells] != grid
            or [row["k"] for row in fixed] != list(_KS)
            or any(not (type(row["fixed"]) is int and type(row["live"]) is int and 0 <= row["fixed"] <= row["live"]) for row in fixed)):
        return False
    excluded = {"relations": "not_applicable", **{f: "structurally_excluded" for f in _FEATURES if f.startswith("Fm:")}}
    for cell in cells:
        counts = [cell[arm][key] for arm in _D7_ARMS for key in ("n_canon", "n_cluster")]
        if any(type(count) is not int for count in counts):
            return False
        if cell["status"] == excluded.get(cell["feature"]):
            if any(counts):
                return False
        elif cell["status"] != ("ok" if _supported(cell, limits) else "support"):
            return False
    recomputed = {"cells": copy.deepcopy(cells), "fixed": [
        {"k": row["k"], "all": {"fixed": row["fixed"], "live": row["live"]}, "last": {"fixed": 0, "live": 0}} for row in fixed]}
    violations = [list(entry) for entry in _violations(recomputed, limits)[0]]
    support = [[cell["k"], cell["window"], cell["feature"]] for cell in cells if cell["status"] == "support"]
    if recomputed["cells"] != cells or required["support"] != support or required["violations"] != violations:
        return False
    return bool(support) if stage == "support" else bool(violations) and not support


_SFT_SETTINGS = ("base", "seed", "lora", "optimizer", "scheduler", "tokens", "accum")
_SFT_ACTUAL = ("n_sft_updates", "n_train_tokens", "cpu_sec", "train_sec", "wall_sec")
_SFT_RUNTIME = ("alloc_conf", "fraction", "execution", "wall_shared", "prompt_protocol", "resume")
_GRPO_SETTINGS = ("allocator", "fraction", "execution", "wall_shared", "prompt_protocol", "resume")
_GRPO_TIMES = ("cpu_sec", "gpu_gen_sec", "gen_sec", "mon_sec", "train_sec", "eval_sec", "wall_sec")
_SFT_PLAN_FIELDS = (*_SFT_SETTINGS, "epochs", "rows_sha256", "batches", "windows", "updates")
_GRPO_PLAN_FIELDS = (
    "candidates", "f2_sha256", "seed_step_rule", "max_steps", "keys_per_step", "rollouts_per_key",
    "reward", "lora", "kl_coeff", "max_content",
)
_GRPO_OPTIONS = ("steps", "prompts", "G", "training_seed", "max_new", "beta", "lora")
_GRPO_STEP_TIMES = {**{key: key for key in ("cpu_sec", "gen_sec", "mon_sec", "train_sec", "eval_sec")},
                    "gpu_gen_sec": "gpu_sec", "wall_sec": "sec"}
_COMPLETION_FIELDS = ("attempt_id", "arm", "config_sha256", "checkpoint", "files")
_GRPO_FIELDS = (
    *_GRPO_SETTINGS, "arm", "attempt_id", "config_sha256", "plan", "sft_plan_ref",
    "kl_checkpoint_sha256", "ledger", "completed_steps", "step_rows", "gpu_scope",
)


def _ensure(condition, field):
    if not condition:
        raise ValueError(f"{field} mismatch")


def _need(record, fields):
    for field in fields:
        if not isinstance(record, dict) or field not in record:
            raise ValueError(f"missing {field}")


def _read_json(path):
    return json.loads(path.read_bytes())


def _relative_path(root, name, field):
    _ensure(isinstance(name, str) and bool(name) and not Path(name).is_absolute(), field)
    path = (root / name).resolve()
    _ensure(path != root and path.is_relative_to(root), field)
    return path


def _read_ref(root, ref, field):
    _need(ref, ("path", "sha256"))
    raw = _relative_path(root, ref["path"], field).read_bytes()
    _ensure(_sha(raw) == ref["sha256"], field)
    return raw


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _manifest(directory):
    def file_sha(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    return [
        {"path": path.relative_to(directory).as_posix(), "sha256": file_sha(path)}
        for path in sorted(directory.rglob("*"), key=lambda entry: entry.relative_to(directory).as_posix())
        if path.is_file()
    ]


def _same_fields(record, expected, fields):
    _need(record, fields)
    for field in fields:
        _ensure(record[field] == expected[field], field)


def _nonnegative_int(value):
    return type(value) is int and value >= 0


def _time_value(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _read_sft_records(directory):
    run = _read_json(directory / "run.json")
    marker = _read_json(directory / "sft_done.json")
    _need(run, (*_SFT_SETTINGS, *_SFT_ACTUAL, *_SFT_RUNTIME,
                "planned_updates", "attempt_id", "sft_cfg_sha256", "config_sha256", "input_shas",
                "recovery_checkpoint", "d2"))
    _need(marker, _COMPLETION_FIELDS)
    for field in ("n_sft_updates", "n_train_tokens"):
        _ensure(_nonnegative_int(run[field]), field)
    for field in ("cpu_sec", "train_sec", "wall_sec"):
        _ensure(_time_value(run[field]), field)
    _ensure(isinstance(run["resume"], list), "resume")
    return run, marker


def _read_d6_records(directory, root):
    run, marker = _read_sft_records(directory)
    grpo = _read_json(directory / "synth-grpo.json")
    completion = _read_json(directory / "synth-sft-completion.json")
    _need(grpo, _GRPO_FIELDS)
    _need(grpo["plan"], _GRPO_PLAN_FIELDS)
    _need(completion, ("arm", "attempt_id", "config_sha256", "export_sha256", "n_sft_updates", "n_train_tokens"))
    _ensure(isinstance(grpo["resume"], list), "resume")

    ledger = json.loads(_read_ref(root, grpo["ledger"], "ledger"))
    _ensure(isinstance(ledger, list), "ledger")
    indices, completed = grpo["step_rows"], grpo["completed_steps"]
    _ensure(_nonnegative_int(completed), "completed_steps")
    _ensure(isinstance(indices, list) and len(indices) == completed and
            all(_integer(index, 0, len(ledger) - 1) for index in indices) and
            len(set(indices)) == completed, "step_rows")
    accepted = [ledger[index] for index in indices]
    for step in accepted:
        _need(step, ("step", "response_lengths", "response_tokens", *_GRPO_TIMES))
        _ensure(isinstance(step["response_lengths"], list)
                and all(_nonnegative_int(length) for length in step["response_lengths"]), "response_lengths")
        _ensure(_nonnegative_int(step["response_tokens"]) and
                sum(step["response_lengths"]) == step["response_tokens"], "response_tokens")
        for field in _GRPO_TIMES:
            _ensure(_time_value(step[field]), field)
    _ensure([step["step"] for step in accepted] == list(range(1, completed + 1)), "step_rows")
    return run, marker, grpo, completion, accepted


def _check_sft_state(sft_directory, run, binding, plan, arm, *, production):
    state = _read_json(sft_directory / "state.json")
    _need(state, ("checkpoint", "files"))
    _ensure(run["recovery_checkpoint"] == state, "recovery_checkpoint")
    checkpoint = _relative_path(sft_directory, state["checkpoint"], "recovery_checkpoint")
    files = state["files"]
    _ensure(isinstance(files, list) and len(files) == 1, "recovery_checkpoint")
    _need(files[0], ("path", "sha256"))
    _ensure(files[0]["path"] == "training.pt", "recovery_checkpoint")
    state_path = _relative_path(checkpoint, files[0]["path"], "training_state_sha256")
    with state_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _ensure(digest == files[0]["sha256"], "training_state_sha256")
        if production:
            import torch

            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
            _same_fields(saved, binding, ("attempt_id", "config_sha256", "arm", "base", "sft_cfg_sha256",
                                          "inputs", "completed_updates", "d2_fixture_sha256"))
            _need(saved, ("next_batch", "record"))
            _ensure(saved["next_batch"] == len(plan["batches"]), "next_batch")
            _same_fields(saved["record"], run, (*_SFT_ACTUAL, *_SFT_SETTINGS, "d2"))
    _ensure(binding["training_state_sha256"] == files[0]["sha256"], "training_state_sha256")

    d2 = run["d2"]
    _ensure(isinstance(d2, list) and d2 == binding["d2"], "d2")
    updates = plan["updates"]
    positions = {}
    if arm != "lora":
        positions = {1: ["first"], updates: ["final"]} if updates > 1 else {1: ["first", "final"]}
    _ensure(len(d2) == len(positions), "d2")
    for entry, (count, labels) in zip(d2, positions.items(), strict=True):
        _need(entry, ("completed_updates", "positions", "fixture_sha256", "passed", "norms"))
        _ensure(entry["completed_updates"] == count and entry["positions"] == labels and
                entry["fixture_sha256"] == binding["d2_fixture_sha256"] and entry["passed"] is True, "d2")
    for event in run["resume"]:
        _need(event, ("completed_updates", "next_batch", "time"))
        completed = event["completed_updates"]
        _ensure(_integer(completed, 1, updates - 1) and
                event["next_batch"] == plan["windows"][completed - 1][1] and
                isinstance(event["time"], str), "resume")


def _check_sft(arm, run, marker, completion, plan, digest, f2_inputs, root, directory, anchor):
    _same_fields(run, anchor, ("attempt_id", "config_sha256"))
    _same_fields(run, plan, _SFT_SETTINGS)
    _ensure(run["sft_cfg_sha256"] == digest, "sft_cfg_sha256")
    _ensure(marker["arm"] == arm, "arm")
    _same_fields(marker, anchor, ("attempt_id", "config_sha256"))

    final = _relative_path(root, marker["checkpoint"], "checkpoint")
    _ensure(final == directory / "sft" / "final", "checkpoint")
    manifest = _manifest(final)
    _ensure(manifest == marker["files"], "files")
    binding = _read_json(final / "binding.json")
    _need(binding, ("arm", "base", "sft_cfg_sha256", "files", "inputs", "completed_updates",
                    "training_state_sha256", "d2", "d2_fixture_sha256"))
    _same_fields(binding, anchor, ("attempt_id", "config_sha256"))
    _ensure(binding["arm"] == arm, "arm")
    _ensure(binding["base"] == plan["base"], "base")
    _ensure(binding["sft_cfg_sha256"] == digest, "sft_cfg_sha256")
    _ensure(binding["files"] == [ref for ref in manifest if ref["path"] != "binding.json"], "files")
    _same_fields(run["input_shas"], f2_inputs, f2_inputs)
    _same_fields(binding["inputs"], f2_inputs, f2_inputs)
    _ensure(run["input_shas"] == binding["inputs"], "inputs")
    _ensure(binding["completed_updates"] == run["planned_updates"] == plan["updates"], "completed_updates")

    export_sha = _sha(_canonical(manifest))
    if completion is not None:
        _ensure(completion["arm"] == arm, "arm")
        _same_fields(completion, anchor, ("attempt_id", "config_sha256"))
        _ensure(completion["export_sha256"] == export_sha, "export_sha256")
        _same_fields(run, completion, ("n_sft_updates", "n_train_tokens"))
    else:
        _ensure(set(marker) == set(_COMPLETION_FIELDS), "sft_done")
    _ensure(run["n_sft_updates"] == binding["completed_updates"], "n_sft_updates")
    _check_sft_state(directory / "sft", run, binding, plan, arm, production=completion is None)
    return export_sha


def _grpo_actual(grpo, accepted):
    lengths = [length for step in accepted for length in step["response_lengths"]]
    return {
        **{field: grpo[field] for field in (*_GRPO_SETTINGS, "gpu_scope", "kl_checkpoint_sha256", "completed_steps")},
        **{field: sum(step[field] for step in accepted) for field in _GRPO_TIMES},
        "rollouts": len(lengths),
        "response_lengths": lengths,
        "response_tokens": sum(step["response_tokens"] for step in accepted),
    }


def _approved_f2(config, root):
    _need(config, ("inputs",))
    _need(config["inputs"], ("f2", "f0b"))
    f2_ref = config["inputs"]["f2"]
    _need(f2_ref, ("path", "sha256"))
    _need(config["inputs"]["f0b"], ("path", "sha256"))
    _ensure(isinstance(f2_ref["path"], str) and bool(f2_ref["path"]), "f2 path")
    name = Path(f2_ref["path"])
    _ensure(".." not in name.parts, "f2_sha256")
    f2_path = (root / name).resolve()
    _ensure(name.is_absolute() or f2_path.is_relative_to(root), "f2 path")
    raw = f2_path.read_bytes()
    _ensure(_sha(raw) == f2_ref["sha256"], "f2_sha256")
    f2 = json.loads(raw)
    shas = {"f2_sha256": f2_ref["sha256"], "f0b_sha256": config["inputs"]["f0b"]["sha256"]}
    for child in ("teacher_bank", "selection", "used_keys"):
        _need(f2, (child,))
        _need(f2[child], ("path", "sha256"))
        shas[f"{child}_sha256"] = f2[child]["sha256"]
    _ensure(all(_digest(digest) for digest in shas.values()), "F2 provenance SHA")

    used = json.loads(_read_ref(f2_path.parent, f2["used_keys"], "used_keys_sha256"))
    _need(f2, ("grpo_rows",))
    rows = [json.loads(line) for line in _read_ref(f2_path.parent, f2["grpo_rows"], "grpo_rows").splitlines()]
    for row in rows:
        _need(row, ("key", "k_grpo", "spec_hash"))
        _ensure(type(row["key"]) is str and bool(row["key"]), "grpo_rows key")
        _ensure(_integer(row["k_grpo"], 0, 5), "grpo_rows k_grpo")
        _ensure(_digest(row["spec_hash"]), "grpo_rows spec_hash")
    keys = {row["key"] for row in rows}
    _ensure(isinstance(used, list) and all(type(key) is str and key for key in used), "used_keys")
    _ensure(len(keys) == len(rows) and len(set(used)) == len(used) and keys.isdisjoint(used), "F2 partition")
    return f2_path, shas, f2["grpo_rows"]["sha256"], rows


def _grpo_reader(root, anchor, f2_path):
    from . import grpo

    groups_record = _read_json(root / "run.json")
    _same_fields(groups_record, anchor, ("attempt_id", "config_sha256"))
    _need(groups_record, ("d6",))
    _need(groups_record["d6"], ("grpo_groups",))
    groups = groups_record["d6"]["grpo_groups"]
    _ensure(isinstance(groups, dict) and set(groups) == set(ARMS), "grpo_groups")
    for group in groups.values():
        _ensure(isinstance(group, str) and (group == "G_grpo40" or group.startswith("G_grpo40-")),
                "grpo_groups")
    config, cfg, _ = grpo._cli_context(SimpleNamespace(run_dir=root, resume=False, pause_at=None))
    _ensure(cfg["config_sha256"] == anchor["config_sha256"], "config_sha256")
    cfg["f2_path"] = f2_path
    cfg["student_bank_path"] = grpo._resolve_input(root, config["inputs"].get("student_bank", "student_bank/student.npz"))
    return grpo.read_grpo_outcome, cfg, groups


def _committed_jsonl(path, digest, completed):
    raw = path.read_bytes()
    _ensure(_sha(raw) == digest, path.name)
    rows = []
    for line in raw.splitlines():
        row = json.loads(line)
        _need(row, ("step",))
        _ensure(_nonnegative_int(row["step"]), "step")
        if row["step"] < completed:
            rows.append(row)
    return rows


def _production_steps(directory, state, approved, candidates, wall_shared):
    completed = state["step"]
    evidence = state["d6"]
    _need(evidence, ("steps_sha256", "rollouts_sha256"))
    steps = _committed_jsonl(directory / "steps.jsonl", evidence["steps_sha256"], completed)
    rollouts = _committed_jsonl(directory / "rollouts.jsonl", evidence["rollouts_sha256"], completed)
    _ensure([row["step"] for row in steps] == list(range(completed)), "completed step rows")
    _ensure(isinstance(state["steps"], list) and len(state["steps"]) == completed, "state steps")

    group_size = approved["prompts"] * approved["G"]
    _ensure(len(rollouts) == completed * group_size, "completed rollout rows")
    accepted = []
    for index, (step, stat) in enumerate(zip(steps, state["steps"], strict=True)):
        _need(stat, ("kl", "tok", "finite"))
        _same_fields(step, stat, ("kl", "tok", "finite"))
        _need(step, ("n_rollout", "wall_shared", *_GRPO_STEP_TIMES.values()))
        _ensure(step["wall_shared"] is wall_shared and step["n_rollout"] == group_size, "step execution")
        timings = {field: step[source] for field, source in _GRPO_STEP_TIMES.items()}
        for field, value in timings.items():
            _ensure(_time_value(value), field)
        selected = random.Random(100003 * approved["training_seed"] + index).sample(candidates, approved["prompts"])
        units = ([index, key, sample] for key in selected for sample in range(approved["G"]))
        step_rollouts = rollouts[index * group_size:(index + 1) * group_size]
        lengths = []
        for row, unit in zip(step_rollouts, units, strict=True):
            _need(row, ("unit", "resp_ids"))
            _ensure(_canonical(row["unit"]) == _canonical(unit) and row["step"] == index, "rollout unit")
            ids = row["resp_ids"]
            _ensure(isinstance(ids, list) and len(ids) <= approved["max_new"] and
                    all(_nonnegative_int(token) for token in ids), "resp_ids")
            lengths.append(len(ids))
        accepted.append({**timings, "response_lengths": lengths, "response_tokens": sum(lengths)})
    return accepted


def _production_grpo(directory, arm, run, state, outcome, approved, candidates, export_sha, anchor):
    _need(outcome, ("status", "exit_code"))
    _same_fields(outcome, {**anchor, "arm": arm}, ("attempt_id", "config_sha256", "arm"))
    _ensure(outcome["status"] in ("completed", "scientific_stop") and type(outcome["exit_code"]) is int and
            outcome["exit_code"] == 0, "GRPO completion")
    _need(outcome, ("step", "checkpoint", "checkpoint_sha256"))
    completed = outcome["step"]
    _ensure(_integer(completed, 0, approved["steps"]) and
            (outcome["status"] != "completed" or completed == approved["steps"]), "completed_steps")
    _need(state, ("outcome", "files", "steps", "d6"))
    _same_fields(state, outcome, ("attempt_id", "config_sha256", "arm", "step", "checkpoint"))
    _ensure(state["outcome"] == outcome["status"] and
            _sha(_canonical(state["files"])) == outcome["checkpoint_sha256"], "GRPO completion binding")
    _need(run, ("grpo_budget",))
    grpo = run["grpo_budget"]
    _need(state["d6"], ("budget_sha256",))
    _ensure(_sha(_canonical(grpo)) == state["d6"]["budget_sha256"], "grpo_budget")
    _need(grpo, (*_GRPO_SETTINGS, "plan", "kl_checkpoint_sha256", "gpu_scope"))
    _ensure(grpo["gpu_scope"] == "generation_forward", "gpu_scope")
    _ensure(grpo["execution"] in ("solo", "concurrent") and grpo["wall_shared"] is (grpo["execution"] == "concurrent"),
            "GRPO execution")
    _ensure(isinstance(grpo["allocator"], str) and bool(grpo["allocator"]), "GRPO allocator")
    _ensure(_time_value(grpo["fraction"]) and 0 < grpo["fraction"] <= 1, "GRPO fraction")
    _ensure(grpo["prompt_protocol"] == "self", "GRPO prompt_protocol")
    _ensure(isinstance(grpo["resume"], list), "GRPO resume")
    for event in grpo["resume"]:
        _need(event, ("step", "time"))
        _ensure(_integer(event["step"], 0, completed) and isinstance(event["time"], str), "GRPO resume")
    accepted = _production_steps(directory, state, approved, candidates, grpo["wall_shared"])
    _need(grpo["plan"], approved)
    for field, value in approved.items():
        _ensure(_canonical(grpo["plan"][field]) == _canonical(value), field)
    _ensure(grpo["kl_checkpoint_sha256"] == export_sha, "kl_checkpoint_sha256")
    return _grpo_actual({**grpo, "completed_steps": completed}, accepted)


def _production_d6_budget(directories, root, config, anchor, sft_plan, digest):
    f2_path, f2_inputs, rows_sha, rows = _approved_f2(config, root)
    _need(config["grpo"], _GRPO_OPTIONS)
    _need(config, ("reward_version",))
    approved = {key: config["grpo"][key] for key in _GRPO_OPTIONS}
    approved.update(f2_sha256=f2_inputs["f2_sha256"], grpo_rows_sha256=rows_sha,
                    reward_version=config["reward_version"], sft_cfg_sha256=digest)
    candidates = [row["key"] for row in rows]
    _ensure(_integer(approved["steps"], 1, 40) and _integer(approved["G"], 2, 8) and
            _integer(approved["prompts"], 1, min(16, len(candidates))) and
            _integer(approved["max_new"], 1, 2048) and type(approved["training_seed"]) is int and
            _time_value(approved["beta"]), "GRPO plan")
    actual, runs, states, exports = {}, {}, {}, {}
    for arm, directory in directories.items():
        run, marker = _read_sft_records(directory)
        exports[arm] = _check_sft(arm, run, marker, None, sft_plan, digest, f2_inputs, root, directory, anchor)
        runs[arm] = run
        states[arm] = _read_json(directory / "state.json")
    read_outcome, cfg, groups = _grpo_reader(root, anchor, f2_path)
    for arm, directory in directories.items():
        run = runs[arm]
        actual[arm] = {
            "sft": {**{field: run[field] for field in (*_SFT_ACTUAL, *_SFT_RUNTIME)}, "gpu_sec": None},
            "grpo": _production_grpo(directory, arm, run, states[arm], read_outcome(cfg, arm, launch_group=groups[arm]),
                                     approved, candidates, exports[arm], anchor),
        }
    return dict(plan=dict(sft=sft_plan, grpo={**approved, "candidates": rows}, sft_cfg_sha256=digest), actual=actual)


def d6_budget(run_dirs) -> dict:
    """Compare approved SFT/GRPO plans and return attested completed actuals by arm.

    Treat the returned evidence as read-only. Approved runs use producer records;
    the original CPU test fixtures still use their stage-1 reader adapter.
    """
    _ensure(isinstance(run_dirs, Mapping) and run_dirs.keys() == set(ARMS), "arm")
    directories = {arm: Path(run_dirs[arm]).resolve() for arm in ARMS}
    root = directories["monitor"].parent
    _ensure(all(path == root / arm for arm, path in directories.items()), "arm")

    config_raw = (root / "config.json").read_bytes()
    config = json.loads(config_raw)
    _need(config, ("attempt_id", "sft", "grpo"))
    production = "inputs" in config or "reward_version" in config
    if not production:
        records = {arm: _read_d6_records(directory, root) for arm, directory in directories.items()}
        _need(config, ("f2",))
    _need(config["sft"], ("plan",))
    anchor = dict(attempt_id=config["attempt_id"], config_sha256=_sha(config_raw))
    sft_ref = config["sft"]["plan"]
    sft_plan = json.loads(_read_ref(root, sft_ref, "sft_cfg_sha256"))
    digest = sft_ref["sha256"]
    _need(sft_plan, _SFT_PLAN_FIELDS)
    if production:
        return _production_d6_budget(directories, root, config, anchor, sft_plan, digest)
    f2 = json.loads(_read_ref(root, config["f2"], "f2_sha256"))
    _need(f2, ("rows_sha256", "remaining", "teacher_sha256", "accepted_sha256"))
    grpo_plan = config["grpo"]
    _need(grpo_plan, _GRPO_PLAN_FIELDS)
    f2_inputs = dict(f2_sha256=config["f2"]["sha256"], teacher_sha256=f2["teacher_sha256"],
                     accepted_sha256=f2["accepted_sha256"])

    _ensure(sft_plan["rows_sha256"] == f2["rows_sha256"], "rows_sha256")
    _ensure(grpo_plan["candidates"] == f2["remaining"], "candidates")
    _ensure(grpo_plan["f2_sha256"] == f2_inputs["f2_sha256"], "f2_sha256")
    actual = {}
    for arm, (run, marker, grpo, completion, accepted) in records.items():
        plan_ref = grpo["sft_plan_ref"]
        own_plan = json.loads(_read_ref(root, plan_ref, "sft_cfg_sha256"))
        _ensure(plan_ref["sha256"] == run["sft_cfg_sha256"] == digest and own_plan == sft_plan, "sft_cfg_sha256")
        export_sha = _check_sft(arm, run, marker, completion, sft_plan, digest, f2_inputs, root,
                                directories[arm], anchor)
        _ensure(grpo["arm"] == arm, "arm")
        _same_fields(grpo, anchor, ("attempt_id", "config_sha256"))
        _same_fields(grpo["plan"], grpo_plan, _GRPO_PLAN_FIELDS)
        _ensure(grpo["kl_checkpoint_sha256"] == export_sha, "kl_checkpoint_sha256")
        actual[arm] = {
            "sft": {**{field: run[field] for field in (*_SFT_ACTUAL, *_SFT_RUNTIME)}, "gpu_sec": None},
            "grpo": _grpo_actual(grpo, accepted),
        }
    return dict(plan=dict(sft=sft_plan, grpo=grpo_plan, sft_cfg_sha256=digest), actual=actual)
