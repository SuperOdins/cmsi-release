"""Checks on the calibration sample of teacher responses."""
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from scipy.stats import beta, binom

from cmsi import engine_sig, runio, witness
from cmsi.seed import H


_LAYERS = range(6)
_SAMPLES = range(4)
_QUESTIONS_PER_LAYER = 200
_PAIR_COUNTS = dict.fromkeys(_LAYERS, _QUESTIONS_PER_LAYER)
_JUDGMENTS = ("accept", "finished", "marker_free", "degenerate", "lang_ok", "correct")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_LOCAL_K = {str(k): k for k in range(1, 6)}
_RISK = Fraction(1, 240)
_BUDGET = 2187
_MAX_TRIALS = 2**53  # Last consecutive integer representable by binary64.


def _canon_ok(canon):
    return type(canon) is str and bool(canon) and not any(c in canon for c in "|\t\r\n")


def _k_ok(k):
    return type(k) is int and k in _LAYERS


def _complete_units(rows, registered_pairs=None):
    try:
        source = iter(rows)
    except TypeError:
        raise SystemExit("CALIB_INVALID") from None

    checked_rows = []
    units = set()
    samples_per_pair = Counter()
    for row in source:
        if not isinstance(row, dict) or row.get("phase") != "calib":
            raise SystemExit("CALIB_INVALID")
        canon, k, sample = row.get("canon"), row.get("k"), row.get("sample")
        if not (_canon_ok(canon) and _k_ok(k) and type(sample) is int and sample in _SAMPLES):
            raise SystemExit("CALIB_INVALID")
        unit = (canon, k, sample)
        if unit in units:
            raise SystemExit("CALIB_INVALID")
        units.add(unit)
        samples_per_pair[canon, k] += 1
        checked_rows.append(row)

    pairs_per_layer = Counter(k for _, k in samples_per_pair)
    if pairs_per_layer != _PAIR_COUNTS or any(n != len(_SAMPLES) for n in samples_per_pair.values()):
        raise SystemExit("CALIB_INVALID")
    if registered_pairs is not None and samples_per_pair.keys() != registered_pairs:
        raise SystemExit("CALIB_INVALID")
    return checked_rows


def dg1(rows) -> dict:
    checked_rows = _complete_units(rows)
    denominators = [0] * len(_LAYERS)
    degenerates = [0] * len(_LAYERS)
    accepted = [set() for _ in _LAYERS]
    for row in checked_rows:
        if any(type(row.get(field)) is not bool for field in _JUDGMENTS):
            raise SystemExit("CALIB_INVALID")
        accept, finished, marker_free, degenerate, lang_ok, correct = (row[field] for field in _JUDGMENTS)
        finished_correct = finished and correct
        if accept != (finished_correct and not degenerate and lang_ok and marker_free):
            raise SystemExit("CALIB_INVALID")

        k = row["k"]
        if finished_correct:
            denominators[k] += 1
        if degenerate and finished_correct:
            degenerates[k] += 1
        if accept:
            accepted[k].add(row["canon"])

    return {
        "N_k": denominators,
        "D_k": degenerates,
        "x_k": [len(layer) for layer in accepted],
        "passed": all(n > 0 and 50 * d <= n for n, d in zip(denominators, degenerates, strict=True)),
    }


def _beta_lower_bound(successes, m):
    if successes == 0:
        return 0.0
    failures_plus_one = m - successes + 1
    try:
        a, b = float(successes), float(failures_plus_one)
        if a != successes or b != failures_plus_one:
            return None
        p = float(beta.ppf(float(_RISK), a, b))
    except (OverflowError, FloatingPointError):
        return None
    return p if math.isfinite(p) and 0 < p <= 1 else None


def _cdf_meets_risk(t0, n, p):
    try:
        cdf = float(binom.cdf(t0 - 1, n, p))
    except (OverflowError, FloatingPointError):
        return None
    if not math.isfinite(cdf) or not 0 <= cdf <= 1:
        return None
    return Fraction(cdf) <= _RISK


def _minimum_trials(t0, p):
    low, high = t0 - 1, t0
    while True:
        meets_risk = _cdf_meets_risk(t0, high, p)
        if meets_risk is None:
            return None
        if meets_risk:
            break
        if high == _MAX_TRIALS:
            return None
        low, high = high, min(high * 2, _MAX_TRIALS)

    # low is a failed candidate, or t0-1 where the CDF equals one.
    # high is a successful candidate. Returning adjacent endpoints verifies minimality.
    while high - low > 1:
        middle = (low + high) // 2
        meets_risk = _cdf_meets_risk(t0, middle, p)
        if meets_risk is None:
            return None
        if meets_risk:
            high = middle
        else:
            low = middle
    return high


def _bounds_for_target(probabilities, t):
    return [_minimum_trials(t, p) if p else None for p in probabilities]


def t_of_x(x, m=200) -> dict:
    if type(m) is not int or m <= 0:
        raise ValueError("m must be a positive integer")
    if not isinstance(x, Sequence) or len(x) != len(_LAYERS):
        raise ValueError("x must contain six counts in layer order")
    if any(type(successes) is not int or not 0 <= successes <= m for successes in x):
        raise ValueError("x counts must be integers between zero and m")

    probabilities = [_beta_lower_bound(successes, m) for successes in x]
    n_200 = _bounds_for_target(probabilities, 200)
    n_150 = _bounds_for_target(probabilities, 150)
    s_200 = None if None in n_200 else sum(n_200)
    s_150 = None if None in n_150 else sum(n_150)
    t = "stop"
    if s_200 is not None and s_150 is not None:
        if s_200 <= _BUDGET:
            t = 200
        elif s_150 <= _BUDGET:
            t = 150
    return {"n_200": n_200, "n_150": n_150, "S_200": s_200, "S_150": s_150, "t": t}


def _json_object(raw):
    if not isinstance(raw, bytes):
        raise SystemExit("CALIB_INVALID")
    try:
        record = json.loads(raw.decode("utf-8"))
    except ValueError:  # Includes decoding and the JSON integer conversion limit.
        raise SystemExit("CALIB_INVALID") from None
    if not isinstance(record, dict):
        raise SystemExit("CALIB_INVALID")
    return record


def _object_field(record, key):
    value = record.get(key)
    if not isinstance(value, dict):
        raise SystemExit("CALIB_INVALID")
    return value


def _digest_ok(value):
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _local_triples(raw):
    try:
        lines = raw.decode("utf-8").split("\n")
    except UnicodeDecodeError:
        raise SystemExit("CALIB_INVALID") from None
    if lines != sorted(lines):
        raise SystemExit("CALIB_INVALID")

    pairs, triples = set(), set()
    for line in lines:
        fields = line.split("\t")
        if len(fields) != 3:
            raise SystemExit("CALIB_INVALID")
        canon, k_text, digest = fields
        k = _LOCAL_K.get(k_text)
        if not (_canon_ok(canon) and k is not None and _digest_ok(digest)):
            raise SystemExit("CALIB_INVALID")
        pair = (canon, k)
        if pair in pairs:
            raise SystemExit("CALIB_INVALID")
        pairs.add(pair)
        triples.add((canon, k, digest))
    return triples


def _registered_cal1(manifest, specs, table):
    registered = getattr(manifest, "calib_rows", None)
    if not isinstance(registered, Sequence) or not isinstance(specs, Sequence):
        raise SystemExit("CALIB_INVALID")

    pairs = set()
    for pair in registered:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise SystemExit("CALIB_INVALID")
        canon, k = pair
        if not (_canon_ok(canon) and _k_ok(k)) or (canon, k) in pairs:
            raise SystemExit("CALIB_INVALID")
        pairs.add((canon, k))
    if Counter(k for _, k in pairs) != _PAIR_COUNTS:
        raise SystemExit("CALIB_INVALID")

    count = table.get("n")
    if type(count) is not int or count != len(specs):
        raise SystemExit("CALIB_INVALID")
    positive_pairs = {(canon, k) for canon, k in pairs if k > 0}
    triples = set()
    for spec in specs:
        if not isinstance(spec, dict):
            raise SystemExit("CALIB_INVALID")
        canon, k = spec.get("key"), spec.get("k")
        ids, kwargs, digest = spec.get("ids"), spec.get("kwargs"), spec.get("spec_hash")
        if not (_canon_ok(canon) and _k_ok(k) and k > 0 and _digest_ok(digest)):
            raise SystemExit("CALIB_INVALID")
        if not isinstance(ids, list) or not isinstance(kwargs, list) or len(ids) != k or len(kwargs) != k:
            raise SystemExit("CALIB_INVALID")
        triples.add((canon, k, digest))
    try:
        actual_sha = witness.table_sha(specs)
    except (TypeError, ValueError):
        raise SystemExit("CALIB_INVALID") from None
    if actual_sha != table.get("sha") or {(canon, k) for canon, k, _ in triples} != positive_pairs:
        raise SystemExit("CALIB_INVALID")
    return pairs, positive_pairs, triples


def _check_inclusions(manifest, positive_pairs, triples, pass_raw):
    splits, layer_by_canon = getattr(manifest, "split", None), getattr(manifest, "k", None)
    if not isinstance(splits, dict) or not isinstance(layer_by_canon, dict):
        raise SystemExit("CALIB_INVALID")
    diag = set()
    for canon, split in splits.items():
        if split == "diag":
            k = layer_by_canon.get(canon)
            if not (_canon_ok(canon) and _k_ok(k)):
                raise SystemExit("CALIB_INVALID")
            diag.add((canon, k))
    if not diag <= positive_pairs:
        raise SystemExit("CALIB_INVALID")
    if not triples <= _local_triples(pass_raw):
        raise SystemExit("CALIB_INVALID")


def _preflight(parts):
    ledger = _object_field(parts, "cal1_open")
    f0a_raw, f0b_raw = parts.get("f0a_raw"), parts.get("f0b_raw")
    f0a, f0b = _json_object(f0a_raw), _json_object(f0b_raw)
    revision = parts.get("r")
    revisions = (revision, ledger.get("rev"), f0a.get("rev"), f0b.get("rev"))
    if any(type(rev) is not int or rev != revision for rev in revisions):
        raise SystemExit("CALIB_INVALID")
    f0a_sha, f0b_sha = sha256(f0a_raw).hexdigest(), sha256(f0b_raw).hexdigest()
    if ledger.get("f0a_sha") != f0a_sha or ledger.get("f0b_sha") != f0b_sha or f0b.get("f0a_sha") != f0a_sha:
        raise SystemExit("CALIB_INVALID")

    engine = _object_field(f0b, "engine")
    try:
        engine_sha = engine_sig._canonical_sha256(engine)
    except ValueError:
        raise SystemExit("CALIB_INVALID") from None
    if engine_sha != f0b.get("engine_sha") or engine_sha != parts.get("engine_sha256"):
        raise SystemExit("CALIB_INVALID")
    resolved_sha = parts.get("engine_resolved_sha256")
    if not _digest_ok(resolved_sha) or resolved_sha != parts.get("cert_resolved_sha256"):
        raise SystemExit("CALIB_INVALID")

    local = _object_field(_object_field(f0b, "passes"), "local")
    reference, pass_raw = local.get("ref"), parts.get("local_pass_raw")
    if not isinstance(reference, str) or not reference.strip() or not isinstance(pass_raw, bytes):
        raise SystemExit("CALIB_INVALID")
    if sha256(pass_raw).hexdigest() != local.get("sha"):
        raise SystemExit("CALIB_INVALID")

    manifest = parts.get("manifest")
    cal_table = _object_field(_object_field(f0a, "tables"), "cal")
    pairs, positive_pairs, triples = _registered_cal1(manifest, parts.get("cal1_specs"), cal_table)
    _check_inclusions(manifest, positive_pairs, triples, pass_raw)
    return {
        "f0b_sha256": f0b_sha,
        "engine_sha256": engine_sha,
        "engine_resolved_sha256": resolved_sha,
    }, pairs


def _existing(path, binding):
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    previous = _json_object(raw)
    if any(previous.get(key) != digest for key, digest in binding.items()):
        raise SystemExit("CALIB_INVALID")
    return raw


def _publish(path, data):
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                if stream.write(data) != len(data):
                    raise OSError("short write while publishing calib")
                stream.flush()
                os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def write_calib(path, **parts) -> None:
    binding, registered_pairs = _preflight(parts)
    path = Path(path)
    existing = _existing(path, binding)
    checked_rows = _complete_units(parts.get("rows"), registered_pairs)
    for row in checked_rows:
        if type(row.get("seed")) is not int:
            raise SystemExit("SEED_MISMATCH")
        expected = H(20261130, "calib", row["canon"], row["k"], row["sample"])
        runio.check_seed(row, expected)

    aggregate = dg1(checked_rows)
    if aggregate["passed"]:
        target = t_of_x(aggregate["x_k"])
    else:
        target = dict(n_200=None, n_150=None, S_200=None, S_150=None, t="stop")
    result = {**aggregate, **target, **binding}
    data = json.dumps(result, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if existing is None:
        _publish(path, data)
    elif existing != data:
        raise SystemExit("CALIB_INVALID")
