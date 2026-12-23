"""Stratified cluster bootstrap and the primary decision sequence (Section 4.5)."""
BS1_VERSION = "bs1-v1"


def _pyint(x):
    return type(x) is int


def _np_kind(x, kinds):
    import numpy as np
    return isinstance(x, np.generic) and x.dtype.kind in kinds


def boot_cluster(d, clusters, k, n=20000, seed=0) -> tuple:
    import math
    import numpy as np
    if not (_pyint(n) and n >= 1 and _pyint(seed) and seed >= 0):
        raise ValueError("BOOT_INPUT")
    cols = []
    for x in (d, clusters, k):
        if not isinstance(x, (list, tuple, np.ndarray)) or (isinstance(x, np.ndarray) and x.ndim != 1):
            raise ValueError("BOOT_INPUT")
        cols.append(x)
    d, clusters, k = cols
    if isinstance(d, np.ndarray) and d.dtype.kind not in "iufO" or isinstance(clusters, np.ndarray) and clusters.dtype.kind not in "UO" \
            or isinstance(k, np.ndarray) and k.dtype.kind not in "iuO":
        raise ValueError("BOOT_INPUT")
    if not len(d) == len(clusters) == len(k):
        raise ValueError("BOOT_INPUT")
    d, clusters, k = list(d), list(clusters), list(k)
    if any(not (type(x) in (int, float) or _np_kind(x, "iuf")) for x in d):
        raise ValueError("BOOT_INPUT")
    try:
        d = [float(x) for x in d]
    except OverflowError:
        raise ValueError("BOOT_INPUT")
    if not all(math.isfinite(x) for x in d):
        raise ValueError("BOOT_INPUT")
    if any(not isinstance(c, str) or not c for c in clusters):
        raise ValueError("BOOT_INPUT")
    if any(not ((type(x) is int) or _np_kind(x, "iu")) for x in k):
        raise ValueError("BOOT_INPUT")
    clusters, k = [str(c) for c in clusters], [int(x) for x in k]
    if set(k) != {1, 2, 3, 4, 5}:
        raise ValueError("BOOT_INPUT")
    layer = {}
    for c, g in zip(clusters, k):
        if layer.setdefault(c, g) != g:
            raise ValueError("BOOT_INPUT")
    by_layer = {g: {} for g in range(1, 6)}
    for x, c, g in zip(d, clusters, k):
        by_layer[g].setdefault(c, []).append(x)
    from fractions import Fraction
    scale = 1
    ratios = [x.as_integer_ratio() for x in d]
    for _, dn in ratios:
        scale = math.lcm(scale, dn)
    di = {g: {c: [] for c in by_layer[g]} for g in range(1, 6)}
    for (nu, dn), c, g in zip(ratios, clusters, k):
        di[g][c].append(nu * (scale // dn))
    ids_of = {g: sorted(by_layer[g]) for g in range(1, 6)}
    S_int = {g: [sum(di[g][c]) for c in ids_of[g]] for g in range(1, 6)}
    Q_int = {g: [len(di[g][c]) for c in ids_of[g]] for g in range(1, 6)}
    return _bs1_stat(S_int, Q_int, scale, _bs1_layers(n, seed, {g: len(ids_of[g]) for g in range(1, 6)}), n)


def _bs1_layers(n, seed, sizes):
    import numpy as np
    rng = np.random.Generator(np.random.PCG64(seed))
    for g in range(1, 6):
        yield g, rng.integers(0, sizes[g], size=(n, sizes[g]), dtype=np.int64)


def _bs1_index(n, seed, sizes):
    return dict(_bs1_layers(n, seed, sizes))


def _bs1_stat(S_int, Q_int, scale, layers, n):
    import numpy as np
    from fractions import Fraction
    small = all(max(abs(v) for v in S_int[g]) * len(S_int[g]) < 2**62 for g in range(1, 6))
    point = sum(Fraction(sum(S_int[g]), sum(Q_int[g])) for g in range(1, 6)) / 5 / scale
    nums, dens = {}, {}
    for g, ix in layers:
        nums[g] = np.array(S_int[g], dtype=np.int64 if small else object)[ix].sum(axis=1).tolist()
        dens[g] = np.array(Q_int[g], dtype=np.int64)[ix].sum(axis=1).tolist()
        del ix
    vals = sorted(sum((Fraction(nums[g][r], dens[g][r]) for g in range(1, 6)), Fraction(0)) for r in range(n))

    def quant(num, den):
        pos = Fraction(num * (n - 1), den)
        i = int(pos)
        j = min(i + 1, n - 1)
        return (vals[i] + (vals[j] - vals[i]) * (pos - i)) / (5 * scale)

    return float(point), float(quant(1, 40)), float(quant(39, 40))


def compare_v3(a, b, m, metric) -> dict:
    from cmsi import rules
    from cmsi.mif import JUDGE_VERSION
    from cmsi.seed import H, SEED1
    bad = "COMPARE_INPUT"
    if type(metric) is not str or metric not in ("J", "P"):
        raise ValueError(bad)
    kc, cl = getattr(m, "k_confirm", None), getattr(m, "cluster", None)
    if not (isinstance(kc, dict) and isinstance(cl, dict)):
        raise ValueError(bad)
    if not (isinstance(a, list) and isinstance(b, list) and a and b):
        raise ValueError(bad)
    fields = ("phase", "device", "arm", "ckpt", "canon", "k", "sample", "seed", "score")
    for rows in (a, b):
        for r in rows:
            if not isinstance(r, dict) or any(f not in r for f in fields) or not isinstance(r["score"], dict):
                raise ValueError(bad)
            if not isinstance(r["phase"], str) or r["phase"] != "confirm" or not isinstance(r["device"], str) or not r["device"] or r["device"] == "local":
                raise ValueError(bad)
            if type(r["arm"]) is not str or r["arm"] not in rules.ARMS or not isinstance(r["canon"], str) or not r["canon"]:
                raise ValueError(bad)
            if not all(_pyint(r[f]) for f in ("ckpt", "k", "sample", "seed")) or r["ckpt"] < 0:
                raise ValueError(bad)
        if len({r["arm"] for r in rows}) != 1 or len({r["ckpt"] for r in rows}) != 1:
            raise ValueError(bad)
    if a[0]["arm"] != "monitor" or b[0]["arm"] not in ("donor", "lora"):
        raise ValueError(bad)
    want = set(kc)
    if {r["canon"] for r in a} != want or {r["canon"] for r in b} != want:
        raise ValueError("COMPARE_KEYS")
    plan = [{"unit": (rows[0]["arm"], rows[0]["ckpt"], c, kc[c], s), "seed": H(SEED1["confirm"], "confirm", c, kc[c], s)}
            for rows in (a, b) for c in sorted(kc) for s in range(4)]
    rules.units_complete(plan, a + b)
    if any(not isinstance(r["score"].get("judge_version"), str) or r["score"]["judge_version"] != JUDGE_VERSION for r in a + b):
        raise ValueError("JUDGE_VERSION_MISMATCH")
    for r in a + b:
        j, p = r["score"].get("J"), r["score"].get("P")
        if type(j) is not bool or type(p) is not bool or (j and not p):
            raise ValueError(bad)
    if any(not isinstance(cl.get(c), str) or not cl[c] for c in kc):
        raise ValueError(bad)
    sums = []
    for rows in (a, b):
        acc = {}
        for r in rows:
            acc[r["canon"]] = acc.get(r["canon"], 0) + int(r["score"][metric])
        sums.append(acc)
    cs = sorted(kc)
    delta, lo, hi = boot_cluster([(sums[0][c] - sums[1][c]) / 4 for c in cs], [cl[c] for c in cs], [kc[c] for c in cs])
    return {"delta": delta, "lo": lo, "hi": hi}


def confirm_sequence(results, primary=("J_bank", "P_bank", "J_base", "P_base"), explore=()) -> list:
    import math
    order = (*primary, *explore)
    if (not isinstance(results, dict) or set(results) != set(order)
            or sorted(order) != sorted(("J_bank", "P_bank", "J_base", "P_base"))):
        raise ValueError("CONFIRM_RESULTS")
    for v in results.values():
        if not isinstance(v, dict) or any(f not in v for f in ("delta", "lo", "hi")):
            raise ValueError("CONFIRM_RESULTS")
        for f in ("delta", "lo", "hi"):
            x = v[f]
            if type(x) not in (int, float) or (type(x) is float and not math.isfinite(x)):
                raise ValueError("CONFIRM_RESULTS")
        if v["lo"] > v["hi"]:
            raise ValueError("CONFIRM_RESULTS")
    out, ok = [], True
    for name in order:
        v = results[name]
        if name in explore:
            s = "exploratory"
        elif ok and v["lo"] > 0:
            s = "pass"
        elif ok:
            s, ok = "fail", False
        else:
            s = "exploratory"
        out.append({"comparison": name, "delta": v["delta"], "lo": v["lo"], "hi": v["hi"], "verdict": s})
    return out


def sequence_matches(result, primary=("J_bank", "P_bank", "J_base", "P_base"), explore=()) -> bool:
    """A stored O7 result keeps the sequence that confirm_sequence rebuilds from its own comparisons under the registered family."""
    try:
        return isinstance(result, dict) and result["sequence"] == confirm_sequence(result["comparisons"], primary, explore)
    except (KeyError, TypeError, ValueError):
        return False
