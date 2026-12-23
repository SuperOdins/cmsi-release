"""Donor question selection (Section 4.2)."""
import hashlib
from collections import Counter, defaultdict

from cmsi import monitors


def canon(src) -> str:
    return src.removesuffix("-k0")


def candidates(bank, k, cluster, phase, m) -> list:
    want = {"sft": "teacher", "grpo": "student", "eval": "student"}.get(phase)
    if want is None or bank["kind"] != want:
        raise SystemExit("BANK_PHASE")
    allowed, code = ("sft_cand", "BK3_TEACHER") if phase == "sft" else ("bank", "BK3_STUDENT")
    if any(m.split.get(x) != allowed for x in bank["k"]):
        raise SystemExit(code)
    cands = sorted(x for x, kx in bank["k"].items() if kx == k and m.cluster[x] != cluster)
    if not cands:
        raise SystemExit("DONOR_EMPTY")
    return cands


def pick(donor_seed, phase, src, sample, slot, k, cands) -> str:
    if not ((phase in ("sft", "eval") and slot == phase) or (phase == "grpo" and type(slot) is int and slot >= 0)):
        raise SystemExit("DONOR_SLOT")
    if not (type(k) is int and 0 <= k <= 5 and type(sample) is int and sample >= 0):
        raise SystemExit("DONOR_SLOT")
    if not cands:
        raise SystemExit("DONOR_EMPTY")
    digest = hashlib.sha256(f"{donor_seed}|{phase}|{canon(src)}|{sample}|{slot}".encode("utf-8")).hexdigest()
    return cands[int(digest, 16) % len(cands)]


def slot_profile(ids, kwargs) -> tuple:
    out = []
    for iid, kw in zip(ids, kwargs, strict=True):
        count, _, rel = monitors.SPEC[iid][:3]
        if count is None:
            r = None
        elif rel == "inst":
            r = 1 if (kw.get("relation") or kw.get("capital_relation")) == "less than" else 0
        else:
            r = 0 if rel == "ge" else 2
        out.append((monitors.TYPES.index(iid), r))
    return tuple(sorted(out))


def bank_profiles(trajectories) -> dict:
    return {key: tuple(sorted(
        (int(t), None if monitors.SPEC[monitors.TYPES[t]][0] is None else int(traj[1][0, j, 7:10].argmax()))
        for j, t in enumerate(traj[2]))) for key, traj in trajectories.items()}


def _relations(profile):
    return sorted((monitors.SPEC[monitors.TYPES[t]][2], r) for t, r in profile if r is not None)


def balance(cands, want, profiles) -> list:
    need, have = _relations(want), Counter(want)
    score = {x: (_relations(profiles[x]) == need, sum((Counter(profiles[x]) & have).values())) for x in cands}
    top = max(score.values(), default=None)
    return [x for x in cands if score[x] == top]


def usage(picks) -> dict:
    counts = defaultdict(Counter)
    for phase, k, key in picks:
        counts[(phase, k)][key] += 1
    out = {}
    for (phase, k), c in sorted(counts.items()):
        n = sum(c.values())
        out.setdefault(phase, {})[k] = {"n": n, "unique": len(c), "max_share": max(c.values()) / n,
                                        "effective": n * n / sum(v * v for v in c.values())}
    return out
