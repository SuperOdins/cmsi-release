"""Question splits, constraint counts, and near-duplicate clusters (Section 4.1)."""
import hashlib
from pathlib import Path

SPLITS = ("confirm", "dev_select", "dev_power", "diag", "bank", "sft_cand", "excluded")

HASH = {
    "manifest": "c94c273f164bd0c1ee8788891e2e844073a3e1e7147dcdc4717b352584e7af70",
    "sft_cand": "414f0d8adb99a379ec096b517dfb3b2fe708ebeaeae1143bf731c157ada87e23",
    "calib": "6b38a1eca40fdee40f40517a17f9d697b59b98dcc50ab39ed9add4dc873a2bc5",
    "calib_kpos": "f846d703adf0377911bb708bfa5b0a1fa8def26dc6c7b6a094eb2036cdc0953e",
    "calib_k0": "fe46685adbb64b3300c4623013323d1bf320c234e8e71f8ffc6ccc863f3a5038",
    "gk1": "8d6bc538f93886167007b0f139b6559388c3ab91b023d2bfb722a262f4ea5587",
    "confirm_k": "7c73501ab89051d9877d1816f67d61385f9939f4e2fdc9a6a8bf9a807afcd843",
    "w1_local": "ee4a3730eb0b28e61319b0ef967e57a5261d5b79908301508d607a32a1e91e85",
    "dev_select_k0": "5acf9c95f8bcbc2bbb8da4e948475b4481de103a95817e8371601fbc13cb270d",
    "bank_k0": "799548502dcf1145c20674b13da55e3787385ec642fca6bd6b105fa754231db7",
}

PHASE_SPLITS = {
    "calib": {"diag"},
    "main": {"sft_cand"}, "sft": {"sft_cand"}, "grpo": {"sft_cand"},
    "student_bank": {"bank"},
    "d7": {"diag"},
    "dev_select": {"dev_select"},
    "dev_power": {"dev_power"},
    "confirm": {"confirm"},
    "m0": {"sft_cand"}, "evalpeak": {"sft_cand"},
    "w1_local": {"sft_cand", "diag", "dev_select", "dev_power", "bank"},
    "w1_confirm": {"confirm"},
    "mathif": {"excluded"},
}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Manifest:
    def __init__(self, rows, file_sha):
        self.split = {key: s for key, s, _, _ in rows}
        self.k = {key: k for key, _, k, _ in rows}
        self.cluster = {key: c for key, _, _, c in rows}
        by = {s: [] for s in SPLITS}
        for key, s, _, _ in rows:
            by[s].append(key)
        h = {"manifest": file_sha}
        self.sft_cand = sorted(by["sft_cand"], key=lambda x: (_sha("20261128|" + x), x))
        h["sft_cand"] = _sha("\n".join(self.sft_cand))
        self.k_grpo = {x: 1 + pos % 5 for pos, x in enumerate(self.sft_cand)}
        h["gk1"] = _sha("\n".join(f"{x}\t{self.k_grpo[x]}" for x in self.sft_cand))
        self.k_confirm = {x: self.k[x] for x in by["confirm"]}
        h["confirm_k"] = _sha("\n".join(f"{x}\t{self.k_confirm[x]}" for x in sorted(self.k_confirm)))
        cal = []
        for x in by["diag"]:
            cal += [(x, self.k[x]), (x, 5 if self.k[x] == 1 else self.k[x] - 1)]
        for v in range(1, 6):
            layer = sorted((x for x in by["diag"] if self.k[x] == v), key=lambda x: (_sha("20261129|" + x), x))
            cal += [(x, 0) for x in layer[:40]]
        self.calib_rows = sorted(cal, key=lambda r: f"{r[0]}\t{r[1]}")
        lines = [f"{x}\t{k}" for x, k in self.calib_rows]
        kpos = [line for line, (_, k) in zip(lines, self.calib_rows) if k > 0]
        h["calib"] = _sha("\n".join(lines))
        h["calib_kpos"] = _sha("\n".join(kpos))
        h["calib_k0"] = _sha("\n".join(sorted(x for x, k in self.calib_rows if k == 0)))
        self.dev_select_k0 = frozenset(by["dev_select"])
        self.bank_k0 = frozenset(x for x in by["bank"] if self.k[x] == 0)
        h["dev_select_k0"] = _sha("\n".join(sorted(self.dev_select_k0)))
        h["bank_k0"] = _sha("\n".join(sorted(self.bank_k0)))
        w1 = [f"{x}\t{j}" for x in self.sft_cand for j in range(1, 6)] + kpos
        w1 += [f"{x}\t{self.k[x]}" for x in by["dev_select"] + by["dev_power"]]
        w1 += [f"{x}\t{self.k[x]}" for x in by["bank"] if self.k[x] >= 1]
        h["w1_local"] = _sha("\n".join(sorted(w1)))
        self.hashes = h
        for name, want in HASH.items():
            if h[name] != want:
                raise SystemExit("MANIFEST_STALE: " + name)

    def guard(self, keys, phase):
        if phase not in PHASE_SPLITS:
            raise SystemExit("GUARD_PHASE")
        canon = [key.removesuffix("-k0") for key in list(keys)]
        if "confirm" not in PHASE_SPLITS[phase] and any(self.split.get(c) == "confirm" for c in canon):
            raise SystemExit("CONFIRM_KEY")
        for c in canon:
            if c not in self.split:
                if phase == "mathif" and c.startswith("mathif-"):
                    continue
                raise SystemExit("GUARD_UNKNOWN")
            s = self.split[c]
            if phase == "mathif":
                ok = s == "excluded" and c.startswith("gsm8k-test-")
            else:
                ok = s in PHASE_SPLITS[phase]
            if not ok:
                raise SystemExit(f"GUARD_SPLIT: {phase} {s}")


def load(drive_root) -> Manifest:
    raw = (Path(drive_root) / "manifest_v3.tsv").read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    if file_sha != HASH["manifest"]:
        raise SystemExit("MANIFEST_STALE: manifest")
    if not raw or b"\r" in raw or raw.endswith(b"\n"):
        raise SystemExit("MANIFEST_STALE: format")
    cells = [line.split("\t") for line in raw.decode("utf-8").split("\n")]
    keys = [r[0] for r in cells]
    if (len(cells) != 8792 or keys != sorted(set(keys))
            or any(len(r) != 4 or r[1] not in SPLITS or r[2] not in ("-", "0", "1", "2", "3", "4", "5") for r in cells)):
        raise SystemExit("MANIFEST_STALE: format")
    rows = [(key, s, None if k == "-" else int(k), c) for key, s, k, c in cells]
    m = Manifest(rows, file_sha)
    splits_of = {}
    for key, s, _, c in rows:
        if s != "excluded":
            splits_of.setdefault(c, set()).add(s)
    if any(len(v) > 1 for v in splits_of.values()):
        raise SystemExit("MANIFEST_BK2")
    return m
