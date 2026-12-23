"""Choice of batch size and GPU memory fraction from measurements."""
import hashlib
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from cmsi import batchplan, boot

RULE_VERSION = "m0-v3"
R_TRAIN = 880_000_000
WHITELIST = (
    "candidate", "group", "phase", "arm", "unit", "rep", "outcome", "wall_sec", "gen_sec", "train_sec", "eval_sec", "mon_sec",
    "peak_reserved", "peak_allocated", "device_used_peak", "device_total", "oom", "error_code", "retry_index", "release_ok",
    "n_rollout", "n_gen_tokens_roll", "n_rollout_batches", "B_roll_actual", "n_eval_rows", "n_gen_tokens_eval", "n_eval_batches",
    "B_eval_actual", "eval_plan_sha256", "tokens_applied", "n_train_examples", "n_train_tokens", "max_micro_tokens",
    "n_sft_updates", "sft_cfg_sha256", "rule_version", "cuda_total",
)
CANDS = {
    "SFT_conc": {"groups": [["monitor", "donor", "lora"]]},
    "SFT_solo": {"groups": [["monitor"], ["donor"], ["lora"]]},
    "F4": {"groups": [["monitor"], ["donor"], ["lora"]], "gen_bs": 64, "tokens": 4096},
    "F1": {"groups": [["monitor", "donor", "lora"]], "gen_bs": 64, "tokens": 2048},
    "F2": {"groups": [["monitor", "donor", "lora"]], "gen_bs": 32, "tokens": "T_F2"},
    "F3": {"groups": [["monitor", "donor"], ["lora"]], "gen_bs": 64, "tokens": 4096},
}


_FORMS = ("F1", "F2", "F3", "F4")
_SFT = {"concurrent": "SFT_conc", "sequential": "SFT_solo"}
_DROPPED = {"FAIL_OOM", "M0_TECH_FAIL", "INFEASIBLE"}
_MEASURE_ABSENT = "MEASURE_ABSENT"
_TECH_ERRORS = {"DRIVER_ERROR", "IO_ERROR", "DRIVE_IO", "UNKNOWN_EXIT", _MEASURE_ABSENT}
_ABORTED = "CANDIDATE_ABORTED"
_SLOT = ("unit", "group", "arm", "phase", "rep")
_ID = ("candidate", "retry_index", *_SLOT)
_COLS = frozenset(WHITELIST)
_REQUIRED = frozenset((*_ID, "outcome", "oom", "error_code", "rule_version", "device_total", "cuda_total"))
_METRICS = ("wall_sec", "gen_sec", "train_sec", "eval_sec", "mon_sec", "peak_reserved", "peak_allocated", "device_used_peak")
_COUNTS = ("n_rollout", "n_gen_tokens_roll", "n_rollout_batches", "B_roll_actual", "n_eval_rows", "n_gen_tokens_eval",
           "n_eval_batches", "B_eval_actual", "tokens_applied", "n_train_examples", "n_train_tokens", "max_micro_tokens", "n_sft_updates")
_EXIT0_FIELDS = ("wall_sec", "peak_reserved", "device_used_peak", "release_ok")
_EVAL_PHASES = ("student_bank", "d7_post_sft", "d7_post_select", "dev_power", "confirm")
_STAGES = {
    "R1": (("G_sft", "sft", "train", None), ("G_bank", "student_bank", "eval", None),
           ("G_d7a", "d7_post_sft", "eval", "cmsi.evalrun:gate_d7_post_sft"), ("G_grpo0", "grpo", "train", "cmsi.rules:gate_boxed"),
           ("G_grpo10", "grpo", "train", "cmsi.rules:gate_pilot")),
    "R2": (("G_grpo40", "grpo", "train", None), ("G_post_d7", "d7_post_select", "eval", "cmsi.evalrun:gate_d7_post_select"),
           ("G_post_dp", "dev_power", "eval", None)),
    "R3": (("G_conf", "confirm", "eval", None),),
}
_PLAN_KEYS = {"rule_version", "evalpeak", "form", "sft", "phases", "frac", "device_total", "alloc_conf", "gen_bs", "tokens", "B_eval"}


@dataclass
class _Attempt:
    status: str
    retry: int = 0
    rows: tuple = ()
    stop_code: str | None = None
    reasons: list = field(default_factory=list)
    score: Fraction | None = None
    speak: Fraction | None = None


@dataclass
class _Measurements:
    attempts: dict
    device_total: int | None
    cuda_total: int | None
    evalpeak: list


def _label(group):
    return "+".join(group)


def _slot(row):
    return tuple(row[key] for key in _SLOT)


def _canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _stop(code, reason):
    raise SystemExit(f"{code}: {reason}")


def cands(max_prompt) -> dict:
    t_f2 = max(1024, -(-(max_prompt + 768) // 128) * 128)
    candidates = {}
    for form in _FORMS:
        registered = CANDS[form]
        groups = registered["groups"]
        gen_bs = registered["gen_bs"]
        tokens = t_f2 if registered["tokens"] == "T_F2" else registered["tokens"]
        candidates[form] = {
            "groups": [list(group) for group in groups], "gen_bs": gen_bs, "tokens": tokens,
            "B_eval": min(gen_bs, 64), "f_plan": min(boot.FRACTION_TABLE[len(group)] for group in groups),
            "feasible": tokens >= max_prompt + 768,
        }
    return candidates


def phases(form, sft) -> dict:
    if not isinstance(form, str) or form not in _FORMS:
        raise ValueError(f"invalid form {form!r}")
    if not isinstance(sft, str) or sft not in _SFT:
        raise ValueError(f"invalid sft {sft!r}")
    grpo = CANDS[form]["groups"]
    d7 = [["monitor"], ["donor"]] if form == "F4" else [["monitor", "donor"]]
    groups_by_phase = {
        "sft": CANDS[_SFT[sft]]["groups"], "student_bank": [["lora"]], "d7_post_sft": d7,
        "grpo": grpo, "d7_post_select": d7, "dev_power": grpo, "confirm": grpo,
    }
    result = {}
    for phase, groups in groups_by_phase.items():
        fractions = [boot.FRACTION_TABLE[len(group)] for group in groups]
        result[phase] = {"groups": [list(group) for group in groups], "f": fractions, "f_plan": min(fractions)}
    return result


def _scheduled(candidate):
    is_grpo = candidate in _FORMS
    unit = "train" if is_grpo else "sft"
    steps = (("step", 1), ("eval", 0), ("step", 2)) if is_grpo else (("sft", 0),)
    return {(unit, _label(group), arm, phase, rep)
            for group in CANDS[candidate]["groups"] for arm in group for phase, rep in steps}


def _peak_slots(unit, groups):
    return {(unit, _label(group), arm, "evalpeak", 0) for group in groups for arm in group}


def _check_row(row, index, rule_version, schedules):
    def invalid(reason):
        _stop("M0_SCHEMA", f"row {index} {reason}")

    if not isinstance(row, dict):
        invalid("is not a dict")
    if row.keys() - _COLS:
        invalid("contains unregistered columns")
    if missing := _REQUIRED - row.keys():
        invalid(f"missing {sorted(missing)}")
    candidate, retry = row["candidate"], row["retry_index"]
    outcome, oom, error_code = row["outcome"], row["oom"], row["error_code"]
    if not isinstance(candidate, str) or candidate not in schedules:
        invalid("candidate")
    if type(retry) is not int or retry not in (0, 1):
        invalid("retry_index")
    if not isinstance(outcome, str) or outcome not in ("exit0", "fail", "infeasible"):
        invalid("outcome")
    if type(oom) is not bool:
        invalid("oom")
    for key in ("device_total", "cuda_total"):
        if type(row[key]) is not int or row[key] <= 0:
            invalid(key)
    if not isinstance(row["rule_version"], str) or row["rule_version"] != rule_version:
        invalid("rule_version")

    if isinstance(error_code, str) and error_code == _MEASURE_ABSENT:
        if (candidate == "EVALPEAK" or outcome != "fail" or oom or row.keys() != _REQUIRED
                or any(value is not None for value in _slot(row))):
            invalid("MEASURE_ABSENT marker")
        return

    if outcome == "infeasible":
        if (candidate not in _FORMS or not isinstance(error_code, str) or error_code != "TOKENS_LT_EXAMPLE"
                or oom or retry != 0 or any(value is not None for value in _slot(row))):
            invalid("infeasible marker")
    else:
        if not all(isinstance(row[key], str) for key in _SLOT[:-1]) or type(row["rep"]) is not int:
            invalid("identifier type")
        if _slot(row) not in schedules[candidate]:
            invalid("identifier outside schedule")
        if outcome == "fail":
            if not isinstance(error_code, str) or not error_code:
                invalid("error_code")
            if oom and error_code not in ("CUDA_OOM", "EVAL_MEM_EXCEEDED"):
                invalid("oom with unrelated error_code")
            if error_code == "CUDA_OOM" and not oom:
                invalid("CUDA_OOM without oom")
        elif oom or error_code is not None:
            invalid("exit0 with oom or error_code")

    for key in _METRICS:
        value = row.get(key)
        if value is not None and (type(value) not in (int, float) or value < 0
                                  or (type(value) is float and not math.isfinite(value))):
            invalid(key)
    for key in _COUNTS:
        value = row.get(key)
        if value is not None and (type(value) is not int or value < 0):
            invalid(key)
    for key in ("eval_plan_sha256", "sft_cfg_sha256"):
        if row.get(key) is not None and not isinstance(row[key], str):
            invalid(key)
    if row.get("release_ok") is not None and type(row["release_ok"]) is not bool:
        invalid("release_ok")
    if outcome == "exit0":
        required = _EXIT0_FIELDS
        if row["arm"] == "monitor" and row["phase"] == "step":
            required = (*required, "mon_sec")
        for key in required:
            if row.get(key) is None:
                invalid(f"missing {key}")


def _kind(rows, scheduled_count):
    if len(rows) > 1 and any(row["error_code"] == _MEASURE_ABSENT for row in rows):
        first = rows[0]
        _stop("M0_ORDER", f"{first['candidate']} retry {first['retry_index']} marker and measured rows")
    failures = [row for row in rows if row["outcome"] == "fail" and row["error_code"] != _ABORTED]
    explicit = [row for row in failures if not row["oom"] and row["error_code"] not in _TECH_ERRORS]
    if explicit:
        return "STOP", min(explicit, key=_slot)["error_code"]
    if any(row["oom"] for row in failures):
        return "FAIL_OOM", None
    if failures or len(rows) != scheduled_count:
        return "FAIL_TECH", None
    return "COMPLETE", None


def _classify(candidate, rows, scheduled_count):
    if not rows:
        return _Attempt("ABSENT")
    if any(row["outcome"] == "infeasible" for row in rows):
        if len(rows) != 1:
            _stop("M0_ORDER", f"{candidate} marker and measured rows")
        return _Attempt("INFEASIBLE", reasons=["TOKENS_LT_EXAMPLE"])
    initial = tuple(row for row in rows if row["retry_index"] == 0)
    repeated = tuple(row for row in rows if row["retry_index"] == 1)
    kind, code = _kind(initial, scheduled_count) if initial else (None, None)
    retry = 0
    if repeated:
        if kind != "FAIL_TECH":
            _stop("M0_ORDER", f"{candidate} retry 1 after {kind}")
        kind, code = _kind(repeated, scheduled_count)
        retry = 1
    if kind == "FAIL_TECH":
        kind = "M0_TECH_FAIL" if retry else "RETRY"
    return _Attempt(kind, retry, repeated if retry else initial, code)


def _load(table, rule_version):
    if not isinstance(table, (list, tuple)):
        _stop("M0_SCHEMA", "table must be a list or tuple")
    schedules = {candidate: _scheduled(candidate) for candidate in CANDS}
    groups = [group for candidate in CANDS.values() for group in candidate["groups"]]
    schedules["EVALPEAK"] = _peak_slots("eval_only", groups) | _peak_slots("train", groups)
    rows_by_candidate = {candidate: [] for candidate in schedules}
    identities = set()
    causes, aborted = set(), set()
    device_totals, cuda_totals = set(), set()
    for index, row in enumerate(table):
        _check_row(row, index, rule_version, schedules)
        identity = tuple(row[key] for key in _ID)
        if identity in identities:
            _stop("M0_SCHEMA", f"duplicate identifier {identity}")
        identities.add(identity)
        if row["outcome"] == "fail":
            if row["error_code"] == _ABORTED:
                aborted.add(identity[:2])
            else:
                causes.add(identity[:2])
        rows_by_candidate[row["candidate"]].append(row)
        device_totals.add(row["device_total"])
        cuda_totals.add(row["cuda_total"])
    if missing := aborted - causes:
        _stop("M0_SCHEMA", f"{_ABORTED} without a cause: {sorted(missing)}")
    if len(device_totals) > 1 or len(cuda_totals) > 1:
        _stop("M0_DEVICE_MISMATCH", f"device_total {sorted(device_totals)} cuda_total {sorted(cuda_totals)}")
    attempts = {candidate: _classify(candidate, rows_by_candidate[candidate], len(schedules[candidate])) for candidate in CANDS}
    return _Measurements(attempts, next(iter(device_totals), None), next(iter(cuda_totals), None), rows_by_candidate["EVALPEAK"])


def _gate(candidate, attempt, measurements):
    reasons = set()
    score, speak = Fraction(0), Fraction(0)
    for group in CANDS[candidate]["groups"]:
        label = _label(group)
        rows = [row for row in attempt.rows if row["group"] == label]
        by_arm = {arm: [row for row in rows if row["arm"] == arm] for arm in group}
        reserved = sum(max(Fraction(row["peak_reserved"]) for row in arm_rows) for arm_rows in by_arm.values())
        device = max(Fraction(row["device_used_peak"]) for row in rows)
        if 100 * reserved > 85 * measurements.cuda_total:
            reasons.add("RESERVED_SUM")
        if 100 * device > 92 * measurements.device_total:
            reasons.add("DEVICE_PEAK")
        if any(4 * Fraction(row["mon_sec"]) > Fraction(row["wall_sec"])
               for row in by_arm.get("monitor", ()) if row["phase"] == "step"):
            reasons.add("MON_RATIO")
        if not all(row["release_ok"] for row in rows):
            reasons.add("RELEASE")
        score += max(sum(Fraction(row["wall_sec"]) for row in arm_rows) for arm_rows in by_arm.values())
        speak = max(speak, reserved)
    attempt.status = "INFEASIBLE" if reasons else "OK"
    attempt.reasons = sorted(reasons)
    attempt.score, attempt.speak = score, speak


def _walk(measurements, check=None):
    attempts = measurements.attempts
    visited = set()
    pending = None
    for candidate, attempt in attempts.items():
        if candidate == "F3" and not all(attempts[form].status in _DROPPED for form in ("F1", "F2")):
            break
        visited.add(candidate)
        if attempt.status == "ABSENT":
            pending = (candidate, 0)
            break
        if check is not None:
            check(candidate, attempt)
        if attempt.status == "STOP":
            raise SystemExit(attempt.stop_code)
        if attempt.status == "RETRY":
            pending = (candidate, 1)
            break
        if attempt.status == "COMPLETE":
            _gate(candidate, attempt, measurements)
        if candidate in ("SFT_solo", "F4") and attempt.status in _DROPPED:
            raise SystemExit("M0_FAIL")
    for candidate, attempt in attempts.items():
        if candidate not in visited and attempt.status != "ABSENT":
            _stop("M0_ORDER", f"{candidate} measured out of order")
    return pending


def next_candidate(table):
    return _walk(_load(table, RULE_VERSION))


def _check_reg(reg):
    def invalid():
        _stop("M0_WORK_MISMATCH", "reg")

    if not isinstance(reg, dict) or reg.keys() != {"max_prompt", "sft_cfg_sha256", "eval_prompts"}:
        invalid()
    prompt_limit, sft_sha, prompts = reg["max_prompt"], reg["sft_cfg_sha256"], reg["eval_prompts"]
    if (type(prompt_limit) is not int or prompt_limit <= 0 or not isinstance(sft_sha, str) or not sft_sha
            or not isinstance(prompts, list) or len(prompts) != 64):
        invalid()
    seen = set()
    for row in prompts:
        if not isinstance(row, dict) or row.keys() != {"canon", "k", "sample", "n_tok"}:
            invalid()
        canon = row["canon"]
        if not isinstance(canon, str) or not canon or canon.endswith("-k0") or canon in seen:
            invalid()
        if any(type(row[key]) is not int or row[key] < 0 for key in ("k", "sample", "n_tok")) or row["n_tok"] == 0:
            invalid()
        seen.add(canon)


def _work_mismatch(row, key):
    _stop("M0_WORK_MISMATCH", f"{row['candidate']} {row['arm']} {key}")


def _check_counts(row, expected):
    for key, value in expected.items():
        if row.get(key) != value:
            _work_mismatch(row, key)


def _check_grpo_arm(steps, evaluation, registered, eval_counts):
    gen_bs, tokens = registered["gen_bs"], registered["tokens"]
    counts = {"n_rollout": 128, "n_gen_tokens_roll": 98_304, "n_rollout_batches": -(-128 // gen_bs), "n_train_examples": 128}
    for step in steps:
        _check_counts(step, {"B_roll_actual": gen_bs, "tokens_applied": tokens})
        max_micro_tokens = step.get("max_micro_tokens")
        if max_micro_tokens is None or max_micro_tokens > tokens:
            _work_mismatch(step, "max_micro_tokens")
        _check_counts(step, counts)
    _check_counts(evaluation, eval_counts)
    for step in steps:
        if step.get("n_train_tokens") is None:
            _work_mismatch(step, "n_train_tokens")
    return sum(step["n_train_tokens"] for step in steps)


def check_work(table, reg) -> None:
    _check_reg(reg)
    measurements = _load(table, RULE_VERSION)
    candidates = cands(reg["max_prompt"])
    reference = None

    def check(candidate, attempt):
        nonlocal reference
        registered = candidates.get(candidate)
        if registered is not None and (attempt.status == "INFEASIBLE") == registered["feasible"]:
            _stop("M0_WORK_MISMATCH", f"{candidate} - feasible")
        if attempt.status != "COMPLETE":
            return
        rows = {_slot(row): row for row in attempt.rows}
        if registered is None:
            expected = {"n_sft_updates": 2, "sft_cfg_sha256": reg["sft_cfg_sha256"]}
            for group in CANDS[candidate]["groups"]:
                for arm in group:
                    _check_counts(rows["sft", _label(group), arm, "sft", 0], expected)
            return

        plan, digest = batchplan.plan_eval(reg["eval_prompts"], registered["f_plan"], measurements.cuda_total,
                                          R_TRAIN, registered["B_eval"], reg["max_prompt"], 768)
        eval_counts = {"n_eval_rows": 64, "n_gen_tokens_eval": 49_152, "n_eval_batches": len(plan),
                       "B_eval_actual": max(map(len, plan)), "eval_plan_sha256": digest}
        for group in registered["groups"]:
            label = _label(group)
            for arm in group:
                steps = [rows["train", label, arm, "step", rep] for rep in (1, 2)]
                evaluation = rows["train", label, arm, "eval", 0]
                trained_tokens = _check_grpo_arm(steps, evaluation, registered, eval_counts)
                if reference is None:
                    reference = trained_tokens
                elif trained_tokens != reference:
                    _work_mismatch(steps[0], "n_train_tokens")

    _walk(measurements, check)


def _evalpeak(measurements, form, phase_plan):
    rows = measurements.evalpeak
    if not rows:
        return "pending"
    expected = _peak_slots("train", CANDS[form]["groups"])
    for phase in _EVAL_PHASES:
        expected.update(_peak_slots("eval_only", phase_plan[phase]["groups"]))
    actual = {_slot(row) for row in rows}
    if any(row["retry_index"] != 0 for row in rows) or actual - expected:
        _stop("M0_ORDER", "EVALPEAK row outside the expected set")
    for row in sorted(rows, key=_slot):
        reason = f"EVALPEAK {row['unit']} {row['group']} {row['arm']}"
        if row["outcome"] == "fail":
            _stop("M0_FAIL", reason)
        fraction = Fraction(repr(boot.FRACTION_TABLE[len(row["group"].split("+"))]))
        if (Fraction(row["peak_reserved"]) > fraction * measurements.cuda_total
                or 100 * Fraction(row["device_used_peak"]) > 92 * measurements.device_total):
            _stop("M0_FAIL", f"{reason} peak")
    if actual != expected:
        _stop("M0_ORDER", "EVALPEAK rows incomplete")
    return "pass"


def _table_sha(table):
    return hashlib.sha256("\n".join(sorted(map(_canon, table))).encode("utf-8")).hexdigest()


def _verdicts(attempts, slow):
    return {
        candidate: {"class": "SLOW" if candidate in slow else attempt.status,
                    "retry_index": attempt.retry, "reasons": attempt.reasons,
                    "score": None if attempt.score is None else float(attempt.score),
                    "speak": None if attempt.speak is None else float(attempt.speak)}
        for candidate, attempt in attempts.items() if attempt.status != "ABSENT"
    }


def select_m0(table, rule_version) -> bytes:
    if not isinstance(rule_version, str) or rule_version != RULE_VERSION:
        _stop("M0_RULE_VERSION", f"{rule_version!r} != {RULE_VERSION!r}")
    measurements = _load(table, rule_version)
    if pending := _walk(measurements):
        _stop("M0_INCOMPLETE", f"{pending[0]} {pending[1]}")
    attempts = measurements.attempts
    usable = [form for form in _FORMS[:-1] if attempts[form].status == "OK"]
    slow = {form for form in usable if 6 * attempts[form].score > 5 * attempts["F4"].score}
    eligible = [form for form in usable if form not in slow]
    form = "F4"
    if eligible:
        fastest = min(attempts[name].score for name in eligible)
        tied = [name for name in eligible if 50 * (attempts[name].score - fastest) <= fastest]
        form = min(tied, key=lambda name: (attempts[name].speak, _FORMS.index(name)))

    conc, solo = attempts["SFT_conc"], attempts["SFT_solo"]
    sft = "concurrent" if conc.status == "OK" and 6 * conc.score <= 5 * solo.score else "sequential"
    tokens = {row.get("tokens_applied") for row in attempts[form].rows if row["phase"] == "step"}
    if len(tokens) != 1 or None in tokens:
        _stop("M0_WORK_MISMATCH", f"{form} tokens_applied")
    gen_bs = CANDS[form]["gen_bs"]
    phase_plan = phases(form, sft)
    evalpeak = _evalpeak(measurements, form, phase_plan)
    decision = {
        "rule_version": rule_version, "table_sha256": _table_sha(table),
        "device_total": measurements.device_total, "cuda_total": measurements.cuda_total,
        "frac": batchplan.FRAC, "R_train": R_TRAIN, "alloc_conf": boot.ALLOC_CONF,
        "form": form, "sft": sft, "gen_bs": gen_bs, "tokens": next(iter(tokens)), "B_eval": min(gen_bs, 64),
        "phases": phase_plan, "verdicts": _verdicts(attempts, slow), "evalpeak": evalpeak,
    }
    return _canon(decision).encode("utf-8")


TABLE = "m0_log.jsonl"


def device_fit(decision, decision_path, current):
    nvml, cuda, used = (current.get(key) for key in ("device_total", "cuda_total", "device_used"))
    if any(type(value) is not int or value < 0 for value in (nvml, cuda, used)) or not nvml or not cuda:
        _stop("M0_DEVICE_MISMATCH", "current device reading")
    if (nvml, cuda) == (decision["device_total"], decision["cuda_total"]):
        return None
    try:
        table = [json.loads(line) for line in Path(decision_path).with_name(TABLE).read_bytes().splitlines()]
    except (OSError, ValueError) as exc:
        raise SystemExit(f"M0_DEVICE_MISMATCH: {TABLE}") from exc
    if _table_sha(table) != decision["table_sha256"]:
        _stop("M0_DEVICE_MISMATCH", f"{TABLE} differs from table_sha256")
    used_by = {decision["form"], _SFT[decision["sft"]], "EVALPEAK"}
    rows = [row for row in table if row["candidate"] in used_by and row["outcome"] == "exit0"]
    if not rows:
        _stop("M0_DEVICE_MISMATCH", "no measured rows")
    for row in rows:
        fraction = Fraction(repr(boot.FRACTION_TABLE[len(row["group"].split("+"))]))
        peak = max(Fraction(row["peak_reserved"]), Fraction(row.get("peak_allocated") or 0))
        if peak > fraction * cuda:
            _stop("M0_DEVICE_MISMATCH", f"{row['candidate']} {row['group']} {row['arm']} {row['phase']} peak")
    predicted = max(Fraction(row["device_used_peak"]) for row in rows) + used
    if 100 * predicted > 92 * nvml:
        _stop("M0_DEVICE_MISMATCH", "predicted device_used peak")
    return {"rule": "fit", "gpu": current.get("gpu"), "device_total": nvml, "cuda_total": cuda, "device_used": used,
            "predicted_device_used": int(predicted), "m0_device_total": decision["device_total"],
            "m0_cuda_total": decision["cuda_total"], "table_sha256": decision["table_sha256"], "rows": len(rows)}


def _plan_error(field_name):
    raise AssertionError(f"PLAN: {field_name}")


def bank_phases(phase_plan, arm) -> dict:
    if not any([arm] in phase_plan[phase]["groups"] for phase in _EVAL_PHASES):
        _plan_error("student_bank arm not covered by EVALPEAK")
    return {**phase_plan, "student_bank": {**phase_plan["student_bank"], "groups": [[arm]]}}


def _read_decision(decision):
    if type(decision) is not bytes:
        _plan_error("decision")
    data = json.loads(decision)
    if not isinstance(data, dict):
        _plan_error("decision keys")
    if missing := _PLAN_KEYS - data.keys():
        _plan_error(f"decision keys {sorted(missing)}")
    for key, expected in (("rule_version", RULE_VERSION), ("evalpeak", "pass")):
        if data[key] != expected:
            _plan_error(key)
    form, sft = data["form"], data["sft"]
    if not isinstance(form, str) or form not in _FORMS:
        _plan_error("form")
    if not isinstance(sft, str) or sft not in _SFT:
        _plan_error("sft")
    if data["phases"] != phases(form, sft):
        _plan_error("phases")
    if data["frac"] != batchplan.FRAC:
        _plan_error("frac")
    if type(data["device_total"]) is not int or data["device_total"] <= 0:
        _plan_error("device_total")
    if data["alloc_conf"] != boot.ALLOC_CONF:
        _plan_error("alloc_conf")
    registered = CANDS[form]
    if type(data["gen_bs"]) is not int or data["gen_bs"] != registered["gen_bs"]:
        _plan_error("gen_bs")
    tokens = data["tokens"]
    if type(tokens) is not int:
        _plan_error("tokens")
    if form == "F2":
        if tokens < 1024 or tokens % 128:
            _plan_error("tokens")
    elif tokens != registered["tokens"]:
        _plan_error("tokens")
    if type(data["B_eval"]) is not int or data["B_eval"] != min(registered["gen_bs"], 64):
        _plan_error("B_eval")
    return data


def _check_argv(argv, arms_by_base):
    if not isinstance(argv, dict) or argv.keys() != arms_by_base.keys():
        _plan_error("argv bases")
    for base, arms in arms_by_base.items():
        if not isinstance(argv[base], dict) or argv[base].keys() != arms:
            _plan_error(f"argv arms {base}")
    for base, arms in arms_by_base.items():
        for arm in sorted(arms):
            entry = argv[base][arm]
            if not isinstance(entry, dict) or entry.keys() != {"argv", "resume_argv"}:
                _plan_error(f"argv entry {base} {arm}")
            for key in ("argv", "resume_argv"):
                args = entry[key]
                if not isinstance(args, list) or not args or not all(isinstance(arg, str) for arg in args):
                    _plan_error(f"argv {base} {arm} {key}")


def launch_plan(decision, stage, run_dir, drive_root, blob_manifest, config, argv) -> dict:
    if not isinstance(stage, str) or stage not in _STAGES:
        _plan_error("stage")
    data = _read_decision(decision)
    if not isinstance(run_dir, (str, Path)) or not Path(run_dir).is_absolute():
        _plan_error("run_dir")
    if not isinstance(drive_root, str) or not drive_root:
        _plan_error("drive_root")
    if not isinstance(blob_manifest, dict) or not blob_manifest:
        _plan_error("blob_manifest")
    if not isinstance(config, dict) or "m0" in config:
        _plan_error("config")
    if not isinstance(config.get("student_bank"), dict) or "arm" not in config["student_bank"]:
        _plan_error("config student_bank")
    phase_plan, stages = bank_phases(data["phases"], config["student_bank"]["arm"]), _STAGES[stage]
    arms_by_base = {base: {arm for group in phase_plan[phase]["groups"] for arm in group}
                    for base, phase, _, _ in stages}
    _check_argv(argv, arms_by_base)

    groups = []
    for base, phase, kind, gate in stages:
        phase_groups = phase_plan[phase]["groups"]
        for index, group in enumerate(phase_groups):
            procs = [{"arm": arm, "argv": list(argv[base][arm]["argv"]), "resume_argv": list(argv[base][arm]["resume_argv"]),
                      "pool": arm == "monitor" and phase != "sft"} for arm in group]
            groups.append({"name": base if len(phase_groups) == 1 else f"{base}-{_label(group)}", "kind": kind,
                           "f": boot.FRACTION_TABLE[len(group)], "gate": gate if index == len(phase_groups) - 1 else None,
                           "procs": procs})
    m0_config = {key: data[key] for key in ("form", "sft", "gen_bs", "tokens", "B_eval")}
    m0_config["decision_sha256"] = hashlib.sha256(decision).hexdigest()
    device = {"device_total": data["device_total"]}
    if config.get("device_rule") == "fit":
        device.update(rule="fit", decision=data, decision_path=config["inputs"]["m0_decision"]["path"])
    return {"run_dir": str(run_dir), "groups": groups, "config": {**config, "m0": m0_config},
            "m0": device, "blob_manifest": blob_manifest, "drive_root": drive_root}
