"""Constraint monitors: ten state entries per constraint and five generic counters (Section 3.3, Table 1).

The counting expressions in the _c_* functions are adapted from the IFEval checker as distributed with MathIF
(constraint_checker.py), Copyright 2023 The Google Research Authors, Apache License 2.0. Modified to return counts for a
response prefix. See THIRD_PARTY.md."""
import math
import re

import nltk

from cmsi import mif
from cmsi.content import content_text
from cmsi.mathif import load
from cmsi.specgen import REPEAT_PH

N_COUNTER = 5
N_FEAT = 10


def _copy_util():
    load()
    import constraint_util
    return constraint_util


def _log(x):
    return math.copysign(math.log1p(abs(x)), x)


def _paragraphs(text):
    return sum(1 for p in re.split(r"\s?\*\*\*\s?", text) if p.strip())


def counters(text) -> list:
    U = _copy_util()
    cur = re.split(r"[.!?]\s", text)[-1]
    return [_log(v) for v in (U.count_words(text), U.count_sentences(text), _paragraphs(text),
                              len(re.split(r"\n\s*\n", text.strip())) if text.strip() else 0,
                              U.count_words(cur))]


def _closed(text):
    for i in range(len(text) - 1, -1, -1):
        if text[i].isspace():
            return text[: i + 1]
    return ""


def _lt(inst):
    return inst._comparison_relation == "less than"


def _c_existence(text, inst):
    return sum(1 for k in inst._keywords if re.search(k, text, flags=re.IGNORECASE)), len(inst._keywords)


def _c_frequency(text, inst):
    return len(re.findall(inst._keyword, text, flags=re.IGNORECASE)), inst._frequency


def _c_words(text, inst):
    return _copy_util().count_words(text), inst._num_words


def _c_bullets(text, inst):
    a = re.findall(r"^\s*\*[^\*].*$", text, flags=re.MULTILINE)
    b = re.findall(r"^\s*-.*$", text, flags=re.MULTILINE)
    return len(a) + len(b), inst._num_bullets


def _c_highlights(text, inst):
    c = 0
    for h in re.findall(r"\*[^\n\*]*\*", text):
        if h.strip("*").strip():
            c += 1
    for h in re.findall(r"\*\*[^\n\*]*\*\*", text):
        if h.removeprefix("**").removesuffix("**").strip():
            c += 1
    return c, inst._num_highlights


def _c_sections(text, inst):
    return len(re.split(r"\s?" + inst._section_spliter + r"\s?\d+\s?", text)) - 1, inst._num_sections


def _c_capital(text, inst):
    return sum(1 for w in nltk.word_tokenize(text) if w.isupper()), inst._frequency


def _c_repeat(text, inst):
    v, q = text.strip().lower(), inst._prompt_to_repeat.strip().lower()
    c = 0
    for a, b in zip(v, q):
        if a != b:
            break
        c += 1
    return c, len(q)


def _c_end(text, inst):
    v = text.strip().strip('"').lower()
    ph = inst._end_phrase.strip().lower()
    return max(k for k in range(len(ph) + 1) if v.endswith(ph[:k])), len(ph)


def _forbidden_closed(text, inst):
    return any(m.end() < len(text) for w in inst._forbidden_words
               for m in re.finditer(r"\b" + w + r"\b", text, flags=re.IGNORECASE))


def _repeat_v_q(text, inst):
    return text.strip().lower(), inst._prompt_to_repeat.strip().lower()


def _repeat_sat(text, inst, c, n):
    v, q = _repeat_v_q(text, inst)
    return v != "" and v.startswith(q)


def _repeat_viol(text, inst, c, n):
    v, q = _repeat_v_q(text, inst)
    return not q.startswith(v) and not v.startswith(q)


def _quotation_viol(text, inst, c, n):
    s = text.strip()
    return s != "" and s[0] != '"'


SPEC = {
    "keywords:existence": (_c_existence, ("keywords",), "ge", lambda t, i, c, n: c == n, None),
    "keywords:frequency": (_c_frequency, ("keyword", "frequency", "relation"), "inst",
                           lambda t, i, c, n: not _lt(i) and c >= n, lambda t, i, c, n: _lt(i) and c >= n),
    "keywords:forbidden_words": (None, ("forbidden_words",), None, None, lambda t, i, c, n: _forbidden_closed(t, i)),
    "length_constraint_checkers:number_words": (_c_words, ("num_words", "relation"), "inst",
                                                lambda t, i, c, n: not _lt(i) and c >= n, lambda t, i, c, n: _lt(i) and c >= n),
    "detectable_format:number_bullet_lists": (_c_bullets, ("num_bullets",), "eq", None, lambda t, i, c, n: c > n),
    "detectable_format:number_highlighted_sections": (_c_highlights, ("num_highlights",), "ge", lambda t, i, c, n: c >= n, None),
    "detectable_format:multiple_sections": (_c_sections, ("section_spliter", "num_sections"), "ge", lambda t, i, c, n: c >= n, None),
    "change_case:capital_word_frequency": (_c_capital, ("capital_frequency", "capital_relation"), "inst",
                                           lambda t, i, c, n: not _lt(i) and _c_capital(_closed(t), i)[0] >= n,
                                           lambda t, i, c, n: _lt(i) and _c_capital(_closed(t), i)[0] >= n),
    "change_case:english_capital": (None, (), None, None, lambda t, i, c, n: not (t + "A").isupper()),
    "change_case:english_lowercase": (None, (), None, None, lambda t, i, c, n: not (t + "a").islower()),
    "punctuation:no_comma": (None, (), None, None, lambda t, i, c, n: "," in t),
    "combination:repeat_prompt": (_c_repeat, ("prompt_to_repeat",), "eq", _repeat_sat, _repeat_viol),
    "startend:end_checker": (_c_end, ("end_phrase",), "eq", None, None),
    "startend:quotation": (None, (), None, None, _quotation_viol),
}
TYPES = sorted(SPEC)


class Monitors:

    def __init__(self, ids, kwargs):
        for kw in kwargs:
            if isinstance(kw, dict) and kw.get("prompt_to_repeat") == REPEAT_PH:
                raise ValueError("REPEAT_UNBOUND")
        reg = load()
        self.ids, self.kwargs, self.insts = ids, kwargs, []
        for iid, kw in zip(ids, kwargs):
            row = SPEC[iid]
            args = {k: v for k, v in kw.items() if v} if kw else {}
            for name in row[1]:
                if name not in args:
                    raise KeyError(f"{iid}: {name}")
            inst = reg[iid](iid)
            inst.build_description(**args)
            self.insts.append(inst)
        self.types = [TYPES.index(i) for i in ids]

    def __call__(self, text):
        counters, selected = self._evaluate_slots(text, ())
        return counters, [feature for _, feature in selected]

    def _evaluate_slots(self, text, skip_slots):
        slots = [j for j in range(len(self.ids)) if j not in skip_slots]
        ids = [self.ids[j] for j in slots]
        kwargs = [self.kwargs[j] for j in slots]
        strict = mif.judge_strict(text, ids, kwargs)[0] if slots else []
        Fm = []
        for j, iid, y in zip(slots, ids, strict, strict=True):
            inst = self.insts[j]
            count, _need, rel, sat, viol = SPEC[iid]
            f = [0.0] * N_FEAT
            f[0] = float(y)
            c = n = None
            if count is not None:
                c, n = count(text, inst)
            if sat is not None and sat(text, inst, c, n):
                f[1] = 1.0
            if viol is not None and viol(text, inst, c, n):
                f[2] = 1.0
            if count is not None:
                hot = 0 if rel == "ge" else 2 if rel == "eq" else (1 if _lt(inst) else 0)
                r = n - 1 - c if hot == 1 else n - c
                f[3], f[4], f[5] = _log(c), _log(n), _log(r)
                f[6] = min(c / max(n, 1), 2.0)
                f[7 + hot] = 1.0
            Fm.append((j, f))
        return counters(text), Fm


def prefixes(tok, ids, limit=768) -> list:
    if len(ids) > limit:
        raise AssertionError(f"prefixes는 {limit}토큰 이하 전용: {len(ids)}")
    return [content_text(tok, ids[:t]) for t in range(len(ids) + 1)]


def monitor_spec(ids, kwargs, mode) -> tuple:  # (ids, kwargs, lang_dropped)
    for kw in kwargs:
        if isinstance(kw, dict) and kw.get("prompt_to_repeat") == REPEAT_PH:
            raise ValueError("REPEAT_UNBOUND")
    if mode not in ("train", "mathif_eval"):
        raise ValueError("MONITOR_MODE")
    if len(ids) != len(kwargs):
        raise ValueError("MONITOR_SPEC_LEN")

    lang = "language:response_language"
    keep_ids, keep_kw = [], []
    for iid, kw in zip(ids, kwargs):
        if mode == "mathif_eval" and iid == lang:
            continue
        if not isinstance(iid, str) or iid not in SPEC:
            raise KeyError(iid)
        keep_ids.append(iid)
        keep_kw.append(kw)
    return keep_ids, keep_kw, len(ids) - len(keep_ids)
