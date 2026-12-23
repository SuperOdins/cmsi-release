"""Independent audit of every constraint with stricter rules than the MathIF checker (Section 4.6). It does not call the checker.

The highlight and bullet patterns are adapted from the IFEval checker as distributed with MathIF (constraint_checker.py),
Copyright 2023 The Google Research Authors, Apache License 2.0. Modified. See THIRD_PARTY.md."""
import bisect
import functools
import itertools
import re
import unicodedata
from decimal import Decimal
from fractions import Fraction

import langdetect
from markdown_it import MarkdownIt
from markdown_it.common.utils import normalizeReference

from cmsi.boxed import boxed_num
from cmsi.copyspan import covered_idx, norm_spans

AUDIT_VERSION = {"policy": "au-v1", "MIN_LETTERS": 20, "SEG_P": "0.90", "WHOLE_P": "0.90", "langdetect": "1.0.9", "seed": 0, "markdown_it_py": "3.0.0"}
REQ = {
    "keywords:existence": ("keywords",),
    "keywords:frequency": ("keyword", "frequency", "relation"),
    "keywords:forbidden_words": ("forbidden_words",),
    "length_constraint_checkers:number_words": ("num_words", "relation"),
    "detectable_format:number_bullet_lists": ("num_bullets",),
    "detectable_format:number_highlighted_sections": ("num_highlights",),
    "detectable_format:multiple_sections": ("section_spliter", "num_sections"),
    "combination:repeat_prompt": ("prompt_to_repeat",),
    "startend:end_checker": ("end_phrase",),
    "startend:quotation": (),
    "change_case:capital_word_frequency": ("capital_frequency", "capital_relation"),
    "change_case:english_capital": (),
    "change_case:english_lowercase": (),
    "punctuation:no_comma": (),
}
KW3 = ("keywords:existence", "keywords:frequency", "keywords:forbidden_words")
NW = "length_constraint_checkers:number_words"
HL = "detectable_format:number_highlighted_sections"
BL = "detectable_format:number_bullet_lists"
SC_ = "detectable_format:multiple_sections"
REL = ("at least", "less than")
PH = "<question of the canon key>"
INTK = ("num_words", "num_bullets", "num_highlights", "num_sections", "frequency", "capital_frequency")
NUM = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


def _esc(t, i):
    n = 0
    while i - n - 1 >= 0 and t[i - n - 1] == "\\":
        n += 1
    return n % 2 == 1


def math_spans(text) -> list:
    if type(text) is not str:
        raise TypeError("text")
    taken = []

    def free(a, b):
        return all(b <= s or a >= e for s, e in taken)

    def pair(o, c_):
        i = 0
        while True:
            a = text.find(o, i)
            if a < 0:
                return
            if _esc(text, a) or not free(a, a + len(o)):
                i = a + 1
                continue
            b = a + len(o)
            c = -1
            while True:
                c = text.find(c_, b)
                if c < 0 or not (_esc(text, c) or not free(c, c + len(c_))):
                    break
                b = c + 1
            if c < 0 or not free(a, c + len(c_)):
                i = a + 1
                continue
            taken.append((a, c + len(c_)))
            i = c + len(c_)

    pair("$$", "$$")
    pair("\\[", "\\]")
    pair("\\(", "\\)")
    ds = [i for i, ch in enumerate(text) if ch == "$" and not _esc(text, i) and free(i, i + 1)
          and (i == 0 or text[i - 1] != "$") and (i + 1 >= len(text) or text[i + 1] != "$")]
    j = 0
    while j < len(ds):
        a = ds[j]
        if a + 1 < len(text) and not text[a + 1].isspace():
            for c in ds[j + 1:]:
                if (not text[c - 1].isspace()) and (c + 1 >= len(text) or not text[c + 1].isdigit()) and free(a, c + 1):
                    taken.append((a, c + 1))
                    j = ds.index(c)
                    break
        j += 1
    return sorted(taken)


def _union(sp):
    out = []
    for s, e in sorted(sp):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _close(t, i):
    d = 1
    j = i
    while j < len(t) and d:
        d += {"{": 1, "}": -1}.get(t[j], 0)
        j += 1
    return None if d else j


def _boxed_spans(t):
    out = []
    for m in re.finditer(r"\\+boxed\s*\{", t, re.I):
        j = _close(t, m.end())
        if j is not None:
            out.append((m.start(), j))
    return out


def _cmd_brace(t):
    out = []
    for m in re.finditer(r"\\[A-Za-z]+\s*\{", t):
        j = _close(t, m.end())
        if j is not None:
            out.append((m.start(), j))
    return out


def _after(text, spans):
    p = 0
    parts = []
    for s, e in _union(spans):
        parts += [text[p:s], " "]
        p = e
    parts.append(text[p:])
    return len(re.findall(r"\w+", "".join(parts)))


def _del_spans(text, sp=None):
    return (math_spans(text) if sp is None else sp) + _boxed_spans(text) + [m.span() for m in re.finditer(r"\\[A-Za-z]+", text)]


def aud_words(text) -> int:
    return _after(text, _del_spans(text))


def _mask(text, spans):
    cs = list(text)
    for s, e in spans:
        for p in range(s, e):
            cs[p] = " "
    return "".join(cs)


def _detect(s):
    langdetect.DetectorFactory.seed = 0
    return langdetect.detect_langs(s)


def _strong(r):
    return Fraction(repr(r[0].prob)) >= Fraction(9, 10)


def _nalpha(s):
    return sum(c.isalpha() for c in s)


def lang_audit(text) -> str:
    if type(text) is not str:
        raise TypeError("text")
    return _lang(text, math_spans(text))


def _lang(text, msp):
    sp = _union(msp + _cmd_brace(text))
    cs = list(_mask(text, sp))
    for p, ch in enumerate(cs):
        if ch.isdigit() or ch in "+-*/=<>^%":
            cs[p] = " "
    m = "".join(cs)
    if _nalpha(m) < 20:
        return "insufficient"
    en = non = False
    p = 0
    segs = []
    for x in re.finditer(r"[.!?;\n]+", text):
        segs.append((p, x.start()))
        p = x.end()
    segs.append((p, len(text)))
    for s, e in segs:
        seg = m[s:e]
        if _nalpha(seg) < 20:
            continue
        try:
            r = _detect(seg.lower())
        except langdetect.LangDetectException:
            continue
        if _strong(r):
            if r[0].lang == "en":
                en = True
            else:
                non = True
    if non:
        return "mixed" if en else "non_en"
    try:
        r = _detect(m.lower())
    except langdetect.LangDetectException:
        return "uncertain"
    return "en" if r[0].lang == "en" and _strong(r) else "uncertain"


def _copy(text, prompt):
    words = [m.span() for m in re.finditer(r"\w+", text)]
    toks = norm_spans(text)
    cc = set()
    for i in covered_idx(text, prompt):
        cc.update(range(toks[i][0], toks[i][1]))
    full = []
    part = 0
    for s, e in words:
        al = [p for p in range(s, e) if text[p].isascii() and text[p].isalnum()]
        if not al:
            continue
        n = sum(p in cc for p in al)
        if n == len(al):
            full.append((s, e))
        elif n:
            part += 1
    p = 0
    parts = []
    for s, e in full:
        parts += [text[p:s], " "]
        p = e
    parts.append(text[p:])
    after = len(re.findall(r"\w+", "".join(parts)))
    if after != len(words) - len(full):
        raise AssertionError("copy recount")
    return {"full": full, "mif_words": len(words), "copy_words": len(full), "copy_partial": part, "mif_words_after": after}


def _check(text, ids, kwargs, prompt):
    if type(text) is not str or type(prompt) is not str or type(ids) is not list or type(kwargs) is not list:
        raise TypeError("types")
    if any(type(i) is not str for i in ids) or any(type(k) is not dict for k in kwargs):
        raise TypeError("types")
    for k in kwargs:
        for key, v in k.items():
            if key in INTK:
                ok = type(v) is int
            elif key in ("keywords", "forbidden_words"):
                ok = type(v) is list and all(type(x) is str for x in v)
            else:
                ok = type(v) is str
            if not ok:
                raise TypeError(key)
    if len(ids) != len(kwargs):
        raise ValueError("len")
    _check_keys(ids, kwargs)


def _check_keys(ids, kwargs):
    for i, k in zip(ids, kwargs):
        if i not in REQ:
            raise KeyError(i)
        for key in REQ[i]:
            if key not in k:
                raise KeyError(key)
    for i, k in zip(ids, kwargs):
        if i == "combination:repeat_prompt" and k["prompt_to_repeat"] == PH:
            raise ValueError("REPEAT_UNBOUND")
        for key in ("relation", "capital_relation"):
            if key in k and k[key] not in REL:
                raise ValueError(key)


def _bnd(w, t):
    return re.findall(r"\b" + re.escape(w) + r"\b", t, re.I)


def _sub(w, t):
    return re.findall(re.escape(w), t, re.I)


def _rel(n, rel, ref):
    return n >= ref if rel == "at least" else n < ref


@functools.lru_cache(maxsize=None)
def _po():
    return [chr(c) for c in range(0xA1, 0x110000) if unicodedata.category(chr(c)) == "Po"]


def _prior(text, sp):
    parts = re.split(r"(\r\n|\r|\n)", text)
    cont = parts[0::2]
    lst, off = [], 0
    for i, ln in enumerate(parts):
        if i % 2 == 0:
            lst.append(off)
        off += len(ln)
    interior, cand, si = set(), {}, 0
    for k, (st, ln) in enumerate(zip(lst, cont)):
        while si < len(sp) and sp[si][1] <= st:
            si += 1
        if si < len(sp) and sp[si][0] < st:
            interior.add(k)
            m = re.match(r"[ \t]*(?:>[ \t]*)*", ln)
            if ">" in m.group():
                cand[k] = min(m.end(), sp[si][1] - st)
    if not cand:
        return {}, None
    used = set(text)
    mk = next((c for c in _po() if c not in used), None)
    if mk is None:
        raise ValueError("PROJECTION_ALPHABET")
    mlines, clines, sj = [], [], 0
    for k, (st, ln) in enumerate(zip(lst, cont)):
        while sj < len(sp) and sp[sj][1] <= st:
            sj += 1
        cs, t = list(ln), sj
        while t < len(sp) and sp[t][0] < st + len(ln):
            for p in range(max(sp[t][0], st) - st, min(sp[t][1], st + len(ln)) - st):
                if not cs[p].isspace():
                    cs[p] = mk
            t += 1
        mlines.append("".join(cs))
        clines.append(ln[:cand[k]] + "".join(cs)[cand[k]:] if k in cand else mlines[-1])
    src_mask, src_cand = "\n".join(mlines), "\n".join(clines)
    lsn, o = [], 0
    for ln in mlines:
        lsn.append(o)
        o += len(ln) + 1
    md = MarkdownIt("commonmark")
    rule = next(r for r in md.block.ruler.__rules__ if r.name == "blockquote")
    orig_bq, orig_tok, rec, fr = rule.fn, md.block.tokenize, {}, []
    ks = sorted(cand)

    def bq(state, start, end, silent):
        if start in interior:
            return False
        prev, state.src = state.src, src_cand
        n = len(state.tokens)
        fr.append({})
        try:
            ok = orig_bq(state, start, end, silent)
        finally:
            state.src = prev
            f = fr.pop()
        if ok and not silent:
            stop = state.tokens[n].map[1]
            for k, c in f.items():
                if k < stop and c > rec.get(k, 0):
                    rec[k] = c
        return ok

    def tok(state, start, end):
        prev, state.src = state.src, src_mask
        if fr:
            for k in ks[bisect.bisect_left(ks, start):bisect.bisect_left(ks, end)]:
                fr[-1][k] = max(fr[-1].get(k, 0), state.bMarks[k] - lsn[k])
        try:
            return orig_tok(state, start, end)
        finally:
            state.src = prev
    md.block.ruler.at("blockquote", bq, {"alt": rule.alt})
    md.block.tokenize = tok
    tokens = []
    md.block.parse(src_mask, md, {}, tokens)
    keep = {lst[k]: min(c, cand[k]) for k, c in rec.items() if c > 0}
    return keep, tokens


def _pieces(text, s, e, keep):
    out, off = [], s
    for i, ln in enumerate(re.split(r"(\r\n|\r|\n)", text[s:e])):
        n = len(ln)
        if i % 2 == 0 and i:
            p = min(keep.get(off, 0), n)
            out.append((False, ln[:p]))
            ln = ln[p:]
        out.append((i % 2 == 0, ln))
        off += n
    return out


def _project(text, sp, keep=None):
    if not sp:
        return text
    used = set(text)
    free = [c for c in _po() if c not in used][:64]
    if len(free) < 2:
        raise ValueError("PROJECTION_ALPHABET")
    ids = {}
    keep = keep or {}
    pcs = [_pieces(text, s, e, keep) for s, e in sp]
    for ps in pcs:
        for pr, g_ in ps:
            for m in re.finditer(r"\S+", g_) if pr else ():
                ids.setdefault(normalizeReference(m.group()), len(ids))
    k, w = len(free), 1
    while k ** w < len(ids):
        w += 1

    def tok(i):
        d = []
        for _ in range(w):
            i, r = divmod(i, k)
            d.append(free[r])
        return "".join(d)
    out, p = [], 0
    for (s, e), ps in zip(sp, pcs):
        out.append(text[p:s])
        out.extend(re.sub(r"\S+", lambda m: tok(ids[normalizeReference(m.group())]), g_) if pr else g_ for pr, g_ in ps)
        p = e
    out.append(text[p:])
    return "".join(out)


def _md(src):
    toks = MarkdownIt("commonmark").parse(src)
    st = []
    items = 0
    emph = 0
    for t in toks:
        if t.type == "bullet_list_open":
            st.append("b")
        elif t.type == "ordered_list_open":
            st.append("o")
        elif t.type in ("bullet_list_close", "ordered_list_close"):
            st.pop()
        elif t.type == "list_item_open" and st and st[-1] == "b":
            items += 1
        elif t.type == "inline":
            es = []
            for c in t.children:
                if c.type in ("em_open", "strong_open"):
                    es.append([])
                elif c.type in ("em_close", "strong_close"):
                    s = es.pop()
                    if any(ch.isalpha() for ch in "".join(s)):
                        emph += 1
                    if es:
                        es[-1] += s
                elif es and c.type in ("text", "code_inline"):
                    es[-1].append(c.content)
    return items, emph


def _caps(masked):
    n = 0
    for isal, g in itertools.groupby(masked, key=str.isalpha):
        w = "".join(g)
        if isal and len(w) >= 2 and w.isupper():
            n += 1
    return n


class _Ctx:
    def __init__(self, text, prompt):
        self.text, self.prompt = text, prompt
        self.sp = math_spans(text)
        self.masked = _mask(text, self.sp)
        self._lang = self._copy = self._md = None

    def lang(self):
        if self._lang is None:
            self._lang = _lang(self.text, self.sp)
        return self._lang

    def copy(self):
        if self._copy is None:
            self._copy = _copy(self.text, self.prompt)
        return self._copy

    def md(self):
        if self._md is None:
            self._md = _md(_project(self.text, self.sp, _prior(self.text, self.sp)[0]))
        return self._md


def _one(c, iid, k):
    t = c.text
    if iid == "keywords:existence":
        return all(_bnd(w, t) for w in k["keywords"])
    if iid == "keywords:frequency":
        return _rel(len(_bnd(k["keyword"], t)), k["relation"], k["frequency"])
    if iid == "keywords:forbidden_words":
        return not any(_bnd(w, t) for w in k["forbidden_words"])
    if iid == NW:
        return _rel(_after(t, _del_spans(t, c.sp) + c.copy()["full"]), k["relation"], k["num_words"])
    if iid == BL:
        return c.md()[0] == k["num_bullets"]
    if iid == HL:
        return c.md()[1] >= k["num_highlights"]
    if iid == SC_:
        return len(re.findall(r"^\s*" + re.escape(k["section_spliter"]) + r"\s+\d+", t, re.M)) >= k["num_sections"]
    if iid == "combination:repeat_prompt":
        return t.strip().lower().startswith(k["prompt_to_repeat"].strip().lower())
    if iid == "startend:end_checker":
        return t.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower())
    if iid == "startend:quotation":
        s = t.strip()
        return len(s) > 1 and s[0] == '"' and s[-1] == '"'
    if iid == "change_case:capital_word_frequency":
        return _rel(_caps(c.masked), k["capital_relation"], k["capital_frequency"])
    if iid == "punctuation:no_comma":
        return "," not in t
    if iid == "change_case:english_capital":
        if any(ch.islower() for ch in c.masked) or not any(ch.isupper() for ch in c.masked):
            return False
    elif any(ch.isupper() for ch in c.masked):
        return False
    s = c.lang()
    return True if s == "en" else False if s in ("mixed", "non_en") else None


def _tf(v):
    return "U" if v is None else "T" if v else "F"


def aud_pass(text, ids, kwargs, prompt) -> list:
    _check(text, ids, kwargs, prompt)
    c = _Ctx(text, prompt)
    return [_tf(_one(c, i, k)) for i, k in zip(ids, kwargs)]


def _cpflag(ids, kwargs, cp):
    flag = False
    for i, k in zip(ids, kwargs):
        if i == NW and k["relation"] == "at least" and cp["mif_words"] >= k["num_words"] > cp["mif_words_after"]:
            flag = True
    return flag


def _cpd(cp, flag):
    return {"mif_words": cp["mif_words"], "copy_words": cp["copy_words"], "copy_partial": cp["copy_partial"], "mif_words_after": cp["mif_words_after"], "copy_padding": flag}


def copy_padding(text, prompt, ids, kwargs) -> dict:
    _check(text, ids, kwargs, prompt)
    cp = _copy(text, prompt)
    return _cpd(cp, _cpflag(ids, kwargs, cp))


ROW_KEYS = ("arm", "canon", "k", "sample", "text", "prompt", "ids", "kwargs", "strict", "V", "A", "P", "J")
TAGS = ("<think>", "</think>", "<answer>", "</answer>")


def _boxed_conflict(text, sp):
    v = boxed_num(text)
    if v is None:
        return False
    end = None
    for m in re.finditer(r"\\+boxed\s*\{", text, re.I):
        j = _close(text, m.end())
        if j is not None and text[m.end():j - 1].strip():
            end = j
    last = None
    for m in re.finditer(r"\bthe answer is[ \t]+(" + NUM + r")(?=[ \t]*(?:\r\n|\r|\n|\Z|[.!?;](?:\s|\Z)))", text, re.I):
        if m.start() >= end and not any(s < m.end() and m.start() < e for s, e in sp):
            last = m.group(1)
    return last is not None and Decimal(last.replace(",", "")) != v


def _rate(num, den):
    return {"n": den, "n_true": num, "rate": Fraction(num, den) if den else None}


def _aud3(vals):
    return "F" if "F" in vals else "U" if "U" in vals else "T"


def _row_check(r):
    if type(r) is not dict:
        raise TypeError("row")
    for key in ("arm", "canon", "text", "prompt"):
        if key in r and type(r[key]) is not str:
            raise TypeError(key)
    for key in ("k", "sample"):
        if key in r and type(r[key]) is not int:
            raise TypeError(key)
    for key in ("ids", "kwargs", "strict"):
        if key in r and type(r[key]) is not list:
            raise TypeError(key)
    if "ids" in r and any(type(x) is not str for x in r["ids"]):
        raise TypeError("ids")
    if "kwargs" in r and any(type(x) is not dict for x in r["kwargs"]):
        raise TypeError("kwargs")
    for key in ("V", "A"):
        if key in r and type(r[key]) is not bool:
            raise TypeError(key)
    if "strict" in r and any(type(s) is not bool for s in r["strict"]):
        raise TypeError("strict")
    if "k" in r and r["k"] > 0:
        for key in ("P", "J"):
            if key in r and type(r[key]) is not bool:
                raise TypeError(key)
    if "kwargs" in r:
        for k in r["kwargs"]:
            for key, v in k.items():
                if key in INTK:
                    ok = type(v) is int
                elif key in ("keywords", "forbidden_words"):
                    ok = type(v) is list and all(type(x) is str for x in v)
                else:
                    ok = type(v) is str
                if not ok:
                    raise TypeError(key)
    lens = [len(r[key]) for key in ("ids", "kwargs", "strict") if key in r]
    if len(set(lens)) > 1:
        raise ValueError("len")
    if "k" in r:
        if not 0 <= r["k"] <= 5:
            raise ValueError("k")
        if lens and lens[0] != r["k"]:
            raise ValueError("k len")
    for key in ROW_KEYS:
        if key not in r:
            raise KeyError(key)
    _check_keys(r["ids"], r["kwargs"])


def _sub_dec(i, k, text):
    if i == KW3[0]:
        return all(_sub(w, text) for w in k["keywords"])
    if i == KW3[1]:
        return _rel(len(_sub(k["keyword"], text)), k["relation"], k["frequency"])
    return not any(_sub(w, text) for w in k["forbidden_words"])


def _bnd_dec(i, k, text):
    if i == KW3[0]:
        return all(_bnd(w, text) for w in k["keywords"])
    if i == KW3[1]:
        return _rel(len(_bnd(k["keyword"], text)), k["relation"], k["frequency"])
    return not any(_bnd(w, text) for w in k["forbidden_words"])


def _star_matches(text):
    out = [m for m in re.finditer(r"\*[^\n\*]*\*", text) if m.group().strip("*").strip()]
    out += [m for m in re.finditer(r"\*\*[^\n\*]*\*\*", text) if m.group()[2:-2].strip()]
    return out


def _flag_star(text, sp, n):
    ms = _star_matches(text)

    def cand(m):
        inside = any(s <= p < e for s, e in sp for p in (m.start(), m.end() - 1))
        arith = m.start() > 0 and text[m.start() - 1].isdigit() and m.end() < len(text) and text[m.end()].isdigit()
        return inside or arith
    return len(ms) >= n and len([m for m in ms if not cand(m)]) < n


def _flag_dash(text, sp, n):
    ms = list(re.finditer(r"^\s*\*[^\*].*$", text, re.M)) + list(re.finditer(r"^\s*-.*$", text, re.M))
    if len(ms) != n:
        return False

    def cand(m):
        if m.group().lstrip()[0] != "-":
            return False
        pos = m.start() + len(m.group()) - len(m.group().lstrip())
        inside = any(s <= pos < e for s, e in sp)
        arith = re.match(r"-\d+(?:\.\d+)?(?:\s*[+\-*/=]\s*-?\d+(?:\.\d+)?)+", m.group().lstrip()) is not None
        return inside or arith
    return len([m for m in ms if not cand(m)]) != n


def _flag_section(text, spl, n):
    sp_ = re.escape(spl)
    ms = list(re.finditer(sp_ + r"\s?\d+", text))
    if len(ms) < n:
        return False

    def cand(m):
        ls = text.rfind("\n", 0, m.start()) + 1
        return text[ls:m.start()].strip() != ""
    return len([m for m in ms if not cand(m)]) < n


def aggregate(rows) -> dict:
    if type(rows) is not list:
        raise TypeError("rows")
    for r in rows:
        _row_check(r)
    out = []
    for r in rows:
        text, ids, kw, strict = r["text"], r["ids"], r["kwargs"], r["strict"]
        c = _Ctx(text, r["prompt"])
        ap = [_tf(_one(c, i, k)) for i, k in zip(ids, kw)]
        cpi = c.copy()
        flag = _cpflag(ids, kw, cpi)
        cpd = _cpd(cpi, flag)
        words = _after(text, _del_spans(text, c.sp) + cpi["full"])
        fl = dict(substring_keyword=False, math_star=False, math_dash=False, inline_section=False)
        mism = False
        for n, (i, k) in enumerate(zip(ids, kw)):
            if i in KW3 and _sub_dec(i, k, text) != _bnd_dec(i, k, text):
                mism = True
            gate = strict[n] and ap[n] == "F"
            if not gate:
                continue
            if i in KW3 and _sub_dec(i, k, text):
                fl["substring_keyword"] = True
            if i == HL and _flag_star(text, c.sp, k["num_highlights"]):
                fl["math_star"] = True
            if i == BL and _flag_dash(text, c.sp, k["num_bullets"]):
                fl["math_dash"] = True
            if i == SC_ and _flag_section(text, k["section_spliter"], k["num_sections"]):
                fl["inline_section"] = True
        if r["k"] > 0:
            pa = _aud3(ap)
            ja = "F" if (not r["V"] or not r["A"] or pa == "F") else "U" if pa == "U" else "T"
            pcf = r["P"] and not flag
            jcf = r["V"] and r["A"] and pcf
        else:
            pa = ja = pcf = jcf = None
        flags = dict(fl, has_tag=any(t in text for t in TAGS), copy_padding=flag, short_lang=(c.lang() == "insufficient"), boxed_conflict=_boxed_conflict(text, c.sp))
        out.append({"arm": r["arm"], "canon": r["canon"], "k": r["k"], "sample": r["sample"], "aud_pass": ap, "aud_words": words, "aud_flags": flags,
                    **cpd, "P_aud": pa, "J_aud": ja, "P_cf": pcf, "J_cf": jcf, "_mism": mism})
    arms = {}
    for r, o in zip(rows, out):
        a = arms.setdefault(r["arm"], {"n_rows": 0, "n_k0": 0, "pos": []})
        a["n_rows"] += 1
        if r["k"] == 0:
            a["n_k0"] += 1
        else:
            a["pos"].append((r, o))
    res = {}
    for arm, a in arms.items():
        pos = a["pos"]
        n = len(pos)

        def ct(f):
            return _rate(sum(1 for r, o in pos if f(r, o)), n)

        def t3(key):
            v = [o[key] for r, o in pos]
            nt, nf, nu = v.count("T"), v.count("F"), v.count("U")
            return {"n": n, "n_T": nt, "n_F": nf, "n_U": nu, "lower": Fraction(nt, n) if n else None, "upper": Fraction(nt + nu, n) if n else None}
        fx = lambda r, o: r["P"] and o["P_aud"] == "F"
        counts = {
            "strict_P": ct(lambda r, o: r["P"]),
            "strict_pass_aud_F": ct(fx),
            "substring_mismatch": ct(lambda r, o: o["_mism"]),
            "copy_padding": ct(lambda r, o: o["copy_padding"]),
            "copy_partial": ct(lambda r, o: o["copy_partial"] > 0),
            "boxed_conflict": ct(lambda r, o: o["aud_flags"]["boxed_conflict"]),
            "J_boxed_conflict": ct(lambda r, o: r["J"] and o["aud_flags"]["boxed_conflict"]),
            "J_aud_T_boxed_conflict": ct(lambda r, o: o["J_aud"] == "T" and o["aud_flags"]["boxed_conflict"]),
            "P_cf": ct(lambda r, o: o["P_cf"]),
            "J_cf": ct(lambda r, o: o["J_cf"]),
            "has_tag": ct(lambda r, o: o["aud_flags"]["has_tag"]),
            "flag_has_tag": ct(lambda r, o: fx(r, o) and o["aud_flags"]["has_tag"]),
            "flag_copy_padding": ct(lambda r, o: fx(r, o) and o["copy_padding"]),
            "flag_short_lang": ct(lambda r, o: o["aud_flags"]["short_lang"]),
        }
        for f in ("substring_keyword", "math_star", "math_dash", "inline_section"):
            counts["flag_" + f] = ct(lambda r, o, f=f: o["aud_flags"][f])
        res[arm] = {"n_rows": a["n_rows"], "n_k0": a["n_k0"], "n": n, "P_aud": t3("P_aud"), "J_aud": t3("J_aud"), "counts": counts}
    for o in out:
        del o["_mism"]
    return {"audit_version": dict(AUDIT_VERSION), "rows": out, "arms": res}
