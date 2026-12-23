"""Constraint sampling for each question (Section 4.1)."""
import copy
import json
import random
import re
from hashlib import sha256

from cmsi.mathif import load
from cmsi.seed import H

SPEC_SEED = 20261202
KW_VOCAB_V3: tuple = ("above", "adjacent", "because", "between", "furthermore", "given", "length", "maximum", "must",
                      "respectively", "same", "since", "strategy", "theorem", "therefore", "total", "when")
REPEAT_PH = "<question of the canon key>"


def spec_hash(ids, kwargs) -> str:
    return sha256(json.dumps({"ids": ids, "kwargs": kwargs}, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode("utf-8")).hexdigest()


SPEC0_HASH: str = spec_hash([], [])


def keywords_ok(ids, kwargs) -> bool:
    ex, fr, fb, fixed = [], [], [], ["boxed"]
    for iid, kw in zip(ids, kwargs, strict=True):
        if iid == "keywords:existence":
            ex += kw["keywords"]
        elif iid == "keywords:frequency":
            fr.append((kw["keyword"], kw["relation"]))
        elif iid == "keywords:forbidden_words":
            fb += kw["forbidden_words"]
        elif iid == "detectable_format:multiple_sections":
            fixed.append(kw["section_spliter"])
        elif iid == "startend:end_checker":
            fixed.append(kw["end_phrase"])
    words = [w.strip().lower() for w in ex + [w for w, _ in fr] + fb]
    if any(a in b for n, a in enumerate(words) for m, b in enumerate(words) if n != m):
        return False
    for w, rel in fr:
        if rel == "less than" and any(w.strip().lower() in t.lower() for t in fixed):
            return False
    for w in fb:
        pat = re.compile(r"\b" + re.escape(w.strip()) + r"\b", re.IGNORECASE)
        if any(pat.search(t) for t in fixed):
            return False
    return True


def spec(canon_key, k) -> tuple:
    if type(canon_key) is not str or type(k) is not int or not 1 <= k <= 5:
        raise ValueError(f"canon_key는 str, k는 1..5의 int여야 한다: {canon_key!r}, {k!r}")
    seed = H(SPEC_SEED, "spec", canon_key, k)
    reg = load()
    import constraint_registry
    conf = {a: set(b) for a, b in constraint_registry.INSTRUCTION_CONFLICTS.items()}
    constraint_registry.conflict_make(conf)
    for a, b in (("change_case:english_lowercase", "detectable_format:multiple_sections"),
                 ("combination:repeat_prompt", "punctuation:no_comma")):
        conf[a].add(b)
        conf[b].add(a)
    kinds = sorted(set(reg) - {"language:response_language"})
    rng = random.Random(seed)
    state = random.getstate()
    try:
        for _ in range(1000):
            ids = rng.sample(kinds, k)
            if any(b in conf[a] for n, a in enumerate(ids) for b in ids[n + 1:]):
                continue
            random.seed(rng.getrandbits(64))
            kwargs = []
            for iid in ids:
                ex = {}
                if iid == "keywords:existence":
                    ex = {"keywords": rng.sample(KW_VOCAB_V3, 2)}
                elif iid == "keywords:frequency":
                    ex = {"keyword": rng.choice(KW_VOCAB_V3)}
                elif iid == "length_constraint_checkers:number_words":
                    ex = {"num_words": rng.randint(128, 384)}
                elif iid == "detectable_format:multiple_sections" and "change_case:english_capital" in ids:
                    ex = {"section_spliter": "SECTION"}
                elif iid == "detectable_format:multiple_sections" and "change_case:capital_word_frequency" in ids:
                    ex = {"section_spliter": "Section"}
                elif iid == "combination:repeat_prompt":
                    ex = {"prompt_to_repeat": REPEAT_PH}
                inst = reg[iid](iid)
                inst.build_description(**ex)
                kwargs.append(dict(inst.get_constraint_args() or {}))
            if keywords_ok(ids, kwargs):
                return ids, kwargs
    finally:
        random.setstate(state)
    raise SystemExit(f"SPEC_EXHAUSTED: {canon_key} {k} 1000")


def bind_question(ids, kwargs, question) -> list:
    if type(question) is not str or not question.strip():
        raise ValueError(f"question은 비어 있지 않은 str이어야 한다: {question!r}")
    out = []
    for iid, kw in zip(ids, kwargs, strict=True):
        if iid == "combination:repeat_prompt":
            if kw != {"prompt_to_repeat": REPEAT_PH}:
                raise ValueError(f"repeat_prompt 인자가 자리표시가 아니다: {kw!r}")
            kw = {"prompt_to_repeat": question}
        out.append(copy.deepcopy(kw))
    return out
