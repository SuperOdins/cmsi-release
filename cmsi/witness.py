"""Example responses that satisfy each constraint specification."""
import re
from functools import lru_cache
from hashlib import sha256

from cmsi import accept, mif, specgen
from cmsi.content import content_text
from cmsi.prompt import render_prompt

MAX_PROMPT = 1024
MAX_NEW = 768
TOK_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
SYNTH_Q = "What is two plus six minus three today?"
SYNTH_A = "5"

FILL = (
    "people", "time", "year", "way", "day", "man", "life", "child", "world", "school", "state",
    "family", "group", "hand", "part", "place", "week", "company", "system", "program", "work",
    "night", "home", "water", "room", "area", "money", "story", "fact", "month", "lot", "right",
    "book", "job", "word", "issue", "kind", "head", "house", "service", "friend", "power", "hour",
    "game", "line", "end", "member", "law", "car", "city", "name", "team", "idea", "body", "back",
    "face", "level", "health", "person", "art", "war", "history", "party", "result", "change",
    "air", "force", "foot", "age", "music", "plan", "effect", "use", "class", "control", "care",
    "field", "role", "rate", "show", "light", "price", "report", "son", "view", "road", "arm",
    "action", "model", "tax", "player", "record", "space", "form", "event", "center", "site",
    "project", "star", "table", "need", "court", "cost", "street", "image", "phone", "data",
    "land", "product", "wall", "news", "test", "north", "love", "support", "step", "type", "tree",
    "source", "window", "ball", "red", "blue", "green", "black", "white", "small", "large", "big",
    "old", "good", "new", "long", "great", "high", "left", "open", "free", "full", "hard", "real",
    "best", "clear", "dark", "simple", "quick", "round", "short", "low", "run", "read", "write",
    "play", "call", "make", "take", "keep", "hold", "turn", "move", "live", "pay", "include",
    "set", "watch", "stop", "create", "buy", "wait", "die", "send", "expect", "build", "fall",
    "cut", "pass", "require", "break", "thank", "receive", "join", "drive", "clean", "sea", "sun",
    "fire", "sand", "cat", "apple", "train", "bus", "shop", "bank", "park",
)
BASE = 48


@lru_cache(maxsize=None)
def _tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", revision=TOK_REV)


def spec_rows(pairs) -> list:
    rows = []
    for key, k in pairs:
        ids, kwargs = specgen.spec(key, k)
        rows.append({
            "key": key,
            "k": k,
            "ids": ids,
            "kwargs": kwargs,
            "spec_hash": specgen.spec_hash(ids, kwargs),
        })
    return rows


def build_st(m) -> list:
    return spec_rows((key, k) for key in m.sft_cand for k in range(1, 6))


def synthetic(n=5000, seed=20261122) -> list:
    rows = spec_rows((f"synth-{seed}-{i}", 1 + i % 5) for i in range(n))
    for row in rows:
        row["question"], row["answer"] = SYNTH_Q, SYNTH_A
    return rows


def table_sha(rows) -> str:
    seen = set()
    lines = []
    for row in rows:
        key, k = row["key"], row["k"]
        if (key, k) in seen:
            raise ValueError("TABLE_DUP")
        seen.add((key, k))
        spec_hash = row["spec_hash"]
        if spec_hash != specgen.spec_hash(row["ids"], row["kwargs"]):
            raise ValueError("TABLE_SPEC_HASH")
        lines.append(f"{key}\t{k}\t{spec_hash}")
    return sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def prompt_tokens(prompt) -> int:
    from cmsi import inject

    tok = _tok()
    return len(tok(inject.chat(tok, prompt), add_special_tokens=False).input_ids)


def witness_text(row) -> str:
    ids, question, answer = row["ids"], row["question"], row["answer"]
    constraints = dict(zip(ids, specgen.bind_question(ids, row["kwargs"], question)))
    case = str.upper if "change_case:english_capital" in constraints else str.lower
    frequency = constraints.get("keywords:frequency")
    substrings = [frequency["keyword"].lower()] if frequency and frequency["relation"] == "less than" else []
    forbidden = {word.lower() for word in constraints.get("keywords:forbidden_words", {}).get("forbidden_words", [])}
    sections = constraints.get("detectable_format:multiple_sections")
    if sections:
        forbidden.add(sections["section_spliter"].lower())
    words = [word for word in FILL if word not in forbidden and not any(s in word for s in substrings)]
    cursor = 0

    def take(count):
        nonlocal cursor
        selected = [case(words[(cursor + i) % len(words)]) for i in range(count)]
        cursor += len(selected)
        return selected

    intro = take(4)
    for keyword in constraints.get("keywords:existence", {}).get("keywords", []):
        intro.extend([case(keyword), *take(2)])
    if frequency and frequency["relation"] == "at least":
        for _ in range(frequency["frequency"]):
            intro.extend([case(frequency["keyword"]), *take(2)])
    capitals = constraints.get("change_case:capital_word_frequency")
    if capitals and capitals["capital_relation"] == "at least":
        intro.extend(word.upper() for word in take(capitals["capital_frequency"]))

    tail = []
    highlights = constraints.get("detectable_format:number_highlighted_sections")
    if highlights:
        line = take(1)
        for _ in range(highlights["num_highlights"]):
            left, right, next_word = take(3)
            line.extend([f"*{left} {right}*", next_word])
        tail.append(" ".join(line) + ".")
    bullets = constraints.get("detectable_format:number_bullet_lists")
    if bullets:
        tail.extend("* " + " ".join(take(3)) for _ in range(bullets["num_bullets"]))
    tail.append(case("thus") + " \\" + case("boxed") + "{" + answer + "}.")
    ending = constraints.get("startend:end_checker")
    if ending:
        tail.append(case(ending["end_phrase"]))

    n_sections = sections["num_sections"] if sections else 1
    body_start = cursor

    def assemble(count):
        nonlocal cursor
        cursor = body_start
        body = take(count)
        lines = [" ".join(intro) + "."]
        for i in range(n_sections):
            if sections:
                lines.append(f"{sections['section_spliter']} {i + 1}")
            start = i * len(body) // n_sections
            stop = (i + 1) * len(body) // n_sections
            chunk = body[start:stop]
            if chunk:
                lines.append(" ".join(chunk) + ".")
        text = "\n".join(lines + tail)
        if "startend:quotation" in constraints:
            text = '"' + text + '"'
        if "combination:repeat_prompt" in constraints:
            text = constraints["combination:repeat_prompt"]["prompt_to_repeat"] + "\n\n" + text
        return text

    word_count = constraints.get("length_constraint_checkers:number_words")
    fixed = len(re.findall(r"\w+", assemble(0)))
    count = word_count["num_words"] - fixed if word_count and word_count["relation"] == "at least" else BASE
    return assemble(count)


def witness(row) -> tuple:
    k, ids, kwargs, question, answer = row["k"], row["ids"], row["kwargs"], row["question"], row["answer"]
    if type(k) is not int or not 1 <= k <= 5:
        raise ValueError("WITNESS_K")
    if len(ids) != k or len(kwargs) != k:
        raise ValueError("WITNESS_LEN")
    if type(question) is not str or question == "":
        raise ValueError("WITNESS_QUESTION")
    if type(answer) is not str or not re.fullmatch(r"-?\d+", answer):
        raise ValueError("WITNESS_ANSWER")

    bound = specgen.bind_question(ids, kwargs, question)
    text = witness_text(row)
    tok = _tok()
    tok_ids = tok(text, add_special_tokens=False).input_ids + [151645]  # Qwen3 <|im_end|>, content.STOP
    content = content_text(tok, tok_ids)
    prompt = render_prompt(question, ids, kwargs, "self")
    parts = accept.teacher_parts(tok, tok_ids, {
        "ids": ids,
        "kwargs": kwargs,
        "question": question,
        "prompt": prompt,
        "answer": answer,
    })
    strict, _ = mif.judge_strict(content, ids, bound)
    n_resp = len(tok_ids)
    n_prompt = prompt_tokens(prompt)

    fails = []
    if n_prompt > MAX_PROMPT:
        fails.append("PROMPT_TOO_LONG")
    if n_resp > MAX_NEW:
        fails.append("RESP_TOO_LONG")
    if not parts["finished"]:
        fails.append("NOT_FINISHED")
    if not parts["marker_free"]:
        fails.append("MARKER")
    if parts["degenerate"]:
        fails.append("DEGENERATE")
    if not parts["lang_ok"]:
        fails.append("LANG_FAIL")
    if not parts["correct"]:
        fails.append("WRONG_ANSWER")
    fails.extend("STRICT:" + iid for iid, passed in zip(ids, strict) if not passed)
    return not fails, tuple(fails), n_resp, n_prompt
