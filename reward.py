#!/usr/bin/env python3
"""
Answer-matching rewards for GRPO on the book data (pure Python, no GPU needed).

The SFT script ends every solution that has a final answer with a line "Cevap: <answer>", so the model learns a
parseable format. This module reads that line (or \\boxed{...}), normalises it and compares it with the gold answer.

TRL-style reward functions (they accept extra dataset columns as keyword arguments):
    correctness_reward(completions, answer, answer_type, **kw) -> [1.0 | 0.0, ...]
    format_reward(completions, **kw)                           -> [0.1 | 0.0, ...]   (has a "Cevap:" line)

Self-test:  python reward.py
"""
import re
from fractions import Fraction

FINAL_RE = re.compile(r"(?im)^\W*\**\s*cevap\s*\**\s*[:：]\s*(.+?)\s*$")


# ----------------------------------------------------------------- extraction
def completion_text(c) -> str:
    """TRL passes a string, or a list of chat messages for conversational data."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c:
        last = c[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return str(c or "")


def last_boxed(text: str):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7:j - 1].strip() if depth == 0 else None


def extract_final(text: str):
    """The model's final answer: last 'Cevap:' line, else the last \\boxed{}, else None."""
    found = FINAL_RE.findall(text or "")
    if found:
        return found[-1].lstrip("*").strip()
    return last_boxed(text or "")


# ----------------------------------------------------------------- normalisation
def clean(a: str) -> str:
    a = str(a).strip()
    a = re.sub(r"\\boxed\{(.*)\}", r"\1", a)
    a = a.replace("**", "").replace("$", "").replace("\\(", "").replace("\\)", "")
    a = re.sub(r"\\(?:dfrac|tfrac)", r"\\frac", a)
    a = re.sub(r"\\(?:left|right|displaystyle|quad|,|;|!)", "", a)
    a = re.sub(r"\^\{?\\circ\}?|°", "", a)                  # degrees
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    a = a.strip().rstrip(".").strip()
    return re.sub(r"\s+", "", a)


def to_number(a: str, decimal_comma: bool):
    """Return a Fraction if `a` is a plain number / fraction, else None."""
    s = clean(a)
    s = re.sub(r"^[a-zA-Z]\w*=", "", s)                       # drop "x=" prefixes
    s = re.sub(r"\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", r"\1/\2", s)
    if decimal_comma and re.fullmatch(r"-?\d+,\d+", s):
        s = s.replace(",", ".")
    s = s.replace("{", "").replace("}", "")
    try:
        if "/" in s:
            n, d = s.split("/", 1)
            return Fraction(n) / Fraction(d)
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def split_elements(a: str):
    s = clean(a)
    s = re.sub(r"^[a-zA-Z]\w*=", "", s)
    s = s.replace("\\{", "{").replace("\\}", "}")            # \{ 0,3 \}  ->  { 0,3 }
    s = s.strip("{}[]()")
    return [p for p in re.split(r"[;,]", s) if p != ""]


# ----------------------------------------------------------------- comparison
def choice_letter(a: str):
    m = re.search(r"(?<![A-Za-zÇĞİÖŞÜçğıöşü])\(?([A-Ea-e])\)?(?![A-Za-zÇĞİÖŞÜçğıöşü])", str(a))
    return m.group(1).upper() if m else None


def answers_match(pred, gold, answer_type: str = "value") -> bool:
    if pred is None or gold is None:
        return False
    if answer_type == "choice":
        p, g = choice_letter(pred), choice_letter(gold)
        return p is not None and p == g
    if answer_type == "set":
        pe, ge = split_elements(pred), split_elements(gold)
        if len(pe) != len(ge):
            return False
        pn = sorted((to_number(x, False) is None, to_number(x, False) or 0, clean(x)) for x in pe)
        gn = sorted((to_number(x, False) is None, to_number(x, False) or 0, clean(x)) for x in ge)
        return pn == gn
    # value / expression: exact (normalised) text, else numeric equality (also handles 0,5 == 1/2)
    if clean(pred) == clean(gold):
        return True
    pn, gn = to_number(pred, True), to_number(gold, True)
    return pn is not None and gn is not None and pn == gn


# ----------------------------------------------------------------- TRL reward functions
def correctness_reward(completions, answer=None, answer_type=None, **kwargs):
    out = []
    for i, c in enumerate(completions):
        pred = extract_final(completion_text(c))
        gold = answer[i] if answer is not None else None
        at = (answer_type[i] if isinstance(answer_type, (list, tuple)) else answer_type) or "value"
        out.append(1.0 if answers_match(pred, gold, at) else 0.0)
    return out


def format_reward(completions, **kwargs):
    return [0.1 if FINAL_RE.search(completion_text(c)) else 0.0 for c in completions]


# ----------------------------------------------------------------- self-test
if __name__ == "__main__":
    T = [  # (pred text, gold, type, expected)
        ("... bulunur.\n\nCevap: C", "C", "choice", True),
        ("Cevap: (c) seçeneği", "C", "choice", True),
        ("Cevap: B", "C", "choice", False),
        ("Cevap: $\\dfrac{50}{17}$", "\\frac{50}{17}", "expression", True),
        ("Cevap: 50/17", "\\frac{50}{17}", "expression", True),
        ("**Cevap:** 137", "137", "value", True),
        ("Cevap: 138", "137", "value", False),
        ("Cevap: 0,5", "1/2", "value", True),
        ("Cevap: 0.5", "\\frac{1}{2}", "value", True),
        ("Cevap: x = 4", "4", "value", True),
        ("Cevap: 30^\\circ", "30", "value", True),
        ("Cevap: {3, 0, 6}", "\\{0,3,6\\}", "set", True),
        ("Cevap: {0, 3}", "\\{0,3,6\\}", "set", False),
        ("sonuç \\boxed{42}", "42", "value", True),
        ("Cevap: 12\nbaşka satır", "12", "value", True),
        ("cevap yok", "12", "value", False),
        ("Cevap: A\nCevap: C", "C", "choice", True),            # last line counts
    ]
    bad = 0
    for text, gold, at, exp in T:
        got = answers_match(extract_final(text), gold, at)
        flag = "ok " if got == exp else "BAD"
        bad += got != exp
        print(f"{flag} {at:10} gold={gold!r:18} pred={extract_final(text)!r}")
    # TRL-style calls (string and conversational completions)
    r = correctness_reward([[{"role": "assistant", "content": "Cevap: C"}], "Cevap: B"], answer=["C", "C"],
                           answer_type=["choice", "choice"])
    f = format_reward(["Cevap: 3", "yok"])
    print("correctness:", r, "format:", f)
    bad += r != [1.0, 0.0] or f != [0.1, 0.0]
    print("ALL OK" if not bad else f"{bad} FAILED")
    raise SystemExit(1 if bad else 0)
