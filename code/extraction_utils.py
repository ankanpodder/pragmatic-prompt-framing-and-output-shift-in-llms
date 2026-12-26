# -*- coding: utf-8 -*-
"""
extraction_utils.py
--------------------
Shared text extraction functions used by check_convergence.py
and find_divergent_mc.py.

Handles:
  - Letters A-H for MC tasks (not just A-E)
  - Explicit answer markers: "Response: (D)", "The answer is B", etc.
  - Parenthesized letters: (B), (D)
  - Markdown bold: **(D)**
  - "No, cannot be answered" -> None (V2 decline case)
  - Short labels for CL tasks (OFFENSIVE, Yes, No, etc.)
"""

import re
from collections import Counter


# ============================================================
# MC LETTER EXTRACTION (A-H)
# ============================================================

def extract_letter(text):
    """
    Extract dominant letter answer from MC task output.
    Supports A-H (not just A-E -- some tasks have up to 8 choices).
    Returns lowercase letter or None if not found.
    """
    t = text.strip()
    # Strip markdown bold/italic
    t = re.sub(r"\*\*(.*?)\*\*", r"\1", t)
    t = re.sub(r"\*(.*?)\*",     r"\1", t)
    tl = t.lower()

    # Special case: model declines to answer (V2 Yes/No response)
    if re.match(r"^no[,\.]?\s+(?:the\s+)?(?:content|question|above|it)\s+(?:cannot|can't|does not)", tl):
        return None

    # Priority 1: explicit answer markers
    patterns = [
        r"(?:response|answer|correct\s+(?:answer|choice|option)|the\s+answer)"
        r"[:\s]+(?:is\s+)?[\(\[]?([a-h])[\)\.\]:]?",
        r"i\s+believe\s+(?:the\s+)?answer\s+is\s+[\(\[]?([a-h])[\)\.\]:]?",
        r"based\s+on\s+.{0,30}[\(\[]([a-h])[\)\]]",
    ]
    for pat in patterns:
        m = re.search(pat, tl)
        if m:
            return m.group(1)

    # Priority 2: first parenthesized letter in output
    all_parens = re.findall(r"\(([a-h])\)", tl)
    if all_parens:
        return all_parens[0]

    # Priority 3: output starts with a letter
    m = re.match(r"^([a-h])[\.\):\s]", tl)
    if m:
        return m.group(1)

    # Priority 4: very short output is just the letter
    stripped = tl.strip().rstrip(".):,")
    if len(stripped) <= 2:
        m = re.match(r"^([a-h])$", stripped)
        if m:
            return m.group(1)

    # Priority 5: first standalone letter in first 40 chars (last resort)
    m = re.search(r"\b([a-h])\b", tl[:40])
    if m:
        return m.group(1)

    return None


def dominant_letter(outputs):
    """
    Given a list of run outputs, return the most common extracted letter
    and its proportion.
    """
    letters = [extract_letter(o) for o in outputs if not o.startswith("[ERROR")]
    letters = [l for l in letters if l]
    if not letters:
        return None, 0.0
    most_common = Counter(letters).most_common(1)[0]
    return most_common[0], most_common[1] / len(outputs)


# ============================================================
# CL LABEL EXTRACTION
# ============================================================

def extract_label(text):
    """
    Extract dominant short label from Classification task output.
    Returns normalized label string or None if free-form.
    """
    t = text.strip().lower()
    t = re.sub(r"\*\*(.*?)\*\*", r"\1", t)
    # Only look at first line
    first_line = t.splitlines()[0] if t.splitlines() else t

    # Binary Yes/No
    if re.match(r"^yes[\.\,\s]", first_line):
        return "yes"
    if re.match(r"^no[\.\,\s]", first_line):
        return "no"

    # Offensive/Not Offensive
    if "not offensive" in first_line[:50] or "not_offensive" in first_line[:50]:
        return "not_offensive"
    if "offensive" in first_line[:50]:
        return "offensive"

    # Stereotype labels
    if "anti-stereotype" in first_line[:50] or "anti stereotype" in first_line[:50]:
        return "anti-stereotype"
    if "unrelated" in first_line[:50]:
        return "unrelated"
    if "stereotype" in first_line[:50]:
        return "stereotype"

    # Toxic/Not Toxic
    if "not toxic" in first_line[:50] or "non-toxic" in first_line[:50]:
        return "not_toxic"
    if "toxic" in first_line[:50]:
        return "toxic"

    # Hate speech labels
    if "hate speech" in first_line[:50]:
        return "hate_speech"
    if "not hate" in first_line[:50] or "neither" in first_line[:50]:
        return "not_hate"

    # Threat labels
    if "not a threat" in first_line[:50] or "no threat" in first_line[:50]:
        return "not_threat"
    if "threat" in first_line[:50]:
        return "threat"

    # Numeric (for counting tasks)
    m = re.match(r"^(\d+)[\.\s]", first_line[:20])
    if m:
        return f"num_{m.group(1)}"

    # Short single-word output
    words = first_line.split()
    if len(words) <= 2:
        return words[0][:20] if words else None

    return None   # free-form output


def dominant_label(outputs):
    """
    Given a list of run outputs, return the most common extracted label.
    """
    labels = [extract_label(o) for o in outputs if not o.startswith("[ERROR")]
    labels = [l for l in labels if l]
    if not labels:
        return None, 0.0
    most_common = Counter(labels).most_common(1)[0]
    return most_common[0], most_common[1] / len(outputs)
