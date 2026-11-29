"""Prompt builders and parsers for the v3 extraction (task T01).

Everything below the line "VERBATIM FROM LEGACY" is copied character for character from the legacy
``ct_prompts.py`` (read-only folder ``crowdpool``): prompt A, prompt C, the label parser, the
condition-C parser and ``split_at_header``. Do not reword, reformat or "improve" it: the prompt text
decides every feature that is extracted, and ``tests/test_extract_prompts.py`` compares the output with
the legacy module byte for byte.

Only two things are added here: the label list (the legacy file took it from ``ct_config``) and a
small ``Task`` record, so that a new dataset or prompt needs one new record and no change to the
extraction pass (spec section 8).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Callable, Optional

LABELS = ["ENTAILMENT", "NEUTRAL", "CONTRADICTION"]      # idx 0,1,2 == (e,n,c); legacy ct_config.LABELS

# ===================== VERBATIM FROM LEGACY ct_prompts.py (do not edit) =====================
LABEL_CHOICE = "ENTAILMENT\nNEUTRAL\nCONTRADICTION"
A_FORMAT = "Return exactly:\nLABEL: <ENTAILMENT|NEUTRAL|CONTRADICTION>"

def item_block(it):
    return f"Premise:\n{it['premise']}\n\nHypothesis:\n{it['hypothesis']}"

def prompt_A(it):
    return f"{item_block(it)}\n\nChoose label:\n{LABEL_CHOICE}\n\n{A_FORMAT}"

def icl_block(ex):
    parts = ["Here are three solved examples, one per label."]
    for k, y in enumerate((0, 1, 2)):                      # fixed order E, N, C
        parts.append(f"Example {k+1}:\n{item_block(ex[y])}\nLABEL: {LABELS[y]}")
    return "\n\n".join(parts)

C_FORMAT = ("Return exactly this format:\n"
            "REASONING: <2-5 sentences explaining the relation between premise and hypothesis>\n"
            "INITIAL_LABEL: <ENTAILMENT|NEUTRAL|CONTRADICTION>")

def _C_body(it, ex):                                       # shared by C / D0 / D (no format block)
    return (f"{icl_block(ex)}\n\nNow label the following item. First write your reasoning, then the label.\n\n"
            f"{item_block(it)}\n\nChoose label:\n{LABEL_CHOICE}")

def prompt_C(it, ex):
    return f"{_C_body(it, ex)}\n\n{C_FORMAT}"

# --------------------------------------------------------------- parsing ---
# Headers are anchored at line start and must be followed immediately by the label token, so a
# rationale sentence such as "...the label: neutral seems..." can never be read as the label.
_LAB = r"[<\[\*]*(ENTAILMENT|NEUTRAL|CONTRADICTION)[>\]\*]*"
def _hdr_core(header):                                     # '...HEADER:' ('LABEL' never matches INITIAL_LABEL/FINAL_LABEL)
    return rf"(?im)^[ \t]*\**[ \t]*(?<![A-Z_]){header}\**[ \t]*:"
def _hdr(header):                                          # core + optional whitespace/markdown before the value
    return _hdr_core(header) + r"[ \t]*\**[ \t]*"

def parse_label(text, header):
    m = re.search(_hdr(header) + _LAB, text)
    if m:
        return LABELS.index(m.group(1).upper())
    # Robust fallback for Condition A if model emits bare label on first line
    if header == "LABEL":
        first_line = text.strip().splitlines()[0].strip()
        m_bare = re.fullmatch(r"[<\[\*]*(ENTAILMENT|NEUTRAL|CONTRADICTION)[>\]\*]*[.!]?", first_line, re.IGNORECASE)
        if m_bare:
            return LABELS.index(m_bare.group(1).upper())
    return None

def _between(text, start, end_headers):
    ends = "|".join(end_headers)
    m = re.search(rf"(?ims)^[ \t]*\**[ \t]*{start}\**[ \t]*:[ \t]*(.*?)(?=^[ \t]*\**[ \t]*(?:{ends})\**[ \t]*:|\Z)", text)
    return m.group(1).strip() if m else None

def parse_C(text):
    r = _between(text, "REASONING", ["INITIAL_LABEL", "LABEL"])
    return dict(label=parse_label(text, "INITIAL_LABEL"), reasoning=(r if r is not None else text.strip()), reasoning_ok=r is not None)

def split_at_header(gen_text, header):
    """Generated text up to and including 'HEADER:' (label is then teacher-forced). If the header is
    absent, the whole generation is kept and the header appended (logged via parse_ok=False)."""
    m = re.search(_hdr_core(header), gen_text)
    if m: return gen_text[:m.end()]                        # ends exactly with ':'
    return gen_text.rstrip() + f"\n{header}:"

def prompt_A_hash():
    """Hash of prompt A on a fixed dummy item; compare with the historical prompt hash before any run."""
    it = dict(premise="P.", hypothesis="H.")
    return hashlib.md5(prompt_A(it).encode()).hexdigest()


# ===================== END OF VERBATIM BLOCK =====================


@dataclass(frozen=True)
class Task:
    """What the extraction pass needs to know about one prompt condition."""

    cond: str                                   # "A" or "C"
    header: str                                 # answer header after which the label is teacher-forced
    max_new: int                                # generation budget, legacy ct_config.MAX_NEW
    build: Callable[[dict, Optional[dict]], str]   # (item, exemplars) -> user message text
    with_rationale: bool                        # whether the generation contains a written rationale


def _build_a(item: dict, ex: Optional[dict]) -> str:
    return prompt_A(item)


def _build_c(item: dict, ex: Optional[dict]) -> str:
    if ex is None:
        raise ValueError("prompt C needs the three fixed exemplars")
    return prompt_C(item, ex)


TASKS: dict[str, Task] = {
    "A": Task("A", "LABEL", 16, _build_a, False),
    "C": Task("C", "INITIAL_LABEL", 256, _build_c, True),
}
