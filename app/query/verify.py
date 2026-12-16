"""Post-generation check: every number in an answer must exist in its sources.

The grounding prompt forbids stating anything the sources do not say, and it
usually holds. This is the backstop for when it does not, aimed at the most
harmful failure in this product: a fee, date, cutoff or seat count that looks
authoritative and is wrong.

The check is deliberately mechanical. No LLM call, no judgement: pull every
number out of the answer and confirm the same digits appear in at least one
of the chunks the model was given. Separators are ignored on both sides, so
"5,70,000" matches "570000" and "080-10-297297" matches "080-10-297 297".

It cannot tell whether a number that IS in the sources is attached to the
right thing (the CSE fee quoted as the ECE fee). It only catches numbers that
came from nowhere, which is the case the prompt cannot fully prevent.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

# Citation markers like [1] or [2][3] are not facts.
_CITATION_RE = re.compile(r"\[\d+\]")
# Digits joined by thousands separators, spaces or hyphens: one number.
_JOIN_RE = re.compile(r"(?<=\d)[,\s\-–]+(?=\d)")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def _normalize(text: str) -> str:
    return _JOIN_RE.sub("", text)


def _numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(_normalize(_CITATION_RE.sub(" ", text))))


def unsupported_numbers(answer: str, sources: Iterable[str]) -> list[str]:
    """Numbers in `answer` that appear in none of `sources`, in answer order."""
    source_numbers: set[str] = set()
    for text in sources:
        source_numbers |= _numbers(text)

    missing: list[str] = []
    for number in _NUMBER_RE.findall(_normalize(_CITATION_RE.sub(" ", answer))):
        if number not in source_numbers and number not in missing:
            missing.append(number)
    return missing
