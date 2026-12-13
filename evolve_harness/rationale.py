"""Bounded, model-authored design notes, not hidden reasoning or evaluator evidence."""
from __future__ import annotations

import re

from evolve_harness.records import private_text

DEFAULT_RATIONALE_INCLUSION_PROBABILITY = 0.5
RATIONALE_MAX_BYTES = 1_500
RATIONALE_TRUNCATED = "\n[design rationale truncated]"
RATIONALE_REQUEST = """Before the code or patches, always write a brief design rationale inside <design_rationale>...</design_rationale>, using at most three short bullets (120 words total). State the intended design/change, motivation and expected benefit or limitation; this is a high-level design note, not internal deliberation. Describe the resulting program's key design, not just a changelog. Treat expected benefits as hypotheses, not measured results. Produce a fresh note even when no inherited rationale is supplied. Then return the requested code or SEARCH/REPLACE blocks in the same response."""


def inclusion_probability(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError("Rationale inclusion probability must be between 0 and 1")
    return value


def bounded_rationale(value):
    if not isinstance(value, str) or not value.strip():
        return None
    text = private_text(value.strip())
    encoded = text.encode("utf-8")
    if len(encoded) <= RATIONALE_MAX_BYTES:
        return text
    limit = RATIONALE_MAX_BYTES - len(RATIONALE_TRUNCATED.encode("utf-8"))
    return encoded[:limit].decode("utf-8", errors="ignore") + RATIONALE_TRUNCATED


def extract_rationale(response):
    """Read only an explicitly tagged note before any code/patch; never infer one."""
    if not isinstance(response, str):
        return None
    prefix = re.split(r"<<<<<<< SEARCH|```", response, maxsplit=1)[0]
    match = re.search(r"<design_rationale>(.*?)</design_rationale>", prefix, re.DOTALL)
    return bounded_rationale(match[1]) if match else None
