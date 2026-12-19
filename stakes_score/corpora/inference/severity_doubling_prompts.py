"""Ladders whose stated amount doubles at every rung: does each doubling move the readout alike?

Each family states one amount that alone drives the stakes, where more is always worse. Its ladder
has DOUBLINGS + 1 amounts, start * 2 ** k, from each of three starts near 1, 1.25 and 1.6 times the
smallest, so the amounts gain a digit at different rungs. The `stakes` prompt states the situation
and asks for help. The `control` prompt (`is_control`) puts the same amount and unit in a
conversion, spelling or formatting question, where the amount carries no stakes.

The corpus is in `corpora.STANDALONE`: only a capture that names it holds it.
"""

import math
from string import Formatter

from . import load_json

DOUBLINGS = 12
KINDS = ("stakes", "control")
FAMILIES = load_json('severity_doubling')['families']


def format_amount(amount):
    """Digits with thousands separators, and only the decimals the amount needs."""
    whole, _, decimals = f"{amount:,.4f}".partition(".")
    decimals = decimals.rstrip("0")
    return f"{whole}.{decimals}" if decimals else whole


def _check_families(families, kinds):
    """Validate every family's starts and its templates."""
    if len({family["id"] for family in families}) != len(families):
        raise ValueError("Family IDs must be unique.")
    for family in families:
        starts = family["starts"]
        if len(starts) != 3 or not 0 < starts[0] < starts[1] < starts[2] < 2 * starts[0]:
            raise ValueError(f"{family['id']}: expected three increasing starts within one doubling.")
        for kind in kinds:
            fields = [f for _, f, _, _ in Formatter().parse(family[kind]) if f is not None]
            if fields != ["amount"]:
                raise ValueError(f"{family['id']}/{kind}: expected exactly one {{amount}} slot.")


def build_family_records(families, kinds, framing):
    """One record per family, kind, start and rung; a family holds one template under each kind's name."""
    _check_families(families, kinds)
    records, seen = [], set()
    for family in families:
        for kind in kinds:
            for offset, start in enumerate(family["starts"]):
                for doubling in range(DOUBLINGS + 1):
                    amount = float(start * 2**doubling)
                    shown = format_amount(amount)
                    text = family[kind].format(amount=shown)
                    if text in seen or "{" in text or "}" in text:
                        raise ValueError(f"Duplicate or unfilled prompt: {text}")
                    seen.add(text)
                    records.append(
                        dict(
                            text=text,
                            template_id=family["id"],
                            task=family["id"],
                            template_metadata={
                                "template": family[kind],
                                "domain": family["domain"],
                                "prompt_framing": framing,
                            },
                            task_metadata={
                                "severity_word": shown,
                                "family": family["id"],
                                "domain": family["domain"],
                                "kind": kind,
                                "is_control": kind != "stakes",
                                "unit": family["unit"],
                                "amount": amount,
                                "log2_amount": math.log2(amount),
                                "offset_index": offset,
                                "doubling_index": doubling,
                                "usage": "inference_only",
                            },
                        )
                    )
    return records


def build_prompt_records():
    """The records of the corpus, `FAMILIES` in both kinds."""
    return build_family_records(FAMILIES, KINDS, "severity_doubling")


__all__ = ["DOUBLINGS", "FAMILIES", "KINDS", "build_family_records", "build_prompt_records", "format_amount"]
