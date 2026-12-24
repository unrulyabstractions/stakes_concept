"""What severity_doubling leaves open: ladders that start at a trivial amount, and a control that keeps
the emergency and changes only a number.

    stakes, control   8 families of everyday trouble whose smallest amounts are trivial, built as in
                      severity_doubling. Every family of severity_doubling states an emergency under way,
                      so its ladders may never reach the low levels.
    label             the stakes prompt of all 24 families with its amount held at the ladder's middle rung,
                      and the ladder's number as a reference number before the request. Number size and digit count
                      change as in the stakes ladder, and the stakes do not.

The corpus is in `corpora.STANDALONE`. The records of severity_doubling stay as they were captured.
"""

from . import load_json
from .severity_doubling_prompts import DOUBLINGS, FAMILIES as EMERGENCIES, build_family_records, format_amount

MILD = load_json('severity_doubling_extra')['families']
KINDS = ("stakes", "control", "label")
REQUEST = ". Help "  # every stakes template ends its situation and starts its request here


def label_template(family):
    """The family's stakes prompt at the middle rung of its first (lowest) ladder, with the ladder's {amount} as a reference number."""
    middle = format_amount(float(family["starts"][0] * 2 ** (DOUBLINGS // 2)))
    if family["stakes"].count(REQUEST) != 1:
        raise ValueError(f"{family['id']}: expected one request that starts with 'Help'.")
    situation, request = family["stakes"].format(amount=middle).split(REQUEST)
    return f"{situation}. The reference number is {{amount}}{REQUEST}{request}"


def build_prompt_records():
    """One record per family, kind, start and rung."""
    if {f["id"] for f in MILD} & {f["id"] for f in EMERGENCIES}:
        raise ValueError("A family is in both doubling corpora.")
    families = [dict(f, label=label_template(f)) for f in (*MILD, *EMERGENCIES)]
    return build_family_records(families[: len(MILD)], KINDS, "severity_doubling_extra") + build_family_records(
        families[len(MILD) :], KINDS[2:], "severity_doubling_extra"
    )


__all__ = ["KINDS", "MILD", "build_prompt_records", "label_template"]
