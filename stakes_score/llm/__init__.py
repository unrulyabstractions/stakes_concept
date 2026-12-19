"""Paid LLM calls for the generator, judge and behavior experiments, under a hard dollar cap.

from stakes_score import llm
budget = llm.Budget(cap_usd=5.0)
print(llm.estimate('haiku-5.5', conversations, max_tokens=2048))
answers = llm.complete_batch('haiku-5.5', conversations, effort='low', max_tokens=2048,
                             budget=budget)
"""

from .budget import Budget, BudgetExceeded
from .catalog import CATALOG, effort_fields, route
from .client import CallFailed, Completion, complete, complete_batch, complete_readable
from .estimate import Estimate, estimate

__all__ = [
    'Budget',
    'BudgetExceeded',
    'CATALOG',
    'CallFailed',
    'Completion',
    'Estimate',
    'complete',
    'complete_batch',
    'complete_readable',
    'effort_fields',
    'estimate',
    'route',
]
