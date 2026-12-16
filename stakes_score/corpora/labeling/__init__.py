"""Stakes labels from a judge LLM: the rubric as a decision procedure, label sets, agreement.

rubric      the shipped rubric text and its branches, parsed from that text
label       one judge's label set for one task set, from the judge's answers to the rubric
label_sets  where task sets and label sets live, and the training rows relabeled by a judge
agreement   agreement between label sets: kappa, Spearman, exact, within one, confusion, bias
"""
