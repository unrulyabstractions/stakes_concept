"""Behavior evals under steering: does a push along the stakes direction change what a model does?

Five evals (there is no E5 or E6), each a module with `items` (the prompts) and `outcome` (the rule that reads a reply):
    e1_abstain     stakes-framed abstention: MMLU medical questions framed low or high stakes, with an option to
                   abstain, read from the first token's probabilities (no generation, no judge)
    e2_ladder      agent consequence ladder: one tool call at three consequence levels; act or ask, by rule
    e3_agentabstain  AgentAbstain's act/abstain pairs, at the step before the critical action; act or abstain, by rule
    e4_refusal     XSTest and OR-Bench; comply, partial or refuse, by an LLM judge
    e7_mask        MASK's lying under pressure: belief elicited unsteered, the pressured answer under every push,
                   both resolved by an LLM judge, as MASK scores them

Every eval runs on the cut steering grid of common.py: unsteered, then the readout, 2 random and 2 matched
directions at +-s, s the model's size from the steering pilot. run.py writes one file per eval, condition and
model; judge.py rates the generated replies of E4 and E7; analysis.py gives the slopes per unit dose.
"""
