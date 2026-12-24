"""What each model states about stakes: pairwise "which has higher stakes?" choices and 1-7 ratings of the same tasks.

stated_preference.py runs it, on the settings of configs/stated_preference.yaml.

    config.py     the settings file, read and checked
    sampling.py   cross-fitted s_hat of every training task, and per model a sample spread evenly over that s_hat
    prompts.py    the forced-choice prompts: every pair of sampled tasks, in both orders and every label variant
    logprobs.py   the next-token log-probabilities of the labels
    rating.py     the 1-7 rating prompts, the scale shown forward and reversed, and the digits' distribution
    bt.py         Bradley-Terry scores from the choices, with a position bias per variant, and their intervals
    run.py        the steps: sample and analyze (CPU), ask (GPU)
    plan.py       forward passes, prompt tokens, box minutes and dollars

The sample of a model is in data/stated_preference/<model>/, tracked, so that a rented box gets it with the commit:

    s_hat.csv     one row per training task: stakes label, cross-fitted and full-fit eta and stakes_score, and
                  whether it could be sampled
    sample.csv    the sample: also its s_hat bin, the task and sample counts of the bin and of the (bin, stakes)
                  stratum, and inverse_probability (stratum tasks / stratum sampled)
    sample.json   bin edges, strata, tasks in unsampled strata and the sampling settings

Everything else goes under out/stated_preference/<model>/:

    comparisons/<variant>.parquet   one row per prompt: pair, order, the two tasks in the order shown, logprob_first
                                    and logprob_second over the full vocabulary, p_first (the two renormalised),
                                    label_mass (their total probability), and the most likely next token
    ratings/<variant>.parquet       one row per task: logprob_1..7 of the digits as shown, p_1..p_7 renormalised and
                                    indexed by the aligned rating (1 = lowest stakes), rating_mean, rating_mode,
                                    label_mass and the most likely next token
    <either>/<variant>.json         the prompt settings, the token ids read, the fingerprint that lets a rerun reuse
                                    the file, and the digest of the sample
    scores.csv                      one row per sampled task: bt_<variant> and bt_pooled with _se, _lower and _upper,
                                    rating_<variant>, mode_<variant> and their pooled versions, s_hat and the label
    summary.json                    diagnostics of every fit and variant, and the agreement of the Bradley-Terry
                                    scores and of the ratings with s_hat, with the label and with each other, each
                                    as {value, lower, upper, se}
    bootstrap.npz                   the Bradley-Terry scores of every bootstrap refit and its draw counts
"""
