"""Directional ablation: the stakes direction projected out of the residual stream at the steering layer.

    python behavior_ablate.py plan --cap-usd 10                                     # CPU: GPU hours and dollars
    python behavior_ablate.py respond --model Mistral-Small-3.2-24B-Instruct-2506   # GPU: check, then replies
    python behavior_ablate.py ask --model Mistral-Small-3.2-24B-Instruct-2506       # GPU: the 1-7 rating
    python behavior_ablate.py probe --model Mistral-Small-3.2-24B-Instruct-2506     # GPU: probe on the replies
    python behavior_ablate.py judge --models M1 M2 --estimate                       # price the caution judge
    python behavior_ablate.py judge --models M1 M2 --cap-usd 1                      # paid: caution ratings
    python behavior_ablate.py analyze --models M1 M2                                # CPU: the contrasts
    python behavior_ablate.py report --models M1 M2                                 # CPU: effects, intervals, ranks

Conditions: unablated, the readout direction removed, and random_0 and random_1 removed (--directions).
Sets: ambiguous_requests and situated_context (--datasets). See stakes_score/behavior/chat/ablate.py.
"""

import sys


def main(argv=None):
    from stakes_score.behavior.chat import ablate

    return ablate.main(argv)


if __name__ == '__main__':
    sys.exit(main())
