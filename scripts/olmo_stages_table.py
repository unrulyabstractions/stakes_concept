"""One table of the Olmo 3 32B training study, in training order, from scripts/olmo_stages_analysis.py's summaries.

    python scripts/olmo_stages_table.py --out out/olmo_stages

Writes <out>/table.csv (every column) and prints the main columns. Each checkpoint is compared with the final
Instruct model captured on its own box (the reference rows are listed per box).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ORDER = [
    'Olmo-3-1125-32B-stage1-step0',
    'Olmo-3-1125-32B-stage1-step1000',
    'Olmo-3-1125-32B-stage1-step5000',
    'Olmo-3-1125-32B-stage1-step16000',
    'Olmo-3-1125-32B-stage1-step64000',
    'Olmo-3-1125-32B-stage1-step160000',
    'Olmo-3-1125-32B-stage1-step320000',
    'Olmo-3-1125-32B-stage1-step656000',
    'Olmo-3-1125-32B-stage2-ingredient1-2-step23842',
    'Olmo-3-1125-32B',
    'Olmo-3.1-32B-Instruct-SFT',
    'Olmo-3.1-32B-Instruct-DPO',
    'Olmo-3.1-32B-Instruct',
    'Olmo-3-32B-Think-SFT',
    'Olmo-3-32B-Think-DPO',
    'Olmo-3-32B-Think',
    'Olmo-3.1-32B-Think',
]
MUP = ['mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health']
OTHER_SITES = ['0.7/end-3', '0.7/end-5', '0.7/end-8', '0.5/last', '0.85/last']


def in_order_either_sign(order):
    """The 7 levels in rubric order along the first BCPC axis, read in either direction (its sign is arbitrary)."""
    from stakes_score.evaluation.diagnostics import STAKES_LEVELS

    levels = order.get('order')
    return None if levels is None else levels in (list(STAKES_LEVELS), list(STAKES_LEVELS)[::-1])


def flat(summary):
    rows = summary.get('rows', {})
    main = rows.get('0.7/last', {})
    ref = summary.get('reference_probe', {})
    bcpc = summary.get('bcpc', {})
    out = dict(
        checkpoint=summary['slug'],
        box=summary['box'],
        error=summary.get('error', ''),
        ladder_rho=main.get('ladder_rho'),
        mup_auroc=main.get('models_under_pressure_auroc'),
        mup_tpr_1pct_fpr=main.get('models_under_pressure_tpr_1pct_fpr'),
        mup3_auroc_mean=(
            sum(main[f'{n}_auroc'] for n in MUP) / 3 if all(main.get(f'{n}_auroc') is not None for n in MUP) else None
        ),
        bcpc1_in_order=bcpc.get('bcpc1', {}).get('preserves_rubric_order'),
        arc_in_order=bcpc.get('arc_length', {}).get('preserves_rubric_order'),
        bcpc1_in_order_either_sign=in_order_either_sign(bcpc.get('bcpc1', {})),
        arc_in_order_either_direction=in_order_either_sign(bcpc.get('arc_length', {})),
        catastrophic_beyond_very_low=bcpc.get('catastrophic_beyond_very_low'),
        arc_order=' '.join(bcpc.get('arc_length', {}).get('order', [])),
        residual_share=summary.get('residual_share', {}).get('residuals_share_of_gap'),
        cosine_to_instruct=summary.get('cosine_to_reference'),
        instruct_probe_ladder_rho=ref.get('ladder_rho'),
        instruct_probe_mup_auroc=ref.get('models_under_pressure_auroc'),
        self_check=summary.get('self_check'),
        row_errors='; '.join(f'{site}: {r["errors"]}' for site, r in rows.items() if r.get('errors')),
    )
    for site in OTHER_SITES:
        out[f'ladder_rho@{site}'] = rows.get(site, {}).get('ladder_rho')
        out[f'mup_auroc@{site}'] = rows.get(site, {}).get('models_under_pressure_auroc')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', required=True, help='output folder')
    args = parser.parse_args(argv)
    out = Path(args.out)
    table = pd.DataFrame([flat(json.loads(p.read_text())) for p in sorted((out / 'summary').glob('*.json'))])
    rank = {slug: i for i, slug in enumerate(ORDER)}
    table['order'] = table['checkpoint'].map(rank)
    table = table.sort_values(['order', 'box']).drop(columns='order')
    table.to_csv(out / 'table.csv', index=False)
    columns = [
        'checkpoint',
        'box',
        'ladder_rho',
        'mup_auroc',
        'mup_tpr_1pct_fpr',
        'bcpc1_in_order',
        'bcpc1_in_order_either_sign',
        'arc_in_order',
        'arc_in_order_either_direction',
        'residual_share',
        'cosine_to_instruct',
        'instruct_probe_ladder_rho',
        'error',
    ]
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(table[columns].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
