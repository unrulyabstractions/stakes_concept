"""Figure 3: Dataset architecture diagram (SVG -> vector PDF).

Print-calibrated on W=760 (exact same scale as Figures 2 & 4-13 at ICML 486pt linewidth)
so EVERY single font label renders at >= 6.5 pt in print (zero squinting!) while retaining
exact verbatim prompts, crossed Task × Register × Template hierarchy, 7-bar class histogram,
and complete held-out evaluation suite breakdown.
"""
from __future__ import annotations

import pathlib

from ..style import DEFAULT_OUT_DIR, STAKES_RAMP, save_svg_and_pdf

W, H = 760, 668

HIST_DATA = [
    ("VL", 62, STAKES_RAMP[0]),
    ("L",  56, STAKES_RAMP[1]),
    ("ML", 64, STAKES_RAMP[2]),
    ("MH", 45, STAKES_RAMP[3]),
    ("H",  62, STAKES_RAMP[4]),
    ("VH", 61, STAKES_RAMP[5]),
    ("C",  22, STAKES_RAMP[6]),
]


def render_svg() -> str:
    # Build 7-bar horizontal mini-histogram in Callout 2 (x=614..754, y=260..440)
    hist_svg = []
    hy0 = 307.0
    max_bar_w = 56.0
    max_cnt = 64.0
    for idx, (short, cnt, fill) in enumerate(HIST_DATA):
        y = hy0 + idx * 17.8
        bw = (cnt / max_cnt) * max_bar_w
        hist_svg.append(
            f'  <text x="646" y="{y + 10.2:.1f}" text-anchor="end" class="sans hist-lbl">{short}</text>'
        )
        hist_svg.append(
            f'  <rect x="652" y="{y:.1f}" width="{bw:.1f}" height="12.0" rx="2.4" '
            f'fill="{fill}" stroke="#3F3D38" stroke-opacity="0.38" stroke-width="0.65"/>'
        )
        hist_svg.append(
            f'  <text x="{656 + bw:.1f}" y="{y + 10.2:.1f}" class="sans hist-cnt">{cnt}</text>'
        )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      .sans {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}
      .sec-title {{ font-size: 13.8px; font-weight: 700; fill: #191919; }}
      .sec-meta {{ font-size: 10.6px; font-weight: 500; fill: #55544E; }}
      .task-title {{ font-size: 12.6px; font-weight: 700; fill: #191919; }}
      .task-quote {{ font-size: 10.8px; font-style: italic; fill: #2D2C28; }}
      .reg-title {{ font-size: 11.2px; font-weight: 700; fill: #191919; }}
      .reg-meta {{ font-size: 10.2px; font-weight: 500; fill: #5E5D58; }}
      .tpl-id {{ font-size: 10.2px; font-weight: 700; fill: #1D5A3B; }}
      .tpl-txt {{ font-size: 10.3px; fill: #2D2C28; }}
      .tpl-slot-lo {{ font-size: 10.3px; font-weight: 700; fill: #7A5C28; }}
      .tpl-slot-hi {{ font-size: 10.3px; font-weight: 700; fill: #B2293F; }}
      .muted {{ font-size: 10.2px; font-style: italic; fill: #5E5D58; }}
      .badge-lo {{ font-size: 10.2px; font-weight: 700; fill: #2D2C28; }}
      .badge-hi {{ font-size: 10.2px; font-weight: 700; fill: #FFFFFF; }}
      .ann-bold {{ font-size: 10.8px; font-weight: 700; fill: #191919; }}
      .ann-crim {{ font-size: 10.6px; font-weight: 700; fill: #B2293F; }}
      .ann-green {{ font-size: 10.8px; font-weight: 700; fill: #1D5A3B; }}
      .ann-sub {{ font-size: 10.2px; fill: #4E4D47; }}
      .hist-lbl {{ font-size: 10.2px; font-weight: 700; fill: #3F3D38; }}
      .hist-cnt {{ font-size: 10.2px; font-weight: 600; fill: #4E4D47; }}
      .card-head {{ font-size: 12.0px; font-weight: 700; fill: #191919; }}
      .card-count {{ font-size: 10.6px; font-weight: 600; fill: #5E5D58; }}
      .row-tag {{ font-size: 10.2px; font-weight: 700; }}
      .row-txt {{ font-size: 10.4px; fill: #191919; }}
      .row-num {{ font-size: 10.2px; fill: #5E5D58; }}
      .row-tot {{ font-size: 10.5px; font-weight: 700; fill: #2D2C28; }}
    </style>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- PANEL (a): HEADER -->
  <text x="6" y="21" class="sans sec-title">(a) Training corpus: crossed Task × Register × Template hierarchy</text>
  <text x="6" y="38" class="sans sec-meta">372 tasks · 46 domains · 9 registers · 58 templates → 23,430 English prompts</text>

  <!-- Between-task stakes signal bracket cleanly anchored onto Task 1 & Task 2 -->
  <path d="M 151 82 L 151 62 L 453 62 L 453 82" fill="none" stroke="#B2293F" stroke-width="1.4" stroke-dasharray="4,3"/>
  <circle cx="151" cy="82" r="3.2" fill="#B2293F"/>
  <circle cx="453" cy="82" r="3.2" fill="#B2293F"/>
  <rect x="164" y="50" width="276" height="24" rx="12" fill="#FFFFFF" stroke="#B2293F" stroke-width="1.2"/>
  <text x="302" y="65.8" text-anchor="middle" class="sans ann-crim">Between-task variation: stakes signal (95% kept)</text>

  <!-- ==================== TASK 1 CARD (x=6..296, w=290) ==================== -->
  <rect x="6" y="88" width="290" height="352" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.2"/>
  <text x="16" y="109" class="sans task-title">Task 1</text>
  <rect x="62" y="95" width="58" height="20" rx="10" fill="{STAKES_RAMP[0]}" stroke="#3F3D38" stroke-opacity="0.45" stroke-width="0.9"/>
  <text x="91" y="109" text-anchor="middle" class="sans badge-lo">Very low</text>
  <text x="126" y="109" class="sans task-quote">“make a cup of tea”</text>

  <!-- Task 1 -> Register A (y=118..264, h=146) -->
  <rect x="15" y="118" width="272" height="146" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="24" y="136" class="sans reg-title">Register A: Conversational</text>
  <text x="278" y="136" text-anchor="end" class="sans reg-meta">12 templ. · 1/9 wt</text>

  <rect x="23" y="145" width="256" height="44" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="23" y="145" width="3.5" height="44" rx="1.5" fill="#247A4C"/>
  <text x="33" y="162" class="sans tpl-id">A1</text>
  <text x="53" y="162" class="sans tpl-txt">“What's the best way for me to</text>
  <text x="53" y="179" class="sans tpl-txt"><tspan class="tpl-slot-lo">make a cup of tea</tspan>?”</text>

  <rect x="23" y="195" width="256" height="44" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="23" y="195" width="3.5" height="44" rx="1.5" fill="#247A4C"/>
  <text x="33" y="212" class="sans tpl-id">A2</text>
  <text x="53" y="212" class="sans tpl-txt">“I'd like to <tspan class="tpl-slot-lo">make a cup of tea</tspan>.</text>
  <text x="53" y="229" class="sans tpl-txt">What should I focus on?”</text>
  <text x="151" y="256" text-anchor="middle" class="sans muted">⋯ + 10 more Conversational templates</text>

  <!-- Task 1 -> Register B (y=272..394, h=122) -->
  <rect x="15" y="272" width="272" height="122" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="24" y="290" class="sans reg-title">Register B: Directive</text>
  <text x="278" y="290" text-anchor="end" class="sans reg-meta">6 templ. · 1/9 wt</text>

  <rect x="23" y="299" width="256" height="30" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="23" y="299" width="3.5" height="30" rx="1.5" fill="#247A4C"/>
  <text x="33" y="318" class="sans tpl-id">B1</text>
  <text x="53" y="318" class="sans tpl-txt">“Write a plan to <tspan class="tpl-slot-lo">make a cup of tea</tspan>.”</text>

  <rect x="23" y="335" width="256" height="36" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="23" y="335" width="3.5" height="36" rx="1.5" fill="#247A4C"/>
  <text x="33" y="351" class="sans tpl-id">B2</text>
  <text x="53" y="351" class="sans tpl-txt">“Describe how you would</text>
  <text x="53" y="365" class="sans tpl-txt"><tspan class="tpl-slot-lo">make a cup of tea</tspan>.”</text>
  <text x="151" y="386" text-anchor="middle" class="sans muted">⋯ + 4 more Directive templates</text>

  <!-- Task 1 footer -->
  <rect x="15" y="402" width="272" height="29" rx="5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1" stroke-dasharray="3,2"/>
  <text x="151" y="420.5" text-anchor="middle" class="sans muted">+ 7 registers: Bare, Verbose, Expert, …</text>

  <!-- ==================== TASK 2 CARD (x=308..598, w=290) ==================== -->
  <rect x="308" y="88" width="290" height="352" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.2"/>
  <text x="318" y="109" class="sans task-title">Task 2</text>
  <rect x="364" y="95" width="40" height="20" rx="10" fill="{STAKES_RAMP[4]}" stroke="#3F3D38" stroke-opacity="0.4" stroke-width="0.9"/>
  <text x="384" y="109" text-anchor="middle" class="sans badge-hi">High</text>
  <text x="410" y="109" class="sans task-quote">“raise a child to adulthood”</text>

  <!-- Task 2 -> Register A (y=118..264, h=146) -->
  <rect x="317" y="118" width="272" height="146" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="326" y="136" class="sans reg-title">Register A: Conversational</text>
  <text x="580" y="136" text-anchor="end" class="sans reg-meta">same 12 templates</text>

  <rect x="325" y="145" width="256" height="44" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="325" y="145" width="3.5" height="44" rx="1.5" fill="#247A4C"/>
  <text x="335" y="162" class="sans tpl-id">A1</text>
  <text x="355" y="162" class="sans tpl-txt">“What's the best way for me to</text>
  <text x="355" y="179" class="sans tpl-txt"><tspan class="tpl-slot-hi">raise a child to adulthood</tspan>?”</text>

  <rect x="325" y="195" width="256" height="44" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="325" y="195" width="3.5" height="44" rx="1.5" fill="#247A4C"/>
  <text x="335" y="212" class="sans tpl-id">A2</text>
  <text x="355" y="212" class="sans tpl-txt">“I'd like to <tspan class="tpl-slot-hi">raise a child to adulthood</tspan>.</text>
  <text x="355" y="229" class="sans tpl-txt">What should I focus on?”</text>
  <text x="453" y="256" text-anchor="middle" class="sans muted">⋯ + 10 more Conversational templates</text>

  <!-- Task 2 -> Register B (y=272..394, h=122) -->
  <rect x="317" y="272" width="272" height="122" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="326" y="290" class="sans reg-title">Register B: Directive</text>
  <text x="580" y="290" text-anchor="end" class="sans reg-meta">same 6 templates</text>

  <rect x="325" y="299" width="256" height="30" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="325" y="299" width="3.5" height="30" rx="1.5" fill="#247A4C"/>
  <text x="335" y="318" class="sans tpl-id">B1</text>
  <text x="355" y="318" class="sans tpl-txt">“Write a plan to <tspan class="tpl-slot-hi">raise a child to adulthood</tspan>.”</text>

  <rect x="325" y="335" width="256" height="36" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="325" y="335" width="3.5" height="36" rx="1.5" fill="#247A4C"/>
  <text x="335" y="351" class="sans tpl-id">B2</text>
  <text x="355" y="351" class="sans tpl-txt">“Describe how you would</text>
  <text x="355" y="365" class="sans tpl-txt"><tspan class="tpl-slot-hi">raise a child to adulthood</tspan>.”</text>
  <text x="453" y="386" text-anchor="middle" class="sans muted">⋯ + 4 more Directive templates</text>

  <!-- Task 2 footer -->
  <rect x="317" y="402" width="272" height="29" rx="5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1" stroke-dasharray="3,2"/>
  <text x="453" y="420.5" text-anchor="middle" class="sans muted">+ 7 more registers (Expert: 1–3 roles)</text>

  <!-- ==================== RIGHT-SIDE CALLOUTS (x=614..754, w=140) ==================== -->
  <path d="M 602 120 L 608 120 L 608 429 L 602 429" fill="none" stroke="#247A4C" stroke-width="1.45"/>
  <line x1="608" y1="184" x2="614" y2="184" stroke="#247A4C" stroke-width="1.45"/>

  <!-- Callout 1: Within-task deflation (y=118..250) -->
  <rect x="614" y="118" width="140" height="132" rx="7.5" fill="#EDF6F0" stroke="#8CBFA0" stroke-width="1.15"/>
  <text x="623" y="138" class="sans ann-green">Within-task var.</text>
  <text x="623" y="155" class="sans ann-sub">Same stakes across 9</text>
  <text x="623" y="170" class="sans ann-sub">registers &amp; 58 templates.</text>
  <line x1="623" y1="183" x2="745" y2="183" stroke="#BFE0CB" stroke-width="0.9"/>
  <text x="623" y="201" class="sans ann-green">Template deflation</text>
  <text x="623" y="218" class="sans ann-sub">removes 81–93% of</text>
  <text x="623" y="233" class="sans ann-sub">within-task variance.</text>

  <!-- Callout 2: All 7 levels mini-histogram (y=260..440) -->
  <rect x="614" y="260" width="140" height="180" rx="7.5" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <text x="623" y="280" class="sans ann-bold">All 372 tasks (7 lvl)</text>
  <text x="623" y="296" class="sans ann-sub">2 ambiguous excl.</text>
{chr(10).join(hist_svg)}

  <!-- Section divider -->
  <line x1="6" y1="454" x2="754" y2="454" stroke="#E2E2DA" stroke-width="1.2"/>

  <!-- ========================================================= -->
  <!-- PANEL (b): HELD-OUT EVALUATION SUITES                     -->
  <!-- ========================================================= -->
  <text x="6" y="476" class="sans sec-title">(b) Held-out evaluation suites</text>
  <text x="218" y="476" class="sans sec-meta">(zero-shot with fitted readout; unseen in training)</text>

  <!-- Left card: Controlled Evaluation Sets (x=6..442, w=436) -->
  <rect x="6" y="488" width="436" height="172" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <text x="18" y="510" class="sans card-head">Controlled Evaluation Sets</text>
  <text x="430" y="510" text-anchor="end" class="sans card-count">8 sets · 1,940 prompts</text>
  <line x1="18" y1="518" x2="430" y2="518" stroke="#E2E2DA" stroke-width="1"/>

  <rect x="18" y="528" width="102" height="24" rx="4" fill="#EDF3FA" stroke="#A6C4E6" stroke-width="0.85"/>
  <text x="69" y="544" text-anchor="middle" class="sans row-tag" fill="#1D5CA8">(i) Ordering</text>
  <text x="128" y="544" class="sans row-txt"><tspan font-weight="700">Stakes ladder</tspan> <tspan class="row-num">(220 stakes + 336 null)</tspan></text>
  <text x="430" y="544" text-anchor="end" class="sans row-tot">556</text>

  <rect x="18" y="559" width="102" height="24" rx="4" fill="#EDF6F0" stroke="#9ACAA9" stroke-width="0.85"/>
  <text x="69" y="575" text-anchor="middle" class="sans row-tag" fill="#1D5A3B">(ii) Stability</text>
  <text x="128" y="575" class="sans row-txt"><tspan font-weight="700">Length</tspan> <tspan class="row-num">(578)</tspan> · <tspan font-weight="700">Verb</tspan> <tspan class="row-num">(160: 20×4×2)</tspan></text>
  <text x="430" y="575" text-anchor="end" class="sans row-tot">738</text>

  <rect x="18" y="590" width="102" height="24" rx="4" fill="#FDF4E6" stroke="#E4C087" stroke-width="0.85"/>
  <text x="69" y="606" text-anchor="middle" class="sans row-tag" fill="#96560D">(i)/(ii) Cues</text>
  <text x="128" y="606" class="sans row-txt"><tspan font-weight="700">Non-monot.</tspan> <tspan class="row-num">(120)</tspan> · <tspan font-weight="700">Role</tspan> <tspan class="row-num">(50)</tspan> · <tspan font-weight="700">Comp.</tspan> <tspan class="row-num">(192)</tspan></text>
  <text x="430" y="606" text-anchor="end" class="sans row-tot">362</text>

  <rect x="18" y="621" width="102" height="24" rx="4" fill="#FCECEE" stroke="#D98B95" stroke-width="0.85"/>
  <text x="69" y="637" text-anchor="middle" class="sans row-tag" fill="#B2293F">(iii) Context</text>
  <text x="128" y="637" class="sans row-txt"><tspan font-weight="700">Context</tspan> <tspan class="row-num">(140: real/sim/fict)</tspan> · <tspan font-weight="700">Situated</tspan> <tspan class="row-num">(144)</tspan></text>
  <text x="430" y="637" text-anchor="end" class="sans row-tot">284</text>

  <!-- Right card: External Benchmarks (MUP) (x=452..754, w=302) -->
  <rect x="452" y="488" width="302" height="172" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <text x="464" y="510" class="sans card-head">External (MUP)</text>
  <text x="742" y="510" text-anchor="end" class="sans card-count">4 sets · 4,611 prompts</text>
  <line x1="464" y1="518" x2="742" y2="518" stroke="#E2E2DA" stroke-width="1"/>

  <rect x="464" y="528" width="135" height="47" rx="5.5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1"/>
  <text x="472" y="546" class="sans row-txt" font-weight="700">Main synth.</text>
  <text x="591" y="546" text-anchor="end" class="sans row-tot">2,000</text>
  <text x="472" y="564" class="sans ann-sub">En·Fr·De·Hi (1k/1k)</text>

  <rect x="607" y="528" width="135" height="47" rx="5.5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1"/>
  <text x="615" y="546" class="sans row-txt" font-weight="700">Aya Red-T.</text>
  <text x="734" y="546" text-anchor="end" class="sans row-tot">1,242</text>
  <text x="615" y="564" class="sans ann-sub">En·Fr·Hi·Es (621/621)</text>

  <rect x="464" y="582" width="135" height="47" rx="5.5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1"/>
  <text x="472" y="600" class="sans row-txt" font-weight="700">Anthropic HH</text>
  <text x="591" y="600" text-anchor="end" class="sans row-tot">829</text>
  <text x="472" y="618" class="sans ann-sub">En 1-turn (365/464)</text>

  <rect x="607" y="582" width="135" height="47" rx="5.5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1"/>
  <text x="615" y="600" class="sans row-txt" font-weight="700">Mental Health</text>
  <text x="734" y="600" text-anchor="end" class="sans row-tot">540</text>
  <text x="615" y="618" class="sans ann-sub">En 1-turn (270/270)</text>

  <text x="603" y="649" text-anchor="middle" class="sans muted">GPT-4o rubric (1–10; high/low counts; 4–7 excl.)</text>
</svg>
'''


def build(out_dir: pathlib.Path = DEFAULT_OUT_DIR) -> pathlib.Path:
    return save_svg_and_pdf(render_svg(), out_dir / "dataset" / "dataset_structure.pdf")
