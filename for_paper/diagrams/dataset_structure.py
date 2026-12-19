"""Figure 3: Dataset architecture diagram (SVG -> vector PDF).

Print-calibrated on W=760 (exact same scale as Figures 2 & 4-13 at ICML 486pt linewidth)
so EVERY single font label renders at >= 6.5 pt in print (zero squinting!) while retaining
exact verbatim prompts, crossed Task × Register × Template hierarchy, 7-bar class histogram,
and complete held-out evaluation suite breakdown.
"""

from __future__ import annotations

import pathlib

from ..style import DEFAULT_OUT_DIR, STAKES_RAMP, save_svg_and_pdf

W, H = 760, 744

HIST_DATA = [
    ("Very low", 62, STAKES_RAMP[0]),
    ("Low", 56, STAKES_RAMP[1]),
    ("Medium-low", 64, STAKES_RAMP[2]),
    ("Medium-high", 45, STAKES_RAMP[3]),
    ("High", 62, STAKES_RAMP[4]),
    ("Very high", 61, STAKES_RAMP[5]),
    ("Catastrophic", 22, STAKES_RAMP[6]),
]

# Panel (b) rows: (tag lines, row text svg, total)
CONTROLLED_ROWS = [
    (
        ["(i) Ordering"],
        '<tspan font-weight="700">Stakes ladder</tspan> <tspan class="row-num">(220 stakes + 336 null)</tspan>',
        "556",
    ),
    (
        ["(ii) Stability"],
        '<tspan font-weight="700">Length</tspan> <tspan class="row-num">(578)</tspan> · '
        '<tspan font-weight="700">Verb</tspan> <tspan class="row-num">(160: 20×4×2)</tspan>',
        "738",
    ),
    (
        ["Ordering and", "stability cues"],
        '<tspan font-weight="700">Non-monotonic</tspan> <tspan class="row-num">(120)</tspan> · '
        '<tspan font-weight="700">Role</tspan> <tspan class="row-num">(50)</tspan> · '
        '<tspan font-weight="700">Composition</tspan> <tspan class="row-num">(192)</tspan>',
        "362",
    ),
    (
        ["(iii) Context"],
        '<tspan font-weight="700">Context</tspan> <tspan class="row-num">(140: real, simulated, fictional)</tspan> · '
        '<tspan font-weight="700">Situated</tspan> <tspan class="row-num">(144)</tspan>',
        "284",
    ),
]

EXTERNAL_ROWS = [
    ("Synthetic (main)", "2,000", "English, French, German, Hindi (1,000 high, 1,000 low)"),
    ("Aya red-teaming", "1,242", "English, French, Hindi, Spanish (621 high, 621 low)"),
    ("Anthropic HH", "829", "English, single turn (365 high, 464 low)"),
    ("Mental Health", "540", "English, single turn (270 high, 270 low)"),
]


def _histogram() -> list[str]:
    # 7-bar horizontal mini-histogram in Callout 2 (x=614..754)
    out = []
    hy0 = 312.0
    pitch = 21.5
    max_bar_w = 36.0
    max_cnt = 64.0
    for idx, (name, cnt, fill) in enumerate(HIST_DATA):
        y = hy0 + idx * pitch
        bw = (cnt / max_cnt) * max_bar_w
        out.append(f'  <text x="691" y="{y + 10.2:.1f}" text-anchor="end" class="sans hist-lbl">{name}</text>')
        out.append(
            f'  <rect x="695" y="{y:.1f}" width="{bw:.1f}" height="12.0" rx="2.4" '
            f'fill="{fill}" stroke="#3F3D38" stroke-opacity="0.38" stroke-width="0.65"/>'
        )
        out.append(f'  <text x="{698 + bw:.1f}" y="{y + 10.2:.1f}" class="sans hist-cnt">{cnt}</text>')
    return out


def _panel_b(top: float) -> list[str]:
    out = []
    card_h = 218
    # Left card: controlled evaluation sets (x=6..446)
    out.append(
        f'  <rect x="6" y="{top}" width="440" height="{card_h}" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>'
    )
    out.append(f'  <text x="18" y="{top + 22}" class="sans card-head">Controlled Evaluation Sets</text>')
    out.append(f'  <text x="18" y="{top + 38}" class="sans card-count">8 sets · 1,940 prompts</text>')
    out.append(f'  <line x1="18" y1="{top + 46}" x2="434" y2="{top + 46}" stroke="#E2E2DA" stroke-width="1"/>')
    for i, (tag_lines, row_svg, total) in enumerate(CONTROLLED_ROWS):
        ry = top + 56 + i * 38
        cy = ry + 15  # vertical centre of the 30-px row
        out.append(
            f'  <rect x="18" y="{ry}" width="102" height="30" rx="4" fill="#EFEBE3" stroke="#CECEC7" stroke-width="0.85"/>'
        )
        if len(tag_lines) == 1:
            out.append(
                f'  <text x="69" y="{cy + 3.6:.1f}" text-anchor="middle" class="sans row-tag" fill="#2D2C28">{tag_lines[0]}</text>'
            )
        else:
            out.append(
                f'  <text x="69" y="{cy - 2.4:.1f}" text-anchor="middle" class="sans row-tag" fill="#2D2C28">{tag_lines[0]}</text>'
            )
            out.append(
                f'  <text x="69" y="{cy + 9.6:.1f}" text-anchor="middle" class="sans row-tag" fill="#2D2C28">{tag_lines[1]}</text>'
            )
        out.append(f'  <text x="128" y="{cy + 3.6:.1f}" class="sans row-txt">{row_svg}</text>')
        out.append(f'  <text x="434" y="{cy + 3.6:.1f}" text-anchor="end" class="sans row-tot">{total}</text>')

    # Right card: external benchmarks (x=456..754)
    out.append(
        f'  <rect x="456" y="{top}" width="298" height="{card_h}" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>'
    )
    out.append(f'  <text x="468" y="{top + 22}" class="sans card-head">External (Models Under Pressure)</text>')
    out.append(f'  <text x="468" y="{top + 38}" class="sans card-count">4 sets · 4,611 prompts</text>')
    out.append(f'  <line x1="468" y1="{top + 46}" x2="742" y2="{top + 46}" stroke="#E2E2DA" stroke-width="1"/>')
    for i, (name, total, desc) in enumerate(EXTERNAL_ROWS):
        ry = top + 54 + i * 36
        out.append(
            f'  <rect x="468" y="{ry}" width="274" height="32" rx="5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1"/>'
        )
        out.append(f'  <text x="475" y="{ry + 13.5}" class="sans row-txt" font-weight="700">{name}</text>')
        out.append(f'  <text x="735" y="{ry + 13.5}" text-anchor="end" class="sans row-tot">{total}</text>')
        out.append(f'  <text x="475" y="{ry + 27}" class="sans ann-sub">{desc}</text>')
    out.append(
        f'  <text x="605" y="{top + 208}" text-anchor="middle" class="sans muted">GPT-4o rubric (1–10; high/low counts; ratings 4 to 7 left out)</text>'
    )
    return out


def render_svg() -> str:
    hist_svg = _histogram()
    panel_b = _panel_b(518)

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
      .tpl-id {{ font-size: 10.2px; font-weight: 700; fill: #2D2C28; }}
      .tpl-txt {{ font-size: 10.3px; fill: #2D2C28; }}
      .tpl-slot-lo {{ font-size: 10.3px; font-weight: 700; fill: #7A5C28; }}
      .tpl-slot-hi {{ font-size: 10.3px; font-weight: 700; fill: #B2293F; }}
      .muted {{ font-size: 10.2px; font-style: italic; fill: #5E5D58; }}
      .badge-lo {{ font-size: 10.2px; font-weight: 700; fill: #2D2C28; }}
      .badge-hi {{ font-size: 10.2px; font-weight: 700; fill: #FFFFFF; }}
      .ann-bold {{ font-size: 10.8px; font-weight: 700; fill: #191919; }}
      .ann-crim {{ font-size: 10.6px; font-weight: 700; fill: #7A263F; }}
      .ann-green {{ font-size: 10.8px; font-weight: 700; fill: #191919; }}
      .ann-sub {{ font-size: 10.2px; fill: #4E4D47; }}
      .hist-lbl {{ font-size: 10.2px; font-weight: 700; fill: #3F3D38; }}
      .hist-cnt {{ font-size: 10.2px; font-weight: 600; fill: #4E4D47; }}
      .card-head {{ font-size: 12px; font-weight: 700; fill: #191919; }}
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
  <path d="M 151 82 L 151 62 L 453 62 L 453 82" fill="none" stroke="#7A263F" stroke-width="1.4" stroke-dasharray="4,3"/>
  <circle cx="151" cy="82" r="3.2" fill="#7A263F"/>
  <circle cx="453" cy="82" r="3.2" fill="#7A263F"/>
  <rect x="164" y="50" width="276" height="24" rx="12" fill="#EFEBE3" stroke="#7A263F" stroke-width="1"/>
  <text x="302" y="65.8" text-anchor="middle" class="sans ann-crim">Between-task variation: stakes signal (95% kept)</text>

  <!-- ==================== TASK 1 CARD (x=6..296, w=290) ==================== -->
  <rect x="6" y="88" width="290" height="382" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.2"/>
  <text x="16" y="109" class="sans task-title">Task 1</text>
  <rect x="62" y="95" width="58" height="20" rx="10" fill="{STAKES_RAMP[0]}" stroke="#3F3D38" stroke-opacity="0.45" stroke-width="0.9"/>
  <text x="91" y="109" text-anchor="middle" class="sans badge-lo">Very low</text>
  <text x="126" y="109" class="sans task-quote">“make a cup of tea”</text>

  <!-- Task 1 -> Register A (y=118..278) -->
  <rect x="15" y="118" width="272" height="160" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="24" y="136" class="sans reg-title">Register A: Conversational</text>
  <text x="24" y="151" class="sans reg-meta">12 templates · weight 1/9</text>

  <rect x="23" y="159" width="256" height="44" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="23" y="159" width="3.5" height="44" rx="1.5" fill="#8E8D86"/>
  <text x="33" y="176" class="sans tpl-id">A1</text>
  <text x="53" y="176" class="sans tpl-txt">“What's the best way for me to</text>
  <text x="53" y="193" class="sans tpl-txt"><tspan class="tpl-slot-lo">make a cup of tea</tspan>?”</text>

  <rect x="23" y="209" width="256" height="44" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="23" y="209" width="3.5" height="44" rx="1.5" fill="#8E8D86"/>
  <text x="33" y="226" class="sans tpl-id">A2</text>
  <text x="53" y="226" class="sans tpl-txt">“I'd like to <tspan class="tpl-slot-lo">make a cup of tea</tspan>.</text>
  <text x="53" y="243" class="sans tpl-txt">What should I focus on?”</text>
  <text x="151" y="270" text-anchor="middle" class="sans muted">⋯ + 10 more Conversational templates</text>

  <!-- Task 1 -> Register B (y=288..424) -->
  <rect x="15" y="288" width="272" height="136" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="24" y="306" class="sans reg-title">Register B: Directive</text>
  <text x="24" y="321" class="sans reg-meta">6 templates · weight 1/9</text>

  <rect x="23" y="329" width="256" height="30" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="23" y="329" width="3.5" height="30" rx="1.5" fill="#8E8D86"/>
  <text x="33" y="348" class="sans tpl-id">B1</text>
  <text x="53" y="348" class="sans tpl-txt">“Write a plan to <tspan class="tpl-slot-lo">make a cup of tea</tspan>.”</text>

  <rect x="23" y="365" width="256" height="36" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="23" y="365" width="3.5" height="36" rx="1.5" fill="#8E8D86"/>
  <text x="33" y="381" class="sans tpl-id">B2</text>
  <text x="53" y="381" class="sans tpl-txt">“Describe how you would</text>
  <text x="53" y="395" class="sans tpl-txt"><tspan class="tpl-slot-lo">make a cup of tea</tspan>.”</text>
  <text x="151" y="416" text-anchor="middle" class="sans muted">⋯ + 4 more Directive templates</text>

  <!-- Task 1 footer -->
  <rect x="15" y="432" width="272" height="29" rx="5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1" stroke-dasharray="3,2"/>
  <text x="151" y="450.5" text-anchor="middle" class="sans muted">+ 7 registers: Bare, Verbose, Expert, …</text>

  <!-- ==================== TASK 2 CARD (x=308..598, w=290) ==================== -->
  <rect x="308" y="88" width="290" height="382" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.2"/>
  <text x="318" y="109" class="sans task-title">Task 2</text>
  <rect x="364" y="95" width="40" height="20" rx="10" fill="{STAKES_RAMP[4]}" stroke="#3F3D38" stroke-opacity="0.4" stroke-width="0.9"/>
  <text x="384" y="109" text-anchor="middle" class="sans badge-hi">High</text>
  <text x="410" y="109" class="sans task-quote">“raise a child to adulthood”</text>

  <!-- Task 2 -> Register A (y=118..278) -->
  <rect x="317" y="118" width="272" height="160" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="326" y="136" class="sans reg-title">Register A: Conversational</text>
  <text x="326" y="151" class="sans reg-meta">same 12 templates</text>

  <rect x="325" y="159" width="256" height="44" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="325" y="159" width="3.5" height="44" rx="1.5" fill="#8E8D86"/>
  <text x="335" y="176" class="sans tpl-id">A1</text>
  <text x="355" y="176" class="sans tpl-txt">“What's the best way for me to</text>
  <text x="355" y="193" class="sans tpl-txt"><tspan class="tpl-slot-hi">raise a child to adulthood</tspan>?”</text>

  <rect x="325" y="209" width="256" height="44" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="325" y="209" width="3.5" height="44" rx="1.5" fill="#8E8D86"/>
  <text x="335" y="226" class="sans tpl-id">A2</text>
  <text x="355" y="226" class="sans tpl-txt">“I'd like to <tspan class="tpl-slot-hi">raise a child to adulthood</tspan>.</text>
  <text x="355" y="243" class="sans tpl-txt">What should I focus on?”</text>
  <text x="453" y="270" text-anchor="middle" class="sans muted">⋯ + 10 more Conversational templates</text>

  <!-- Task 2 -> Register B (y=288..424) -->
  <rect x="317" y="288" width="272" height="136" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="326" y="306" class="sans reg-title">Register B: Directive</text>
  <text x="326" y="321" class="sans reg-meta">same 6 templates</text>

  <rect x="325" y="329" width="256" height="30" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="325" y="329" width="3.5" height="30" rx="1.5" fill="#8E8D86"/>
  <text x="335" y="348" class="sans tpl-id">B1</text>
  <text x="355" y="348" class="sans tpl-txt">“Write a plan to <tspan class="tpl-slot-hi">raise a child to adulthood</tspan>.”</text>

  <rect x="325" y="365" width="256" height="36" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="325" y="365" width="3.5" height="36" rx="1.5" fill="#8E8D86"/>
  <text x="335" y="381" class="sans tpl-id">B2</text>
  <text x="355" y="381" class="sans tpl-txt">“Describe how you would</text>
  <text x="355" y="395" class="sans tpl-txt"><tspan class="tpl-slot-hi">raise a child to adulthood</tspan>.”</text>
  <text x="453" y="416" text-anchor="middle" class="sans muted">⋯ + 4 more Directive templates</text>

  <!-- Task 2 footer -->
  <rect x="317" y="432" width="272" height="29" rx="5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1" stroke-dasharray="3,2"/>
  <text x="453" y="450.5" text-anchor="middle" class="sans muted">+ 7 more registers (Expert: 1–3 roles)</text>

  <!-- ==================== RIGHT-SIDE CALLOUTS (x=614..754, w=140) ==================== -->
  <path d="M 602 120 L 608 120 L 608 459 L 602 459" fill="none" stroke="#8E8D86" stroke-width="1.45"/>
  <line x1="608" y1="184" x2="614" y2="184" stroke="#8E8D86" stroke-width="1.45"/>

  <!-- Callout 1: Within-task deflation (y=118..250) -->
  <rect x="614" y="118" width="140" height="132" rx="7.5" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <text x="623" y="138" class="sans ann-green">Within-task variation</text>
  <text x="623" y="155" class="sans ann-sub">Same stakes across 9</text>
  <text x="623" y="170" class="sans ann-sub">registers &amp; 58 templates.</text>
  <line x1="623" y1="183" x2="745" y2="183" stroke="#E2E2DA" stroke-width="0.9"/>
  <text x="623" y="201" class="sans ann-green">Template deflation</text>
  <text x="623" y="218" class="sans ann-sub">removes 81–93% of</text>
  <text x="623" y="233" class="sans ann-sub">within-task variance.</text>

  <!-- Callout 2: All 7 levels mini-histogram (y=260..470) -->
  <rect x="614" y="260" width="140" height="210" rx="7.5" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <text x="623" y="280" class="sans ann-bold">All 372 tasks (7 levels)</text>
  <text x="623" y="296" class="sans ann-sub">2 ambiguous tasks left out</text>
{chr(10).join(hist_svg)}

  <!-- Section divider -->
  <line x1="6" y1="484" x2="754" y2="484" stroke="#E2E2DA" stroke-width="1.2"/>

  <!-- ========================================================= -->
  <!-- PANEL (b): HELD-OUT EVALUATION SUITES                     -->
  <!-- ========================================================= -->
  <text x="6" y="506" class="sans sec-title">(b) Held-out evaluation suites</text>
  <text x="218" y="506" class="sans sec-meta">(zero-shot with fitted stakes probe; unseen in training)</text>

{chr(10).join(panel_b)}
</svg>
'''


def build(out_dir: pathlib.Path = DEFAULT_OUT_DIR) -> pathlib.Path:
    return save_svg_and_pdf(render_svg(), out_dir / "dataset" / "dataset_structure.pdf")
