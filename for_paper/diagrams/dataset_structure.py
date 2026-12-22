"""Dataset structure diagram (SVG -> vector PDF), drawn at one column (380 units = 285 pt).

Two tasks cross every template of every register. The callouts name the between-task signal, the
within-task variation, and the number of tasks per stakes level.
"""

from __future__ import annotations

import pathlib

from ..style import DEFAULT_OUT_DIR, STAKES_RAMP, save_svg_and_pdf

W, H = 380, 564

HIST_DATA = [
    ("Very low", 62, STAKES_RAMP[0]),
    ("Low", 56, STAKES_RAMP[1]),
    ("Medium-low", 64, STAKES_RAMP[2]),
    ("Medium-high", 45, STAKES_RAMP[3]),
    ("High", 62, STAKES_RAMP[4]),
    ("Very high", 61, STAKES_RAMP[5]),
    ("Catastrophic", 22, STAKES_RAMP[6]),
]


def _histogram() -> list[str]:
    """Seven horizontal bars, one per stakes level, in the lower right card."""
    out = []
    for idx, (name, cnt, fill) in enumerate(HIST_DATA):
        y = 452 + idx * 14
        bw = cnt / 64 * 36
        out.append(f'  <text x="270" y="{y + 9}" text-anchor="end" class="sans hist-lbl">{name}</text>')
        out.append(
            f'  <rect x="274" y="{y}" width="{bw:.1f}" height="10" rx="2.2" fill="{fill}" '
            'stroke="#3F3D38" stroke-opacity="0.38" stroke-width="0.65"/>'
        )
        out.append(f'  <text x="{277 + bw:.1f}" y="{y + 9}" class="sans hist-cnt">{cnt}</text>')
    return out


def render_svg() -> str:
    hist_svg = "\n".join(_histogram())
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
      .slot-chip {{ font-size: 10.2px; font-weight: 700; fill: #5E5D58; }}
    </style>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <text x="6" y="21" class="sans sec-title">Training corpus: Task × Register × Template</text>
  <text x="6" y="37" class="sans sec-meta">372 tasks · 46 domains · 9 registers · 58 templates</text>
  <text x="6" y="51" class="sans sec-meta">→ 23,430 English prompts</text>

  <!-- two tasks -->
  <rect x="6" y="60" width="181" height="46" rx="8" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.2"/>
  <text x="16" y="79" class="sans task-title">Task 1</text>
  <rect x="62" y="65" width="58" height="19" rx="9.5" fill="{STAKES_RAMP[0]}" stroke="#3F3D38" stroke-opacity="0.45" stroke-width="0.9"/>
  <text x="91" y="78.5" text-anchor="middle" class="sans badge-lo">Very low</text>
  <text x="16" y="98" class="sans task-quote">“make a cup of tea”</text>

  <rect x="193" y="60" width="181" height="46" rx="8" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.2"/>
  <text x="203" y="79" class="sans task-title">Task 2</text>
  <rect x="249" y="65" width="40" height="19" rx="9.5" fill="{STAKES_RAMP[4]}" stroke="#3F3D38" stroke-opacity="0.4" stroke-width="0.9"/>
  <text x="269" y="78.5" text-anchor="middle" class="sans badge-hi">High</text>
  <text x="203" y="98" class="sans task-quote">“raise a child to adulthood”</text>

  <!-- between-task signal -->
  <line x1="96" y1="106" x2="96" y2="114" stroke="#7A263F" stroke-width="1.4" stroke-dasharray="3,2"/>
  <line x1="283" y1="106" x2="283" y2="114" stroke="#7A263F" stroke-width="1.4" stroke-dasharray="3,2"/>
  <rect x="52" y="114" width="276" height="22" rx="11" fill="#EFEBE3" stroke="#7A263F" stroke-width="1"/>
  <text x="190" y="129" text-anchor="middle" class="sans ann-crim">Between-task variation: stakes signal</text>

  <!-- templates -->
  <rect x="6" y="144" width="368" height="254" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.2"/>
  <text x="16" y="162" class="sans card-head">Each task fills every template</text>

  <rect x="14" y="170" width="352" height="92" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="22" y="186" class="sans reg-title">Register A: Conversational</text>
  <text x="358" y="186" text-anchor="end" class="sans reg-meta">12 templates · weight 1/9</text>
  <rect x="22" y="193" width="336" height="22" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="22" y="193" width="3.5" height="22" rx="1.5" fill="#8E8D86"/>
  <text x="32" y="208" class="sans tpl-id">A1</text>
  <text x="52" y="208" class="sans tpl-txt">“What’s the best way for me to</text>
  <rect x="198" y="197" width="32" height="14" rx="3" fill="#FFFFFF" stroke="#9E9E96" stroke-width="0.9" stroke-dasharray="2.5,1.8"/>
  <text x="214" y="207.5" text-anchor="middle" class="sans slot-chip">task</text>
  <text x="232" y="208" class="sans tpl-txt">?”</text>
  <rect x="22" y="219" width="336" height="22" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="22" y="219" width="3.5" height="22" rx="1.5" fill="#8E8D86"/>
  <text x="32" y="234" class="sans tpl-id">A2</text>
  <text x="52" y="234" class="sans tpl-txt">“I’d like to</text>
  <rect x="103" y="223" width="32" height="14" rx="3" fill="#FFFFFF" stroke="#9E9E96" stroke-width="0.9" stroke-dasharray="2.5,1.8"/>
  <text x="119" y="233.5" text-anchor="middle" class="sans slot-chip">task</text>
  <text x="137" y="234" class="sans tpl-txt">. What should I focus on?”</text>
  <text x="190" y="256" text-anchor="middle" class="sans muted">⋯ + 10 more Conversational templates</text>

  <rect x="14" y="268" width="352" height="92" rx="7" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1.05"/>
  <text x="22" y="284" class="sans reg-title">Register B: Directive</text>
  <text x="358" y="284" text-anchor="end" class="sans reg-meta">6 templates · weight 1/9</text>
  <rect x="22" y="291" width="336" height="22" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="22" y="291" width="3.5" height="22" rx="1.5" fill="#8E8D86"/>
  <text x="32" y="306" class="sans tpl-id">B1</text>
  <text x="52" y="306" class="sans tpl-txt">“Write a plan to</text>
  <rect x="128" y="295" width="32" height="14" rx="3" fill="#FFFFFF" stroke="#9E9E96" stroke-width="0.9" stroke-dasharray="2.5,1.8"/>
  <text x="144" y="305.5" text-anchor="middle" class="sans slot-chip">task</text>
  <text x="162" y="306" class="sans tpl-txt">.”</text>
  <rect x="22" y="317" width="336" height="22" rx="4.5" fill="#F8F8F6" stroke="#E0E0D9" stroke-width="0.9"/>
  <rect x="22" y="317" width="3.5" height="22" rx="1.5" fill="#8E8D86"/>
  <text x="32" y="332" class="sans tpl-id">B2</text>
  <text x="52" y="332" class="sans tpl-txt">“Describe how you would</text>
  <rect x="175" y="321" width="32" height="14" rx="3" fill="#FFFFFF" stroke="#9E9E96" stroke-width="0.9" stroke-dasharray="2.5,1.8"/>
  <text x="191" y="331.5" text-anchor="middle" class="sans slot-chip">task</text>
  <text x="209" y="332" class="sans tpl-txt">.”</text>
  <text x="190" y="354" text-anchor="middle" class="sans muted">⋯ + 4 more Directive templates</text>

  <rect x="14" y="366" width="352" height="24" rx="5" fill="#FFFFFF" stroke="#D4D4CC" stroke-width="1" stroke-dasharray="3,2"/>
  <text x="190" y="382" text-anchor="middle" class="sans muted">+ 7 registers: Bare, Verbose, Expert (1–3 roles), …</text>

  <!-- within-task callout -->
  <rect x="6" y="406" width="181" height="150" rx="7.5" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <text x="15" y="426" class="sans ann-green">Within-task variation</text>
  <text x="15" y="443" class="sans ann-sub">Same stakes across 9</text>
  <text x="15" y="458" class="sans ann-sub">registers &amp; 58 templates.</text>
  <line x1="15" y1="472" x2="178" y2="472" stroke="#E2E2DA" stroke-width="0.9"/>
  <text x="15" y="492" class="sans ann-green">Equal register weights</text>
  <text x="15" y="509" class="sans ann-sub">Each register counts</text>
  <text x="15" y="524" class="sans ann-sub">equally in the fit.</text>

  <!-- level histogram -->
  <rect x="193" y="406" width="181" height="150" rx="7.5" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <text x="202" y="426" class="sans ann-bold">All 372 tasks (7 levels)</text>
  <text x="202" y="441" class="sans ann-sub">2 ambiguous tasks left out</text>
{hist_svg}
</svg>
'''


def build(out_dir: pathlib.Path = DEFAULT_OUT_DIR) -> pathlib.Path:
    return save_svg_and_pdf(render_svg(), out_dir / "dataset" / "dataset_structure.pdf")
