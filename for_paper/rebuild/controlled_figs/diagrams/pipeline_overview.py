"""Figure 1: Four-stage pipeline overview diagram (SVG -> vector PDF).

Print-calibrated on W=760 (exact same scale as Figures 2 & 4-13 at ICML 486pt linewidth)
so EVERY text label renders at >= 6.5 pt in print (zero squinting!) and uses exact paper
notation (ℝᵈ, ⌊0.7L⌋, h̃ᵢ, ŝᵢ).
"""
from __future__ import annotations

import pathlib

from ..style import DEFAULT_OUT_DIR, MODEL_META, STAKES_RAMP, save_svg_and_pdf

W, H = 760, 340

RAMP_SPEC = [
    ("Very low",     STAKES_RAMP[0], "tea"),
    ("Low",          STAKES_RAMP[1], ""),
    ("Med-low",      STAKES_RAMP[2], ""),
    ("Med-high",     STAKES_RAMP[3], ""),
    ("High",         STAKES_RAMP[4], "raise child"),
    ("Very high",    STAKES_RAMP[5], ""),
    ("Catastrophic", STAKES_RAMP[6], "missile"),
]

MODELS_STAGE2 = [
    ("Gemma 4 31B",       "L42", MODEL_META["gemma-4-31B-it"]["color"]),
    ("Inkling 2 Mini",    "L16", MODEL_META["Inkling-2-Mini"]["color"]),
    ("Llama 3.3 70B",     "L56", MODEL_META["Llama-3.3-70B-Instruct"]["color"]),
    ("Mistral 24B",       "L28", MODEL_META["Mistral-Small-3.2-24B-Instruct-2506"]["color"]),
    ("Muse 30B",          "L36", MODEL_META["Muse-Glimmer-30B"]["color"]),
    ("Nemotron 3.5 30B",  "L36", MODEL_META["NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"]["color"]),
    ("Olmo 3.1 32B",      "L44", MODEL_META["Olmo-3.1-32B-Instruct"]["color"]),
    ("Qwen3.8 27B",       "L44", MODEL_META["Qwen3.8-27B"]["color"]),
    ("Qwen4 35B-A3B",     "L28", MODEL_META["Qwen4-35B-A3B"]["color"]),
]


def render_svg() -> str:
    # Stage 1 ladder (Card 1: x=6..184, middle box x=14..176, y=128..274)
    ladder_svg = []
    y0 = 136.0
    for idx, (label, fill, ex) in enumerate(RAMP_SPEC):
        y = y0 + idx * 19.2
        sw_w = 9.0 + idx * 1.1
        ladder_svg.append(
            f'  <rect x="20" y="{y:.1f}" width="{sw_w:.1f}" height="13.5" rx="2.6" '
            f'fill="{fill}" stroke="#3F3D38" stroke-opacity="0.45" stroke-width="0.75"/>'
        )
        lx = 25.0 + sw_w
        ladder_svg.append(
            f'  <text x="{lx:.1f}" y="{y + 10.5:.1f}" class="sans lvl-lbl">{label}</text>'
        )
        if ex:
            ladder_svg.append(
                f'  <text x="171" y="{y + 10.5:.1f}" text-anchor="end" class="sans ex-lbl">{ex}</text>'
            )

    # Stage 2 models (Card 2: x=196..374, middle box x=204..366, y=128..274)
    models_svg = []
    my0 = 153.5
    for idx, (mname, mlayer, mcol) in enumerate(MODELS_STAGE2):
        my = my0 + idx * 13.2
        models_svg.append(
            f'  <rect x="210" y="{my:.1f}" width="150" height="12.2" rx="3" fill="#F8F8F6" stroke="#DADAD2" stroke-width="0.8"/>'
        )
        models_svg.append(
            f'  <circle cx="220" cy="{my + 6.1:.1f}" r="3.2" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.9"/>'
        )
        models_svg.append(
            f'  <text x="229" y="{my + 9.6:.1f}" class="sans model-name">{mname}</text>'
        )
        models_svg.append(
            f'  <text x="354" y="{my + 9.6:.1f}" text-anchor="end" class="mono model-layer">{mlayer}</text>'
        )

    # Stage 3 mini-PCA arch (Card 3: x=386..564, middle box x=394..556, y=128..274)
    # Axes: y-axis x=408 (y=158..252), x-axis y=252 (x=408..548), BCPC1 centered at y=268
    arch_pts = [
        (433, 184, STAKES_RAMP[0], "VL",  -15.5, 4),
        (444, 208, STAKES_RAMP[1], "L",   -12,   4),
        (461, 224, STAKES_RAMP[2], "ML",  -11,  13),
        (483, 230, STAKES_RAMP[3], "MH",    0,  15),
        (505, 223, STAKES_RAMP[4], "H",    10,  13),
        (524, 206, STAKES_RAMP[5], "VH",   14,   4),
        (538, 182, STAKES_RAMP[6], "C",     0, -10),
    ]
    curve_d = "M 433 184 C 446 218, 464 232, 483 230 C 504 230, 525 217, 538 182"
    arch_svg = [
        f'  <path d="{curve_d}" fill="none" stroke="#3F3D38" stroke-width="1.7" stroke-dasharray="3.5,2.2" opacity="0.85"/>'
    ]
    for px, py, fill, short, dx, dy in arch_pts:
        arch_svg.append(
            f'  <circle cx="{px}" cy="{py}" r="4.8" fill="{fill}" stroke="#3F3D38" stroke-width="0.95"/>'
        )
        arch_svg.append(
            f'  <text x="{px + dx}" y="{py + dy}" text-anchor="middle" class="sans pt-lbl">{short}</text>'
        )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      .sans {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}
      .mono {{ font-family: "Menlo", "Courier New", monospace; }}
      .step-num {{ font-size: 11.5px; font-weight: 700; fill: #FFFFFF; }}
      .card-title {{ font-size: 12.6px; font-weight: 700; fill: #191919; }}
      .lvl-lbl {{ font-size: 10.3px; font-weight: 600; fill: #2D2C28; }}
      .ex-lbl {{ font-size: 10.2px; font-style: italic; fill: #5E5D58; }}
      .body-bold {{ font-size: 10.8px; font-weight: 700; fill: #191919; }}
      .body-sub {{ font-size: 10.2px; fill: #55544E; }}
      .model-name {{ font-size: 10.2px; font-weight: 600; fill: #191919; }}
      .model-layer {{ font-size: 10.2px; font-weight: 600; fill: #5E5D58; }}
      .axis-lbl {{ font-size: 10.2px; font-weight: 600; fill: #5E5D58; }}
      .pt-lbl {{ font-size: 10.2px; font-weight: 700; fill: #2D2C28; }}
      .math-txt {{ font-size: 12.0px; font-weight: 700; fill: #191919; }}
    </style>
    <marker id="stage-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#72726C"/>
    </marker>
    <linearGradient id="stakes-grad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%"   stop-color="{STAKES_RAMP[0]}"/>
      <stop offset="18%"  stop-color="{STAKES_RAMP[1]}"/>
      <stop offset="36%"  stop-color="{STAKES_RAMP[2]}"/>
      <stop offset="54%"  stop-color="{STAKES_RAMP[3]}"/>
      <stop offset="72%"  stop-color="{STAKES_RAMP[4]}"/>
      <stop offset="88%"  stop-color="{STAKES_RAMP[5]}"/>
      <stop offset="100%" stop-color="{STAKES_RAMP[6]}"/>
    </linearGradient>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- STAGE 1 (x=6..184, w=178) -->
  <rect x="6" y="8" width="178" height="324" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <circle cx="24" cy="28" r="10.5" fill="#2D2C28"/>
  <text x="24" y="32" text-anchor="middle" class="sans step-num">1</text>
  <text x="41" y="32.5" class="sans card-title">Generate &amp; Label</text>

  <rect x="14" y="48" width="162" height="60" rx="6.5" fill="#FFFFFF" stroke="#DCDCD5" stroke-width="1"/>
  <text x="95" y="72" text-anchor="middle" class="sans body-bold">Claude Opus 5.5</text>
  <text x="95" y="92" text-anchor="middle" class="sans body-sub">7-level stakes rubric</text>

  <line x1="95" y1="110" x2="95" y2="124" stroke="#72726C" stroke-width="1.35" marker-end="url(#stage-arr)"/>

  <rect x="14" y="128" width="162" height="146" rx="6.5" fill="#FFFFFF" stroke="#DCDCD5" stroke-width="1"/>
{chr(10).join(ladder_svg)}

  <rect x="14" y="282" width="162" height="40" rx="6" fill="#FFFFFF" stroke="#CECEC7" stroke-width="1"/>
  <text x="95" y="299" text-anchor="middle" class="sans body-bold">372 tasks · 46 domains</text>
  <text x="95" y="315" text-anchor="middle" class="sans body-sub">confounds decorrelated</text>

  <line x1="186" y1="170" x2="193.5" y2="170" stroke="#72726C" stroke-width="1.6" marker-end="url(#stage-arr)"/>

  <!-- STAGE 2 (x=196..374, w=178) -->
  <rect x="196" y="8" width="178" height="324" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <circle cx="214" cy="28" r="10.5" fill="#2D2C28"/>
  <text x="214" y="32" text-anchor="middle" class="sans step-num">2</text>
  <text x="231" y="32.5" class="sans card-title">Cache States</text>

  <rect x="204" y="48" width="162" height="60" rx="6.5" fill="#FFFFFF" stroke="#DCDCD5" stroke-width="1"/>
  <text x="285" y="72" text-anchor="middle" class="sans body-bold">9 registers × 58 templ.</text>
  <text x="285" y="92" text-anchor="middle" class="sans body-sub">23,430 English prompts</text>

  <line x1="285" y1="110" x2="285" y2="124" stroke="#72726C" stroke-width="1.35" marker-end="url(#stage-arr)"/>

  <rect x="204" y="128" width="162" height="146" rx="6.5" fill="#FFFFFF" stroke="#DCDCD5" stroke-width="1"/>
  <text x="285" y="146" text-anchor="middle" class="sans body-sub" style="font-weight:700; fill:#3F3D38;">9 LLMs · layer ⌊0.7L⌋</text>
{chr(10).join(models_svg)}

  <rect x="204" y="282" width="162" height="40" rx="6" fill="#FFFFFF" stroke="#CECEC7" stroke-width="1"/>
  <text x="285" y="299" text-anchor="middle" class="sans body-bold">Residual hᵢ ∈ ℝᵈ</text>
  <text x="285" y="315" text-anchor="middle" class="sans body-sub">final prompt token</text>

  <line x1="376" y1="170" x2="383.5" y2="170" stroke="#72726C" stroke-width="1.6" marker-end="url(#stage-arr)"/>

  <!-- STAGE 3 (x=386..564, w=178) -->
  <rect x="386" y="8" width="178" height="324" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <circle cx="404" cy="28" r="10.5" fill="#2D2C28"/>
  <text x="404" y="32" text-anchor="middle" class="sans step-num">3</text>
  <text x="421" y="32.5" class="sans card-title">Inspect Geometry</text>

  <rect x="394" y="48" width="162" height="60" rx="6.5" fill="#EDF6F0" stroke="#8CBFA0" stroke-width="1.1"/>
  <text x="475" y="72" text-anchor="middle" class="sans body-bold" style="fill:#1D5A3B;">Template deflation</text>
  <text x="475" y="92" text-anchor="middle" class="sans body-sub" style="fill:#246342;">Drops 81–93% surface var.</text>

  <line x1="475" y1="110" x2="475" y2="124" stroke="#72726C" stroke-width="1.35" marker-end="url(#stage-arr)"/>

  <rect x="394" y="128" width="162" height="146" rx="6.5" fill="#FFFFFF" stroke="#DCDCD5" stroke-width="1"/>
  <text x="475" y="148" text-anchor="middle" class="sans body-sub" style="font-weight:700; fill:#3F3D38;">Between-class PCA</text>

  <line x1="408" y1="252" x2="548" y2="252" stroke="#B8B8B0" stroke-width="1"/>
  <line x1="408" y1="158" x2="408" y2="252" stroke="#B8B8B0" stroke-width="1"/>
  <text x="478" y="268" text-anchor="middle" class="sans axis-lbl">BCPC1</text>
  <text x="413" y="167" class="sans axis-lbl">BCPC2</text>
{chr(10).join(arch_svg)}

  <rect x="394" y="282" width="162" height="40" rx="6" fill="#EDF6F0" stroke="#8CBFA0" stroke-width="1"/>
  <text x="475" y="299" text-anchor="middle" class="sans body-bold" style="fill:#1D5A3B;">Curve recovers order</text>
  <text x="475" y="315" text-anchor="middle" class="sans body-sub" style="fill:#246342;">1D arch · no ordinal labels</text>

  <line x1="566" y1="170" x2="573.5" y2="170" stroke="#72726C" stroke-width="1.6" marker-end="url(#stage-arr)"/>

  <!-- STAGE 4 (x=576..754, w=178) -->
  <rect x="576" y="8" width="178" height="324" rx="9" fill="#F5F5F2" stroke="#CECEC7" stroke-width="1.15"/>
  <circle cx="594" cy="28" r="10.5" fill="#B2293F"/>
  <text x="594" y="32" text-anchor="middle" class="sans step-num">4</text>
  <text x="611" y="32.5" class="sans card-title">Linear Readout</text>

  <rect x="584" y="48" width="162" height="60" rx="6.5" fill="#FDF3F4" stroke="#D98B95" stroke-width="1.1"/>
  <text x="665" y="65" text-anchor="middle" class="sans body-sub" style="font-weight:700; fill:#B2293F;">Ordinal logit probe</text>
  <text x="695" y="85" text-anchor="end" class="sans math-txt">ηᵢ = β₀ + βᵀ</text>
  <text x="699" y="85" text-anchor="start" class="sans math-txt">hᵢ</text>
  <path d="M 699.2 73.6 Q 701.1 71.7 702.9 73.6 T 706.6 73.6" fill="none" stroke="#191919" stroke-width="1.25" stroke-linecap="round"/>
  <text x="665" y="101.5" text-anchor="middle" class="sans body-sub">ρ = 0.87–0.95 vs. arc</text>

  <line x1="665" y1="110" x2="665" y2="124" stroke="#72726C" stroke-width="1.35" marker-end="url(#stage-arr)"/>

  <rect x="584" y="128" width="162" height="146" rx="6.5" fill="#FFFFFF" stroke="#DCDCD5" stroke-width="1"/>
  <text x="665" y="149" text-anchor="middle" class="sans body-bold">Stakes score ŝᵢ</text>
  <text x="665" y="166" text-anchor="middle" class="sans body-sub">5th–95th train scale</text>

  <!-- Anchor labels cleanly ABOVE uniform tick stems -->
  <text x="608" y="196" text-anchor="middle" class="sans ex-lbl" style="fill:#6E5A38;">tea</text>
  <text x="670" y="196" text-anchor="middle" class="sans ex-lbl" style="fill:#B2293F;">raise child</text>
  <text x="724" y="196" text-anchor="middle" class="sans ex-lbl" style="fill:#36131E;">missile</text>

  <rect x="596" y="210" width="138" height="15" rx="7.5" fill="url(#stakes-grad)" stroke="#3F3D38" stroke-opacity="0.35" stroke-width="0.8"/>
  <line x1="608" y1="204" x2="608" y2="231" stroke="#3F3D38" stroke-width="1.3"/>
  <circle cx="608" cy="217.5" r="3.3" fill="#FFFFFF" stroke="#3F3D38" stroke-width="1.2"/>
  <line x1="670" y1="204" x2="670" y2="231" stroke="#B2293F" stroke-width="1.3"/>
  <circle cx="670" cy="217.5" r="3.3" fill="#FFFFFF" stroke="#B2293F" stroke-width="1.2"/>
  <line x1="724" y1="204" x2="724" y2="231" stroke="#36131E" stroke-width="1.3"/>
  <circle cx="724" cy="217.5" r="3.3" fill="#FFFFFF" stroke="#36131E" stroke-width="1.2"/>

  <text x="615" y="250" text-anchor="middle" class="sans body-bold" style="font-size:10.3px; fill:#6E5A38;">0.0 (low)</text>
  <text x="716" y="250" text-anchor="middle" class="sans body-bold" style="font-size:10.3px; fill:#36131E;">1.0 (high)</text>

  <rect x="584" y="282" width="162" height="40" rx="6" fill="#FDF4E6" stroke="#E4C087" stroke-width="1"/>
  <text x="665" y="299" text-anchor="middle" class="sans body-bold" style="fill:#96560D;">Zero-shot evaluation</text>
  <text x="665" y="315" text-anchor="middle" class="sans body-sub" style="fill:#8A5616;">8 controlled · 4 MUP sets</text>
</svg>
'''


def build(out_dir: pathlib.Path = DEFAULT_OUT_DIR) -> pathlib.Path:
    return save_svg_and_pdf(render_svg(), out_dir / "introduction" / "pipeline_overview.pdf")
