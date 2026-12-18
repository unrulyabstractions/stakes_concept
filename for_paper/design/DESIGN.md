# Figure design rules for the stakes paper

Code: `for_paper/design/theme.py`. Call `theme.use()` first. Builders write to `$DESIGN_FIGS` (default: `stakes_design/figs` in the system temp folder).

## Size and type
- Build every figure at its printed width: `COL` 3.25 in or `FULL` 6.75 in. Include it at `\linewidth` with no scaling. `theme.save(fig, stem, expect_width=COL)` checks the width.
- One family: Helvetica Neue, for math too ($\rho$, $R^2$, minus). `save` fails if any other font is embedded. Do not put Unicode arrows in text: Helvetica Neue lacks them; draw them with `annotate`.
- Sizes at print: panel letter 8.5 pt bold, panel title 7.5 pt bold, axis titles and direct labels 7 pt, ticks, values and notes 6.5 pt. Nothing is smaller than 6.5 pt.
- PDF with TrueType (Type 42) fonts, vector marks, plus a 200 dpi PNG.

## Colour has one job each
| Job | Token | Values |
|---|---|---|
| Stakes level (ordinal) | `LEVELS` | `#D4AD90 #CA8D68 #C16940 #B3431B #9D1E07 #790D13 #520D16` (sand to oxblood) |
| The one thing the figure is about | `ACCENT` | `#2357A8` |
| Every other model or comparator | `CONTEXT`, `CONTEXT_DARK` | `#B9B6AD`, `#8F8C83` |
| Ranges and bands | `BAND`, `BAND_LIGHT` | `#DEDBD3`, `#F2F1EC` |
| Up to three named series, never beside the ramp | `SERIES` | `#2357A8 #1F9A8E #B5731A` |
| Gain and loss | `GAIN`, `LOSS` | `#2357A8`, `#9D1E07`, grey midpoint |
| Text | `INK`, `INK_2`, `INK_3` | `#1E1D1A`, `#4A4842`, `#76736B` |

- Text never wears a data colour. A short key stroke or dot in the mark colour sits beside the name.
- A level is never named by colour alone. Level axes use `level_axis(ax)`: short names plus a thin ramp strip on the baseline. Adjacent dark steps are close for protan readers, so the names are required.
- The two greys are a de-emphasis tier, not two categories. Never ask the reader to tell them apart.

## Many models
- Nine models never get nine colours. Draw them as thin `CONTEXT` lines (0.6 pt) and draw the focus in `ACCENT` (1.2 pt), or summarise them as a `BAND` range with the median in `CONTEXT_DARK`.
- When each model must be read, models are rows (dot plot), named on the axis in the fixed order `MODELS`, not a legend.
- Short names everywhere (`Gemma`, `Qwen3.8`); full names (`MODEL_FULL`) only in tables.
- Markers code nothing. One marker shape: a filled circle with a 0.6 pt white ring.

## Marks and axes
- Focal line 1.2 pt, context line 0.6 pt, marker 4 pt (context 2.8 pt).
- One baseline, no box, no tick stubs. Hairline grid (0.4 pt) on the value axis only.
- Reference lines (chance, baseline) are 0.7 pt dashed `INK_3`, named at their end with `ref_line`.
- Panels that compare the same quantity share one x range.

## Labels and titles
- Panel title states the takeaway in one line ("Every model peaks near High"), led by a bold lower-case letter (`panel_title(ax, "a", ...)`).
- Direct labels at line ends (`direct_labels`) instead of legends. Labels that collide are spread and tied back with a thin leader.
- Put a number on a mark only when it is the point of the panel (`value_label`).
- A legend is a last resort: at most four entries, placed inside the plot near its marks.
