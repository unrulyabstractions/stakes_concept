// Visual tokens of the paper (for_paper/design/theme.py). One job per colour.
window.STAKES = window.STAKES || {};
STAKES.theme = (() => {
  const T = {
    SURFACE: "#FFFFFF",
    INK: "#1E1D1A", INK_2: "#4A4842", INK_3: "#76736B",
    CONTEXT: "#B9B6AD", CONTEXT_DARK: "#8F8C83",
    BAND: "#DEDBD3", BAND_LIGHT: "#F2F1EC", GRID: "#E6E4DE", BASELINE: "#A9A69D",
    LEVEL_KEYS: ["very_low", "low", "medium_low", "medium_high", "high", "very_high", "catastrophic"],
    LEVEL_NAMES: ["Very low", "Low", "Medium-low", "Medium-high", "High", "Very high", "Catastrophic"],
    LEVEL_SHORT: ["VL", "L", "ML", "MH", "H", "VH", "C"],
    LEVELS: ["#D4AD90", "#CA8D68", "#C16940", "#B3431B", "#9D1E07", "#790D13", "#520D16"],
    ACCENT: "#2357A8",
    SERIES: ["#2357A8", "#1F9A8E", "#B5731A"],
    FONT: '"Helvetica Neue", Helvetica, Arial, system-ui, sans-serif',
  };
  T.GAIN = T.ACCENT;
  T.LOSS = T.LEVELS[4];
  // text on a level chip: light ink on the dark end of the ramp
  T.levelInk = (k) => (k >= 3 ? "#FFFFFF" : T.INK);

  // Plotly layout defaults: white canvas, one baseline, hairline grid on the value axis.
  T.axis = (extra = {}) => Object.assign({
    showgrid: false, zeroline: false, showline: true, linecolor: T.BASELINE, linewidth: 1,
    ticks: "", tickfont: { size: 11, color: T.INK_3 }, title: { font: { size: 12, color: T.INK_2 } },
    automargin: true,
  }, extra);
  T.valueAxis = (extra = {}) => T.axis(Object.assign({ showgrid: true, gridcolor: T.GRID, gridwidth: 1, showline: false }, extra));
  T.layout = (extra = {}) => {
    const base = {
      paper_bgcolor: T.SURFACE, plot_bgcolor: T.SURFACE,
      font: { family: T.FONT, size: 12, color: T.INK },
      margin: { l: 56, r: 16, t: 28, b: 44 },
      showlegend: false,
      hoverlabel: { bgcolor: "#FFFFFF", bordercolor: T.BAND, font: { family: T.FONT, size: 12, color: T.INK }, align: "left" },
      xaxis: T.axis(), yaxis: T.valueAxis(),
    };
    return deepMerge(base, extra);
  };
  T.config = { displayModeBar: false, displaylogo: false, responsive: true, modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"] };

  function deepMerge(a, b) {
    const out = Object.assign({}, a);
    for (const [k, v] of Object.entries(b)) {
      if (v && typeof v === "object" && !Array.isArray(v) && a[k] && typeof a[k] === "object" && !Array.isArray(a[k])) {
        out[k] = deepMerge(a[k], v);
      } else out[k] = v;
    }
    return out;
  }
  T.deepMerge = deepMerge;
  return T;
})();
