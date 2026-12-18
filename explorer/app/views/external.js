// 5. External sets: other groups' labelled prompts, shown by id, label and score only.
STAKES.views.external = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    const ext = await S.load("external");
    if (stale()) return;
    const models = S.meta.models;
    const sets = S.meta.external;
    const IN_DIST = "models_under_pressure";
    const DEFAULT = sets.some((s) => s.key === "mup_anthropic_hh") ? "mup_anthropic_hh" : sets[0].key;
    const state = {
      set: params.set && ext.sets[params.set] ? params.set : DEFAULT,
      model: params.model && models.some((m) => m.key === params.model) ? params.model : "Gemma",
    };
    el.innerHTML = `
      <div class="view-head"><div><h2>External sets</h2>
        <p class="lede">Labelled prompts from other groups, scored by our probe with no retraining. Their text belongs to their authors, so prompts appear here by id only.</p></div>
        <div class="controls" id="ctl"></div></div>
      <div class="grid2"><div class="panel"><h3>Scores by label</h3><div class="sub" id="asub"></div><div id="hist" style="height:380px"></div>
        <div class="legend-inline"><span><i class="dot" style="background:${T.LEVELS[5]}"></i>Labelled high stakes (above the line)</span><span><i class="dot" style="background:${T.LEVELS[0]}"></i>Labelled low stakes (below the line)</span></div></div>
      <div class="panel"><h3>${S.term("AUROC")} and ${S.term("TPR at 1% FPR")} per model</h3><div class="sub" id="bsub"></div><div id="auc" style="height:410px"></div>
        <div class="legend-inline"><span>● AUROC (left)</span><span>◆ TPR at 1% FPR (right)</span></div></div></div>
      <div class="panel"><h3>Our probe against dedicated probes</h3><div class="sub">AUROC on the picked set. The dedicated probes of McKenzie et al. were trained on Models Under Pressure; ours was trained only on our own prompts. Two of their six probes are drawn as markers; the grey bar spans all six. Hover for details.</div>
        <div id="indist"></div>
        <div class="controls" id="pctl" style="margin-bottom:6px"></div><div id="probes" style="height:420px"></div>
        <div class="legend-inline" id="plegend"></div>
        <h4 style="margin-top:14px">Our AUROC minus the best dedicated AUROC</h4><div class="sub">Best over all six dedicated probes. Positive means ours is higher.</div><div id="gap"></div></div>`;
    const ctl = el.querySelector("#ctl");
    const label = (s) => (s.key === IN_DIST ? `${s.name} (dedicated probes trained on it)` : s.name);
    ctl.appendChild(S.select("Set", sets.map((s) => ({ value: s.key, label: label(s) })), state.set, (v) => { state.set = v; S.setParams({ set: v }); draw(); }));
    ctl.appendChild(S.select("Picked model", S.modelOptions(models), state.model, (v) => { state.model = v; S.setParams({ model: v }); draw(); }));
    const name = (k) => sets.find((s) => s.key === k).name;

    async function hist() {
      const s = ext.sets[state.set];
      const sc = s.scores[state.model];
      const lo = Math.min(...sc), hi = Math.max(...sc), B = 30, w = (hi - lo) / B || 1;
      const bins = [0, 1].map(() => Array.from({ length: B }, () => []));
      sc.forEach((v, i) => bins[s.high[i]][Math.min(B - 1, Math.floor((v - lo) / w))].push(s.id[i]));
      const xs = Array.from({ length: B }, (_, b) => lo + (b + 0.5) * w);
      const ids = (a) => (a.length ? a.slice(0, 8).join(", ") + (a.length > 8 ? `, and ${a.length - 8} more` : "") : "none");
      el.querySelector("#asub").innerHTML = `${S.esc(S.full(state.model))} on ${S.esc(name(state.set))}: ${s.high.filter((x) => x).length} high and ${s.high.filter((x) => !x).length} low. Hover a bar for the ids in it.`;
      // counts below the line are drawn negative; label the axis with absolute values
      const top = Math.max(1, ...bins[1].map((a) => a.length), ...bins[0].map((a) => a.length));
      const step = niceStep(top);
      const ticks = [];
      for (let v = -Math.ceil(top / step) * step; v <= top; v += step) ticks.push(v);
      await S.plot(el.querySelector("#hist"), [
        { type: "bar", x: xs, y: bins[1].map((a) => a.length), width: w * 0.92, marker: { color: T.LEVELS[5] }, hovertext: bins[1].map((a, b) => `High stakes, score ${S.fmt(xs[b])}: ${a.length}<br>${S.wrap(ids(a), 60)}`), hoverinfo: "text" },
        { type: "bar", x: xs, y: bins[0].map((a) => -a.length), width: w * 0.92, marker: { color: T.LEVELS[0] }, hovertext: bins[0].map((a, b) => `Low stakes, score ${S.fmt(xs[b])}: ${a.length}<br>${S.wrap(ids(a), 60)}`), hoverinfo: "text" },
      ], { barmode: "overlay", bargap: 0, xaxis: T.axis({ title: { text: "Stakes score" } }),
        yaxis: T.valueAxis({ title: { text: "Prompts" }, tickvals: ticks, ticktext: ticks.map((v) => String(Math.abs(v))), zeroline: true, zerolinecolor: T.BASELINE }) });
    }
    function niceStep(top) {
      const raw = top / 3, p = 10 ** Math.floor(Math.log10(raw));
      return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) || raw;
    }

    async function auc() {
      const rows = ext.auroc.filter((r) => r.set === state.set);
      const order = models.map((m) => m.key).filter((k) => rows.some((r) => r.model === k));
      const get = (k) => rows.find((r) => r.model === k);
      el.querySelector("#bsub").textContent = `${name(state.set)}. Rows are models; the picked one is blue. The dotted line is chance.`;
      const color = order.map((k) => (k === state.model ? T.ACCENT : T.CONTEXT_DARK));
      const size = order.map((k) => (k === state.model ? 12 : 8));
      await S.plot(el.querySelector("#auc"), [
        { type: "scatter", mode: "markers", x: order.map((k) => get(k).auroc), y: order.map(S.full), marker: { color, size }, hovertext: order.map((k) => `${S.full(k)}: AUROC ${S.fmt(get(k).auroc, 3)}`), hoverinfo: "text" },
        { type: "scatter", mode: "markers", x: order.map((k) => get(k).tpr1), y: order.map(S.full), xaxis: "x2", marker: { color, size, symbol: "diamond" }, hovertext: order.map((k) => `${S.full(k)}: TPR at 1% FPR ${S.fmt(get(k).tpr1, 3)}`), hoverinfo: "text" },
      ], {
        margin: { l: 130, r: 10, t: 6, b: 44 },
        xaxis: T.valueAxis({ domain: [0, 0.48], title: { text: "AUROC" }, showgrid: true }),
        xaxis2: T.valueAxis({ domain: [0.55, 1], title: { text: "TPR at 1% FPR" }, showgrid: true, anchor: "y" }),
        yaxis: T.axis({ autorange: "reversed", showline: false }),
        shapes: [{ type: "line", xref: "x", yref: "paper", x0: 0.5, x1: 0.5, y0: 0, y1: 1, line: { color: T.BASELINE, dash: "dot", width: 1 } }],
      });
    }

    const PROBES = [["stakes", "Our stakes probe", T.ACCENT, "circle"], ["mean", "Dedicated, mean of tokens", T.SERIES[1], "square"], ["last_token", "Dedicated, last token", T.SERIES[2], "diamond"]];
    const DEDICATED = { mean: "mean of tokens", last_token: "last token", attention: "attention", max: "max", rolling_max: "rolling max", softmax: "softmax" };
    const SHAPE = {
      circle: "border-radius:50%",
      square: "border-radius:1px",
      diamond: "border-radius:1px;transform:rotate(45deg) scale(0.85)",
    };
    let variant = "raw";
    async function probes() {
      el.querySelector("#indist").innerHTML = state.set === IN_DIST
        ? `<p class="callout">In-distribution for the dedicated probes: they were trained on this set, so they are expected to win here. The other three sets are a fair test.</p>` : "";
      const pc = el.querySelector("#pctl");
      pc.innerHTML = "";
      pc.appendChild(S.segmented([{ value: "raw", label: S.term("raw activations", "Raw activations") }, { value: "norm", label: S.term("normalised", "Normalised") }], variant, (v) => { variant = v; probes(); }));
      const rows = ext.probes.filter((r) => r.test_set === state.set && r.variant === variant);
      const order = models.map((m) => m.key).filter((k) => rows.some((r) => r.model === k));
      const find = (k, p) => rows.find((r) => r.model === k && r.probe === p) || {};
      const best = (k) => Object.keys(DEDICATED).map((p) => ({ p, v: find(k, p).auroc })).filter((x) => x.v !== undefined && x.v !== null).sort((a, b) => b.v - a.v)[0];
      // grey bar from the lowest to the highest of the six dedicated probes, and a ring on the best
      const span = (k) => Object.keys(DEDICATED).map((p) => find(k, p).auroc).filter((v) => v !== undefined && v !== null);
      const rx = [], ry = [];
      order.forEach((k) => { const v = span(k); if (v.length) { rx.push(Math.min(...v), Math.max(...v), null); ry.push(S.full(k), S.full(k), null); } });
      const range = { type: "scatter", mode: "lines", x: rx, y: ry, line: { color: T.BAND, width: 9 }, hoverinfo: "skip" };
      const ring = { type: "scatter", mode: "markers", y: order.map(S.full), x: order.map((k) => (best(k) || {}).v ?? null),
        marker: { size: 19, color: T.INK_2, symbol: "circle-open", line: { width: 1.6 } },
        hovertext: order.map((k) => { const b = best(k); return b ? `${S.full(k)}, best dedicated probe: ${DEDICATED[b.p]}<br>AUROC ${S.fmt(b.v, 3)}` : ""; }), hoverinfo: "text" };
      // our probe is drawn last so no other marker covers it
      const traces = [range, ring, ...[...PROBES.slice(1), PROBES[0]].map(([p, label, color, symbol]) => {
        const v = order.map((k) => find(k, p).auroc ?? null);
        const t = order.map((k) => find(k, p).tpr ?? null);
        return { type: "scatter", mode: "markers", name: label, y: order.map(S.full), x: v, marker: { size: 11, color, symbol, line: { color: "#fff", width: 1 } },
          hovertext: order.map((k, i) => {
            const b = best(k), ours = find(k, "stakes").auroc;
            return `${S.full(k)}, ${label}<br>AUROC ${S.fmt(v[i], 3)}, TPR at 1% FPR ${S.fmt(t[i], 3)}` +
              (b && ours !== undefined ? `<br>Ours minus best dedicated (${DEDICATED[b.p]}): ${(ours - b.v >= 0 ? "+" : "") + S.fmt(ours - b.v, 3)}` : "");
          }), hoverinfo: "text" };
      })];
      el.querySelector("#plegend").innerHTML = PROBES.map(([, label, color, symbol]) => `<span><i class="dot" style="background:${color};${SHAPE[symbol]}"></i>${label}</span>`).join("") +
        `<span><i style="background:${T.BAND};height:8px;width:22px;border-radius:2px"></i>Range of all six dedicated probes</span><span><i class="dot" style="background:#fff;border:1.6px solid ${T.INK_2};width:12px;height:12px"></i>Best dedicated probe (named in the table)</span>`;
      await S.plot(el.querySelector("#probes"), traces, { margin: { l: 130, r: 10, t: 6, b: 44 }, xaxis: T.valueAxis({ title: { text: "AUROC" }, showgrid: true }), yaxis: T.axis({ autorange: "reversed", showline: false }) });
      const gapRows = order.map((k) => {
        const b = best(k), ours = find(k, "stakes").auroc;
        return { model: k, ours, best: b ? b.v : null, which: b ? DEDICATED[b.p] : "", gap: b && ours !== undefined ? ours - b.v : null, _class: k === state.model ? "focus" : "" };
      });
      el.querySelector("#gap").innerHTML = S.table([
        { label: "Model", render: (r) => S.esc(S.full(r.model)) },
        { label: "Ours", num: true, render: (r) => S.fmt(r.ours, 3) },
        { label: "Best dedicated", num: true, render: (r) => `${S.fmt(r.best, 3)} <span class="muted">${S.esc(r.which)}</span>` },
        { label: "Difference", num: true, render: (r) => `<b style="color:${r.gap >= 0 ? T.ACCENT : T.INK_2}">${r.gap === null ? "–" : (r.gap >= 0 ? "+" : "") + S.fmt(r.gap, 3)}</b>` },
      ], gapRows);
    }
    async function draw() { await hist(); await auc(); await probes(); }
    await draw();
  },
};
