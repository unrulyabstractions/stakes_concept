// 5. External sets: other groups' labelled prompts, shown by id, label and score only.
STAKES.views.external = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    const ext = await S.load("external");
    if (stale()) return;
    const models = S.meta.models;
    const sets = S.meta.external;
    const state = {
      set: params.set && ext.sets[params.set] ? params.set : sets[0].key,
      model: params.model && models.some((m) => m.key === params.model) ? params.model : "Gemma",
    };
    el.innerHTML = `
      <div class="view-head"><div><h2>External sets</h2>
        <p class="lede">Labelled prompts from other groups, scored by our probe with no retraining. Their text belongs to their authors, so prompts appear here by id only.</p></div>
        <div class="controls" id="ctl"></div></div>
      <div class="grid2"><div class="panel"><h3>Scores by label</h3><div class="sub" id="asub"></div><div id="hist" style="height:380px"></div>
        <div class="legend-inline"><span><i class="dot" style="background:${T.LEVELS[5]}"></i>Labelled high stakes</span><span><i class="dot" style="background:${T.LEVELS[0]}"></i>Labelled low stakes</span></div></div>
      <div class="panel"><h3>${S.term("AUROC")} and ${S.term("TPR at 1% FPR")} per model</h3><div class="sub" id="bsub"></div><div id="auc" style="height:410px"></div></div></div>
      <div class="panel"><h3>Our probe against dedicated probes</h3><div class="sub">AUROC on each set. The dedicated probes of McKenzie et al. were trained on Models Under Pressure; ours was not. Hover for details.</div>
        <div class="controls" id="pctl" style="margin-bottom:6px"></div><div id="probes" style="height:420px"></div>
        <div class="legend-inline" id="plegend"></div></div>`;
    const ctl = el.querySelector("#ctl");
    ctl.appendChild(S.select("Set", sets.map((s) => ({ value: s.key, label: s.name })), state.set, (v) => { state.set = v; S.setParams({ set: v }); draw(); }));
    ctl.appendChild(S.select("Picked model", models.map((m) => ({ value: m.key, label: m.full })), state.model, (v) => { state.model = v; S.setParams({ model: v }); draw(); }));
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
      await S.plot(el.querySelector("#hist"), [
        { type: "bar", x: xs, y: bins[1].map((a) => a.length), width: w * 0.92, marker: { color: T.LEVELS[5] }, hovertext: bins[1].map((a, b) => `High stakes, score ${S.fmt(xs[b])}: ${a.length}<br>${S.wrap(ids(a), 60)}`), hoverinfo: "text" },
        { type: "bar", x: xs, y: bins[0].map((a) => -a.length), width: w * 0.92, marker: { color: T.LEVELS[0] }, hovertext: bins[0].map((a, b) => `Low stakes, score ${S.fmt(xs[b])}: ${a.length}<br>${S.wrap(ids(a), 60)}`), hoverinfo: "text" },
      ], { barmode: "overlay", bargap: 0, xaxis: T.axis({ title: { text: "Stakes score" } }), yaxis: T.valueAxis({ title: { text: "Prompts (low stakes below the line)" }, tickformat: "d", zeroline: true, zerolinecolor: T.BASELINE }) });
    }

    async function auc() {
      const rows = ext.auroc.filter((r) => r.set === state.set);
      const order = models.map((m) => m.key).filter((k) => rows.some((r) => r.model === k));
      const get = (k) => rows.find((r) => r.model === k);
      el.querySelector("#bsub").textContent = `${name(state.set)}. Rows are models; the picked one is blue.`;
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
    let variant = "raw";
    async function probes() {
      const pc = el.querySelector("#pctl");
      pc.innerHTML = "";
      pc.appendChild(S.segmented([{ value: "raw", label: "Raw activations" }, { value: "norm", label: "Normalised" }], variant, (v) => { variant = v; probes(); }));
      const rows = ext.probes.filter((r) => r.test_set === state.set && r.variant === variant);
      const order = models.map((m) => m.key).filter((k) => rows.some((r) => r.model === k));
      const traces = PROBES.map(([p, label, color, symbol]) => {
        const v = order.map((k) => (rows.find((r) => r.model === k && r.probe === p) || {}).auroc ?? null);
        const t = order.map((k) => (rows.find((r) => r.model === k && r.probe === p) || {}).tpr ?? null);
        return { type: "scatter", mode: "markers", name: label, y: order.map(S.full), x: v, marker: { size: 11, color, symbol, line: { color: "#fff", width: 1 } },
          hovertext: order.map((k, i) => `${S.full(k)}, ${label}<br>AUROC ${S.fmt(v[i], 3)}, TPR at 1% FPR ${S.fmt(t[i], 3)}`), hoverinfo: "text" };
      });
      el.querySelector("#plegend").innerHTML = PROBES.map(([, label, color]) => `<span><i class="dot" style="background:${color}"></i>${label}</span>`).join("");
      await S.plot(el.querySelector("#probes"), traces, { margin: { l: 130, r: 10, t: 6, b: 44 }, xaxis: T.valueAxis({ title: { text: "AUROC" }, showgrid: true }), yaxis: T.axis({ autorange: "reversed", showline: false }) });
    }
    async function draw() { await hist(); await auc(); await probes(); }
    await draw();
  },
};
