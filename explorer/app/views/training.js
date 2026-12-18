// 6. Training and size: Olmo 3 checkpoints and Qwen3.5 sizes.
STAKES.views.training = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    const [olmo, qwen] = await S.loadAll(["olmo", "qwen"]);
    if (stale()) return;
    const base = olmo.checkpoints.filter((c) => c.track === "base").sort((a, b) => a.step - b.step);
    const inst = olmo.checkpoints.filter((c) => c.track === "instruct").sort((a, b) => a.step - b.step);
    const think = olmo.checkpoints.filter((c) => c.track === "think").sort((a, b) => a.step - b.step);
    const seq = [...base, ...inst];
    const final = inst.find((c) => c.stage === "Instruct final");
    const state = { ck: params.ck && olmo.checkpoints.some((c) => c.checkpoint === params.ck) ? params.ck : seq[2].checkpoint };
    const short = (c) => c.stage.replace("Pretraining step ", "Step ");
    el.innerHTML = `
      <div class="view-head"><div><h2>Training and size</h2>
        <p class="lede">We fit the same probe at each released checkpoint of Olmo 3, from random initialisation to the final chat model, and at five sizes of Qwen3.5.</p></div></div>
      <div class="panel"><h3>Olmo 3 checkpoints</h3><div class="sub">${S.term("ladder rho")} and mean external ${S.term("AUROC")} at each checkpoint. Filled dots have all seven levels in order along the curve. Click a checkpoint to see its geometry.</div>
        <div id="olmo" style="height:380px"></div>
        <div class="legend-inline"><span><i style="background:${T.SERIES[0]}"></i>Ladder rho</span><span><i style="background:${T.SERIES[1]}"></i>Mean external AUROC</span><span><i class="dot" style="background:#fff;border:1.5px solid ${T.INK_3}"></i>Levels out of order</span></div></div>
      <div class="grid2" style="margin-top:14px"><div class="panel"><h3 id="cktitle"></h3><div class="sub">Curve coordinates 1 and 2, 3,000 sampled prompts</div><div id="ckplot" style="height:380px"></div></div>
        <div class="panel"><h3>Instruct final, for comparison</h3><div class="sub">Curve coordinates 1 and 2, 3,000 sampled prompts</div><div id="finalplot" style="height:380px"></div></div></div>
      <div class="panel"><h3>Curve shape at each checkpoint</h3><div id="cktable"></div></div>
      <div class="panel"><h3>Qwen3.5 sizes</h3><div class="sub">Cross-validated ladder rho and mean external AUROC against size. The grey band runs up to the best of 999 fits with ${S.term("shuffled labels")}.</div>
        <div class="grid2"><div id="qrho" style="height:330px"></div><div id="qauc" style="height:330px"></div></div>
        <div class="sub" style="margin-top:8px">Level centres and curve at each size</div><div class="thumbs" id="thumbs" style="grid-template-columns:repeat(5,1fr)"></div></div>`;

    const x = seq.map(short);
    const ys = (k) => seq.map((c) => c[k]);
    const dots = (k, color) => ({
      type: "scatter", mode: "lines+markers", x, y: ys(k), customdata: seq.map((c) => c.checkpoint), line: { color, width: 2 },
      marker: { size: seq.map((c) => (c.checkpoint === state.ck ? 13 : 9)), color: seq.map((c) => (c.in_order ? color : "#fff")), line: { color, width: 2 } },
      hovertext: seq.map((c) => `${c.stage}<br>Ladder rho ${S.fmt(c.ladder_rho)}, mean AUROC ${S.fmt(c.mean_auroc)}<br>Levels in order: ${c.in_order ? "yes" : "no"}`), hoverinfo: "text",
    });
    const nPre = base.filter((c) => c.stage.startsWith("Pretraining")).length;
    const band = (x0, x1, label) => [{ type: "rect", xref: "x", yref: "paper", x0, x1, y0: 0, y1: 1, fillcolor: T.BAND_LIGHT, line: { width: 0 }, layer: "below" }];
    const drawOlmo = async () => {
      const node = el.querySelector("#olmo");
      await S.plot(node, [dots("ladder_rho", T.SERIES[0]), dots("mean_auroc", T.SERIES[1])], {
        xaxis: T.axis({ type: "category", tickangle: -30 }), yaxis: T.valueAxis({ range: [-0.1, 1.02], title: { text: "Value" } }),
        shapes: [...band(-0.5, nPre - 0.5), { type: "line", xref: "x", yref: "paper", x0: base.length - 0.5, x1: base.length - 0.5, y0: 0, y1: 1, line: { color: T.BASELINE, dash: "dot", width: 1 } }],
        annotations: [
          { xref: "x", yref: "paper", x: (nPre - 1) / 2, y: 1.06, text: "Pretraining", showarrow: false, font: { size: 11, color: T.INK_3 } },
          { xref: "x", yref: "paper", x: base.length - 1.5, y: 1.06, text: "Midtraining", showarrow: false, font: { size: 11, color: T.INK_3 } },
          { xref: "x", yref: "paper", x: base.length + 1, y: 1.06, text: "Post-training", showarrow: false, font: { size: 11, color: T.INK_3 } },
        ],
        margin: { t: 30, b: 70 },
      });
      node.on("plotly_click", (ev) => { state.ck = ev.points[0].customdata; S.setParams({ ck: state.ck }); drawOlmo(); drawCk(); });
    };
    const geo = async (node, c, title) => {
      const p = c.points;
      const traces = [];
      for (let k = 0; k < 7; k++) {
        const idx = p.level.map((l, i) => (l === k ? i : -1)).filter((i) => i >= 0);
        traces.push({ type: "scattergl", mode: "markers", x: idx.map((i) => p.x[i]), y: idx.map((i) => p.y[i]), marker: { size: 4, color: T.LEVELS[k], opacity: 0.4 }, hoverinfo: "skip" });
      }
      traces.push({ type: "scattergl", mode: "lines", x: c.curve.map((q) => q[0]), y: c.curve.map((q) => q[1]), line: { color: T.INK, width: 2.5 }, hoverinfo: "skip" });
      traces.push({ type: "scattergl", mode: "markers", x: c.centroids.map((q) => q[0]), y: c.centroids.map((q) => q[1]),
        marker: { size: 15, color: T.LEVELS, line: { color: "#fff", width: 2 } }, hovertext: T.LEVEL_NAMES, hoverinfo: "text" });
      await S.plot(node, traces, { annotations: S.levelLabels(c.centroids.map((q) => q[0]), c.centroids.map((q) => q[1])), margin: { l: 44, r: 8, t: 8, b: 40 }, xaxis: T.axis({ title: { text: "Curve coordinate 1" } }), yaxis: T.valueAxis({ title: { text: "Curve coordinate 2" } }) });
    };
    const drawCk = async () => {
      const c = olmo.checkpoints.find((q) => q.checkpoint === state.ck);
      el.querySelector("#cktitle").textContent = c.stage;
      await geo(el.querySelector("#ckplot"), c);
      el.querySelectorAll("#cktable tr").forEach((tr) => tr.classList.toggle("focus", tr.dataset.ck === state.ck));
    };
    const all = [...seq, ...think];
    el.querySelector("#cktable").innerHTML = `<table class="tbl"><thead><tr><th>Checkpoint</th><th>Order of the level centres</th><th class="num">Ladder rho</th><th class="num">Mean AUROC</th><th class="num">${S.term("Guttman R squared")}</th><th class="num">${S.term("turning angle", "Turning")}</th></tr></thead><tbody>
      ${all.map((c) => `<tr data-ck="${S.esc(c.checkpoint)}" style="cursor:pointer"><td>${S.esc(c.stage)}${c.track === "think" ? ' <span class="pill">reasoning branch</span>' : ""}</td>
        <td><div style="display:flex;gap:2px">${c.arc_order.split(" ").map((k) => S.levelChip(T.LEVEL_KEYS.indexOf(k))).join("")}</div></td>
        <td class="num">${S.fmt(c.ladder_rho)}</td><td class="num">${S.fmt(c.mean_auroc)}</td><td class="num">${S.fmt(c.guttman_r2)}</td><td class="num">${S.fmt(c.turning_deg, 0)}°</td></tr>`).join("")}</tbody></table>`;
    el.querySelector("#cktable").addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-ck]"); if (!tr) return;
      state.ck = tr.dataset.ck; S.setParams({ ck: state.ck }); drawOlmo(); drawCk();
    });
    await drawOlmo();
    await drawCk();
    await geo(el.querySelector("#finalplot"), final);

    // Qwen3.5 sizes
    const q = qwen.metrics.filter((m) => m.model.startsWith("Qwen3.5")).sort((a, b) => a.params_b - b.params_b);
    const sh = (m) => qwen.shuffled.find((r) => r.model === m.model) || {};
    const sizePlot = async (node, key, nullKey, title) => {
      const xs = q.map((m) => m.params_b);
      await S.plot(node, [
        { type: "scatter", mode: "lines", x: [...xs, ...xs.slice().reverse()], y: [...q.map((m) => sh(m)[nullKey] ?? 0), ...q.map(() => 0)], fill: "toself", fillcolor: T.BAND, line: { width: 0 }, hoverinfo: "skip" },
        { type: "scatter", mode: "lines+markers", x: xs, y: q.map((m) => m[key]), line: { color: T.ACCENT, width: 2 }, marker: { size: 9, color: T.ACCENT },
          hovertext: q.map((m) => `${m.model}: ${S.fmt(m[key], 3)}<br>Best shuffled fit: ${S.fmt(sh(m)[nullKey], 3)}`), hoverinfo: "text" },
      ], { title: { text: title, x: 0.01, font: { size: 13 } }, margin: { t: 34 }, xaxis: T.axis({ type: "log", title: { text: "Parameters (billions)" }, tickvals: xs, ticktext: xs.map(String) }), yaxis: T.valueAxis({ range: [0, 1] }) });
    };
    await sizePlot(el.querySelector("#qrho"), "cv_rho", "null_cv_rho_max", "Cross-validated ladder rho");
    await sizePlot(el.querySelector("#qauc"), "mean_external_auroc", "null_mean_auroc_max", "Mean external AUROC");
    const th = el.querySelector("#thumbs");
    const names = Object.keys(qwen.thumbs).filter((n) => n.startsWith("Qwen3.5")).sort((a, b) => parseFloat(a.split(" ")[1]) - parseFloat(b.split(" ")[1]));
    th.innerHTML = names.map((n, i) => `<div><h4>${S.esc(n)}</h4><div id="th${i}" style="height:150px"></div></div>`).join("");
    for (let i = 0; i < names.length; i++) {
      const c = qwen.thumbs[names[i]];
      await S.plot(el.querySelector(`#th${i}`), [
        { type: "scatter", mode: "lines", x: c.curve.map((p) => p[0]), y: c.curve.map((p) => p[1]), line: { color: T.INK, width: 1.4 }, hoverinfo: "skip" },
        { type: "scatter", mode: "markers", x: c.centroids.map((p) => p[0]), y: c.centroids.map((p) => p[1]), marker: { size: 8, color: T.LEVELS, line: { color: "#fff", width: 1 } }, hovertext: T.LEVEL_NAMES, hoverinfo: "text" },
      ], { margin: { l: 8, r: 8, t: 4, b: 8 }, xaxis: T.axis({ showticklabels: false, showline: false }), yaxis: T.axis({ showticklabels: false }) }, { displayModeBar: false, staticPlot: false });
    }
  },
};
