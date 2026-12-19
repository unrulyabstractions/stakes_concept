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
    // open where the ordering first appears: the first in-order pretraining checkpoint
    const firstOrdered = seq.find((c) => c.in_order && c.step > 0) || seq[1] || seq[0];
    const state = { ck: params.ck && olmo.checkpoints.some((c) => c.checkpoint === params.ck) ? params.ck : firstOrdered.checkpoint };
    const narrow = S.narrow();
    const short = (c) => c.stage.replace("Pretraining step ", "Step ");
    el.innerHTML = `
      <div class="view-head"><div><h2>Training and size</h2>
        <p class="lede">We fit the same probe at each released checkpoint of Olmo 3, from random initialisation to the final chat model, and at five sizes of Qwen3.5.</p></div></div>
      <div class="panel"><h3>Olmo 3 checkpoints</h3><div class="sub">${S.term("ladder rho")} and mean external ${S.term("AUROC")} at each checkpoint. Filled dots have all seven levels in order along the curve. Click a checkpoint to see its geometry. The reasoning branch (Think) is in the table below, not on this chart.</div>
        <div id="olmo" style="height:380px"></div>
        <div class="legend-inline"><span><i style="background:${T.SERIES[0]}"></i>Ladder rho</span><span><i style="background:${T.SERIES[1]}"></i>Mean external AUROC</span><span><i class="dot" style="background:#fff;border:1.5px solid ${T.INK_3}"></i>Levels out of order</span></div></div>
      <div class="grid2" style="margin-top:14px"><div class="panel"><h3 id="cktitle"></h3><div class="sub">Curve coordinates 1 and 2, 3,000 sampled prompts</div><div id="ckplot" style="height:380px"></div></div>
        <div class="panel"><h3>Instruct final, for comparison</h3><div class="sub">Curve coordinates 1 and 2, 3,000 sampled prompts</div><div id="finalplot" style="height:380px"></div></div></div>
      <div class="panel" style="margin-top:14px"><h3>Curve shape at each checkpoint</h3><div class="sub">Click a row to see its geometry above.</div><div id="cktable"></div></div>
      <div class="panel"><h3>Qwen3.5 sizes</h3><div class="sub">Cross-validated ladder rho and mean external AUROC against size, in blue. The dashed grey line is what fits with ${S.term("shuffled labels")} reach:
        the best of 999 for rho, and their 95th percentile for AUROC. Hover for the permutation p.</div>
        <div class="legend-inline"><span><i style="background:${T.ACCENT}"></i>Real labels</span><span><i style="height:0;border-top:2px dashed ${T.CONTEXT_DARK}"></i>Shuffled labels</span></div>
        <div class="grid2"><div id="qrho" style="height:330px"></div><div><div id="qauc" style="height:330px"></div>
          <p class="note" style="margin-top:4px">Why shuffled labels reach about 0.9 here: a probe fit on shuffled labels can still point in a useful direction by chance, so transfer is a harder test than unseen tasks. The real probe beats the shuffled 95th percentile at every size, but only by a small margin.</p></div></div>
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
        xaxis: T.axis({ type: "category", tickangle: narrow ? -90 : -30, tickfont: { size: narrow ? 9 : 11, color: T.INK_3 } }), yaxis: T.valueAxis({ range: [-0.1, 1.02], title: { text: "Ladder rho / mean AUROC" } }),
        shapes: [...band(-0.5, nPre - 0.5), { type: "line", xref: "x", yref: "paper", x0: base.length - 0.5, x1: base.length - 0.5, y0: 0, y1: 1, line: { color: T.BASELINE, dash: "dot", width: 1 } }],
        annotations: [
          { xref: "x", yref: "paper", x: (nPre - 1) / 2, y: 1.06, text: "Pretraining", showarrow: false, font: { size: 11, color: T.INK_3 } },
          ...(narrow ? [] : [{ xref: "x", yref: "paper", x: base.length - 1.5, y: 1.06, text: "Midtraining", showarrow: false, font: { size: 11, color: T.INK_3 } }]),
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
    // A curve has no fixed start, so an order read from the catastrophic end is the same order reversed.
    const orderCell = (arc) => {
      let keys = arc.split(" ");
      const rev = keys[0] === "catastrophic";
      if (rev) keys = keys.slice().reverse();
      return `<div style="display:flex;gap:2px;align-items:center;flex-wrap:nowrap">${keys.map((k) => S.levelChip(T.LEVEL_KEYS.indexOf(k))).join("")}${rev ? ' <span class="pill" style="margin-left:4px" data-tip="The fitted curve runs from catastrophic to very low here. Read from the other end, the levels are in order.">read in reverse</span>' : ""}</div>`;
    };
    // on a phone the numbers come first, so they are on screen without a swipe
    const orderTh = `<th>Order of the level centres</th>`;
    const numTh = narrow
      ? `<th class="num">${S.term("ladder rho", "rho")}</th><th class="num">${S.term("AUROC")}</th><th class="num">${S.term("Guttman R squared", "R²")}</th><th class="num">${S.term("turning angle", "Turn")}</th>`
      : `<th class="num">Ladder rho</th><th class="num">Mean AUROC</th><th class="num">${S.term("Guttman R squared")}</th><th class="num">${S.term("turning angle", "Turning")}</th>`;
    const numTd = (c) => `<td class="num">${S.fmt(c.ladder_rho)}</td><td class="num">${S.fmt(c.mean_auroc)}</td><td class="num">${S.fmt(c.guttman_r2)}</td><td class="num">${S.fmt(c.turning_deg, 0)}°</td>`;
    el.querySelector("#cktable").innerHTML = `<span class="swipe-note">Swipe the table for the level order →</span><div class="scrollwrap"><table class="tbl"><thead><tr><th>Checkpoint</th>${narrow ? numTh + orderTh : orderTh + numTh}</tr></thead><tbody>
      ${all.map((c) => `<tr data-ck="${S.esc(c.checkpoint)}" style="cursor:pointer"><td>${S.esc(narrow ? short(c) : c.stage)}${c.track === "think" ? ` <span class="pill">${narrow ? "reasoning" : "reasoning branch"}</span>` : ""}</td>
        ${narrow ? numTd(c) + `<td>${orderCell(c.arc_order)}</td>` : `<td>${orderCell(c.arc_order)}</td>` + numTd(c)}</tr>`).join("")}</tbody></table></div>`;
    S.markScroll(el.querySelector("#cktable"));
    el.querySelector("#cktable").addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-ck]"); if (!tr) return;
      state.ck = tr.dataset.ck; S.setParams({ ck: state.ck }); drawOlmo(); drawCk();
      // the geometry panel sits far above the table on a phone: bring it into view
      const panel = el.querySelector("#ckplot").closest(".panel"), r = panel.getBoundingClientRect();
      if (r.top < 0 || r.top > window.innerHeight * 0.6) panel.scrollIntoView({ block: "start", behavior: "smooth" });
    });
    await drawOlmo();
    await drawCk();
    await geo(el.querySelector("#finalplot"), final);

    // Qwen3.5 sizes
    const q = qwen.metrics.filter((m) => m.model.startsWith("Qwen3.5")).sort((a, b) => a.params_b - b.params_b);
    const sh = (m) => qwen.shuffled.find((r) => r.model === m.model) || {};
    const pv = (v) => (v === undefined || v === null ? "–" : S.fmt(v, 3) + (v <= 0.001 ? " (the floor with 999 shuffles)" : ""));
    const sizePlot = async (node, key, nullKey, nullLabel, pKey, title, range) => {
      const xs = q.map((m) => m.params_b);
      await S.plot(node, [
        { type: "scatter", mode: "lines+markers", name: nullLabel, x: xs, y: q.map((m) => sh(m)[nullKey] ?? null), line: { color: T.CONTEXT_DARK, width: 1.5, dash: "dash" }, marker: { size: 5, color: T.CONTEXT_DARK },
          hovertext: q.map((m) => `${m.model}<br>${nullLabel}: ${S.fmt(sh(m)[nullKey], 3)}`), hoverinfo: "text" },
        { type: "scatter", mode: "lines+markers", name: "Real labels", x: xs, y: q.map((m) => m[key]), line: { color: T.ACCENT, width: 2 }, marker: { size: 9, color: T.ACCENT },
          hovertext: q.map((m) => `${m.model}: ${S.fmt(m[key], 3)}<br>${nullLabel}: ${S.fmt(sh(m)[nullKey], 3)}<br>Permutation p: ${pv(sh(m)[pKey])}`), hoverinfo: "text" },
      ], { title: { text: title, x: 0.01, font: { size: 13 } }, margin: { t: 34 }, showlegend: false,
        xaxis: T.axis({ type: "log", title: { text: "Parameters (billions)" }, tickvals: xs, ticktext: xs.map(String) }), yaxis: T.valueAxis({ range }) });
    };
    await sizePlot(el.querySelector("#qrho"), "cv_rho", "null_cv_rho_max", "Best of 999 shuffled fits", "cv_rho_p", "Cross-validated ladder rho", [0, 1]);
    await sizePlot(el.querySelector("#qauc"), "mean_external_auroc", "null_mean_auroc_p95", "95th percentile of 999 shuffled fits", "mean_auroc_p", "Mean external AUROC", [0.5, 1]);
    const th = el.querySelector("#thumbs");
    const names = Object.keys(qwen.thumbs).filter((n) => n.startsWith("Qwen3.5")).sort((a, b) => parseFloat(a.split(" ")[1]) - parseFloat(b.split(" ")[1]));
    th.innerHTML = names.map((n, i) => `<div><h4>${S.esc(n)}</h4><div id="th${i}" style="height:150px"></div></div>`).join("");
    for (let i = 0; i < names.length; i++) {
      const c = qwen.thumbs[names[i]];
      await S.plot(el.querySelector(`#th${i}`), [
        { type: "scatter", mode: "lines", x: c.curve.map((p) => p[0]), y: c.curve.map((p) => p[1]), line: { color: T.INK, width: 1.4 }, hoverinfo: "skip" },
        { type: "scatter", mode: "markers", x: c.centroids.map((p) => p[0]), y: c.centroids.map((p) => p[1]), marker: { size: 8, color: T.LEVELS, line: { color: "#fff", width: 1 } }, hovertext: T.LEVEL_NAMES, hoverinfo: "text" },
      ], { margin: { l: 14, r: 14, t: 12, b: 8 }, xaxis: T.axis({ showticklabels: false, showline: false }), yaxis: T.axis({ showticklabels: false }),
        annotations: [0, 6].map((k) => ({ x: c.centroids[k][0], y: c.centroids[k][1], text: T.LEVEL_SHORT[k], showarrow: false, yshift: 10, xshift: k === 0 ? 12 : -10, font: { size: 10, color: T.INK_2 } })) }, { staticPlot: false });
    }
  },
};
