// 9. Robustness and method: rubric variants, writer and labeler grid, method ablations, sweeps, prefix context.
STAKES.views.robustness = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    const [R, P] = await S.loadAll(["robustness", "prefix_context"]);
    if (stale()) return;
    const models = S.meta.main;
    const state = {
      tab: params.tab || "rubric",
      model: params.model && models.includes(params.model) ? params.model : "Gemma",
      metric: params.metric || "ext_auroc",
    };
    const TABS = [["rubric", "Rubric variants"], ["grid", "Writer and labeler"], ["methods", "Method choices"], ["layers", "Layer"], ["positions", "Token position"], ["prefix", "Prefix context"]];
    const METRIC = { ext_auroc: "Mean external AUROC", ladder_rho: "Ladder rho" };
    el.innerHTML = `
      <div class="view-head"><div><h2>Robustness and method</h2>
        <p class="lede">How much the results move when we change the labels, the helper models, the fitting method, where in the model we read, or what text comes before the prompt.</p></div>
        <div class="controls" id="ctl"></div></div>
      <div class="tabs" id="tabs">${TABS.map(([k, n]) => `<button data-k="${k}" class="${k === state.tab ? "on" : ""}">${n}</button>`).join("")}</div>
      <div id="body"></div>`;
    el.querySelector("#tabs").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      state.tab = b.dataset.k; S.setParams({ tab: state.tab });
      el.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
      draw();
    });
    const ctl = el.querySelector("#ctl");
    ctl.appendChild(S.select("Picked model", models.map((m) => ({ value: m, label: S.full(m) })), state.model, (v) => { state.model = v; S.setParams({ model: v }); draw(); }));
    ctl.appendChild(S.segmented(Object.entries(METRIC).map(([k, v]) => ({ value: k, label: v })), state.metric, (v) => { state.metric = v; S.setParams({ metric: v }); draw(); }));
    const body = el.querySelector("#body");
    const mlabel = () => (state.metric === "ext_auroc" ? S.term("AUROC", "Mean external AUROC") : S.term("ladder rho", "Ladder rho"));

    // rows = categories, one dot per model, picked model in accent, a reference line
    async function dotRows(node, cats, valueOf, ref, catLabel = (c) => c, height) {
      const traces = [];
      for (const m of models.filter((x) => x !== state.model).concat([state.model])) {
        const focus = m === state.model;
        const xs = cats.map((c) => valueOf(c, m));
        traces.push({ type: "scatter", mode: "markers", y: cats.map(catLabel), x: xs, marker: { size: focus ? 12 : 7, color: focus ? T.ACCENT : T.CONTEXT, line: { color: "#fff", width: 1 } },
          hovertext: cats.map((c, k) => `${S.full(m)}, ${catLabel(c)}: ${S.fmt(xs[k], 3)}`), hoverinfo: "text" });
      }
      node.style.height = (height || Math.max(360, cats.length * 24 + 70)) + "px";
      await S.plot(node, traces, { margin: { l: 200, r: 14, t: 6, b: 44 }, xaxis: T.valueAxis({ title: { text: METRIC[state.metric] }, showgrid: true }), yaxis: T.axis({ autorange: "reversed", showline: false, tickfont: { size: 11 } }),
        shapes: ref === null || ref === undefined ? [] : [{ type: "line", xref: "x", yref: "paper", x0: ref, x1: ref, y0: 0, y1: 1, line: { color: T.CONTEXT_DARK, dash: "dash", width: 1.2 } }] });
    }

    async function rubric() {
      const cells = [...new Set(R.rubric.map((r) => r.cell))];
      const name = (c) => (c === "original" ? "Original labels" : c.replace(/^R(\d)$/, "Rubric $1, consensus").replace(/^R(\d):(.*)$/, (_, n, l) => `Rubric ${n}, ${l.replace(/-/g, " ")}`).replace("Rubric 0", "Rubric 0 (same wording)"));
      const val = (c, m) => (R.rubric.find((r) => r.cell === c && r.model === m) || {})[state.metric] ?? null;
      body.innerHTML = `<div class="split"><div class="panel"><div class="sub">${mlabel()} when the prompts are relabelled with other rubrics and labelers. Dashed line: ${S.esc(S.full(state.model))} with the original labels.</div><div id="rb"></div></div>
        <div class="panel"><h3>What a cell is</h3><p class="note">Each rubric rewrites the seven-level instructions. "Consensus" is the median of three labelers; the other rows use one labeler. The probe is refit on each set of labels and tested on the same held-out sets.</p></div></div>`;
      await dotRows(body.querySelector("#rb"), cells, val, val("original", state.model), name);
    }
    async function grid() {
      const gens = [...new Set(R.generator.map((r) => r.generator))];
      const judges = [...new Set(R.generator.map((r) => r.judge))];
      const val = (g, j) => { const r = R.generator.find((x) => x.generator === g && x.judge === j && x.model === state.model); return r ? r[state.metric] : null; };
      const z = judges.map((j) => gens.map((g) => val(g, j)));
      body.innerHTML = `<div class="panel"><div class="sub">${mlabel()} for ${S.esc(S.full(state.model))}, by the model that wrote the prompts (columns) and the model that labelled them (rows). Empty cells were not run.</div><div id="gr" style="height:${Math.max(420, judges.length * 26 + 160)}px"></div></div>
        <div class="panel"><h3>Labeler only</h3><div class="sub">Prompts written by Claude Opus 5.5, labels from each labeler</div><div id="jd"></div></div>`;
      const vals = z.flat().filter((v) => v !== null);
      await S.plot(body.querySelector("#gr"), [{ type: "heatmap", x: gens, y: judges, z, colorscale: [[0, "#F2F1EC"], [1, T.ACCENT]], zmin: Math.min(...vals), zmax: Math.max(...vals),
        hovertemplate: "Writer %{x}<br>Labeler %{y}<br>%{z:.3f}<extra></extra>", xgap: 2, ygap: 2, colorbar: { thickness: 10, outlinewidth: 0, tickfont: { size: 10, color: T.INK_3 } } }],
        { margin: { l: 220, r: 20, t: 6, b: 150 }, xaxis: T.axis({ tickangle: -40, showline: false, title: { text: "Writer" } }), yaxis: T.axis({ showline: false, autorange: "reversed", title: { text: "Labeler" } }) });
      const js = [...new Set(R.judge.map((r) => r.judge))];
      await dotRows(body.querySelector("#jd"), js, (j, m) => (R.judge.find((r) => r.judge === j && r.model === m) || {})[state.metric] ?? null, null, (j) => j.replace(/^agent-agy-/, ""));
    }
    async function methods() {
      const ms = [...new Set(R.methods.map((r) => r.method))];
      const NAME = { paper: "Paper method", "arc-length": "Arc length instead of the probe", "confounds-erased": "Surface features erased", linear: "Linear instead of ordinal", lda: "Linear discriminant", "ordinal-bcpc": "Ordinal on curve coordinates", nested: "Nested levels", unweighted: "No sample weights", shuffled: "Shuffled labels", registers: "Hold out registers", domains: "Hold out domains", "no-deflation": "No deflation", "labels-binary": "2 levels", "labels-3": "3 levels", "labels-4": "4 levels", "labels-5": "5 levels" };
      const name = (m) => NAME[m] || m.replace("leave-out-", "Leave out ").replace("pca-", "PCA to ").replace("curve-", "Curve, ").replace("deflation-", "Deflation ").replace(/_/g, " ");
      const order = ["paper", ...ms.filter((m) => m !== "paper")];
      const val = (c, m) => (R.methods.find((r) => r.method === c && r.model === m) || {})[state.metric] ?? null;
      body.innerHTML = `<div class="panel"><div class="sub">${mlabel()} for each fitting choice. Dashed line: the paper's method for ${S.esc(S.full(state.model))}.</div><div id="mt"></div></div>`;
      await dotRows(body.querySelector("#mt"), order, val, val("paper", state.model), name);
    }
    async function sweep(kind) {
      const rows = R.sweeps.filter((r) => r.kind === kind);
      const summary = kind === "layers" ? R.layer_summary : R.position_summary;
      const traces = [];
      const site = (l) => { const m = /^[A-Za-z](\d+)$/.exec(l); return m ? Number(m[1]) : null; };
      if (kind === "layers") {
        for (const m of models.filter((x) => x !== state.model).concat([state.model])) {
          const focus = m === state.model;
          const r = rows.filter((x) => x.model === m && site(x.layer) !== null);
          if (!r.length) continue;
          const n = Math.max(...r.map((x) => site(x.layer))) + 1;
          const pts = r.map((x) => ({ x: site(x.layer) / Math.max(1, n - 1), y: x[state.metric], lab: x.layer })).sort((p, q) => p.x - q.x);
          traces.push({ type: "scatter", mode: focus ? "lines+markers" : "lines", x: pts.map((p) => p.x), y: pts.map((p) => p.y), line: { color: focus ? T.ACCENT : T.CONTEXT, width: focus ? 2.5 : 1 }, marker: { size: 5, color: T.ACCENT },
            hovertext: pts.map((p) => `${S.full(m)}, layer ${p.lab}: ${S.fmt(p.y, 3)}`), hoverinfo: "text" });
        }
      } else {
        const r = rows.filter((x) => x.model === state.model);
        const order = (p) => (p === "last" ? 0 : p.startsWith("end-") ? Number(p.slice(4)) : p === "mean" ? 100 : 101);
        const cats = [...new Set(r.map((x) => x.position))].sort((p, q) => order(p) - order(q));
        const depths = [...new Set(r.map((x) => x.layer))].sort();
        for (const d of depths.filter((x) => x !== "0.7").concat(depths.includes("0.7") ? ["0.7"] : [])) {
          const focus = d === "0.7";
          const ys = cats.map((c) => (r.find((x) => x.layer === d && x.position === c) || {})[state.metric] ?? null);
          traces.push({ type: "scatter", mode: "lines+markers", x: cats.map((c) => (c === "last" ? "last token" : c.replace("end-", "last − "))), y: ys, line: { color: focus ? T.ACCENT : T.CONTEXT, width: focus ? 2.5 : 1 }, marker: { size: focus ? 7 : 5, color: focus ? T.ACCENT : T.CONTEXT },
            hovertext: cats.map((c, k) => `Depth ${d}, ${c}: ${S.fmt(ys[k], 3)}`), hoverinfo: "text" });
        }
      }
      const s = summary.find((x) => x.model === state.model);
      const shapes = kind === "layers" && s ? [{ type: "line", xref: "x", yref: "paper", x0: s.read_x, x1: s.read_x, y0: 0, y1: 1, line: { color: T.INK_3, dash: "dot", width: 1.2 } }] : [];
      body.innerHTML = `<div class="split"><div class="panel"><div class="sub">${mlabel()} ${kind === "layers" ? "against relative depth, all models; the dotted line marks the layer the paper reads" : `at each token position for ${S.esc(S.full(state.model))}. Blue: depth 0.7, the paper's choice; grey: depths 0.4, 0.6 and 0.8`}.</div><div id="sw" style="height:440px"></div></div>
        <div class="panel"><h3>${S.esc(S.full(state.model))}</h3><div id="sws"></div></div></div>`;
      await S.plot(body.querySelector("#sw"), traces, { xaxis: T.axis(kind === "layers" ? { title: { text: "Relative depth (0 = first layer, 1 = last)" }, range: [0, 1] } : { title: { text: "Token position read" }, type: "category", tickangle: -30 }), yaxis: T.valueAxis({ title: { text: METRIC[state.metric] } }), shapes });
      const items = !s ? [] : kind === "layers" ? [["Layer read in the paper", s.read], ["Relative depth", S.fmt(s.read_x)], ["Ladder rho there", S.fmt(s.rho_read, 3)], ["Best ladder rho", `${S.fmt(s.rho_best, 3)} at depth ${S.fmt(s.rho_best_x)}`], ["AUROC there", S.fmt(s.auc_read, 3)], ["Best AUROC", `${S.fmt(s.auc_best, 3)} at depth ${S.fmt(s.auc_best_x)}`]]
        : [["Last token", S.esc(s.last_label)], ["Positions tried", s.n_positions], ["Ladder rho at last token", S.fmt(s.rho_last, 3)], ["Best ladder rho", `${S.fmt(s.rho_best_val, 3)} at ${S.esc(s.rho_best)}`], ["AUROC at last token", S.fmt(s.auc_last, 3)], ["Best AUROC", `${S.fmt(s.auc_best_val, 3)} at ${S.esc(s.auc_best)}`]];
      body.querySelector("#sws").innerHTML = S.table([{ label: "Measure", render: (r) => r[0] }, { label: "Value", num: true, render: (r) => r[1] }], items);
    }
    async function prefix() {
      const bins = [...new Set(P.metrics.map((r) => r.bin))].sort((a, b) => a - b);
      const PROBE = { original: ["Paper probe", T.ACCENT, "solid"], pooled: [S.term("pooled probe", "Pooled probe"), T.SERIES[1], "dash"] };
      const traces = [];
      for (const m of models.filter((x) => x !== state.model).concat([state.model])) {
        const focus = m === state.model;
        for (const probe of Object.keys(PROBE)) {
          const r = P.metrics.filter((x) => x.model === m && x.probe === probe).sort((a, b) => a.bin - b.bin);
          if (!r.length || (!focus && probe !== "original")) continue;
          traces.push({ type: "scatter", mode: focus ? "lines+markers" : "lines", x: r.map((x) => String(x.bin)), y: r.map((x) => x[state.metric]),
            line: { color: focus ? PROBE[probe][1] : T.CONTEXT, width: focus ? 2.5 : 1, dash: focus ? PROBE[probe][2] : "solid" }, marker: { size: 7, color: PROBE[probe][1] },
            hovertext: r.map((x) => `${S.full(m)}, ${probe === "original" ? "paper" : "pooled"} probe, ${x.bin} tokens: ${S.fmt(x[state.metric], 3)}`), hoverinfo: "text" });
        }
      }
      const geoN = (P.geometry.find((r) => r.model === state.model) || {}).n_training ?? "";
      body.innerHTML = `<div class="split"><div class="panel"><div class="sub">${mlabel()} when the prompt follows an unrelated WildChat excerpt, against the ${S.term("prefix length")}. Grey: the paper probe of every other model.</div>
        <div id="pm" style="height:420px"></div><div class="legend-inline"><span><i style="background:${T.ACCENT}"></i>Paper probe</span><span><i style="height:0;border-top:2px dashed ${T.SERIES[1]}"></i>Pooled probe</span></div></div>
        <div class="panel"><h3>${S.esc(S.full(state.model))}: shape of the curve</h3><div class="sub">Each bin's level centres aligned to bin 0 on the ${geoN} prompts every bin holds (${S.term("Procrustes alignment")}).</div><div id="pg"></div></div></div>
        <div class="panel"><h3>Transfer to multi-turn and agent data</h3><div class="sub">${S.term("AUROC")} of the paper probe and the pooled probe for ${S.esc(S.full(state.model))}. The difference has a 95% interval.</div><div id="pt"></div></div>`;
      await S.plot(body.querySelector("#pm"), traces, { xaxis: T.axis({ title: { text: "Prefix length (tokens)" }, type: "category" }), yaxis: T.valueAxis({ title: { text: METRIC[state.metric] } }) });
      const geo = P.geometry.filter((r) => r.model === state.model).sort((a, b) => a.bin - b.bin);
      body.querySelector("#pg").innerHTML = geo.length ? S.table([{ label: "Prefix tokens", num: true, render: (r) => r.bin },
        { label: "Rotation (deg)", num: true, render: (r) => S.fmt(r.rotation_deg, 1) }, { label: "Scale", num: true, render: (r) => S.fmt(r.scale, 2) }, { label: "Residual", num: true, render: (r) => S.fmt(r.residual, 3) }], geo)
        : `<p class="note">No geometry rows for ${S.esc(S.full(state.model))}.</p>`;
      const tr = P.transfer.filter((r) => r.model === state.model);
      const sets = [...new Set(tr.map((r) => r.label))];
      const at = (l, probe) => tr.find((r) => r.label === l && r.probe === probe) || {};
      body.querySelector("#pt").innerHTML = `<div class="scrollwrap">${S.table([{ label: "Data", render: (l) => S.esc(l) }, { label: "Paper probe", num: true, render: (l) => S.fmt(at(l, "original").auroc, 3) },
        { label: "Pooled probe", num: true, render: (l) => S.fmt(at(l, "pooled").auroc, 3) },
        { label: "Pooled minus paper", num: true, render: (l) => { const d = at(l, "pooled - original"); return `${S.fmt(d.auroc, 3)} <span class="muted">[${S.fmt(d.ci_low, 3)}, ${S.fmt(d.ci_high, 3)}]</span>`; } }], sets)}</div>`;
    }
    async function draw() {
      if (state.tab === "rubric") await rubric();
      else if (state.tab === "prefix") await prefix();
      else if (state.tab === "grid") await grid();
      else if (state.tab === "methods") await methods();
      else await sweep(state.tab);
    }
    await draw();
  },
};
