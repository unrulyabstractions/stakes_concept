// 2. Geometry: prompts on the curve coordinates, the seven level centres and the fitted curve.
STAKES.views.geometry = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    const models = S.meta.models;
    const state = {
      model: params.model && models.some((m) => m.key === params.model) ? params.model : "Gemma",
      axes: params.axes || "12",
      mode: params.mode || "one",
    };
    el.innerHTML = `
      <div class="view-head"><div>
        <h2>Stakes lie along a curve</h2>
        <p class="lede" id="lede"></p>
      </div><div class="controls" id="ctl"></div></div>
      <div id="body"></div>`;
    const ctl = el.querySelector("#ctl");
    const body = el.querySelector("#body");
    const [shape, qwen] = await S.loadAll(["shape", "qwen"]);

    const drawControls = () => {
      ctl.innerHTML = "";
      ctl.appendChild(S.segmented([{ value: "one", label: "One model" }, { value: "compare", label: "Compare models" }, { value: "aligned", label: "Aligned shapes" }],
        state.mode, (v) => { state.mode = v; S.setParams({ mode: v }); drawControls(); draw(); }));
      if (state.mode !== "compare") {
        const pool = state.mode === "aligned" ? models.filter((m) => m.group === "main") : models;
        if (!pool.some((m) => m.key === state.model)) state.model = "Gemma";
        ctl.appendChild(S.select("Model", pool.map((m) => ({ value: m.key, label: m.full })), state.model,
          (v) => { state.model = v; S.setParams({ model: v }); draw(); }));
      }
      if (state.mode !== "aligned") {
        ctl.appendChild(S.select("Axes", [{ value: "12", label: "Coordinates 1 and 2" }, { value: "13", label: "Coordinates 1 and 3" }, { value: "23", label: "Coordinates 2 and 3" }],
          state.axes, (v) => { state.axes = v; S.setParams({ axes: v }); draw(); }));
      }
    };

    const ax = () => [Number(state.axes[0]) - 1, Number(state.axes[1]) - 1];

    // curve and centres; gl=true when drawn over a WebGL point cloud, which hides SVG traces
    const centroidTraces = (g, [a, b], small = false, gl = false) => [{
      type: gl ? "scattergl" : "scatter", mode: "lines", x: g.curve.map((p) => p[a]), y: g.curve.map((p) => p[b]),
      line: { color: T.INK, width: small ? 1.4 : 2.5 }, hoverinfo: "skip", showlegend: false,
    }, {
      type: gl ? "scattergl" : "scatter", mode: "markers",
      x: g.centroids.map((p) => p[a]), y: g.centroids.map((p) => p[b]),
      marker: { size: small ? 10 : 18, color: T.LEVELS, line: { color: "#fff", width: 2 } },
      hovertext: T.LEVEL_NAMES.map((n) => `Level centre: ${n}`), hoverinfo: "text", showlegend: false,
    }];
    const labels = (g, [a, b]) => S.levelLabels(g.centroids.map((p) => p[a]), g.centroids.map((p) => p[b]));

    async function drawOne() {
      body.innerHTML = `<div class="split"><div class="panel"><div id="scatter" style="height:620px"></div>
        <div class="legend-inline">${T.LEVEL_NAMES.map((n, k) => `<span><i class="dot" style="background:${T.LEVELS[k]}"></i>${n}</span>`).join("")}<span><i style="background:${T.INK}"></i>Fitted curve</span></div></div>
        <div class="stack"><div class="panel"><h3>Where each level sits</h3><div class="sub">Median ${S.term("arc length")} of each level's prompts</div><div id="arcbar" style="height:220px"></div></div>
        <div class="panel"><h3>Shape of the curve</h3><div id="shape"></div></div></div></div>`;
      const [g, prompts, tasks] = await S.loadAll([`geometry/${S.fileKey(state.model)}`, "prompts", "tasks"]);
      if (stale()) return;
      const [a, b] = ax();
      const traces = [];
      for (let k = 0; k < 7; k++) {
        const idx = [];
        for (let i = 0; i < prompts.level.length; i++) if (prompts.level[i] === k) idx.push(i);
        traces.push({
          type: "scattergl", mode: "markers", name: T.LEVEL_NAMES[k],
          x: idx.map((i) => g.x[a][i]), y: idx.map((i) => g.x[b][i]), customdata: idx,
          marker: { size: 4, color: T.LEVELS[k], opacity: 0.45 },
          hovertext: idx.map((i) => `<b>${S.esc(T.LEVEL_NAMES[k])}</b> · ${S.esc(prompts.registers[prompts.register[i]])}<br>${S.wrap(S.esc(S.cut(prompts.text[i], 220)), 70)}<br><span style="color:${T.INK_3}">Task: ${S.esc(tasks.task[prompts.task[i]])}</span>`),
          hoverinfo: "text",
        });
      }
      traces.push(...centroidTraces(g, [a, b], false, true));
      const node = body.querySelector("#scatter");
      await S.plot(node, traces, {
        title: { text: `${S.full(state.model)}: ${prompts.level.length.toLocaleString()} prompts`, x: 0.01, font: { size: 13 } },
        xaxis: T.axis({ title: { text: `Curve coordinate ${a + 1}` } }),
        yaxis: T.valueAxis({ title: { text: `Curve coordinate ${b + 1}` } }),

        annotations: labels(g, [a, b]),
        margin: { l: 60, r: 10, t: 36, b: 48 },
      });
      node.on("plotly_click", (ev) => {
        const p = ev.points[0];
        if (p.customdata === undefined) return;
        S.go("prompts", { task: prompts.task[p.customdata], model: state.model });
      });
      await S.plot(body.querySelector("#arcbar"), [{
        type: "bar", orientation: "h", y: T.LEVEL_SHORT, x: g.level_arc, marker: { color: T.LEVELS },
        hovertext: T.LEVEL_NAMES.map((n, k) => `${n}: ${S.fmt(g.level_arc[k], 1)}`), hoverinfo: "text",
      }], {
        margin: { l: 36, r: 10, t: 6, b: 34 }, yaxis: T.axis({ autorange: "reversed", showline: false }),
        xaxis: T.valueAxis({ title: { text: "Arc length" } }),
      });
      drawShape(body.querySelector("#shape"));
    }

    function drawShape(node) {
      const row = shape.table.find((r) => r.model === state.model);
      const q = qwen.metrics.find((r) => r.model === S.meta.models.find((m) => m.key === state.model).slug);
      const items = row ? [
        ["Levels in order along the curve", row.in_order_either_direction ? "Yes" : "No"],
        [S.term("Guttman R squared"), S.fmt(row.guttman_r2)],
        [S.term("turning angle", "Turning angle"), `${S.fmt(row.turning_deg, 0)}°`],
        [S.term("bend", "Bend"), S.fmt(row.bend)],
        ["Length over straight distance", S.fmt(row.len_over_chord)],
      ] : q ? [
        ["Levels in order along the curve", q.levels_in_order ? "Yes" : "No"],
        [S.term("Guttman R squared"), S.fmt(q.guttman_r2)],
        [S.term("turning angle", "Turning angle"), `${S.fmt(q.turning_deg, 0)}°`],
        [S.term("bend", "Bend"), S.fmt(q.bend)],
      ] : [];
      const order = row ? row.arc_order.split(" ").map((k) => T.LEVEL_KEYS.indexOf(k)) : null;
      node.innerHTML = (order ? `<div class="sub">Order of the level centres along the curve</div><div style="display:flex;gap:3px;margin-bottom:10px">${order.map((k) => S.levelChip(k)).join("")}</div>` : "") +
        S.table([{ label: "Measure", key: "0", render: (r) => r[0] }, { label: "Value", num: true, render: (r) => r[1] }], items);
    }

    async function drawCompare() {
      const main = models.filter((m) => m.group === "main");
      body.innerHTML = `<div class="panel"><div class="sub">Level centres and fitted curve for each model. Prompts are hidden. Click a model to see its prompts.</div>
        <div class="grid3">${main.map((m) => `<div><h4><a href="#geometry?model=${encodeURIComponent(m.key)}&mode=one">${S.esc(m.full)}</a></h4><div id="cmp-${S.fileKey(m.key)}" style="height:250px"></div></div>`).join("")}</div></div>`;
      const gs = await S.loadAll(main.map((m) => `geometry/${S.fileKey(m.key)}`));
      if (stale()) return;
      const [a, b] = ax();
      for (let i = 0; i < main.length; i++) {
        await S.plot(body.querySelector(`#cmp-${S.fileKey(main[i].key)}`), centroidTraces(gs[i], [a, b]), {
          annotations: labels(gs[i], [a, b]),
          margin: { l: 40, r: 8, t: 8, b: 32 },
          xaxis: T.axis({ title: { text: `Coordinate ${a + 1}` } }), yaxis: T.valueAxis({ title: { text: `Coordinate ${b + 1}` } }),
        }, { displayModeBar: false });
      }
    }

    async function drawAligned() {
      const main = models.filter((m) => m.group === "main");
      body.innerHTML = `<div class="split"><div class="panel"><div class="sub">Each model's seven level centres after ${S.term("Procrustes alignment")} to the shared mean shape (black dashed).
        Shown in the plane of the mean shape's two main axes.</div><div id="al" style="height:600px"></div></div>
        <div class="panel"><h3>Fit to the mean shape</h3><div class="sub">Procrustes distance of each model's aligned centres from the shared mean shape. Lower is closer.</div><div id="gpa"></div></div></div>`;
      const traces = [];
      for (const m of main) {
        const p = shape.aligned[m.key];
        if (!p) continue;
        const focus = m.key === state.model;
        traces.push({
          type: "scatter", mode: "lines+markers", x: p.map((q) => q[0]), y: p.map((q) => q[1]),
          line: { color: focus ? T.ACCENT : T.CONTEXT, width: focus ? 2.5 : 1 },
          marker: { size: focus ? 12 : 7, color: focus ? T.LEVELS : T.CONTEXT, line: { color: "#fff", width: 1.5 } },
          hovertext: T.LEVEL_NAMES.map((n) => `${m.full}: ${n}`), hoverinfo: "text",
        });
      }
      traces.sort((x, y) => (x.line.color === T.ACCENT) - (y.line.color === T.ACCENT));
      traces.push({
        type: "scatter", mode: "lines", x: shape.mean.map((q) => q[0]), y: shape.mean.map((q) => q[1]),
        line: { color: T.INK, width: 1.5, dash: "dash" }, hovertext: T.LEVEL_NAMES.map((n) => `Mean shape: ${n}`), hoverinfo: "text",
      });
      await S.plot(body.querySelector("#al"), traces, {
        annotations: S.levelLabels(shape.mean.map((q) => q[0]), shape.mean.map((q) => q[1])).map((a) => Object.assign(a, { yshift: -16 })),
        xaxis: T.axis({ title: { text: "Mean shape axis 1" }, zeroline: false }),
        yaxis: T.valueAxis({ title: { text: "Mean shape axis 2" }, scaleanchor: "x" }),
      });
      const rows = shape.gpa.map((r) => Object.assign({}, r, { _class: r.model === state.model ? "focus" : "" }))
        .sort((x, y) => x.rho_to_gpa_mean - y.rho_to_gpa_mean);
      body.querySelector("#gpa").innerHTML = S.table([
        { label: "Model", render: (r) => S.esc(S.full(r.model)) },
        { label: "Distance", num: true, render: (r) => S.fmt(r.rho_to_gpa_mean, 3) },
        { label: "Permutation p", num: true, render: (r) => (r.loo_p_perm < 0.001 ? "< 0.001" : S.fmt(r.loo_p_perm, 3)) },
      ], rows) + `<p class="note" style="margin-top:8px">The permutation p asks how often shuffled level labels give a shape this close.</p>`;
    }

    const LEDE = {
      one: `Each dot is one prompt, placed by its first ${S.term("BCPC", "curve coordinates")} and coloured by its stakes level.
        Large ringed dots are the seven ${S.term("centroid", "level centres")}; the line is the ${S.term("principal curve", "fitted curve")} through them.
        Click a prompt to open it in the prompt browser.`,
      compare: `The seven ${S.term("centroid", "level centres")} and the ${S.term("principal curve", "fitted curve")} of each of the nine models, on the same two curve coordinates.`,
      aligned: `The nine models' level centres, laid on top of each other after ${S.term("Procrustes alignment")}. The shapes nearly coincide.`,
    };
    const draw = () => {
      el.querySelector("#lede").innerHTML = LEDE[state.mode];
      return state.mode === "compare" ? drawCompare() : state.mode === "aligned" ? drawAligned() : drawOne();
    };
    drawControls();
    await draw();
  },
};
