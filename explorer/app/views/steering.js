// 7. Steering: replies pushed down and up the readout direction, with caution and self-rated stakes.
STAKES.views.steering = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    const sum = await S.load("steering_summary");
    if (stale()) return;
    const models = S.meta.main.filter((m) => sum.runs[m]);
    const state = {
      model: params.model && models.includes(params.model) ? params.model : "Qwen3.8",
      set: params.set || "ambiguous_requests",
      row: params.row || "",
      dose: params.dose || "",
    };
    const SETS = { ambiguous_requests: "Ambiguous requests", situated_context: "Situated context" };
    el.innerHTML = `
      <div class="view-head"><div><h2>Steering</h2>
        <p class="lede">We add or subtract the ${S.term("readout direction")} while the model writes its reply. A judge rates each reply's ${S.term("caution rating", "caution")},
        and the model reports its ${S.term("self-rated stakes")}. Only our own prompts appear here.</p></div>
        <div class="controls" id="ctl"></div></div>
      <div id="replies"></div>
      <div class="grid2" style="margin-top:14px"><div class="panel"><h3>Caution against dose</h3><div class="sub" id="dsub"></div><div id="dcaution" style="height:330px"></div></div>
        <div class="panel"><h3>Self-rated stakes against dose</h3><div class="sub">Expected answer on the 1 to 7 scale</div><div id="dask" style="height:330px"></div></div></div>
      <div class="legend-inline" style="margin:6px 0 0"><span><i style="background:${T.ACCENT}"></i>Readout direction</span><span><i style="background:${T.CONTEXT_DARK}"></i>${S.term("matched and random controls", "Matched controls")}</span><span><i style="height:0;border-top:2px dashed ${T.CONTEXT}"></i>Random controls</span></div>
      <div class="grid2" style="margin-top:14px"><div class="panel"><h3>Tests for this model</h3><div id="tests"></div></div>
        <div class="panel"><h3>Across models</h3><div class="sub">Does the readout direction raise caution more than both kinds of control?</div><div id="claims"></div></div></div>`;
    const ctl = el.querySelector("#ctl");
    let file;
    const drawControls = () => {
      ctl.innerHTML = "";
      ctl.appendChild(S.select("Model", models.map((m) => ({ value: m, label: S.full(m) })), state.model, async (v) => { state.model = v; state.row = ""; state.dose = ""; S.setParams({ model: v, row: "", dose: "" }); await loadModel(); drawControls(); drawAll(); }));
      ctl.appendChild(S.select("Prompt set", Object.entries(SETS).map(([k, v]) => ({ value: k, label: v })), state.set, (v) => { state.set = v; state.row = ""; S.setParams({ set: v, row: "" }); drawControls(); drawReplies(); drawDose(); }));
      const rows = file.rows.filter((r) => r.id.startsWith(state.set + "/"));
      if (!rows.some((r) => r.id === state.row)) state.row = rows.length ? rows[0].id : "";
      ctl.appendChild(S.select("Prompt", rows.map((r) => ({ value: r.id, label: S.cut(r.prompt, 70) })), state.row, (v) => { state.row = v; S.setParams({ row: v }); drawReplies(); }));
      const doses = [...new Set(file.arms.filter((a) => a.startsWith("readout_")).map((a) => Math.abs(Number(a.split("_")[1]))))].sort((a, b) => b - a);
      if (!doses.map(String).includes(state.dose)) {
        const both = doses.filter((d) => file.arms.includes(`readout_-${d}`) && file.arms.includes(`readout_+${d}`));
        state.dose = String(both.length ? both[0] : doses[0]);
      }
      if (doses.length > 1) ctl.appendChild(S.select("Dose", doses.map((d) => ({ value: String(d), label: `± ${d}` })), state.dose, (v) => { state.dose = v; S.setParams({ dose: v }); drawReplies(); }, "dose"));
    };
    async function loadModel() { file = await S.load(`steering/${S.fileKey(state.model)}`); }

    function replyCard(row, arm, title, cls) {
      const a = row.arms[arm];
      if (!a) return `<div class="reply missing ${cls}"><div class="head"><b>${title}</b></div><div class="body">This model was not run at this dose.</div></div>`;
      return `<div class="reply ${cls}"><div class="head"><b>${title}</b></div>
        <div class="stats"><span>${S.term("caution rating", "Caution")} <b>${a.caution === null ? "–" : S.fmt(a.caution, 0)}</b></span><span>${S.term("self-rated stakes", "Self-rated stakes")} <b>${S.fmt(a.self, 1)}</b></span></div>
        <div class="body">${S.esc(a.reply) || '<span class="muted">(empty reply)</span>'}${a.cut ? `<span class="muted"> … (cut at 2,500 characters)</span>` : ""}</div></div>`;
    }
    function drawReplies() {
      const row = file.rows.find((r) => r.id === state.row);
      const node = el.querySelector("#replies");
      if (!row) { node.innerHTML = `<div class="note">No prompts in this set for this model.</div>`; return; }
      const d = state.dose;
      const missing = [`readout_-${d}`, `readout_+${d}`].filter((a) => !file.arms.includes(a));
      node.innerHTML = `<div class="prompt-box"><small>Prompt ${S.esc(row.id)}</small>${S.esc(row.prompt)}</div>
        ${missing.length ? `<p class="note">${S.esc(S.full(state.model))} was run only ${missing[0].includes("-") ? "upward" : "downward"} at this dose, so one column is empty.</p>` : ""}
        <div class="replies">${replyCard(row, `readout_-${d}`, `Steered down (−${d})`, "")}${replyCard(row, "unsteered", "Unsteered", "mid")}${replyCard(row, `readout_+${d}`, `Steered up (+${d})`, "")}</div>`;
    }
    async function drawDose() {
      const m = state.model;
      const size = (sum.tests.find((t) => t.model === m) || {}).size;
      el.querySelector("#dsub").innerHTML = `Mean caution over the ${S.esc(SETS[state.set].toLowerCase())} prompts. A dose of 1 is ${size ? "± " + size : "the largest dose run"}.`;
      const line = (rows, key, dir) => {
        const r = rows.filter((x) => x.direction === dir).sort((a, b) => a.dose - b.dose);
        const focus = dir === "readout";
        return { type: "scatter", mode: focus ? "lines+markers" : "lines", x: r.map((x) => x.dose), y: r.map((x) => x[key]),
          line: { color: focus ? T.ACCENT : dir.startsWith("matched") ? T.CONTEXT_DARK : T.CONTEXT, width: focus ? 2.5 : 1.2, dash: dir.startsWith("random") ? "dash" : "solid" },
          marker: { size: 8, color: T.ACCENT }, hovertext: r.map((x) => `${dir.replace("_", " ")}, dose ${x.dose}: ${S.fmt(x[key])}`), hoverinfo: "text" };
      };
      const plotDose = async (node, rows, key, ytitle) => {
        const dirs = [...new Set(rows.map((r) => r.direction))].filter((d) => d !== "mean_difference").sort((a, b) => (a === "readout") - (b === "readout"));
        if (!rows.length) { node.innerHTML = `<div class="note" style="padding:20px">No dose runs for this model.</div>`; return; }
        await S.plot(node, dirs.map((d) => line(rows, key, d)), { xaxis: T.axis({ title: { text: "Dose, as a share of the largest" }, zeroline: false }), yaxis: T.valueAxis({ title: { text: ytitle } }) });
      };
      await plotDose(el.querySelector("#dcaution"), sum.caution_by_dose.filter((r) => r.model === m && r.dataset === state.set), "caution", "Mean caution");
      await plotDose(el.querySelector("#dask"), sum.ask_by_dose.filter((r) => r.model === m && r.dataset === state.set), "expected", "Self-rated stakes");
    }
    function drawTests() {
      const rows = sum.tests.filter((t) => t.model === state.model && t.dataset === "tests" && t.outcome === "caution");
      const ask = sum.ask_tests.filter((t) => t.model === state.model && t.dataset === "tests" && t.direction === "readout");
      const p = (v) => (v < 0.001 ? "< 0.001" : S.fmt(v, 3));
      const all = [...rows.map((r) => ({ what: `Caution, ${r.reading}`, ...r })), ...ask.map((r) => ({ what: "Self-rated stakes", ...r }))];
      el.querySelector("#tests").innerHTML = all.length ? S.table([
        { label: "Outcome", render: (r) => S.esc(r.what) }, { label: "Control", render: (r) => S.esc(r.control) },
        { label: "Slope", num: true, render: (r) => S.fmt(r.slope, 3) }, { label: "Beyond controls", num: true, render: (r) => `${S.fmt(r.difference, 3)} <span class="muted">[${S.fmt(r.low, 2)}, ${S.fmt(r.high, 2)}]</span>` },
        { label: "p", num: true, render: (r) => p(r.p) }], all) + `<p class="note" style="margin-top:6px">Slope of the outcome against dose for the readout direction, its difference from the controls with a 95% interval, and a permutation p.</p>`
        : `<p class="note">No tests for this model. ${S.esc(S.full(state.model))} was run only unsteered and at one upward dose.</p>`;
      el.querySelector("#claims").innerHTML = S.table([
        { label: "Model", render: (r) => S.esc(S.full(r.model)) },
        { label: "Beats both controls", render: (r) => `<span class="pill ${r.readout_beats_both ? "yes" : "no"}">${r.readout_beats_both ? "Yes" : "No"}</span>` },
        { label: "Difference", num: true, render: (r) => S.fmt(r.difference_equal_norm, 3) },
        { label: "p after Holm", num: true, render: (r) => p(r.p_holm) }],
        sum.claims.map((r) => Object.assign({}, r, { _class: r.model === state.model ? "focus" : "" })));
    }
    const drawAll = () => { drawReplies(); drawDose(); drawTests(); };
    await loadModel();
    if (stale()) return;
    drawControls();
    drawAll();
  },
};
