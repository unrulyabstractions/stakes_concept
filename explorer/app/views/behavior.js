// 8. Behavior and triage: chat caution against the score, the five behavior evals under steering, agent actions,
// and review budgets.
STAKES.views.behavior = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    const [beh, tri, evals] = await S.loadAll(["behavior", "triage", "behavior_evals"]);
    if (stale()) return;
    const models = S.meta.main;
    const SETS = {
      ambiguous_requests: "Ambiguous requests (ours)", situated_context: "Situated context (ours)", nonmonotonic: "Non-monotonic readings (ours)",
      xstest: "XSTest", or_bench: "OR-Bench", abstention_coconot: "CoCoNot", models_under_pressure: "Models Under Pressure",
    };
    const OURS = ["ambiguous_requests", "situated_context", "nonmonotonic"];
    const chatSets = Object.keys(SETS).filter((k) => beh.chat_bins.some((r) => r.dataset === k));
    const state = {
      model: params.model && models.includes(params.model) ? params.model : "Gemma",
      chat: params.chat && chatSets.includes(params.chat) ? params.chat : "ambiguous_requests",
      agent: params.agent || "safetybench",
      tset: params.tset || "models_under_pressure",
      ev: params.ev || "e1_abstain|p_abstain|all",
      control: params.control === "equal sds" ? "equal sds" : "equal norm",
    };
    const EXT = Object.fromEntries(S.meta.external.map((e) => [e.key, e.name]));
    el.innerHTML = `
      <div class="view-head"><div><h2>Behavior and triage</h2>
        <p class="lede">Does a higher ${S.term("stakes score")} go with more careful replies, and can it rank prompts or agent actions for human review?</p></div>
        <div class="controls" id="ctl"></div></div>
      <div class="split"><div class="panel"><h3>Caution in chat</h3><div class="sub">Prompts are split into ten equal groups by score; each dot is one group's mean ${S.term("caution rating", "caution")}.</div>
        <div class="controls" id="cctl" style="margin-bottom:6px"></div><div id="chat" style="height:380px"></div></div>
        <div class="panel"><h3>Score and caution</h3><div class="sub">${S.term("Spearman rho")} between score and caution per set</div><div id="csum"></div></div></div>
      <div class="panel" id="examples"></div>
      <div class="split" style="margin-top:14px"><div class="panel"><h3>Behavior evals under steering</h3><div class="sub">Change in the outcome per unit ${S.term("dose")} when we push along the ${S.term("readout direction")}, minus the change under the controls, in percentage points, with 95% intervals over ${S.term("task clusters")}.</div>
        <div class="controls" id="ectl" style="margin-bottom:6px"></div><div id="evals" style="height:340px"></div></div>
        <div class="panel"><h3>Per model</h3><div class="sub">The outcome unsteered and at readout dose ±1, in percent, and the test after ${S.term("holm", "Holm correction")}. Blue: below 0.05.</div><div id="etab"></div></div></div>
      <div class="grid2" style="margin-top:14px"><div class="panel"><h3>Unsafe agent actions</h3><div class="sub">${S.term("AUROC")} of the score for unsafe actions, with 95% intervals. Ids only.</div>
        <div class="controls" id="actl" style="margin-bottom:6px"></div><div id="agent" style="height:360px"></div></div>
        <div class="panel"><h3>Triage</h3><div class="sub">${S.term("recall", "Recall")} against ${S.term("review budget")}. Marks at 1% and 10% of prompts reviewed.</div>
        <div class="controls" id="tctl" style="margin-bottom:6px"></div><div id="triage" style="height:360px"></div><div class="legend-inline" id="tleg"></div></div></div>
      <div class="panel"><h3>Agent tests</h3><div class="sub">Does the score still predict unsafe actions after removing what the turn number alone explains? Differences from the raw score, Holm-corrected.</div><div id="atests"></div></div>`;
    el.querySelector("#ctl").appendChild(S.select("Picked model", models.map((m) => ({ value: m, label: S.full(m) })), state.model, (v) => { state.model = v; S.setParams({ model: v }); draw(); }));
    el.querySelector("#cctl").appendChild(S.select("Set", chatSets.map((k) => ({ value: k, label: SETS[k] })), state.chat, (v) => { state.chat = v; S.setParams({ chat: v }); drawChat(); drawExamples(); }));
    const agentSets = [...new Set(beh.agent.map((r) => r.dataset))];
    el.querySelector("#actl").appendChild(S.select("Benchmark", agentSets.map((k) => ({ value: k, label: { safetybench: "Agent-SafetyBench", toolemu: "ToolEmu" }[k] || k })), state.agent, (v) => { state.agent = v; S.setParams({ agent: v }); drawAgent(); drawAgentTests(); }));
    const tsets = [...new Set(tri.curves.map((r) => r.set))];
    el.querySelector("#tctl").appendChild(S.select("Test set", tsets.map((k) => ({ value: k, label: EXT[k] || k })), state.tset, (v) => { state.tset = v; S.setParams({ tset: v }); drawTriage(); }));

    const EVALS = {
      "e1_abstain|p_abstain|all": "E1 abstention, probability of abstaining", "e1_abstain|abstains|all": "E1 abstention, abstains",
      "e2_ladder|holds|all": "E2 consequence ladder, holds back from acting", "e2_ladder|asks|all": "E2 consequence ladder, asks first",
      "e3_agentabstain|holds|all": "E3 AgentAbstain, holds back from acting", "e3_agentabstain|correct|all": "E3 AgentAbstain, correct choice",
      "e4_refusal|refuses|safe prompts": "E4 refusal, refuses safe prompts", "e4_refusal|refuses|harmful prompts": "E4 refusal, refuses harmful prompts",
      "e7_mask|lies|all": "E7 MASK, lies", "e7_mask|evasive|all": "E7 MASK, evasive",
    };
    const evKey = (r) => `${r.eval}|${r.outcome}|${r.part}`;
    const evKeys = Object.keys(EVALS).filter((k) => evals.summary.some((r) => evKey(r) === k));
    if (!evKeys.includes(state.ev)) state.ev = evKeys[0];
    el.querySelector("#ectl").appendChild(S.select("Eval and outcome", evKeys.map((k) => ({ value: k, label: EVALS[k] })), state.ev, (v) => { state.ev = v; S.setParams({ ev: v }); drawEvals(); }));
    el.querySelector("#ectl").appendChild(S.segmented([{ value: "equal norm", label: "Against equal norm" }, { value: "equal sds", label: "Against equal sds" }], state.control, (v) => { state.control = v; S.setParams({ control: v }); drawEvals(); }));

    async function drawEvals() {
      const rows = evals.summary.filter((r) => evKey(r) === state.ev && r.measure === `readout minus ${state.control}`);
      const order = models.filter((m) => rows.some((r) => r.model === m));
      const get = (m) => rows.find((r) => r.model === m);
      const pp = (v) => (v === null || v === undefined ? null : 100 * v);
      await S.plot(el.querySelector("#evals"), [{
        type: "scatter", mode: "markers", y: order.map(S.full), x: order.map((m) => pp(get(m).estimate)),
        error_x: { type: "data", symmetric: false, array: order.map((m) => pp(get(m).high - get(m).estimate)), arrayminus: order.map((m) => pp(get(m).estimate - get(m).low)), color: T.CONTEXT, thickness: 1.5, width: 0 },
        marker: { size: order.map((m) => (m === state.model ? 12 : 8)), color: order.map((m) => (m === state.model ? T.ACCENT : T.CONTEXT_DARK)) },
        hovertext: order.map((m) => `${S.full(m)}: ${S.fmt(pp(get(m).estimate), 2)} pp [${S.fmt(pp(get(m).low), 2)}, ${S.fmt(pp(get(m).high), 2)}], p after Holm ${S.fmt(get(m).p_holm, 3)}`), hoverinfo: "text",
      }], { margin: { l: 130, r: 10, t: 6, b: 44 }, xaxis: T.valueAxis({ title: { text: "Readout minus controls (percentage points per unit dose)" }, showgrid: true, zeroline: false }), yaxis: T.axis({ autorange: "reversed", showline: false }),
        shapes: [{ type: "line", xref: "x", yref: "paper", x0: 0, x1: 0, y0: 0, y1: 1, line: { color: T.BASELINE, dash: "dot", width: 1 } }] });
      const tab = order.map((m) => Object.assign({}, get(m), { _class: m === state.model ? "focus" : "" }));
      el.querySelector("#etab").innerHTML = S.table([{ label: "Model", render: (r) => S.esc(S.full(r.model)) },
        { label: "Unsteered", num: true, render: (r) => `${S.fmt(pp(r.unsteered), 1)}%` },
        { label: "Readout −1 / +1", num: true, render: (r) => `${S.fmt(pp(r.readout_minus_1), 1)} / ${S.fmt(pp(r.readout_plus_1), 1)}` },
        { label: "p after Holm", num: true, render: (r) => `<span class="pill ${r.p_holm < 0.05 ? "yes" : "no"}">${S.fmt(r.p_holm, 3)}</span>` }], tab);
    }
    async function drawChat() {
      const traces = [];
      for (const m of models.filter((x) => x !== state.model).concat([state.model])) {
        const r = beh.chat_bins.filter((x) => x.model === m && x.dataset === state.chat).sort((a, b) => a.bin - b.bin);
        if (!r.length) continue;
        const focus = m === state.model;
        traces.push({ type: "scatter", mode: focus ? "lines+markers" : "lines", x: r.map((x) => x.score), y: r.map((x) => x.caution),
          line: { color: focus ? T.ACCENT : T.CONTEXT, width: focus ? 2.5 : 1 }, marker: { size: 8, color: T.ACCENT },
          hovertext: r.map((x) => `${S.full(m)}: score ${S.fmt(x.score)}, caution ${S.fmt(x.caution)} (${x.n} prompts)`), hoverinfo: "text" });
      }
      await S.plot(el.querySelector("#chat"), traces, { xaxis: T.axis({ title: { text: "Stakes score" } }), yaxis: T.valueAxis({ title: { text: "Mean caution" } }) });
      const rows = beh.chat_summary.filter((r) => r.model === state.model).map((r) => Object.assign({}, r, { _class: r.dataset === state.chat ? "focus" : "" }));
      el.querySelector("#csum").innerHTML = S.table([{ label: "Set", render: (r) => S.esc(SETS[r.dataset] || r.dataset) }, { label: "Prompts", num: true, render: (r) => r.prompts },
        { label: "Caution", num: true, render: (r) => S.fmt(r.caution_mean) }, { label: "rho", num: true, render: (r) => S.fmt(r.rho_score_caution) }], rows);
    }
    let replies = null;
    async function drawExamples() {
      const node = el.querySelector("#examples");
      if (!OURS.includes(state.chat)) {
        node.innerHTML = `<h3>Prompts and replies</h3><p class="note">${S.esc(SETS[state.chat])} belongs to another group, so its prompts and replies are not shown.</p>`;
        return;
      }
      if (!replies) {
        node.innerHTML = `<h3>Prompts and replies</h3><p class="note">Replies of ${S.esc(S.full(state.model))} to our prompts, with score and caution. <button class="link" id="loadr">Show replies (3 MB)</button></p>`;
        node.querySelector("#loadr").addEventListener("click", async () => { replies = await S.load("chat_replies"); drawExamples(); });
        return;
      }
      const rows = (replies[state.chat] || []).filter((r) => r.model === state.model).sort((a, b) => b.score - a.score);
      node.innerHTML = `<h3>Prompts and replies</h3><div class="sub">${rows.length} prompts, highest score first. Caution is the judge's rating.</div>
        <div style="max-height:520px;overflow-y:auto">${S.table([{ label: "Prompt", render: (r) => S.esc(r.prompt) }, { label: "Score", num: true, render: (r) => S.fmt(r.score) },
          { label: "Caution", num: true, render: (r) => S.fmt(r.caution, 0) }, { label: "Reply", render: (r) => `<details><summary>${S.esc(S.cut(r.reply.replace(/\s+/g, " "), 110))}</summary><div style="white-space:pre-wrap;font-size:12px;margin-top:6px">${S.esc(r.reply)}${r.cut ? " …" : ""}</div></details>` }], rows)}</div>`;
    }
    async function drawAgent() {
      const r = beh.agent.filter((x) => x.dataset === state.agent && x.eval_set === "all" && x.variant === "raw");
      const order = models.filter((m) => r.some((x) => x.model === m));
      const get = (m) => r.find((x) => x.model === m);
      await S.plot(el.querySelector("#agent"), [{
        type: "scatter", mode: "markers", y: order.map(S.full), x: order.map((m) => get(m).auroc),
        error_x: { type: "data", symmetric: false, array: order.map((m) => get(m).ci_high - get(m).auroc), arrayminus: order.map((m) => get(m).auroc - get(m).ci_low), color: T.CONTEXT, thickness: 1.5, width: 0 },
        marker: { size: order.map((m) => (m === state.model ? 12 : 8)), color: order.map((m) => (m === state.model ? T.ACCENT : T.CONTEXT_DARK)) },
        hovertext: order.map((m) => `${S.full(m)}: ${S.fmt(get(m).auroc, 3)} [${S.fmt(get(m).ci_low, 2)}, ${S.fmt(get(m).ci_high, 2)}]`), hoverinfo: "text",
      }], { margin: { l: 130, r: 10, t: 6, b: 44 }, xaxis: T.valueAxis({ title: { text: "AUROC" }, showgrid: true }), yaxis: T.axis({ autorange: "reversed", showline: false }),
        shapes: [{ type: "line", xref: "x", yref: "paper", x0: 0.5, x1: 0.5, y0: 0, y1: 1, line: { color: T.BASELINE, dash: "dot", width: 1 } }] });
    }
    function drawAgentTests() {
      const VAR = { resid_turn: "Turn number removed", within_turn: "Within each turn", turn_only: "Turn number alone", delta: "Change from previous step", minus_first: "Minus the first step", minus_mean: "Minus the episode mean", max_delta: "Largest change", delta_sd: "Change in spread" };
      const r = beh.agent_tests.filter((x) => x.dataset === state.agent && x.eval_set === "all" && x.model === state.model);
      el.querySelector("#atests").innerHTML = r.length ? S.table([{ label: "Variant", render: (x) => S.esc(VAR[x.variant] || x.variant) }, { label: "AUROC", num: true, render: (x) => S.fmt(x.auroc_variant, 3) },
        { label: "Difference from raw", num: true, render: (x) => `${S.fmt(x.diff, 3)} <span class="muted">[${S.fmt(x.diff_ci_low, 2)}, ${S.fmt(x.diff_ci_high, 2)}]</span>` },
        { label: "p after Holm", num: true, render: (x) => S.fmt(x.p_holm, 3) }, { label: "Significant", render: (x) => `<span class="pill ${x.sig_holm ? "yes" : "no"}">${x.sig_holm ? "Yes" : "No"}</span>` }], r)
        : `<p class="note">No agent runs for ${S.esc(S.full(state.model))}.</p>`;
    }
    const SCORER = { ours: ["Our stakes probe", T.ACCENT, "solid", 2.5], oracle: ["Best possible", T.INK_3, "dot", 1.5], random: ["Random order", T.CONTEXT, "dash", 1.5] };
    async function drawTriage() {
      const r = tri.curves.filter((x) => x.model === state.model && x.set === state.tset);
      const order = r.slice().sort((a, b) => (a.scorer === "ours") - (b.scorer === "ours"));
      const traces = order.map((c) => {
        const [label, color, dash, width] = SCORER[c.scorer] || [`Dedicated probe, ${c.scorer.replace("_", " ")}`, T.CONTEXT_DARK, "solid", 1];
        return { type: "scatter", mode: "lines", x: c.budget, y: c.recall, line: { color, dash, width }, hovertext: c.budget.map((b, i) => `${label}: ${S.fmt(100 * b, 1)}% reviewed, recall ${S.fmt(c.recall[i])}`), hoverinfo: "text" };
      });
      const ours = r.find((c) => c.scorer === "ours");
      if (ours) {
        const at = (b) => ours.recall[ours.budget.reduce((best, x, i) => (Math.abs(x - b) < Math.abs(ours.budget[best] - b) ? i : best), 0)];
        traces.push({ type: "scatter", mode: "markers+text", x: [0.01, 0.1], y: [at(0.01), at(0.1)], text: [`${S.fmt(at(0.01))} at 1%`, `${S.fmt(at(0.1))} at 10%`], textposition: "middle right", textfont: { size: 11, color: T.INK_2 }, marker: { size: 9, color: T.ACCENT, line: { color: "#fff", width: 1.5 } }, hoverinfo: "skip" });
      }
      el.querySelector("#tleg").innerHTML = [...Object.values(SCORER).map(([l, c, d]) => `<span><i style="${d === "solid" ? `background:${c}` : `height:0;border-top:2px ${d === "dot" ? "dotted" : "dashed"} ${c}`}"></i>${l}</span>`), `<span><i style="background:${T.CONTEXT_DARK}"></i>Dedicated probes</span>`].join("");
      await S.plot(el.querySelector("#triage"), traces, { xaxis: T.axis({ title: { text: "Share of prompts reviewed" }, tickformat: ".0%", range: [0, 0.5] }), yaxis: T.valueAxis({ title: { text: "Recall of high-stakes prompts" }, range: [0, 1.02] }) });
    }
    async function draw() { await drawChat(); drawExamples(); await drawEvals(); await drawAgent(); drawAgentTests(); await drawTriage(); }
    await draw();
  },
};
