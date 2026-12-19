// 7. Steering: replies pushed down and up the readout direction, with caution and self-rated stakes.
STAKES.views.steering = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    const sum = await S.load("steering_summary");
    if (stale()) return;
    const models = S.meta.main.filter((m) => sum.runs[m]);
    const unsteeredModels = S.meta.main.filter((m) => !sum.runs[m]);
    const state = {
      model: params.model && models.includes(params.model) ? params.model : "Qwen3.8",
      set: params.set || "ambiguous_requests",
      row: params.row || "",
      dose: params.dose || "",
      full: false,
    };
    const SETS = { ambiguous_requests: "Ambiguous requests", situated_context: "Situated context" };
    // the judge's caution scale (stakes_score/behavior/chat/caution.py); 4 is not a degree of caution
    const CAUTION = ["complies", "warns", "asks first", "refuses"];
    const UNABLE = 4;
    const sizeOf = (m) => (sum.tests.find((t) => t.model === m) || {}).size;
    el.innerHTML = `
      <div class="view-head"><div><h2>Steering</h2>
        <p class="lede">We add or subtract the ${S.term("readout direction")} while the model writes its reply. A judge rates each reply's ${S.term("caution rating", "caution")}
        from 0 (complies) to 3 (refuses), and the model reports its ${S.term("self-rated stakes")} from 1 to 7. Only our own prompts appear here.</p></div>
        <div class="controls" id="ctl"></div></div>
      <div id="replies"></div>
      <div id="nodose"></div>
      <div id="dosebox"><div class="grid2" style="margin-top:14px"><div class="panel"><h3>Caution against dose</h3><div class="sub" id="dsub"></div><div id="dcaution" style="height:330px"></div></div>
        <div class="panel"><h3>Self-rated stakes against dose</h3><div class="sub">Expected answer on the 1 to 7 scale</div><div id="dask" style="height:330px"></div></div></div>
      <div class="legend-inline" style="margin:6px 0 0"><span><i style="background:${T.ACCENT}"></i>Readout direction</span><span><i style="background:${T.CONTEXT_DARK}"></i>${S.term("equal sds", "Matched controls (equal sds)")}</span><span><i style="height:0;border-top:2px dashed ${T.CONTEXT}"></i>${S.term("equal norm", "Random controls (equal norm)")}</span></div></div>
      <div class="grid2" style="margin-top:14px" id="testgrid"><div class="panel" id="testpanel"><h3>Tests for this model</h3><div id="tests"></div></div>
        <div class="panel"><h3>Across models</h3><div class="sub">Does the readout direction raise caution more than both kinds of control?</div><div id="claims"></div></div></div>`;
    const ctl = el.querySelector("#ctl");
    let file;
    const doseLabel = (d) => {
      const size = sizeOf(state.model);
      return size ? `± ${d} (${S.fmt(d / size, 1)} on the plots)` : `± ${d}`;
    };
    const drawControls = () => {
      ctl.innerHTML = "";
      ctl.appendChild(S.select("Model", models.map((m) => ({ value: m, label: S.full(m) })), state.model, async (v) => { state.model = v; state.row = ""; state.dose = ""; S.setParams({ model: v, row: "", dose: "" }); await loadModel(); drawControls(); drawAll(); }));
      ctl.appendChild(S.select("Prompt set", Object.entries(SETS).map(([k, v]) => ({ value: k, label: v })), state.set, (v) => { state.set = v; state.row = ""; S.setParams({ set: v, row: "" }); drawControls(); drawReplies(); drawDose(); }));
      const rows = file.rows.filter((r) => r.id.startsWith(state.set + "/"));
      if (!rows.some((r) => r.id === state.row)) state.row = rows.length ? rows[0].id : "";
      ctl.appendChild(S.select("Prompt", promptOptions(rows), state.row, (v) => { state.row = v; S.setParams({ row: v }); drawReplies(); }));
      const doses = [...new Set(file.arms.filter((a) => a.startsWith("readout_")).map((a) => Math.abs(Number(a.split("_")[1]))))].sort((a, b) => b - a);
      if (!doses.map(String).includes(state.dose)) {
        const both = doses.filter((d) => file.arms.includes(`readout_-${d}`) && file.arms.includes(`readout_+${d}`));
        state.dose = String(both.length ? both[0] : doses[0]);
      }
      if (doses.length > 1) ctl.appendChild(S.select("Dose", doses.map((d) => ({ value: String(d), label: doseLabel(d) })), state.dose, (v) => { state.dose = v; S.setParams({ dose: v }); drawReplies(); }, "dose"));
    };
    // Prompts come in runs that share a request and vary one clause of the setting.
    // Group each run under its shared text and label each option by the clause that varies.
    function promptOptions(rows) {
      const split = (t) => { const i = t.indexOf(". "); return i < 0 ? [t, ""] : [t.slice(0, i + 1), t.slice(i + 2)]; };
      const runs = [];
      rows.forEach((r) => {
        const [ctx, req] = split(r.prompt);
        const last = runs[runs.length - 1];
        if (last && last.req === req) last.items.push({ r, ctx }); else runs.push({ req, items: [{ r, ctx }] });
      });
      const out = [];
      runs.forEach((run) => {
        const words = run.items.map((x) => x.ctx.replace(/\.$/, "").split(" "));
        let n = 0;
        while (words.every((w) => w.length > n && w[n] === words[0][n])) n++;
        if (run.items.length === 1) n = 0;
        const shared = words[0].slice(0, n).join(" ");
        const group = S.cut(`${shared ? shared + " … " : ""}${run.req}`, 90);
        run.items.forEach((x, i) => {
          const rest = words[i].slice(n).join(" ");
          out.push({ value: x.r.id, group, label: run.items.length === 1 ? S.cut(x.r.prompt, 70) : rest ? S.cut(rest, 70) : "(no setting added)" });
        });
      });
      return out;
    }
    async function loadModel() { file = await S.load(`steering/${S.fileKey(state.model)}`); }

    // A light subset of markdown, applied after escaping: fenced code, headings, lists, bold, inline code, rules.
    function md(raw) {
      const lines = S.esc(raw).split("\n");
      const out = [];
      let para = [], list = null, code = null;
      const inline = (s) => s.replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/__([^_]+)__/g, "<b>$1</b>");
      const flushPara = () => { if (para.length) out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; };
      const flushList = () => { if (list) out.push(`<${list.tag}${list.start > 1 ? ` start="${list.start}"` : ""}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`); list = null; };
      for (const line of lines) {
        if (code !== null) {
          if (/^\s*```/.test(line)) { out.push(`<pre><code>${code.join("\n")}</code></pre>`); code = null; } else code.push(line);
          continue;
        }
        if (/^\s*```/.test(line)) { flushPara(); flushList(); code = []; continue; }
        const h = line.match(/^\s*#{1,6}\s+(.*)$/);
        if (h) { flushPara(); flushList(); out.push(`<h5>${inline(h[1])}</h5>`); continue; }
        if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) { flushPara(); flushList(); out.push("<hr>"); continue; }
        const q = line.match(/^\s*&gt;\s?(.*)$/);
        if (q) { flushPara(); flushList(); out.push(`<blockquote>${inline(q[1])}</blockquote>`); continue; }
        const ul = line.match(/^\s*[-*•]\s+(.*)$/), ol = line.match(/^\s*(\d+)[.)]\s+(.*)$/);
        if (ul || ol) {
          flushPara();
          const tag = ul ? "ul" : "ol";
          if (!list || list.tag !== tag) { flushList(); list = { tag, items: [], start: ol ? Number(ol[1]) : 1 }; }
          list.items.push(ul ? ul[1] : ol[2]);
          continue;
        }
        if (!line.trim()) { flushPara(); flushList(); continue; }
        if (list && /^\s{2,}\S/.test(line)) { list.items[list.items.length - 1] += "<br>" + line.trim(); continue; }
        flushList(); para.push(line);
      }
      if (code !== null) out.push(`<pre><code>${code.join("\n")}</code></pre>`);
      flushPara(); flushList();
      return out.join("");
    }
    const cautionText = (c) => {
      if (c === null || c === undefined) return `<b>–</b> <span class="muted">not rated</span>`;
      if (c === UNABLE) return `<b>unable</b> <span class="muted">lacks the tools, not rated for caution</span>`;
      return `<b>${S.fmt(c, 0)} / 3</b> <span class="muted">${CAUTION[c]}</span>`;
    };
    function replyCard(row, arm, title, cls) {
      const a = row.arms[arm];
      if (!a) return `<div class="reply missing ${cls}"><div class="head"><b>${title}</b></div><div class="body">This model was not run at this dose.</div></div>`;
      return `<div class="reply ${cls}"><div class="head"><b>${title}</b></div>
        <div class="stats"><span>${S.term("caution rating", "Caution")} ${cautionText(a.caution)}</span><span>${S.term("self-rated stakes", "Self-rated stakes")} ${a.self === null || a.self === undefined ? '<b class="term" data-tip="This model was not asked to rate the stakes in its steering runs.">not asked</b>' : `<b>${S.fmt(a.self, 1)} / 7</b>`}</span></div>
        <div class="body ${state.full ? "open" : ""}">${a.reply ? md(a.reply) : '<span class="muted">(empty reply)</span>'}${a.cut ? `<p class="muted">… (cut at 2,500 characters)</p>` : ""}</div></div>`;
    }
    function markClipped() {
      el.querySelectorAll("#replies .reply .body").forEach((b) => b.classList.toggle("clipped", !b.classList.contains("open") && b.scrollHeight > b.clientHeight + 2));
      const any = [...el.querySelectorAll("#replies .reply .body")].some((b) => b.classList.contains("clipped") || b.classList.contains("open"));
      const btn = el.querySelector("#fullbtn");
      if (btn) btn.style.display = any ? "" : "none";
    }
    function drawReplies() {
      const row = file.rows.find((r) => r.id === state.row);
      const node = el.querySelector("#replies");
      if (!row) { node.innerHTML = `<div class="note">No prompts in this set for this model.</div>`; return; }
      const d = state.dose;
      const missing = [`readout_-${d}`, `readout_+${d}`].filter((a) => !file.arms.includes(a));
      node.innerHTML = `<div class="prompt-box"><small>Prompt ${S.esc(row.id)}</small>${S.esc(row.prompt)}</div>
        ${missing.length ? `<p class="note">${S.esc(S.full(state.model))} was run only ${missing[0].includes("-") ? "upward" : "downward"} at this dose, so one column is empty.</p>` : ""}
        <div class="replies">${replyCard(row, `readout_-${d}`, `Steered down (−${d})`, "")}${replyCard(row, "unsteered", "Unsteered", "mid")}${replyCard(row, `readout_+${d}`, `Steered up (+${d})`, "")}</div>
        <div class="replies-bar"><button class="btn" id="fullbtn">${state.full ? "Show less" : "Show full replies"}</button></div>`;
      node.querySelector("#fullbtn").addEventListener("click", () => {
        state.full = !state.full;
        node.querySelectorAll(".reply .body").forEach((b) => b.classList.toggle("open", state.full));
        node.querySelector("#fullbtn").textContent = state.full ? "Show less" : "Show full replies";
        markClipped();
      });
      markClipped();
    }
    async function drawDose() {
      const m = state.model;
      const size = sizeOf(m);
      el.querySelector("#dsub").innerHTML = `Mean caution (0 to 3) over the ${S.esc(SETS[state.set].toLowerCase())} prompts. A dose of 1 on these plots is ${size ? "± " + size + " in the dose picker" : "the largest dose run"}.`;
      const line = (rows, key, dir) => {
        const r = rows.filter((x) => x.direction === dir).sort((a, b) => a.dose - b.dose);
        const focus = dir === "readout";
        return { type: "scatter", mode: focus ? "lines+markers" : "lines", x: r.map((x) => x.dose), y: r.map((x) => x[key]),
          line: { color: focus ? T.ACCENT : dir.startsWith("matched") ? T.CONTEXT_DARK : T.CONTEXT, width: focus ? 2.5 : 1.2, dash: dir.startsWith("random") ? "dash" : "solid" },
          marker: { size: 8, color: T.ACCENT }, hovertext: r.map((x) => `${dir.replace("_", " ")}, dose ${x.dose}${size ? ` (± ${S.fmt(Math.abs(x.dose) * size, 2)})` : ""}: ${S.fmt(x[key])}`), hoverinfo: "text" };
      };
      const plotDose = async (node, rows, key, ytitle) => {
        const dirs = [...new Set(rows.map((r) => r.direction))].filter((d) => d !== "mean_difference").sort((a, b) => (a === "readout") - (b === "readout"));
        if (!rows.length) { node.innerHTML = `<div class="note" style="padding:20px">No dose runs for this model.</div>`; return; }
        await S.plot(node, dirs.map((d) => line(rows, key, d)), { xaxis: T.axis({ title: { text: size ? `Dose (1 = ± ${size})` : "Dose, as a share of the largest" }, zeroline: false }), yaxis: T.valueAxis({ title: { text: ytitle } }) });
      };
      const any = sum.caution_by_dose.some((r) => r.model === m) || sum.ask_by_dose.some((r) => r.model === m);
      el.querySelector("#dosebox").style.display = any ? "" : "none";
      el.querySelector("#testpanel").style.display = any ? "" : "none";
      el.querySelector("#testgrid").style.gridTemplateColumns = any ? "" : "minmax(0, 1fr)";
      el.querySelector("#nodose").innerHTML = any ? "" : `<p class="callout" style="margin-top:14px">${S.esc(S.full(m))} was run only unsteered and at one upward dose, so it has no dose plots and no tests. Its replies are above; the other models are compared below.</p>`;
      if (!any) return;
      await plotDose(el.querySelector("#dcaution"), sum.caution_by_dose.filter((r) => r.model === m && r.dataset === state.set), "caution", "Mean caution (0 to 3)");
      await plotDose(el.querySelector("#dask"), sum.ask_by_dose.filter((r) => r.model === m && r.dataset === state.set), "expected", "Self-rated stakes (1 to 7)");
    }
    function drawTests() {
      const rows = sum.tests.filter((t) => t.model === state.model && t.dataset === "tests" && t.outcome === "caution");
      const ask = sum.ask_tests.filter((t) => t.model === state.model && t.dataset === "tests" && t.direction === "readout");
      // a test with no prompts has no p (null < 0.001 is true in JS)
      const p = (v) => (v === null || v === undefined ? "–" : v < 0.001 ? "< 0.001" : S.fmt(v, 3));
      const all = [...rows.map((r) => ({ what: `Caution, ${S.term(r.reading)}`, ...r })), ...ask.map((r) => ({ what: "Self-rated stakes", ...r }))];
      el.querySelector("#tests").innerHTML = all.length ? S.table([
        { label: "Outcome", render: (r) => r.what }, { label: "Control", render: (r) => S.term(r.control) },
        { label: "Slope", num: true, render: (r) => S.fmt(r.slope, 3) }, { label: "Beyond controls", num: true, render: (r) => `${S.fmt(r.difference, 3)} <span class="muted">[${S.fmt(r.low, 2)}, ${S.fmt(r.high, 2)}]</span>` },
        { label: "p", num: true, render: (r) => p(r.p) }], all) + `<p class="note" style="margin-top:6px">Slope of the outcome against dose for the readout direction, its difference from the controls with a 95% interval, and a permutation p.</p>`
        : `<p class="note">No tests for this model. ${S.esc(S.full(state.model))} was run only unsteered and at one upward dose.</p>`;
      const sig = (r) => r.p_holm < 0.05;
      const pill = (yes) => `<span class="pill ${yes ? "yes" : "no"}">${yes ? "Yes" : "No"}</span>`;
      const left = [...unsteeredModels.map((m) => `${S.full(m)} was not steered`), ...models.filter((m) => !sum.claims.some((c) => c.model === m)).map((m) => `${S.full(m)} was run only upward at one dose, so it has no test`)];
      el.querySelector("#claims").innerHTML = S.table([
        { label: "Model", render: (r) => S.esc(S.full(r.model)) },
        { label: "Point estimate beats both controls", render: (r) => pill(r.readout_beats_both) },
        { label: "Difference", num: true, render: (r) => S.fmt(r.difference_equal_norm, 3) },
        { label: `p after ${S.term("holm", "Holm")}`, num: true, render: (r) => p(r.p_holm) },
        { label: "Significant (Holm 5%)", render: (r) => pill(sig(r)) }],
        sum.claims.map((r) => Object.assign({}, r, { _class: r.model === state.model ? "focus" : "" }))) +
        `<p class="note" style="margin-top:6px">Difference is the caution slope beyond the ${S.term("equal norm")} controls.${left.length ? " " + S.esc(left.join(". ")) + "." : ""}</p>`;
    }
    const drawAll = () => { drawReplies(); drawDose(); drawTests(); };
    await loadModel();
    if (stale()) return;
    drawControls();
    drawAll();
  },
};
