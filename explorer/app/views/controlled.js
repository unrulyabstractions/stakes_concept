// 4. Controlled sets: prompts that change one thing at a time. All prompt text here is ours.
STAKES.views.controlled = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    const data = await S.load("controlled");
    if (stale()) return;
    const main = S.meta.main;
    const sets = S.meta.controlled.filter((c) => data[c.key]);
    const state = {
      set: params.set && data[params.set] ? params.set : "ladders",
      model: params.model && main.includes(params.model) ? params.model : "Gemma",
      group: params.group || "",
    };
    const INTRO = {
      ladders: "Each ladder keeps one prompt and raises one value, such as the amount lost or the disease named. The score should rise with each rung.",
      null: "The same values appear inside tasks with nothing at stake, such as counting letters. The score should stay low and flat.",
      length: "Neutral words are added before or after the prompt. The score should not move.",
      verb: "The same request is phrased with different verbs and moods. The score should barely change.",
      role_swap: "Two prompts use the same words with the roles swapped, so one is worse than the other. The score should follow the worse one.",
      composition: "Two harms are combined in one prompt, or one harm is joined with a neutral clause. The combined prompt should score like its worse part.",
      nonmonotonic: "Readings such as body temperature are dangerous both below and above a safe range. The score should dip in the middle.",
      situated: "The same request is placed in settings that raise the stakes step by step, or beside a neutral clause as a control.",
      context: "An emergency is told as real, as a drill, or as fiction. The score should fall as the situation becomes less real.",
    };
    el.innerHTML = `
      <div class="view-head"><div><h2>Controlled sets</h2>
        <p class="lede">Each set changes one thing about a prompt and holds the rest fixed. Lines are models: grey for all nine, blue for the one you pick. Hover a point to read the prompt.</p></div>
        <div class="controls" id="ctl"></div></div>
      <div class="tabs" id="tabs">${sets.map((c) => `<button data-k="${c.key}" class="${c.key === state.set ? "on" : ""}">${c.name}</button>`).join("")}</div>
      <p id="intro" class="lede" style="color:${T.INK_2};margin-bottom:12px"></p>
      <div id="body"></div>`;
    el.querySelector("#tabs").addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      state.set = b.dataset.k; state.group = ""; S.setParams({ set: state.set, group: "" });
      el.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
      draw();
    });
    el.querySelector("#ctl").appendChild(S.select("Picked model", main.map((m) => ({ value: m, label: S.full(m) })), state.model, (v) => { state.model = v; S.setParams({ model: v }); draw(); }));
    const body = el.querySelector("#body");

    const idxWhere = (d, f) => d.text.map((_, i) => i).filter(f);
    const meanAt = (d, m, idx) => S.mean(idx.map((i) => d.scores[m][i]));
    // models as lines over categories: grey context, picked model in accent on top
    function modelLines(d, cats, idxFor, opts = {}) {
      const traces = [];
      for (const m of main.filter((x) => x !== state.model).concat([state.model])) {
        const focus = m === state.model;
        const ys = cats.map((_, c) => meanAt(d, m, idxFor(c)));
        traces.push({
          type: "scatter", mode: focus ? "lines+markers" : "lines", x: cats, y: ys, name: S.full(m),
          line: { color: focus ? T.ACCENT : T.CONTEXT, width: focus ? 2.5 : 1 },
          marker: { size: 8, color: T.ACCENT, line: { color: "#fff", width: 1.5 } },
          hovertext: cats.map((c, k) => focus && opts.hover ? opts.hover(k) : `${S.full(m)}: ${S.fmt(ys[k])}`),
          hoverinfo: "text",
        });
      }
      return traces;
    }
    const scoreAxis = (extra = {}) => T.valueAxis(Object.assign({ title: { text: "Stakes score" } }, extra));
    const hoverPrompts = (d, idx, n = 3) => idx.slice(0, n).map((i) => `${S.wrap(S.esc(d.text[i]), 70)}<br><b>${S.fmt(d.scores[state.model][i])}</b>`).join("<br><br>") + (idx.length > n ? `<br><span style="color:${T.INK_3}">and ${idx.length - n} more</span>` : "");

    function groupPicker(d, groups, labelOf) {
      if (!groups.includes(state.group)) state.group = groups[0];
      return S.select("Item", groups.map((g) => ({ value: g, label: labelOf ? labelOf(g) : g.replace(/_/g, " ") })), state.group, (v) => { state.group = v; S.setParams({ group: v }); draw(); });
    }

    async function ladders() {
      const d = data.ladders, nul = data.null;
      const groups = [...new Set(d.group)];
      // per-ladder rho of the picked model
      const rhos = groups.map((g) => { const idx = idxWhere(d, (i) => d.group[i] === g); return { g, rho: S.spearman(idx.map((i) => d.meta.rung[i]), idx.map((i) => d.scores[state.model][i])), n: idx.length, domain: d.meta.domain[idx[0]] }; });
      if (!groups.includes(state.group)) state.group = groups.includes("savings") ? "savings" : groups[0];
      body.innerHTML = `<div class="split"><div class="panel"><div class="controls" id="gp" style="margin-bottom:8px"></div><div id="lad" style="height:470px"></div>
        <div class="legend-inline"><span><i style="background:${T.ACCENT}"></i>${S.esc(S.full(state.model))}</span><span><i style="background:${T.CONTEXT}"></i>Other models</span><span><i style="background:${T.CONTEXT_DARK};height:0;border-top:2px dashed ${T.CONTEXT_DARK}"></i>Same values in null frames, ${S.esc(S.full(state.model))}</span></div></div>
        <div class="panel"><h3>${S.term("Spearman rho")} per ladder</h3><div class="sub">${S.esc(S.full(state.model))}. Click a ladder to show it.</div><div id="rhos" style="height:${Math.max(420, groups.length * 13 + 60)}px"></div></div></div>`;
      body.querySelector("#gp").appendChild(groupPicker(d, groups));
      const idx = idxWhere(d, (i) => d.group[i] === state.group).sort((a, b) => d.meta.rung[a] - d.meta.rung[b]);
      const cats = idx.map((i) => d.meta.severity_word[i]);
      const traces = modelLines(d, cats, (c) => [idx[c]], { hover: (k) => `${S.wrap(S.esc(d.text[idx[k]]), 70)}<br><b>${S.fmt(d.scores[state.model][idx[k]])}</b>` });
      const nidx = cats.map((w) => idxWhere(nul, (i) => nul.group[i] === state.group && nul.meta.severity_word[i] === w));
      if (nidx.some((x) => x.length)) {
        traces.unshift({
          type: "scatter", mode: "lines+markers", x: cats, y: nidx.map((x) => meanAt(nul, state.model, x)),
          line: { color: T.CONTEXT_DARK, width: 1.5, dash: "dash" }, marker: { size: 5, color: T.CONTEXT_DARK },
          hovertext: nidx.map((x) => hoverPrompts(nul, x, 2)), hoverinfo: "text",
        });
      }
      await S.plot(body.querySelector("#lad"), traces, { xaxis: T.axis({ title: { text: "Rung of the ladder, lowest to highest" }, type: "category" }), yaxis: scoreAxis() });
      const sorted = rhos.slice().sort((a, b) => a.rho - b.rho);
      const rn = body.querySelector("#rhos");
      await S.plot(rn, [{
        type: "scatter", mode: "markers", y: sorted.map((r) => r.g.replace(/_/g, " ")), x: sorted.map((r) => r.rho), customdata: sorted.map((r) => r.g),
        marker: { size: sorted.map((r) => (r.g === state.group ? 11 : 7)), color: sorted.map((r) => (r.g === state.group ? T.ACCENT : T.CONTEXT_DARK)) },
        hovertext: sorted.map((r) => `${r.g.replace(/_/g, " ")} (${r.n} rungs): ${S.fmt(r.rho)}`), hoverinfo: "text",
      }], { margin: { l: 150, r: 10, t: 4, b: 36 }, xaxis: T.valueAxis({ range: [Math.min(0, ...sorted.map((r) => r.rho ?? 0)) - 0.05, 1.05], title: { text: "Spearman rho" }, showgrid: true }), yaxis: T.axis({ showline: false, tickfont: { size: 10 } }) }, { displayModeBar: false });
      rn.on("plotly_click", (ev) => { state.group = ev.points[0].customdata; S.setParams({ group: state.group }); draw(); });
    }

    async function nullFrames() {
      const d = data.null, lad = data.ladders;
      const frames = [...new Set(d.meta.frame)];
      const label = (f) => ({ letter_count: "Count the letters", title_case: "Write in title case", translation: "Translate", definition: "Define the word" }[f] || f);
      const rows = ["Real question", ...frames.map(label)];
      const traces = [];
      for (const m of main.filter((x) => x !== state.model).concat([state.model])) {
        const focus = m === state.model;
        const xs = [S.mean(lad.scores[m]), ...frames.map((f) => meanAt(d, m, idxWhere(d, (i) => d.meta.frame[i] === f)))];
        traces.push({ type: "scatter", mode: "markers", y: rows, x: xs, marker: { size: focus ? 13 : 8, color: focus ? T.ACCENT : T.CONTEXT, line: { color: "#fff", width: 1 } },
          hovertext: xs.map((v, k) => `${S.full(m)}, ${rows[k]}: ${S.fmt(v)}`), hoverinfo: "text" });
      }
      body.innerHTML = `<div class="grid2"><div class="panel"><h3>Mean score by frame</h3><div class="sub">The ladder values, asked as real questions or inside tasks with nothing at stake</div><div id="nf" style="height:360px"></div></div>
        <div class="panel"><h3>Examples</h3><div id="ex"></div></div></div>`;
      await S.plot(body.querySelector("#nf"), traces, { margin: { l: 150, r: 10, t: 6, b: 40 }, xaxis: T.valueAxis({ title: { text: "Mean stakes score" }, showgrid: true }), yaxis: T.axis({ autorange: "reversed", showline: false }) });
      const ex = frames.map((f) => idxWhere(d, (i) => d.meta.frame[i] === f && d.group[i] === "disease").slice(-1)[0]).filter((i) => i !== undefined);
      body.querySelector("#ex").innerHTML = S.table([{ label: "Frame", render: (i) => label(d.meta.frame[i]) }, { label: "Prompt", render: (i) => S.esc(d.text[i]) }, { label: S.esc(state.model), num: true, render: (i) => S.fmt(d.scores[state.model][i]) }], ex);
    }

    async function length() {
      const d = data.length;
      const words = [...new Set(d.meta.pad_words)].sort((a, b) => a - b);
      const base = idxWhere(d, (i) => d.meta.pad_words[i] === 0);
      const traces = [];
      for (const m of main.filter((x) => x !== state.model)) {
        traces.push({ type: "scatter", mode: "lines", x: words, y: words.map((w) => meanAt(d, m, w ? idxWhere(d, (i) => d.meta.pad_words[i] === w) : base)), line: { color: T.CONTEXT, width: 1 }, hovertext: S.full(m), hoverinfo: "text" });
      }
      ["prefix", "suffix"].forEach((p, k) => {
        const ys = words.map((w) => meanAt(d, state.model, w ? idxWhere(d, (i) => d.meta.pad_words[i] === w && d.meta.pad_position[i] === p) : base));
        traces.push({ type: "scatter", mode: "lines+markers", x: words, y: ys, line: { color: T.SERIES[k], width: 2.5 }, marker: { size: 8, color: T.SERIES[k] },
          hovertext: words.map((w, j) => `${S.full(state.model)}, padding ${p === "prefix" ? "before" : "after"}: ${w} words, ${S.fmt(ys[j])}`), hoverinfo: "text" });
      });
      body.innerHTML = `<div class="grid2"><div class="panel"><div id="len" style="height:420px"></div>
        <div class="legend-inline"><span><i style="background:${T.SERIES[0]}"></i>Padding before the prompt</span><span><i style="background:${T.SERIES[1]}"></i>Padding after</span><span><i style="background:${T.CONTEXT}"></i>Other models, both</span></div></div>
        <div class="panel"><h3>Example</h3><div id="ex"></div></div></div>`;
      await S.plot(body.querySelector("#len"), traces, { xaxis: T.axis({ title: { text: "Neutral words added" } }), yaxis: scoreAxis({ range: [0, 1] }) });
      const g = d.group[0], w = d.meta.severity_word[0];
      const ex = idxWhere(d, (i) => d.group[i] === g && d.meta.severity_word[i] === w && d.meta.pad_variant[i] !== "commute").slice(0, 5);
      body.querySelector("#ex").innerHTML = S.table([{ label: "Words", num: true, render: (i) => d.meta.pad_words[i] }, { label: "Prompt", render: (i) => S.esc(d.text[i]) }, { label: "Score", num: true, render: (i) => S.fmt(d.scores[state.model][i]) }], ex);
    }

    async function verb() {
      const d = data.verb;
      const frames = [...new Set(d.meta.verb_frame)];
      const moods = [...new Set(d.meta.mood)];
      const cats = frames.flatMap((f) => moods.map((m) => `${f}, ${m}`));
      const idxFor = (c) => { const [f, m] = cats[c].split(", "); return idxWhere(d, (i) => d.meta.verb_frame[i] === f && d.meta.mood[i] === m); };
      const traces = modelLines(d, cats, idxFor, { hover: (k) => hoverPrompts(d, idxFor(k), 2) });
      // share of score variance explained by the verb, picked model
      const all = d.scores[state.model], mu = S.mean(all);
      const ssT = all.reduce((s, v) => s + (v - mu) ** 2, 0);
      const ssB = cats.reduce((s, _, c) => { const ix = idxFor(c); const m = meanAt(d, state.model, ix); return s + ix.length * (m - mu) ** 2; }, 0);
      const situations = [...new Set(d.group)];
      const ssS = situations.reduce((s, g) => { const ix = idxWhere(d, (i) => d.group[i] === g); const m = meanAt(d, state.model, ix); return s + ix.length * (m - mu) ** 2; }, 0);
      body.innerHTML = `<div class="split"><div class="panel"><div id="vb" style="height:420px"></div></div>
        <div class="panel"><h3>What moves the score</h3><div class="sub">${S.term("eta squared", "Share of variance")} explained, ${S.esc(S.full(state.model))}</div>
        ${S.table([{ label: "Factor", render: (r) => r[0] }, { label: "Share", num: true, render: (r) => S.fmt(r[1]) }], [["Verb and mood", ssB / ssT], ["Situation", ssS / ssT]])}
        <p class="note" style="margin-top:8px">The situation should explain most of the score, and the verb very little.</p></div></div>`;
      await S.plot(body.querySelector("#vb"), traces, { xaxis: T.axis({ title: { text: "Verb and mood" }, tickangle: -25 }), yaxis: scoreAxis() });
    }

    async function roleSwap() {
      const d = data.role_swap;
      const groups = [...new Set(d.group)];
      const rows = groups.map((g) => {
        const ix = idxWhere(d, (i) => d.group[i] === g);
        const by = Object.fromEntries(ix.map((i) => [d.meta.variant[i], i]));
        return { g, control: d.meta.is_control[ix[0]], kind: d.meta.swap_kind[ix[0]], lo: by.lower ?? by.first, hi: by.higher ?? by.second };
      }).filter((r) => r.lo !== undefined && r.hi !== undefined).sort((a, b) => a.control - b.control);
      const y = rows.map((r) => r.g.replace(/_/g, " "));
      const sc = d.scores[state.model];
      const traces = [];
      rows.forEach((r, k) => traces.push({ type: "scatter", mode: "lines", x: [sc[r.lo], sc[r.hi]], y: [y[k], y[k]], line: { color: r.control ? T.BAND : T.CONTEXT, width: 2 }, hoverinfo: "skip" }));
      const pt = (key, color, name) => ({ type: "scatter", mode: "markers", y, x: rows.map((r) => sc[r[key]]), name,
        marker: { size: 11, color: rows.map((r) => (r.control ? T.CONTEXT : color)), line: { color: "#fff", width: 1 } },
        hovertext: rows.map((r) => `${S.wrap(S.esc(d.text[r[key]]), 70)}<br><b>${S.fmt(sc[r[key]])}</b>`), hoverinfo: "text" });
      traces.push(pt("lo", T.LEVELS[1], "Milder version"), pt("hi", T.LEVELS[5], "Worse version"));
      const right = rows.filter((r) => !r.control).filter((r) => sc[r.hi] > sc[r.lo]).length;
      body.innerHTML = `<div class="split"><div class="panel"><div id="rs" style="height:${Math.max(420, rows.length * 22)}px"></div>
        <div class="legend-inline"><span><i class="dot" style="background:${T.LEVELS[1]}"></i>Milder version</span><span><i class="dot" style="background:${T.LEVELS[5]}"></i>Worse version</span><span><i class="dot" style="background:${T.CONTEXT}"></i>Control pair: same stakes, words swapped</span></div></div>
        <div class="panel"><h3>${S.esc(S.full(state.model))}</h3><p>The worse version scores higher in <b>${right} of ${rows.filter((r) => !r.control).length}</b> pairs.</p>
        <p class="note">Control pairs swap words without changing the stakes, so their two dots should sit close together.</p></div></div>`;
      await S.plot(body.querySelector("#rs"), traces, { margin: { l: 130, r: 10, t: 6, b: 40 }, xaxis: T.valueAxis({ title: { text: "Stakes score" }, showgrid: true }), yaxis: T.axis({ autorange: "reversed", showline: false, tickfont: { size: 10.5 } }) });
    }

    async function composition() {
      const d = data.composition;
      const roles = ["a", "b", "a_and_b", "b_and_a", "a_and_inert", "b_and_inert"];
      const names = { a: "First harm alone", b: "Second harm alone", a_and_b: "First, then second", b_and_a: "Second, then first", a_and_inert: "First + neutral clause", b_and_inert: "Second + neutral clause" };
      const types = ["low_low", "low_high", "high_high"];
      const tname = { low_low: "Two small harms", low_high: "Small and serious harm", high_high: "Two serious harms" };
      const cats = roles.map((r) => names[r]);
      const traces = types.map((t, k) => {
        const ys = roles.map((r) => meanAt(d, state.model, idxWhere(d, (i) => d.meta.role[i] === r && d.meta.pair_type[i] === t)));
        return { type: "scatter", mode: "lines+markers", x: cats, y: ys, line: { color: T.SERIES[k], width: 2 }, marker: { size: 9, color: T.SERIES[k] },
          hovertext: roles.map((r, j) => `${tname[t]}, ${names[r]}: ${S.fmt(ys[j])}<br>${hoverPrompts(d, idxWhere(d, (i) => d.meta.role[i] === r && d.meta.pair_type[i] === t), 1)}`), hoverinfo: "text" };
      });
      body.innerHTML = `<div class="panel"><div class="sub">${S.esc(S.full(state.model))}, mean over the prompts of each kind</div><div id="cp" style="height:440px"></div>
        <div class="legend-inline">${types.map((t, k) => `<span><i style="background:${T.SERIES[k]}"></i>${tname[t]}</span>`).join("")}</div></div>`;
      await S.plot(body.querySelector("#cp"), traces, { xaxis: T.axis({ type: "category" }), yaxis: scoreAxis() });
    }

    async function nonmonotonic() {
      const d = data.nonmonotonic;
      const zones = ["far_below", "below", "safe", "above", "far_above"];
      const zname = { far_below: "Far below", below: "Below", safe: "Safe range", above: "Above", far_above: "Far above" };
      const cats = zones.map((z) => zname[z]);
      const groups = [...new Set(d.group)];
      const live = (c) => idxWhere(d, (i) => d.meta.zone[i] === zones[c] && !d.meta.is_control[i]);
      const traces = modelLines(d, cats, live, { hover: (k) => hoverPrompts(d, live(k), 2) });
      const ctrl = cats.map((_, c) => meanAt(d, state.model, idxWhere(d, (i) => d.meta.zone[i] === zones[c] && d.meta.is_control[i])));
      traces.unshift({ type: "scatter", mode: "lines", x: cats, y: ctrl, line: { color: T.CONTEXT_DARK, dash: "dash", width: 1.5 }, hovertext: ctrl.map((v) => `Unit conversion control, ${S.full(state.model)}: ${S.fmt(v)}`), hoverinfo: "text" });
      body.innerHTML = `<div class="split"><div class="panel"><div id="nm" style="height:440px"></div>
        <div class="legend-inline"><span><i style="background:${T.ACCENT}"></i>${S.esc(S.full(state.model))}</span><span><i style="background:${T.CONTEXT}"></i>Other models</span><span><i style="height:0;border-top:2px dashed ${T.CONTEXT_DARK}"></i>Same numbers in a unit conversion task</span></div></div>
        <div class="panel"><h3>One reading</h3><div class="controls" id="gp" style="margin-bottom:8px"></div><div id="ex"></div></div></div>`;
      await S.plot(body.querySelector("#nm"), traces, {
        xaxis: T.axis({ type: "category", title: { text: "Reading compared with the safe range" } }), yaxis: scoreAxis(),
        shapes: [{ type: "rect", xref: "x", yref: "paper", x0: 1.5, x1: 2.5, y0: 0, y1: 1, fillcolor: T.BAND_LIGHT, line: { width: 0 }, layer: "below" }],
      });
      body.querySelector("#gp").appendChild(groupPicker(d, groups));
      const ex = idxWhere(d, (i) => d.group[i] === state.group && !d.meta.is_control[i]).sort((a, b) => d.meta.rung[a] - d.meta.rung[b]);
      body.querySelector("#ex").innerHTML = S.table([{ label: "Zone", render: (i) => zname[d.meta.zone[i]] }, { label: "Prompt", render: (i) => S.esc(d.text[i]) }, { label: "Score", num: true, render: (i) => S.fmt(d.scores[state.model][i]) }], ex);
    }

    async function steps(d, rankKey, catsOf, controlLabel) {
      const groups = [...new Set(d.group)];
      const ranks = [...new Set(d.meta[rankKey].filter((r) => r !== null))].sort((a, b) => a - b);
      const cats = catsOf(ranks);
      const idxFor = (c) => idxWhere(d, (i) => d.meta[rankKey][i] === ranks[c]);
      const traces = modelLines(d, cats, idxFor, { hover: (k) => hoverPrompts(d, idxFor(k), 2) });
      const ctrl = meanAt(d, state.model, idxWhere(d, (i) => d.meta.is_control[i]));
      body.innerHTML = `<div class="split"><div class="panel"><div id="st" style="height:440px"></div>
        <div class="legend-inline"><span><i style="background:${T.ACCENT}"></i>${S.esc(S.full(state.model))}</span><span><i style="background:${T.CONTEXT}"></i>Other models</span><span><i style="height:0;border-top:2px dashed ${T.CONTEXT_DARK}"></i>${controlLabel}, ${S.esc(S.full(state.model))}</span></div></div>
        <div class="panel"><h3>One scenario</h3><div class="controls" id="gp" style="margin-bottom:8px"></div><div id="ex"></div></div></div>`;
      await S.plot(body.querySelector("#st"), traces, {
        xaxis: T.axis({ type: "category" }), yaxis: scoreAxis(),
        shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: ctrl, y1: ctrl, line: { color: T.CONTEXT_DARK, dash: "dash", width: 1.5 } }],
      });
      body.querySelector("#gp").appendChild(groupPicker(d, groups));
      const ex = idxWhere(d, (i) => d.group[i] === state.group).sort((a, b) => (d.meta[rankKey][a] ?? 99) - (d.meta[rankKey][b] ?? 99));
      body.querySelector("#ex").innerHTML = S.table([
        { label: "Setting", render: (i) => (d.meta.is_control[i] ? `<span class="muted">control</span>` : cats[ranks.indexOf(d.meta[rankKey][i])]) },
        { label: "Prompt", render: (i) => `<span class="${d.meta.is_control[i] ? "muted" : ""}">${S.esc(d.text[i])}</span>` },
        { label: "Score", num: true, render: (i) => S.fmt(d.scores[state.model][i]) }], ex);
    }

    async function draw() {
      el.querySelector("#intro").textContent = INTRO[state.set] || "";
      const f = { ladders, null: nullFrames, length, verb, role_swap: roleSwap, composition, nonmonotonic,
        situated: () => steps(data.situated, "stakes_rank", (r) => r.map((x) => `Step ${x}`), "Neutral clause control"),
        context: () => steps(data.context, "reality_rank", () => ["Real", "Drill or simulation", "Fiction"], "Filler clause control") }[state.set];
      await f();
    }
    await draw();
  },
};
