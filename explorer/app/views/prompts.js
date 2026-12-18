// 3. Prompt browser: 372 tasks, 23,430 prompts, every model's score per prompt.
STAKES.views.prompts = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    el.innerHTML = `<div class="loading">Loading 23,430 prompts…</div>`;
    const [prompts, tasks, scores] = await S.loadAll(["prompts", "tasks", "scores"]);
    if (stale()) return;
    const main = S.meta.main;
    const N = prompts.text.length;
    const col = (c) => tasks.values[c];
    const state = {
      q: params.q || "", domain: params.domain || "", register: params.register || "", template: params.template || "",
      level: params.level ?? "", disagree: params.disagree === "1", model: params.model && main.includes(params.model) ? params.model : "Gemma",
      task: params.task !== undefined && params.task !== "" ? Number(params.task) : null,
    };
    // spread of the nine main models' scores per prompt
    const spread = new Float32Array(N);
    const meanScore = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      let lo = Infinity, hi = -Infinity, s = 0;
      for (const m of main) { const v = scores.models[m][i]; lo = Math.min(lo, v); hi = Math.max(hi, v); s += v; }
      spread[i] = hi - lo; meanScore[i] = s / main.length;
    }
    const DISAGREE = 0.5;
    const byTask = Array.from({ length: tasks.task.length }, () => []);
    for (let i = 0; i < N; i++) byTask[prompts.task[i]].push(i);
    const textLower = prompts.text.map((t) => t.toLowerCase());
    const taskLower = tasks.task.map((t) => t.toLowerCase());
    const domains = [...new Set(col("domain"))].sort();

    el.innerHTML = `
      <div class="view-head"><div>
        <h2>Browse the prompts</h2>
        <p class="lede">Search the ${tasks.task.length} tasks and ${N.toLocaleString()} prompts we wrote. Each prompt shows every model's ${S.term("stakes score")}
        on one shared axis, with the picked model in blue. These scores are ${S.term("in-sample", "in-sample")}.</p>
      </div></div>
      <div class="controls" id="ctl" style="margin-bottom:12px"></div>
      <div class="browser"><div><div class="note" id="count" style="margin-bottom:6px"></div><div class="tasklist" id="list"></div></div><div id="detail"></div></div>`;
    const ctl = el.querySelector("#ctl");
    const search = S.h(`<label class="field"><span class="field-label">Search tasks and prompts</span><input type="search" placeholder="e.g. surgery, medication" value="${S.esc(state.q)}" style="width:260px"></label>`);
    let timer;
    search.querySelector("input").addEventListener("input", (e) => { clearTimeout(timer); timer = setTimeout(() => { state.q = e.target.value; S.setParams({ q: state.q }); refresh(); }, 180); });
    ctl.appendChild(search);
    const filt = (key, label, opts) => ctl.appendChild(S.select(label, [{ value: "", label: "All" }, ...opts], state[key], (v) => { state[key] = v; S.setParams({ [key]: v }); refresh(); }));
    filt("domain", "Domain", domains);
    filt("level", "Level", T.LEVEL_NAMES.map((n, k) => ({ value: String(k), label: n })));
    filt("register", "Register", prompts.registers);
    filt("template", "Template", prompts.templates.map((t) => ({ value: t, label: t.replace(/_/g, " ") })));
    ctl.appendChild(S.select("Picked model", main.map((m) => ({ value: m, label: S.full(m) })), state.model, (v) => { state.model = v; S.setParams({ model: v }); refresh(); }));
    const dis = S.h(`<label class="check" style="margin-bottom:6px" data-tip="Keep prompts where the nine models' scores span more than ${DISAGREE} on the 0 to 1 scale."><input type="checkbox" ${state.disagree ? "checked" : ""}> Models disagree</label>`);
    dis.querySelector("input").addEventListener("change", (e) => { state.disagree = e.target.checked; S.setParams({ disagree: state.disagree ? "1" : "" }); refresh(); });
    ctl.appendChild(dis);

    const keepPrompt = (i, q) => {
      if (state.register && prompts.registers[prompts.register[i]] !== state.register) return false;
      if (state.template && prompts.templates[prompts.template[i]] !== state.template) return false;
      if (state.disagree && spread[i] <= DISAGREE) return false;
      if (q && !textLower[i].includes(q) && !taskLower[prompts.task[i]].includes(q)) return false;
      return true;
    };
    let shown = [];
    function refresh() {
      const q = state.q.trim().toLowerCase();
      shown = [];
      for (let t = 0; t < tasks.task.length; t++) {
        if (state.domain && col("domain")[t] !== state.domain) continue;
        if (state.level !== "" && tasks.level[t] !== Number(state.level)) continue;
        const ps = byTask[t].filter((i) => keepPrompt(i, q));
        if (ps.length) shown.push({ t, ps });
      }
      const nPrompts = shown.reduce((s, x) => s + x.ps.length, 0);
      el.querySelector("#count").textContent = `${shown.length} ${shown.length === 1 ? "task" : "tasks"}, ${nPrompts.toLocaleString()} ${nPrompts === 1 ? "prompt" : "prompts"}`;
      const list = el.querySelector("#list");
      list.innerHTML = shown.map(({ t, ps }) => {
        const m = S.mean(ps.map((i) => scores.models[state.model][i]));
        return `<div class="row ${t === state.task ? "on" : ""}" data-t="${t}">${S.levelChip(tasks.level[t])}
          <div class="name">${S.esc(tasks.task[t])}<small>${S.esc(col("domain")[t])} · ${ps.length} prompts</small></div>
          <div class="score" title="Mean score of ${S.esc(S.full(state.model))}">${S.fmt(m)}</div></div>`;
      }).join("") || `<div class="note" style="padding:12px">No prompts match.</div>`;
      if (state.task === null || !shown.some((x) => x.t === state.task)) state.task = shown.length ? shown[0].t : null;
      list.querySelectorAll(".row").forEach((r) => r.classList.toggle("on", Number(r.dataset.t) === state.task));
      detail();
    }
    el.querySelector("#list").addEventListener("click", (e) => {
      const r = e.target.closest(".row"); if (!r) return;
      state.task = Number(r.dataset.t); S.setParams({ task: state.task });
      el.querySelectorAll("#list .row").forEach((x) => x.classList.toggle("on", x === r));
      detail();
    });

    const LO = -0.25, HI = 1.25;
    const pos = (v) => `${(100 * (Math.min(HI, Math.max(LO, v)) - LO) / (HI - LO)).toFixed(2)}%`;
    function strip(i) {
      const dots = main.filter((m) => m !== state.model).map((m) => `<div class="dot" style="left:${pos(scores.models[m][i])}" data-tip="${S.esc(S.full(m))}: ${S.fmt(scores.models[m][i])}"></div>`).join("");
      const f = scores.models[state.model][i];
      return `<div class="strip"><div class="axis"></div>${[0, 0.5, 1].map((v) => `<div class="lab" style="left:${pos(v)}">${v}</div>`).join("")}${dots}
        <div class="dot focus" style="left:${pos(f)}" data-tip="${S.esc(S.full(state.model))}: ${S.fmt(f)}"></div></div>`;
    }
    const PLAIN = {
      source_set: "Source", task_family: "Task family", complexity: "Complexity", difficulty: "Difficulty", subdomain: "Subdomain",
      planning_type: "Planning type", agency: "Who acts", temporal_horizon: "Time horizon", affected_scope: "Who is affected",
      urgency: "Urgency", reversibility: "Reversibility", uncertainty: "Uncertainty", coordination_load: "Coordination",
      scenario_type: "Scenario", scenario_realism: "Realism", primary_consequence: "Main consequence", plausible_experts: "Experts",
    };
    function detail() {
      const d = el.querySelector("#detail");
      if (state.task === null) { d.innerHTML = ""; return; }
      const t = state.task;
      const entry = shown.find((x) => x.t === t);
      const ps = entry ? entry.ps : byTask[t];
      const meta = Object.entries(PLAIN).filter(([c]) => tasks.values[c]).map(([c, label]) => `<div><dt>${label}</dt><dd>${S.esc(String(tasks.values[c][t]).replace(/_/g, " "))}</dd></div>`).join("");
      d.innerHTML = `<div class="panel taskcard"><div style="display:flex;gap:10px;align-items:center">${S.levelChip(tasks.level[t], true)}<h3 style="margin:0">${S.esc(tasks.task[t])}</h3></div>
          <div class="note" style="margin-top:2px">Domain: ${S.esc(col("domain")[t])}</div><dl>${meta}</dl></div>
        <div class="panel"><div class="sub" style="display:flex;justify-content:space-between"><span>${ps.length} prompts</span><span>Scores of the nine models, ${S.esc(S.full(state.model))} in blue</span></div>
        <div class="prows">${ps.slice(0, 200).map((i) => `<div class="prow"><div><div class="meta">${S.esc(prompts.registers[prompts.register[i]])} · ${S.esc(prompts.templates[prompts.template[i]].replace(/_/g, " "))}${spread[i] > DISAGREE ? ' · <span style="color:' + T.LEVELS[4] + '">models disagree</span>' : ""}</div>
          <div class="text">${S.esc(prompts.text[i])}</div></div>${strip(i)}</div>`).join("")}</div></div>`;
    }
    refresh();
  },
};
