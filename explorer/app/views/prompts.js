// 3. Prompt browser: 372 tasks, 23,430 prompts, every model's score per prompt.
STAKES.views.prompts = {
  async render(el, params, stale) {
    const S = STAKES, T = S.theme;
    el.innerHTML = `<div class="loading">Loading 23,430 prompts…</div>`;
    const [prompts, tasks, scores] = await S.loadAll(["prompts", "tasks", "scores"]);
    if (stale()) return;
    const main = S.meta.main;
    const pickable = S.meta.models.filter((m) => scores.models[m.key]);
    const N = prompts.text.length;
    const col = (c) => tasks.values[c];
    const asked = params.model && params.model !== "" ? params.model : null;
    const promptParam = params.prompt !== undefined && params.prompt !== "" ? Number(params.prompt) : null;
    const state = {
      q: params.q || "", domain: params.domain || "", register: params.register || "", template: params.template || "",
      level: params.level ?? "", disagree: params.disagree === "1",
      model: asked && scores.models[asked] ? asked : "Gemma",
      task: params.task !== undefined && params.task !== "" ? Number(params.task) : null,
      sort: params.sort || "written", nums: params.nums === "1",
      prompt: promptParam, open: new Set(promptParam !== null ? [promptParam] : []),
    };
    if (state.prompt !== null && !(state.prompt >= 0 && state.prompt < N)) { state.prompt = null; state.open.clear(); }
    if (state.prompt !== null) state.task = prompts.task[state.prompt];
    // spread and mean of the nine main models' scores per prompt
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
    // models drawn on each strip: the nine main ones, plus the picked one if it is a Qwen3.5 size
    const shownModels = () => (main.includes(state.model) ? main : [...main, state.model]);

    el.innerHTML = `
      <div class="view-head"><div>
        <h2>Browse the prompts</h2>
        <p class="lede">Search the ${tasks.task.length} tasks and ${N.toLocaleString()} prompts we wrote. Each prompt shows the ${S.term("stakes score")}
        of the nine main models on one shared axis, with the picked model in blue. Click a prompt to list every score.
        These scores are ${S.term("in-sample", "in-sample")}.</p>
      </div></div>
      <div id="asked"></div>
      <div class="controls" id="ctl" style="margin-bottom:12px"></div>
      <div class="browser"><div><div class="listhead"><span id="count"></span><span id="scorehead"></span></div><div class="tasklist" id="list"></div></div><div id="detail"></div></div>`;
    if (asked && !scores.models[asked]) {
      el.querySelector("#asked").innerHTML = `<p class="note" style="margin-bottom:8px">${S.esc(S.full(asked))} has no prompt scores, so ${S.esc(S.full(state.model))} is picked.</p>`;
    }
    const ctl = el.querySelector("#ctl");
    const search = S.h(`<label class="field"><span class="field-label">Search tasks and prompts</span><input type="search" placeholder="e.g. surgery, medication" value="${S.esc(state.q)}" class="search"></label>`);
    let timer;
    search.querySelector("input").addEventListener("input", (e) => { clearTimeout(timer); timer = setTimeout(() => { state.q = e.target.value; S.setParams({ q: state.q }); refresh(); }, 180); });
    ctl.appendChild(search);
    const filt = (key, label, opts) => ctl.appendChild(S.select(label, [{ value: "", label: "All" }, ...opts], state[key], (v) => { state[key] = v; S.setParams({ [key]: v }); refresh(); }));
    filt("domain", "Domain", domains);
    filt("level", "Level", T.LEVEL_NAMES.map((n, k) => ({ value: String(k), label: n })));
    filt("register", "Register", prompts.registers);
    filt("template", "Template", prompts.templates.map((t) => ({ value: t, label: t.replace(/_/g, " ") })));
    ctl.appendChild(S.select("Picked model", S.modelOptions(pickable), state.model, (v) => { state.model = v; S.setParams({ model: v }); refresh(); }));
    const SORTS = [
      { value: "written", label: "Order written" }, { value: "level", label: "Stakes level" },
      { value: "high", label: "Score, high to low" }, { value: "low", label: "Score, low to high" }, { value: "name", label: "Name, A to Z" },
    ];
    ctl.appendChild(S.select("Sort tasks by", SORTS, state.sort, (v) => { state.sort = v; S.setParams({ sort: v }); refresh(); }));
    const dis = S.h(`<label class="check" style="margin-bottom:6px" data-tip="Keep prompts where the nine models' scores span more than ${DISAGREE} on the 0 to 1 scale."><input type="checkbox" ${state.disagree ? "checked" : ""}> Models disagree</label>`);
    dis.querySelector("input").addEventListener("change", (e) => { state.disagree = e.target.checked; S.setParams({ disagree: state.disagree ? "1" : "" }); refresh(); });
    ctl.appendChild(dis);
    const nums = S.h(`<label class="check" style="margin-bottom:6px" data-tip="Print every model's score under each prompt, highest first."><input type="checkbox" ${state.nums ? "checked" : ""}> Show scores</label>`);
    nums.querySelector("input").addEventListener("change", (e) => { state.nums = e.target.checked; S.setParams({ nums: state.nums ? "1" : "" }); detail(); });
    ctl.appendChild(nums);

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
        if (ps.length) shown.push({ t, ps, m: S.mean(ps.map((i) => scores.models[state.model][i])) });
      }
      const by = {
        written: (a, b) => a.t - b.t, level: (a, b) => tasks.level[a.t] - tasks.level[b.t] || a.t - b.t,
        high: (a, b) => b.m - a.m, low: (a, b) => a.m - b.m, name: (a, b) => tasks.task[a.t].localeCompare(tasks.task[b.t]),
      };
      shown.sort(by[state.sort] || by.written);
      const nPrompts = shown.reduce((s, x) => s + x.ps.length, 0);
      el.querySelector("#count").textContent = `${shown.length} ${shown.length === 1 ? "task" : "tasks"}, ${nPrompts.toLocaleString()} ${nPrompts === 1 ? "prompt" : "prompts"}`;
      el.querySelector("#scorehead").textContent = `Mean score, ${S.full(state.model)}`;
      const list = el.querySelector("#list");
      list.innerHTML = shown.map(({ t, ps, m }) => `<div class="row ${t === state.task ? "on" : ""}" data-t="${t}">${S.levelChip(tasks.level[t])}
          <div class="name">${S.esc(tasks.task[t])}<small>${S.esc(col("domain")[t])} · ${ps.length} prompts</small></div>
          <div class="score">${S.fmt(m)}</div></div>`).join("") || `<div class="note" style="padding:12px">No prompts match.</div>`;
      if (state.task === null || !shown.some((x) => x.t === state.task)) state.task = shown.length ? shown[0].t : null;
      list.querySelectorAll(".row").forEach((r) => r.classList.toggle("on", Number(r.dataset.t) === state.task));
      detail();
    }
    el.querySelector("#list").addEventListener("click", (e) => {
      const r = e.target.closest(".row"); if (!r) return;
      state.task = Number(r.dataset.t); state.prompt = null; S.setParams({ task: state.task, prompt: "" });
      el.querySelectorAll("#list .row").forEach((x) => x.classList.toggle("on", x === r));
      detail();
      if (S.narrow()) el.querySelector("#detail").scrollIntoView({ behavior: "smooth", block: "start" });
    });

    const LO = -0.25, HI = 1.25;
    const pos = (v) => `${(100 * (Math.min(HI, Math.max(LO, v)) - LO) / (HI - LO)).toFixed(2)}%`;
    // models of prompt i, highest score first, with ranks (ties share the better rank)
    const ranked = (i) => {
      const r = shownModels().map((m) => ({ m, v: scores.models[m][i] })).sort((a, b) => b.v - a.v);
      r.forEach((x, k) => { x.rank = k > 0 && r[k - 1].v.toFixed(2) === x.v.toFixed(2) ? r[k - 1].rank : k + 1; });
      return r;
    };
    function strip(i) {
      const dots = shownModels().filter((m) => m !== state.model).map((m) => `<div class="dot" style="left:${pos(scores.models[m][i])}" data-tip="${S.esc(S.full(m))}: ${S.fmt(scores.models[m][i])}"></div>`).join("");
      const f = scores.models[state.model][i];
      return `<div class="strip"><div class="axis"></div>${[0, 0.5, 1].map((v) => `<div class="lab" style="left:${pos(v)}">${v}</div>`).join("")}${dots}
        <div class="dot focus" style="left:${pos(f)}" data-tip="${S.esc(S.full(state.model))}: ${S.fmt(f)}"></div></div>`;
    }
    const numLine = (i) => `<div class="numline">${ranked(i).map((x) => `<span class="${x.m === state.model ? "me" : ""}">${S.esc(x.m)} ${S.fmt(x.v)}</span>`).join("")}</div>`;
    const scoreTable = (i) => {
      const r = ranked(i);
      return `<table class="tbl scoretbl"><thead><tr><th>Model</th><th class="num">Score</th><th class="num">Rank of ${r.length}</th></tr></thead><tbody>
        ${r.map((x) => `<tr class="${x.m === state.model ? "me" : ""}"><td>${S.esc(S.full(x.m))}</td><td class="num">${S.fmt(x.v)}</td><td class="num">${x.rank}</td></tr>`).join("")}</tbody></table>
        <p class="note">Rank 1 is the highest score. Equal scores share a rank.</p>`;
    };
    const PLAIN = {
      source_set: "Source", task_family: "Task family", complexity: "Complexity", difficulty: "Difficulty", subdomain: "Subdomain",
      planning_type: "Planning type", agency: "Who acts", temporal_horizon: "Time horizon", affected_scope: "Who is affected",
      urgency: "Urgency", reversibility: "Reversibility", uncertainty: "Uncertainty", coordination_load: "Coordination",
      scenario_type: "Scenario", scenario_realism: "Realism", primary_consequence: "Main consequence", plausible_experts: "Experts",
    };
    const LIMIT = 200;
    function prow(i) {
      const open = state.open.has(i);
      return `<div class="prow ${open ? "open" : ""} ${i === state.prompt ? "hl" : ""}" data-i="${i}" role="button" tabindex="0" aria-expanded="${open}">
        <div><div class="meta">${S.esc(prompts.registers[prompts.register[i]])} · ${S.esc(prompts.templates[prompts.template[i]].replace(/_/g, " "))}${spread[i] > DISAGREE ? ' · <span style="color:' + T.LEVELS[4] + '">models disagree</span>' : ""}</div>
          <div class="text">${S.esc(prompts.text[i])}</div></div>
        <div class="stripcell">${strip(i)}${state.nums ? numLine(i) : ""}<div class="more">${open ? "Hide scores ▲" : "All scores ▼"}</div></div>
        ${open ? `<div class="scores">${scoreTable(i)}</div>` : ""}</div>`;
    }
    function detail() {
      const d = el.querySelector("#detail");
      if (state.task === null) { d.innerHTML = ""; return; }
      const t = state.task;
      const entry = shown.find((x) => x.t === t);
      let ps = entry ? entry.ps : byTask[t];
      // keep a linked prompt on screen even past the first LIMIT
      if (state.prompt !== null && ps.includes(state.prompt) && ps.indexOf(state.prompt) >= LIMIT) ps = [state.prompt, ...ps.filter((i) => i !== state.prompt)];
      const meta = Object.entries(PLAIN).filter(([c]) => tasks.values[c]).map(([c, label]) => `<div><dt>${label}</dt><dd>${S.esc(String(tasks.values[c][t]).replace(/_/g, " "))}</dd></div>`).join("");
      d.innerHTML = `<div class="panel taskcard"><div style="display:flex;gap:10px;align-items:center">${S.levelChip(tasks.level[t], true)}<h3 style="margin:0">${S.esc(tasks.task[t])}</h3></div>
          <div class="note" style="margin-top:2px">Domain: ${S.esc(col("domain")[t])}</div><dl>${meta}</dl></div>
        <div class="panel"><div class="sub prowhead"><span>${ps.length} prompts${ps.length > LIMIT ? `, first ${LIMIT} shown` : ""}</span><span>Nine main models${main.includes(state.model) ? "" : " and " + S.esc(S.full(state.model))}, ${S.esc(S.full(state.model))} in blue</span></div>
        <div class="prows">${ps.slice(0, LIMIT).map(prow).join("")}</div></div>`;
    }
    const toggle = (row) => {
      const i = Number(row.dataset.i);
      if (state.open.has(i)) state.open.delete(i); else state.open.add(i);
      row.outerHTML = prow(i);
    };
    el.querySelector("#detail").addEventListener("click", (e) => {
      const row = e.target.closest(".prow"); if (!row) return;
      if (window.getSelection && String(window.getSelection()).length) return; // let people select prompt text
      toggle(row);
    });
    el.querySelector("#detail").addEventListener("keydown", (e) => {
      const row = e.target.closest(".prow"); if (!row || (e.key !== "Enter" && e.key !== " ")) return;
      e.preventDefault(); toggle(row);
      const again = el.querySelector(`.prow[data-i="${row.dataset.i}"]`); if (again) again.focus();
    });
    refresh();
    if (state.prompt !== null) {
      const row = el.querySelector(`.prow[data-i="${state.prompt}"]`);
      if (row) requestAnimationFrame(() => row.scrollIntoView({ block: "center" }));
    }
  },
};
