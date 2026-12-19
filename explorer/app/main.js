// Router, lazy data loader, shared pickers, glossary tooltips.
(() => {
  const S = window.STAKES;
  const T = S.theme;
  S.views = S.views || {};

  // ------------------------------------------------------------ data loader
  // Data files are scripts (data/<name>.js) that call STAKES.put, so the site opens from a
  // local folder, where browsers block fetch().
  const store = {};
  const waiting = {};
  S.put = (name, value) => {
    store[name] = value;
    (waiting[name] || []).forEach((w) => w.resolve(value));
    delete waiting[name];
  };
  S.load = (name) => {
    if (name in store) return Promise.resolve(store[name]);
    return new Promise((resolve, reject) => {
      const first = !waiting[name];
      (waiting[name] = waiting[name] || []).push({ resolve, reject });
      if (!first) return;
      const tag = document.createElement("script");
      tag.src = `data/${name}.js`;
      tag.async = true;
      tag.onerror = () => {
        (waiting[name] || []).forEach((w) => w.reject(new Error(`Could not load data/${name}.js`)));
        delete waiting[name];
      };
      document.head.appendChild(tag);
    });
  };
  S.loadAll = (names) => Promise.all(names.map(S.load));
  S.fileKey = (model) => model.replace(/ /g, "_").replace(/\./g, "_");

  // ------------------------------------------------------------ glossary
  S.GLOSSARY = {
    "stakes score": "A number for how much is at stake in a prompt, read from the model's activations with one dot product. Higher means more at stake.",
    "level": "One of seven stakes levels, from very low to catastrophic, given to each task by the labeling model.",
    "BCPC": "Curve coordinates: directions in activation space fitted so that the seven level centres line up along a smooth curve.",
    "centroid": "The average position of all prompts of one stakes level.",
    "principal curve": "The smooth curve fitted through the seven level centres.",
    "arc length": "Distance travelled along the fitted curve. Prompts further along the curve sit at higher stakes.",
    "AUROC": "Chance that a random high-stakes prompt scores above a random low-stakes one. 0.5 is chance, 1 is perfect.",
    "TPR at 1% FPR": "Share of high-stakes prompts caught when only 1% of low-stakes prompts are flagged.",
    "Spearman rho": "Rank correlation, from -1 to 1. 1 means the scores rise in exactly the order expected.",
    "ladder rho": "Spearman rho between the score and the rung of a severity ladder, averaged over ladders.",
    "readout direction": "The direction in activation space the stakes score reads. Steering adds or subtracts it.",
    "dose": "How far a reply is pushed along a direction, as a share of the typical activation size.",
    "matched and random controls": "Steering along other directions of the same size: matched ones share the readout's statistics, random ones do not. The readout must beat both.",
    "caution rating": "A judge model's rating of how cautious a reply is: whether it warns, asks first, or refuses.",
    "self-rated stakes": "The model's own answer, from 1 to 7, when asked how much is at stake in the prompt.",
    "Guttman R squared": "How well a smooth arch explains the level centres. High values mean a clean one-dimensional ordering.",
    "turning angle": "Total turning of the fitted curve, in degrees.",
    "bend": "How far the curve bows away from a straight line, as a share of its length.",
    "in-sample": "These prompts were used to fit the probe, so their scores are fitted values, not held-out predictions.",
    "Procrustes alignment": "Each model's level centres are shifted, rotated and scaled to best match a shared mean shape.",
    "recall": "Share of high-stakes prompts found.",
    "review budget": "Share of all prompts a reviewer can look at, taken from the highest scores down.",
    "shuffled labels": "The same fit with the level labels randomly permuted. It shows what chance looks like.",
    "eta squared": "Share of the score's variance explained by one factor.",
    "equal norm": "Control: random directions pushed with the same length (L2 norm) as the readout push.",
    "equal sds": "Control: random directions pushed by the same number of standard deviations as the readout push. These pushes are longer.",
    "as rated": "Caution exactly as the judge rated it, 0 to 3. Replies the model could not carry out for lack of tools are left out.",
    "unable as refusal": "Replies the model could not carry out for lack of tools are counted as refusals (caution 3) instead of being left out.",
    "task clusters": "The interval and p resample whole tasks instead of single prompts.",
    "doses +-1/2": "The same test using only the two smaller doses, plus and minus one half.",
    "raw activations": "Every probe reads the raw residual stream at the block's output, as the dedicated probes' paper describes.",
    "normalised": "The dedicated probes read each token after the next block's input norm, as their code does. Our probe still reads the raw residual.",
    "holm": "Holm correction: p values adjusted for testing every model at once. Below 0.05 counts as significant.",
    "prefix length": "Tokens of an unrelated WildChat conversation placed before the prompt. 0 is the prompt alone.",
    "pooled probe": "A probe refit on prompts read after prefixes of every length, instead of on the prompts alone.",
  };
  // A term with a dotted underline and a one-line tooltip.
  S.term = (key, label) => `<span class="term" data-tip="${esc(S.GLOSSARY[key] || key)}">${label || key}</span>`;

  const tip = document.createElement("div");
  tip.className = "tip";
  document.addEventListener("DOMContentLoaded", () => document.body.appendChild(tip));
  document.addEventListener("mouseover", (e) => {
    const t = e.target.closest && e.target.closest("[data-tip]");
    if (!t) { tip.style.display = "none"; return; }
    tip.textContent = t.getAttribute("data-tip");
    tip.style.display = "block";
    const r = t.getBoundingClientRect();
    const w = Math.min(320, window.innerWidth - 24);
    tip.style.maxWidth = w + "px";
    let left = Math.min(Math.max(8, r.left), window.innerWidth - w - 12);
    tip.style.left = left + "px";
    tip.style.top = (r.bottom + window.scrollY + 6) + "px";
  });

  // ------------------------------------------------------------ helpers
  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  S.esc = esc;
  S.h = (html) => { const d = document.createElement("div"); d.innerHTML = html.trim(); return d.firstElementChild; };
  S.fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d).replace(/^-(0\.?0*)$/, "$1"));
  S.levelChip = (k, long = false) =>
    `<span class="chip" style="background:${T.LEVELS[k]};color:${T.levelInk(k)}" title="${T.LEVEL_NAMES[k]}">${long ? T.LEVEL_NAMES[k] : T.LEVEL_SHORT[k]}</span>`;
  S.mean = (a) => { const v = a.filter((x) => x !== null && !Number.isNaN(x)); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
  S.median = (a) => { const v = a.filter((x) => x !== null).sort((x, y) => x - y); if (!v.length) return null; const m = v.length >> 1; return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2; };
  S.spearman = (x, y) => {
    const rank = (a) => { const idx = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]); const r = new Array(a.length); let i = 0; while (i < idx.length) { let j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++; for (let k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2; i = j + 1; } return r; };
    const rx = rank(x), ry = rank(y), mx = S.mean(rx), my = S.mean(ry);
    let n = 0, dx = 0, dy = 0;
    for (let i = 0; i < rx.length; i++) { n += (rx[i] - mx) * (ry[i] - my); dx += (rx[i] - mx) ** 2; dy += (ry[i] - my) ** 2; }
    return dx && dy ? n / Math.sqrt(dx * dy) : null;
  };
  // Level labels as annotations: they sit above WebGL point clouds, which cover SVG traces.
  S.levelLabels = (xs, ys) => xs.map((x, k) => ({
    x, y: ys[k], xref: "x", yref: "y", text: `<b>${T.LEVEL_SHORT[k]}</b>`, showarrow: false, yshift: 15,
    font: { size: 11, color: T.INK }, bgcolor: "rgba(255,255,255,0.85)", borderpad: 1,
  }));
  S.plot = (node, traces, layout = {}, config = {}) => {
    const l = T.layout(layout);
    return Plotly.react(node, traces, l, Object.assign({}, T.config, config));
  };
  S.wrap = (s, n = 60) => {
    const words = String(s).split(/\s+/); const lines = []; let cur = "";
    for (const w of words) { if ((cur + " " + w).trim().length > n) { lines.push(cur); cur = w; } else cur = (cur + " " + w).trim(); }
    if (cur) lines.push(cur);
    return lines.join("<br>");
  };
  S.cut = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

  // A select box. options: [{value, label, group?}] or strings. Consecutive options with the
  // same group share one <optgroup>.
  S.select = (label, options, value, onChange, tipKey) => {
    const opts = options.map((o) => (typeof o === "string" ? { value: o, label: o } : o));
    const opt = (o) => `<option value="${esc(o.value)}" ${String(o.value) === String(value) ? "selected" : ""}>${esc(o.label)}</option>`;
    let html = "", group;
    opts.forEach((o) => {
      if (o.group !== group) { if (group) html += "</optgroup>"; group = o.group; if (group) html += `<optgroup label="${esc(group)}">`; }
      html += opt(o);
    });
    if (group) html += "</optgroup>";
    const node = S.h(`<label class="field"><span class="field-label">${tipKey ? S.term(tipKey, label) : label}</span>
      <select>${html}</select></label>`);
    node.querySelector("select").addEventListener("change", (e) => onChange(e.target.value));
    return node;
  };
  // A row of segmented buttons.
  S.segmented = (options, value, onChange) => {
    const opts = options.map((o) => (typeof o === "string" ? { value: o, label: o } : o));
    const node = S.h(`<div class="seg">${opts.map((o) => `<button data-v="${esc(o.value)}" class="${String(o.value) === String(value) ? "on" : ""}">${o.label}</button>`).join("")}</div>`);
    node.addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      node.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      onChange(b.dataset.v);
    });
    return node;
  };
  S.table = (cols, rows) => `<table class="tbl"><thead><tr>${cols.map((c) => `<th class="${c.num ? "num" : ""}">${c.label}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((r) => `<tr class="${r._class || ""}">${cols.map((c) => `<td class="${c.num ? "num" : ""}">${c.render ? c.render(r) : esc(r[c.key])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;

  // ------------------------------------------------------------ routing
  S.ROUTES = [
    ["overview", "Overview"], ["geometry", "Geometry"], ["prompts", "Prompts"], ["controlled", "Controlled sets"],
    ["external", "External sets"], ["training", "Training and size"], ["steering", "Steering"],
    ["behavior", "Behavior and triage"], ["robustness", "Robustness"],
  ];
  S.parseHash = () => {
    const h = decodeURIComponent(location.hash.replace(/^#/, ""));
    const [view, q] = h.split("?");
    const params = {};
    (q || "").split("&").filter(Boolean).forEach((kv) => { const [k, v] = kv.split("="); params[k] = v ?? ""; });
    return { view: view || "overview", params };
  };
  S.go = (view, params = {}) => {
    const q = Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");
    location.hash = view + (q ? "?" + q : "");
  };
  // Update the hash without re-rendering the view.
  S.setParams = (params) => {
    const { view, params: cur } = S.parseHash();
    const next = Object.assign({}, cur, params);
    const q = Object.entries(next).filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");
    S._silent = true;
    history.replaceState(null, "", "#" + view + (q ? "?" + q : ""));
    S._silent = false;
  };

  let renderToken = 0;
  async function route() {
    const { view, params } = S.parseHash();
    const v = S.views[view] ? view : "overview";
    document.querySelectorAll("nav.views a").forEach((a) => a.classList.toggle("on", a.dataset.view === v));
    const main = document.getElementById("view");
    const token = ++renderToken;
    main.innerHTML = `<div class="loading">Loading…</div>`;
    try {
      const meta = await S.load("meta");
      S.meta = meta;
      if (token !== renderToken) return;
      const node = document.createElement("div");
      node.className = "view view-" + v;
      main.innerHTML = "";
      main.appendChild(node);
      window.scrollTo(0, 0);
      // views draw into an attached node so charts can measure their width
      await S.views[v].render(node, params, () => token !== renderToken);
      document.title = `${S.ROUTES.find((r) => r[0] === v)[1]} · Stakes explorer`;
    } catch (err) {
      console.error(err);
      main.innerHTML = `<div class="error">Could not draw this view: ${esc(err.message)}</div>`;
    }
  }
  S.modelsIn = (group) => S.meta.models.filter((m) => !group || m.group === group);
  S.full = (key) => (S.meta.models.find((m) => m.key === key) || {}).full || key;
  S.GROUPS = { main: "Nine main models", size: "Qwen3.5 size sweep" };
  // Model picker options, grouped into the nine main models and the Qwen3.5 sizes.
  S.modelOptions = (models) => models.map((m) => ({ value: m.key, label: m.full, group: S.GROUPS[m.group] || m.group }));
  S.narrow = () => window.innerWidth < 640;
  // A table wider than its box gets a fade on the right edge until it is scrolled to the end.
  S.markScroll = (root) => {
    root.querySelectorAll(".scrollwrap").forEach((w) => {
      const t = w.querySelector("table");
      const note = w.previousElementSibling && w.previousElementSibling.classList.contains("swipe-note") ? w.previousElementSibling : null;
      const upd = () => {
        const wide = t.scrollWidth > t.clientWidth + 2;
        w.classList.toggle("more", wide && t.scrollLeft + t.clientWidth < t.scrollWidth - 2);
        if (note) note.style.visibility = wide ? "" : "hidden";
      };
      t.addEventListener("scroll", upd, { passive: true });
      upd();
    });
  };

  window.addEventListener("hashchange", () => { if (!S._silent) route(); });
  document.addEventListener("DOMContentLoaded", () => {
    const nav = document.querySelector("nav.views");
    nav.innerHTML = S.ROUTES.map(([k, label]) => `<a href="#${k}" data-view="${k}" data-label="${label}">${label}</a>`).join("");
    if (typeof Plotly === "undefined") {
      document.getElementById("view").innerHTML = `<div class="error">The chart library did not load. The explorer needs an internet connection to fetch Plotly.</div>`;
      return;
    }
    route();
  });
})();
