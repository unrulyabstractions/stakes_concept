// 1. Overview: one card per result, in the order of the paper's introduction.
STAKES.views.overview = {
  async render(el) {
    const S = STAKES, T = S.theme;
    const { cards } = await S.load("overview");
    const opens = {
      geometry: "Geometry", training: "Training and size", robustness: "Robustness", controlled: "Controlled sets",
      external: "External sets", steering: "Steering", behavior: "Behavior and triage",
    };
    const extra = { R4: ["external"], R5: ["behavior"], R6: ["behavior"] };
    el.innerHTML = `
      <div class="view-head"><div>
        <h2>What the paper finds</h2>
        <p class="lede">We read a ${S.term("stakes score")} from the activations of nine open language models.
        Each card states one result, shows its figure from the paper, and links to a view where you can explore the data behind it.</p>
      </div></div>
      <div class="howto">
        <div class="ramp-big">${T.LEVEL_NAMES.map((n, k) => `<div style="background:${T.LEVELS[k]};color:${T.levelInk(k)}">${T.LEVEL_SHORT[k]}<br><span style="font-weight:400">${n}</span></div>`).join("")}</div>
        <p><b>How to read this.</b> Every prompt belongs to a task with one of seven stakes ${S.term("level", "levels")}.
        Colour always runs from sand (very low) to oxblood (catastrophic), and the level name is always shown beside it.
        The model you pick is drawn in <b style="color:${T.ACCENT}">blue</b>; the other models stay grey.</p>
      </div>
      <div class="cards">${cards.map((c) => `
        <div class="card">
          <div class="tag">${c.id}</div>
          <div class="claim">${S.esc(c.claim)}</div>
          <div class="fig"><img loading="lazy" src="figures/${c.figure}.png" alt="Figure for ${c.id}"></div>
          <div class="nums">${c.numbers.map((n) => `<div><b>${S.esc(n.value)}</b><span>${S.esc(n.label)}</span></div>`).join("")}</div>
          <div class="go">${[c.view, ...(extra[c.id] || [])].map((v) => `<a href="#${v}">Explore in ${opens[v]} →</a>`).join("")}</div>
        </div>`).join("")}
      </div>`;
  },
};
