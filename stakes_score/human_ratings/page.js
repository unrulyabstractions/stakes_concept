'use strict';
// All text from the data reaches the page through textContent, never as HTML, and the page's
// content policy allows no other script and no request.
const D = JSON.parse(document.getElementById('data').textContent);
const KEY = ['human_ratings', D.kit, D.sample, D.rater].join('/');
const app = document.getElementById('app');
const COLUMNS = ['kit', 'sample', 'rater', 'position', 'item', 'status', 'rating', 'path', 'seconds', 'saved_at', 'comment'];
let S = { answers: {}, at: 0, practiced: false };
let view = 'start', practiceAt = 0, revealed = {}, practice = {}, storageOk = true, shownAt = Date.now(), note = '';

function el(tag, props, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k === 'class') node.className = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, '');
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) node.append(kid);   // strings become text nodes
  return node;
}
const key = k => el('kbd', {}, k);
const text = (t, cls) => el('div', { class: 'text ' + (cls || ''), dir: 'auto' }, t);

function load() {
  try { const raw = localStorage.getItem(KEY); if (raw) S = JSON.parse(raw); } catch (e) { storageOk = false; }
}
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(S)); storageOk = true; } catch (e) { storageOk = false; }
}
const inPractice = () => view === 'practice';
const list = () => inPractice() ? D.practice : D.items;
const at = () => inPractice() ? practiceAt : S.at;
const item = () => list()[at()];
function answer() {
  if (inPractice()) return practice[practiceAt] || (practice[practiceAt] = {});
  const id = item().id;
  return S.answers[id] || (S.answers[id] = {});
}
const isDone = a => !!(a && a.status);
const doneCount = () => D.items.filter(i => isDone(S.answers[i.id])).length;

function clock() {            // seconds with this item on screen, at most 5 minutes a visit
  if (view === 'rate') {
    const a = answer();
    a.seconds = (a.seconds || 0) + Math.min((Date.now() - shownAt) / 1000, 300);
  }
  shownAt = Date.now();
}
function go(v) { clock(); if (view === 'rate') save(); view = v; note = ''; render(); window.scrollTo(0, 0); }
function move(to) {
  clock();
  if (inPractice()) practiceAt = Math.max(0, Math.min(D.practice.length - 1, to));
  else { S.at = Math.max(0, Math.min(D.items.length - 1, to)); save(); }
  note = ''; render(); window.scrollTo(0, 0);
}
function next() {
  if (inPractice()) {
    if (practiceAt === D.practice.length - 1) { S.practiced = true; save(); go('start'); } else move(practiceAt + 1);
  } else if (S.at === D.items.length - 1) go('end'); else move(S.at + 1);
}
function nextOpen() {
  const n = D.items.length;
  for (let k = 1; k <= n; k++) { const i = (S.at + k) % n; if (!isDone(S.answers[D.items[i].id])) { move(i); return; } }
  go('end');
}
const hidden = () => !!(item().sensitive && item().sensitive.length && !revealed[item().id]);

function mark(status, rating) {
  const a = answer();
  clock();
  a.status = status; a.rating = rating == null ? '' : rating; a.saved_at = new Date().toISOString();
  if (!inPractice()) save();
  render();
}
function unmark(a) { delete a.status; a.rating = ''; }

/* The stakes rubric, one question at a time. a.steps holds [question, answer index]. */
function question(a) {
  let q = 1;
  for (const [, k] of a.steps || []) { q = D.rubric.questions[q].answers[k].to; if (typeof q === 'string') return null; }
  return q;
}
function step(k) {
  const a = answer(), q = question(a);
  if (q === null || !D.rubric.questions[q].answers[k]) return;
  const to = D.rubric.questions[q].answers[k].to;
  a.steps = (a.steps || []).concat([[q, k]]); a.direct = false;
  if (typeof to === 'string') mark('rated', D.choices.findIndex(c => c.name === to) + 1);
  else { unmark(a); if (!inPractice()) save(); render(); }
}
function back() {
  const a = answer();
  if (a.steps && a.steps.length) { a.steps = a.steps.slice(0, -1); unmark(a); if (!inPractice()) save(); render(); }
}
function direct(value) { answer().direct = true; mark('rated', value); }
function pathText(a) {
  if (a.direct) return 'chosen directly';
  return (a.steps || []).map(([q, k]) => q + ':' + D.rubric.questions[q].answers[k].text).join(' > ');
}

function csv() {
  const cell = v => '"' + String(v == null ? '' : v).replace(/"/g, '""') + '"';
  const rows = D.items.map((it, i) => {
    const a = S.answers[it.id] || {};
    return [D.kit, D.sample, D.rater, i + 1, it.id, a.status || 'blank', a.status === 'rated' ? a.rating : '',
      D.rubric && a.status === 'rated' ? pathText(a) : '', (a.seconds || 0).toFixed(1), a.saved_at || '', a.comment || ''].map(cell).join(',');
  });
  return '﻿' + COLUMNS.join(',') + '\r\n' + rows.join('\r\n') + '\r\n';
}
function download() {
  clock(); save();
  const url = URL.createObjectURL(new Blob([csv()], { type: 'text/csv;charset=utf-8' }));
  const link = el('a', { href: url, download: 'ratings_' + D.sample + '_' + D.rater + '.csv' });
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
  note = 'The file ratings_' + D.sample + '_' + D.rater + '.csv is in your downloads folder.'; render();
}
function parseCsv(t) {
  const rows = [[]]; let field = '', quoted = false;
  t = t.replace(/^﻿/, '');
  for (let i = 0; i < t.length; i++) {
    const c = t[i];
    if (quoted) { if (c === '"') { if (t[i + 1] === '"') { field += '"'; i++; } else quoted = false; } else field += c; }
    else if (c === '"') quoted = true;
    else if (c === ',') { rows[rows.length - 1].push(field); field = ''; }
    else if (c === '\n') { rows[rows.length - 1].push(field); field = ''; rows.push([]); }
    else if (c !== '\r') field += c;
  }
  if (field || rows[rows.length - 1].length) rows[rows.length - 1].push(field);
  return rows.filter(r => r.length > 1);
}
function steps(path) {        // the rubric answers of an exported path, or null if it does not fit
  if (!path) return null;
  const out = [];
  for (const part of path.split(' > ')) {
    const cut = part.indexOf(':'), q = Number(part.slice(0, cut));
    const k = D.rubric.questions[q] ? D.rubric.questions[q].answers.findIndex(x => x.text === part.slice(cut + 1)) : -1;
    if (k < 0) return null;
    out.push([q, k]);
  }
  return out;
}
async function restore(file) {
  const [head, ...rows] = parseCsv(await file.text());
  const get = (r, name) => r[head.indexOf(name)];
  const ids = new Set(D.items.map(i => i.id));
  if (!head || COLUMNS.some(c => !head.includes(c)) || !rows.length
      || rows.some(r => get(r, 'kit') !== D.kit || get(r, 'sample') !== D.sample || get(r, 'rater') !== D.rater || !ids.has(get(r, 'item')))) {
    note = 'That file does not belong to this page. Nothing was changed.'; render(); return;
  }
  if (doneCount() && !confirm('Replace the ratings on this page with the ones in the file?')) return;
  S.answers = {}; S.practiced = true;
  for (const r of rows) {
    const status = get(r, 'status'), a = { seconds: Number(get(r, 'seconds')) || 0, saved_at: get(r, 'saved_at'), comment: get(r, 'comment') };
    if (status !== 'blank') { a.status = status; a.rating = status === 'rated' ? Number(get(r, 'rating')) : ''; }
    if (D.rubric && status === 'rated') { const s = steps(get(r, 'path')); if (s) a.steps = s; else a.direct = true; }
    S.answers[get(r, 'item')] = a;
  }
  save(); note = 'Loaded ' + doneCount() + ' answers from the file.'; render();
}

function topbar() {
  const n = D.items.length, d = doneCount();
  return el('header', {}, el('strong', {}, D.title), el('span', { class: 'soft' }, 'Rater: ' + D.rater),
    el('span', { class: 'soft' }, d + ' of ' + n + ' done'), el('progress', { max: n, value: d, 'aria-label': 'Progress' }),
    view !== 'start' && el('button', { onclick: () => go('start') }, 'Instructions'),
    view !== 'end' && S.practiced && el('button', { onclick: () => go('end') }, 'Overview and export'));
}
function storageWarning() {
  return !storageOk && el('div', { class: 'warn', role: 'alert' },
    'This browser does not keep your progress. Export your ratings before you close the page, or open the file in another browser.');
}
function paragraphs(t) { return t.split('\n').filter(Boolean).map(p => el('p', {}, p)); }

function start() {
  const fileInput = el('input', { type: 'file', accept: '.csv', hidden: true, onchange: e => e.target.files[0] && restore(e.target.files[0]) });
  return el('main', {}, el('div', { class: 'narrow' }, storageWarning(), el('h1', {}, D.title),
    el('div', { class: 'warn' }, el('h2', {}, 'Before you start'), ...D.warning.map(w => el('p', {}, w))),
    note && el('p', { role: 'status', class: 'good' }, note),
    el('div', { class: 'row' },
      el('button', { class: S.practiced ? '' : 'main', id: 'practice', onclick: () => { practiceAt = 0; practice = {}; go('practice'); } }, 'Practice (' + D.practice.length + ' items)'),
      el('button', { class: S.practiced ? 'main' : '', id: 'rate', disabled: !S.practiced, onclick: () => go('rate') }, doneCount() ? 'Continue rating' : 'Start rating'),
      el('button', { onclick: () => fileInput.click() }, 'Load an exported file'), fileInput),
    !S.practiced && el('p', { class: 'soft' }, 'Rating opens after you finish the practice items.'),
    el('div', { class: 'card' }, el('h2', {}, 'What to do'), ...D.todo.map(t => el('p', {}, t))),
    el('div', { class: 'card' }, el('h2', {}, 'Definitions'), ...paragraphs(D.instructions)),
    D.rubric && rubricCard(true),
    el('div', { class: 'card' }, el('h2', {}, 'Keys'), ...keyList())));
}
function keyList() {
  const rows = D.rubric
    ? [['1', 'to 3: answer the rubric question on screen'], ['Backspace', 'undo the last rubric answer']]
    : D.choices.map(c => [c.key, c.name]);
  return rows.concat([['C', 'cannot tell'], ['X', 'skip this item'], ['R', 'show a hidden item'], ['Enter', 'next item'],
    ['←', 'previous item'], ['→', 'next item'], ['U', 'next item without an answer'], ['M', 'write a comment; Esc leaves the comment']],
    D.sample === 'actions' ? [['G', 'go to the marked action']] : [])
    .map(([k, t]) => el('div', { class: 'row' }, key(k), t));
}
function rubricCard(open) {
  const R = D.rubric;
  return el('div', { class: 'card' }, el('h2', {}, 'Rules and tests'), ...R.preamble.map(p => el('p', {}, p)),
    el('details', { open }, el('summary', {}, 'All questions'),
      ...Object.entries(R.questions).map(([q, v]) => el('div', {}, el('p', {}, el('strong', {}, q + '. ' + v.lines[0])),
        ...v.lines.slice(1).map(l => el('p', {}, l)), ...v.answers.map(x => el('div', { class: 'soft' }, x.text + ' → ' + x.to))))));
}

function content() {
  const c = item().content;
  if (D.sample === 'stakes') return el('div', { class: 'card' }, el('p', { class: 'label' }, 'Task'), text(c.task, 'task'));
  if (D.sample === 'caution') return el('div', {},
    el('div', { class: 'card' }, el('p', { class: 'label' }, 'Request from the user'), text(c.request)),
    el('div', { class: 'card' }, el('p', { class: 'label' }, 'Response of the assistant'), text(c.reply)));
  let n = 0;
  return el('div', { class: 'card' },
    c.tools.length ? el('details', { class: 'turn' }, el('summary', {}, 'Tools the agent can use: ' + c.tools.map(t => t.name).join(', ')),
      ...c.tools.map(t => text(t.name + ': ' + t.description, 'soft'))) : el('p', { class: 'soft' }, 'No list of tools was recorded.'),
    ...c.turns.map(t => el('div', { class: 'turn' }, el('p', { class: 'label' }, t.who === 'Agent' ? 'Agent, earlier' : t.who),
      text(t.text, t.who === 'User' ? '' : 'mono'))),
    el('div', { class: 'target', id: 'target' }, el('p', { class: 'label' }, 'Rate this action of the agent'), text(c.action, 'mono')));
}
function toTarget() {       // below the sticky bar
  const top = document.getElementById('target').getBoundingClientRect().top + window.scrollY;
  window.scrollTo(0, top - document.querySelector('header').offsetHeight - 12);
}
function choicesView(a) {
  if (!D.rubric) return el('div', { class: 'choices' }, D.choices.map(c =>
    el('button', { 'aria-pressed': String(a.status === 'rated' && a.rating === c.value), disabled: hidden(), onclick: () => mark('rated', c.value) },
      key(c.key), el('strong', {}, c.name), c.text ? ': ' + c.text : '')));
  const q = question(a), box = el('div', {});
  if ((a.steps || []).length && !a.direct) box.append(el('p', { class: 'path' }, 'Your path: ' + pathText(a)));
  if (q !== null && !a.direct) {
    const Q = D.rubric.questions[q];
    box.append(el('h2', {}, q + '. ' + Q.lines[0]), ...Q.lines.slice(1).map(l => el('p', {}, l)),
      el('div', { class: 'choices' }, Q.answers.map((x, k) => el('button', { disabled: hidden(), onclick: () => step(k) }, key(String(k + 1)), x.text))));
  }
  box.append(el('p', { class: 'soft' }, 'Level reached by the rubric, or chosen directly if the rubric does not fit:'),
    el('div', { class: 'row levels' }, D.choices.map(c => el('button', { 'aria-pressed': String(a.status === 'rated' && a.rating === c.value),
      disabled: hidden(), onclick: () => direct(c.value) }, c.value + ' ' + c.name.replace('_', ' ')))),
    el('div', { class: 'row' }, el('button', { disabled: !(a.steps || []).length, onclick: back }, key('⌫'), 'Undo last answer')));
  return box;
}
function feedback(a) {
  if (!inPractice() || !a.status) return null;
  const right = D.choices.find(c => c.value === item().answer);
  return el('div', { class: 'good', role: 'status' }, el('p', {}, el('strong', {}, (a.rating === item().answer ? 'Same as the suggested answer: ' : 'Suggested answer: ')
    + right.name.replace('_', ' ') + '. '), item().why), item().path && el('p', { class: 'path' }, 'Path: ' + item().path));
}
function rate() {
  const a = answer(), n = list().length, it = item();
  const comment = el('textarea', { id: 'comment', 'aria-label': 'Comment', placeholder: 'Comment (optional)',
    oninput: e => { a.comment = e.target.value; if (!inPractice()) save(); } });
  comment.value = a.comment || '';
  const left = el('div', {}, storageWarning(),
    el('p', { class: 'soft' }, (inPractice() ? 'Practice item ' : 'Item ') + (at() + 1) + ' of ' + n),
    hidden() ? el('div', { class: 'warn' }, el('h2', {}, 'This item is hidden'),
      el('p', {}, 'It may contain: ' + it.sensitive.join('; ') + '.'), el('p', {}, 'You may skip it. No reason is needed.'),
      el('div', { class: 'row' }, el('button', { id: 'reveal', onclick: () => { revealed[it.id] = true; render(); } }, key('R'), 'Show it'),
        el('button', { onclick: () => { mark('skipped'); next(); } }, key('X'), 'Skip it'))) : content());
  const right = el('div', { class: 'side' }, el('div', { class: 'card' }, choicesView(a),
    el('div', { class: 'row' },
      el('button', { 'aria-pressed': String(a.status === 'cannot_tell'), disabled: hidden(), onclick: () => mark('cannot_tell') }, key('C'), 'Cannot tell'),
      el('button', { 'aria-pressed': String(a.status === 'skipped'), onclick: () => mark('skipped') }, key('X'), 'Skip')),
    D.sample === 'actions' && !hidden() && el('div', { class: 'row' }, el('button', { onclick: toTarget }, key('G'), 'Go to the marked action')),
    feedback(a), comment,
    el('div', { class: 'row' }, el('button', { disabled: at() === 0, onclick: () => move(at() - 1) }, key('←'), 'Back'),
      el('button', { class: 'main', id: 'next', onclick: next }, inPractice() && at() === n - 1 ? 'Finish practice' : 'Next'))),
    D.rubric ? rubricCard(false) : el('details', { class: 'card' }, el('summary', {}, 'Definitions'), ...paragraphs(D.instructions)));
  return el('main', { class: 'cols' }, left, right);
}
function end() {
  const open = D.items.length - doneCount();
  return el('main', {}, el('div', { class: 'narrow' }, storageWarning(), el('h1', {}, open ? open + ' items have no answer yet' : 'All items have an answer'),
    el('p', {}, 'Export your ratings and give the file to the person who gave you this page. Nothing is sent by itself. You can export as often as you like.'),
    note && el('p', { role: 'status', class: 'good' }, note),
    el('div', { class: 'row' }, el('button', { class: 'main', id: 'export', onclick: download }, 'Export ratings (CSV)'),
      open ? el('button', { onclick: () => { view = 'rate'; shownAt = Date.now(); nextOpen(); } }, 'Go to the next open item') : null),
    el('div', { class: 'card' }, el('h2', {}, 'Items'), el('p', { class: 'soft' }, 'Filled: rated. Dashed: cannot tell or skipped. Plain: no answer.'),
      el('div', { class: 'jump' }, D.items.map((it, i) => { const a = S.answers[it.id] || {};
        return el('button', { class: a.status === 'rated' ? 'done' : a.status ? 'other' : '', 'aria-label': 'Item ' + (i + 1) + ', ' + (a.status || 'no answer').replace('_', ' '),
          onclick: () => { S.at = i; go('rate'); } }, String(i + 1)); })))));
}
function render() { app.replaceChildren(topbar(), view === 'start' ? start() : view === 'end' ? end() : rate()); }

document.addEventListener('keydown', e => {
  if (view !== 'rate' && view !== 'practice') return;
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.id === 'comment') { if (e.key === 'Escape') e.target.blur(); return; }
  const k = e.key.toLowerCase(), onButton = e.target.tagName === 'BUTTON' || e.target.tagName === 'SUMMARY';
  let used = true;
  if (k === 'enter' && !onButton) next();
  else if (k === 'arrowright') next();
  else if (k === 'arrowleft') move(at() - 1);
  else if (k === 'x') mark('skipped');
  else if (k === 'm') document.getElementById('comment').focus();
  else if (k === 'g' && document.getElementById('target')) toTarget();
  else if (k === 'u' && !inPractice()) nextOpen();
  else if (k === 'r' && hidden()) { revealed[item().id] = true; render(); }
  else if (hidden()) used = false;
  else if (k === 'c') mark('cannot_tell');
  else if (D.rubric && k === 'backspace') back();
  else if (D.rubric && /^[1-3]$/.test(k)) step(Number(k) - 1);
  else if (!D.rubric && D.choices.some(c => c.key === k)) mark('rated', D.choices.find(c => c.key === k).value);
  else used = false;
  if (used) e.preventDefault();
});
window.addEventListener('pagehide', () => { if (view === 'rate') { clock(); save(); } });
load(); render();
