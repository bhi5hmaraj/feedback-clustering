'use strict';
const $ = id => document.getElementById(id);
// Every text on these pages comes from strangers, so it only ever goes in as text, never as HTML.
const el = (tag, props = {}, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; };
const project = location.pathname.split('/')[2], here = `projects/${project}`;
const day = v => new Date(v).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
const count = (n, one) => `${n.toLocaleString()} ${one}${n === 1 ? '' : 's'}`;
const dollars = n => `$${n.toFixed(2)}`;

async function api(method, path, body, headers = {}) {
  const isForm = body instanceof FormData;
  const r = await fetch('/api/v1/' + path, {
    method, headers: { ...(body && !isForm && { 'Content-Type': 'application/json' }), ...headers },
    body: body && !isForm ? JSON.stringify(body) : body,
  });
  if (r.status === 401) { location.href = '/login'; return new Promise(() => {}); }
  const got = await r.json().catch(() => null);
  if (!r.ok) throw new Error(got?.error?.message ?? 'The server gave no good answer. Try again.');
  return got;
}
function say(text, isError) { $('say').className = isError ? 'error' : 'soft'; $('say').textContent = text; }
// Does the work of a button or a form once, and says when it fails.
async function run(button, work) {
  if (button) button.disabled = true;
  try { say(''); await work(); } catch (e) { say(e.message, true); } finally { if (button) button.disabled = false; }
}
function onSubmit(form, work) {
  form.onsubmit = e => { e.preventDefault(); run(form.querySelector('button:not([type=button])'), () => work(Object.fromEntries(new FormData(form)))); };
}
const button = (text, work, className = 'outline') => { const b = el('button', { type: 'button', className, textContent: text, onclick: () => run(b, work) }); return b; };
const options = (select, values, chosen) => { select.replaceChildren(...values.map(([value, text]) => el('option', { value, textContent: text }))); if (chosen !== undefined) select.value = chosen; };
const lines = (list, rows, empty) => list.replaceChildren(...(rows.length ? rows : [el('li', { className: 'soft', textContent: empty })]));
// A secret that the server shows only once.
function showOnce(place, words, ...texts) {
  place.replaceChildren(el('div', { className: 'once' }, words, ...texts.map(t => el('pre', { textContent: t })), button('Copy', async () => { await navigator.clipboard.writeText(texts.at(-1)); say('Copied.'); })));
}

const menu = on => { $('side').classList.toggle('open', on); $('menu').setAttribute('aria-expanded', on); if (on) $('side').querySelector('a,button').focus(); };
$('menu').onclick = () => menu(true);
document.addEventListener('click', e => { if ($('side').classList.contains('open') && !$('side').contains(e.target) && e.target !== $('menu')) menu(false); });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && $('side').classList.contains('open')) { menu(false); $('menu').focus(); } });
