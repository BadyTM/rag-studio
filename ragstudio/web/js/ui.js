// Shared components.

import { html, useState } from '../vendor/preact-htm.module.js';
import { t, has } from './i18n.js';
import { api } from './api.js';

export function Header({ title, children }) {
  return html`
    <header class="header">
      <h1>${title}</h1>
      <span class="spacer"></span>
      ${children}
    </header>`;
}

export function Empty({ icon, heading, body, children }) {
  return html`
    <div class="empty">
      <div class="icon" aria-hidden="true">${icon}</div>
      <h2>${heading}</h2>
      <p>${body}</p>
      ${children}
    </div>`;
}

export function Stat({ value, label }) {
  return html`<div class="panel stat"><div class="value num">${value}</div><div class="label">${label}</div></div>`;
}

// Toasts: info ones go away by themselves, errors stay until dismissed.
export function Toasts({ toasts, onDismiss }) {
  return html`
    <div class="toasts" role="status" aria-live="polite">
      ${toasts.map((toast) => html`
        <div class=${`toast ${toast.kind}`} key=${toast.id}>
          <div class="toast-body">
            <div>${toast.text}</div>
            ${toast.details?.length ? html`<ul>${toast.details.map((d) => html`<li>${d}</li>`)}</ul>` : null}
          </div>
          <button class="close" aria-label=${t('common.close')} onClick=${() => onDismiss(toast.id)}>×</button>
        </div>`)}
    </div>`;
}

// The UTF-16 position the browser reports, as a code-point position the backend uses.
export function codePoints(text, utf16Offset) {
  let count = 0;
  for (let i = 0; i < utf16Offset; count++) i += text.codePointAt(i) > 0xffff ? 2 : 1;
  return count;
}

// The backend's code-point positions as UTF-16 positions for String.slice: an array
// indexed by code point, or null when the text has no characters beyond U+FFFF and
// the two are the same.
export function utf16Offsets(text) {
  if (!/[\uD800-\uDBFF]/.test(text)) return null;
  const map = [];
  let position = 0;
  for (const char of text) {
    map.push(position);
    position += char.length;
  }
  map.push(position);
  return map;
}

// A backend error code as a sentence. Codes are namespaced: llm.*, embed.*, config.*,
// or a plain pipeline code; anything without a sentence of its own says so with its code.
export function errorText(code, params = {}) {
  const [space, rest] = code.includes('.') ? [code.slice(0, code.indexOf('.')), code.slice(code.indexOf('.') + 1)] : ['', code];
  const key = { llm: `llmError.${rest}`, embed: `embedError.${rest}`, config: 'pipelineError.config' }[space]
    ?? `pipelineError.${code}`;
  // A message that names a detail the caller does not have (a failed run keeps its code only).
  if (has(`${key}_plain`) && !Object.keys(params ?? {}).length) return t(`${key}_plain`);
  return has(key) ? t(key, params) : t('error.request', { code });
}

// Which sections are collapsed, by section id. Kept in the `ui.collapsed` setting: the
// window starts with fresh browser storage every time, so localStorage would forget it.
let collapsedSections = {};

export function initCollapsed(sections) {
  collapsedSections = { ...(sections ?? {}) };
}

// [collapsed, setCollapsed] for the section `id`, remembered across restarts.
export function useCollapsed(id) {
  const [collapsed, setCollapsed] = useState(() => Boolean(collapsedSections[id]));
  const set = (next) => {
    setCollapsed(next);
    if (Boolean(collapsedSections[id]) === next) return;
    collapsedSections = { ...collapsedSections, [id]: next };
    api.put('/api/settings/ui.collapsed', { value: collapsedSections }).catch(() => { /* not remembered */ });
  };
  return [collapsed, set];
}

// A section of a parameters panel; the whole header row toggles it, and a collapsed
// group shows `summary` (its current values) in place of its controls.
export function Group({ id, title, tag, tone = 'warn', summary, children }) {
  const [collapsed, setCollapsed] = useCollapsed(id);
  const toggle = () => setCollapsed(!collapsed);
  const bodyId = `group-${id.replace(/\W/g, '-')}`;
  return html`
    <div class=${`param-group ${collapsed ? 'collapsed' : ''}`}>
      <h2>
        <button class="group-toggle" aria-expanded=${!collapsed} aria-controls=${bodyId} onClick=${toggle}>
          <span class="group-head">
            <span class="group-title"><span class="chevron" aria-hidden="true">▾</span>${title}</span>
            ${tag ? html`<span class=${`pill ${tone} tag`}>${tag}</span>` : null}
          </span>
          ${collapsed && summary ? html`<span class="group-summary num">${summary}</span>` : null}
        </button>
      </h2>
      ${collapsed ? null : html`<div class="param-body" id=${bodyId}>${children}</div>`}
    </div>`;
}
