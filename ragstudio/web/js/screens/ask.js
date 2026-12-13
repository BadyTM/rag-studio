// Ask: questions across the whole library, in conversations, with every claim cited to
// PDF, page and passage.

import { html, useState, useEffect, useRef } from '../../vendor/preact-htm.module.js';
import { api } from '../api.js';
import { t, has, language, formatNumber, formatMoney } from '../i18n.js';
import { errorText } from '../ui.js';
import { shared } from '../state.js';
import { PageViewer } from './library.js';
import { AnswerOptions } from './models.js';
import { CITATION, numbersIn, sourceLabel } from './playground.js';

const SEARCH_DEBOUNCE_MS = 250;
const SNIPPET_CHARS = 220;

// Survives switching screens within a session.
const remembered = { id: null, sourcesOpen: true, draft: null };

// The answer being written. It belongs to the session, not to the screen: leaving Ask
// mid-answer unmounts the screen, and the screen that comes back picks the stream up
// again. `view` is whichever Ask screen is mounted, or null while none is.
const live = { pending: null, streamId: null, view: null };

function updatePending(update) {
  live.pending = typeof update === 'function' ? update(live.pending) : update;
  live.view?.setPending(live.pending);
}

function askError(code, params) {
  return has(`askError.${code}`) ? t(`askError.${code}`, params) : errorText(code, params);
}

function relative(iso) {
  const seconds = (Date.parse(iso) - Date.now()) / 1000;
  const format = new Intl.RelativeTimeFormat(language(), { numeric: 'auto' });
  for (const [unit, size] of [['year', 31536000], ['month', 2592000], ['week', 604800], ['day', 86400], ['hour', 3600], ['minute', 60]]) {
    if (Math.abs(seconds) >= size) return format.format(Math.round(seconds / size), unit);
  }
  return format.format(0, 'minute');
}

function configLabel(label) {
  return label === 'playground' || label === 'defaults' ? t(`ask.config.${label}`) : label;
}

function newStreamId() {
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function AskScreen({ version, settings, onJob, onError }) {
  const [conversations, setConversations] = useState(null);
  const [query, setQuery] = useState('');
  const [id, setId] = useState(remembered.id);
  const [detail, setDetail] = useState(null);             // {conversation, messages}
  const [draft, setDraft] = useState(remembered.draft);   // settings of a conversation not created yet
  const [documents, setDocuments] = useState([]);
  const [models, setModels] = useState(null);
  const [pending, setPending] = useState(live.pending);   // the question being answered: {question, condensed, sources, text}
  const [selected, setSelected] = useState(null);         // {messageId, n} or {passage}
  const [sourcesOpen, setSourcesOpen] = useState(remembered.sourcesOpen);
  const [status, setStatus] = useState(null);
  const [confirm, setConfirm] = useState(null);
  const [problem, setProblem] = useState(null);
  const created = useRef(null);      // a conversation made by sending: already loaded, not to fetch again
  const end = useRef();

  remembered.id = id;
  remembered.sourcesOpen = sourcesOpen;
  remembered.draft = draft;

  // Registered on every render, so the stream always reaches the current closures.
  useEffect(() => {
    const view = { setPending, setProblem, finish };
    live.view = view;
    return () => { if (live.view === view) live.view = null; };
  });

  function loadList() {
    return api.get(`/api/conversations${query.trim() ? `?q=${encodeURIComponent(query.trim())}` : ''}`)
      .then((found) => setConversations(found.conversations), onError);
  }

  useEffect(() => {
    api.get('/api/documents').then((found) => setDocuments(found.documents), onError);
    api.get('/api/models').then(setModels, () => {});
  }, [version]);
  useEffect(() => {
    const timer = setTimeout(loadList, SEARCH_DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [query, version]);

  // A new conversation starts from the active configuration (or the defaults).
  useEffect(() => {
    if (id !== null || draft) return;
    const active = settings['pipeline.active'];
    if (active) setDraft({ config: active.config, label: active.label, doc_ids: null });
    else api.get('/api/pipeline/defaults').then((config) => setDraft({ config, label: 'defaults', doc_ids: null }), onError);
  }, [id, draft]);

  useEffect(() => {
    setSelected(null);
    setProblem(null);
    setConfirm(null);
    if (id === null) { setDetail(null); return; }
    if (created.current === id) { created.current = null; return; }
    setDetail(null);       // never show (or change) one conversation under another's id while it loads
    api.get(`/api/conversations/${id}`).then((found) => {
      setDetail(found);
      const last = [...found.messages].reverse().find((m) => m.role === 'assistant');
      if (last) setSelected({ messageId: last.id, n: null });
    }, (error) => { setId(null); onError(error); });
  }, [id]);

  const current = detail?.conversation ?? (id === null ? draft : null);
  const configJson = current ? JSON.stringify([current.config, current.doc_ids]) : null;
  useEffect(() => {
    setStatus(null);
    if (!current) return;
    api.post('/api/index/status', { config: current.config }).then(setStatus, () => {});
  }, [configJson, version]);

  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }); }, [detail?.messages.length, pending?.text, pending?.sources]);

  async function change(fields) {
    if (id === null) {
      setDraft({ ...draft, ...fields, ...(fields.generation ? {
        config: { ...draft.config, generation: { ...draft.config.generation, ...fields.generation } } } : {}) });
      return;
    }
    try {
      const body = fields.doc_ids === null ? { all_documents: true } : fields;
      const { conversation } = await api.put(`/api/conversations/${id}`, body);
      setDetail({ ...detail, conversation });
      loadList();
    } catch (error) {
      onError(error);
    }
  }

  async function send(question, confirmed = false) {
    setProblem(null);
    setConfirm(null);
    let conversationId = id;
    try {
      if (conversationId === null) {
        const { conversation } = await api.post('/api/conversations', {
          config: draft.config, label: draft.label, doc_ids: draft.doc_ids });
        conversationId = conversation.id;
        created.current = conversation.id;
        setDetail({ conversation, messages: [] });
        setId(conversation.id);
        setDraft(null);
      }
      live.streamId = newStreamId();
      updatePending({ question, condensed: null, sources: null, text: '' });
      let finished = null;
      await api.stream(`/api/conversations/${conversationId}/ask`, { question, confirmed, stream_id: live.streamId }, (event) => {
        if (event.type === 'condensed') updatePending((p) => ({ ...p, condensed: event.question }));
        else if (event.type === 'sources') updatePending((p) => ({ ...p, sources: event.sources }));
        else if (event.type === 'delta') updatePending((p) => ({ ...p, text: p.text + event.text }));
        else if (event.type === 'done') finished = event;
        else if (event.type === 'error') live.view?.setProblem({ code: event.code });
      });
      // With no Ask screen mounted there is nothing to update: the next one loads the stored answer.
      await live.view?.finish(conversationId, finished);
    } catch (error) {
      if (error.code === 'confirm_required') setConfirm({ question, estimate: error.params.estimate });
      else live.view?.setProblem(error);
      return false;
    } finally {
      updatePending(null);
      live.streamId = null;
    }
    return true;
  }

  // Also after an error event: the question itself was stored and belongs on screen.
  async function finish(conversationId, finished) {
    if (conversationId !== id) return;
    const { conversation, messages } = await api.get(`/api/conversations/${conversationId}`);
    setDetail({ conversation, messages });
    if (finished) setSelected({ messageId: finished.message.id, n: finished.message.citations?.[0]?.n ?? null });
    loadList();
  }

  function stop() {
    if (live.streamId) api.post('/api/ask/stop', { stream_id: live.streamId }).catch(() => {});
  }

  async function remove(conversationId) {
    try {
      await api.del(`/api/conversations/${conversationId}`);
      if (conversationId === id) setId(null);
      loadList();
    } catch (error) {
      onError(error);
    }
  }

  function buildIndex() {
    api.post('/api/index/build', { config: current.config }).then((started) => onJob(started.job), onError);
  }

  const messages = detail?.messages ?? [];
  const last = messages[messages.length - 1];
  const questionShown = pending && last?.role === 'user' && last.text === pending.question;
  const selectedMessage = selected?.messageId ? messages.find((m) => m.id === selected.messageId) : null;

  return html`
    <div class=${`ask ${sourcesOpen ? 'with-sources' : ''}`}>
      <${ConversationList} conversations=${conversations} current=${id} query=${query} onQuery=${setQuery}
                           onSelect=${(cid) => { if (!pending) setId(cid); }}
                           onNew=${() => { if (!pending) { setId(null); setDraft(null); } }} />
      <section class="chat">
        <${ChatHead} conversation=${detail?.conversation} sourcesOpen=${sourcesOpen} onSources=${() => setSourcesOpen(!sourcesOpen)}
                     onRename=${(title) => change({ title })} onDelete=${() => remove(id)} busy=${Boolean(pending)} />
        <div class="messages">
          ${!messages.length && !pending ? html`
            <div class="ask-empty">
              <div class="icon" aria-hidden="true">☷</div>
              <h2>${t('screen.ask.empty.heading')}</h2>
              <p>${t('screen.ask.empty.body')}</p>
            </div>` : null}
          ${messages.map((m) => m.role === 'user'
            ? html`<div class="bubble user">${m.text}</div>`
            : html`<${Answer} message=${m} selected=${selected} onCite=${(n) => { setSelected({ messageId: m.id, n }); setSourcesOpen(true); }}
                               onShow=${() => setSelected({ messageId: m.id, n: null })}
                               onPassage=${(passage) => { setSelected({ passage }); setSourcesOpen(true); }} />`)}
          ${pending ? html`
            ${questionShown ? null : html`<div class="bubble user">${pending.question}</div>`}
            <${Streaming} pending=${pending} />` : null}
          <div ref=${end}></div>
        </div>
        ${status && current ? html`<${IndexNotice} status=${status} config=${current.config} onBuild=${buildIndex} />` : null}
        ${problem ? html`<div class="notice error">${askError(problem.code, problem.params)}</div>` : null}
        ${confirm ? html`<${ConfirmNotice} estimate=${confirm.estimate} onCancel=${() => setConfirm(null)}
                                          onRun=${() => send(confirm.question, true)} />` : null}
        <${Composer} current=${current} documents=${documents} models=${models} busy=${Boolean(pending)}
                     onSend=${send} onStop=${stop} onChange=${change} settings=${settings} />
      </section>
      ${sourcesOpen ? html`
        <${SourcesColumn} message=${selectedMessage} selected=${selected} onSelect=${setSelected} onError=${onError}
                          onClose=${() => setSourcesOpen(false)} />` : null}
    </div>`;
}

function ConversationList({ conversations, current, query, onQuery, onSelect, onNew }) {
  return html`
    <nav class="conversations" aria-label=${t('ask.conversations')}>
      <button class="btn" onClick=${onNew}>${t('ask.new')}</button>
      <input type="search" value=${query} placeholder=${t('ask.search')} aria-label=${t('ask.search')}
             onInput=${(e) => onQuery(e.target.value)} />
      <div class="conversation-list">
        ${conversations === null ? html`<div class="faint pad">${t('doc.loading')}</div>`
          : !conversations.length ? html`<div class="faint pad">${t(query ? 'ask.noMatches' : 'ask.noConversations')}</div>`
          : conversations.map((c) => html`
            <button class="conversation" aria-current=${c.id === current ? 'true' : null} onClick=${() => onSelect(c.id)}>
              <span class="conversation-title">${c.title || t('ask.untitled')}</span>
              <span class="conversation-date">${relative(c.updated_at)}</span>
            </button>`)}
      </div>
    </nav>`;
}

function ChatHead({ conversation, sourcesOpen, onSources, onRename, onDelete, busy }) {
  const [editing, setEditing] = useState(false);
  const [confirming, setConfirming] = useState(false);
  useEffect(() => { setEditing(false); setConfirming(false); }, [conversation?.id]);
  return html`
    <div class="chat-head">
      ${conversation && editing ? html`
        <input class="title-input" value=${conversation.title} aria-label=${t('ask.rename')} maxlength="120"
               ref=${(el) => el && el.focus()}
               onKeyDown=${(e) => { if (e.key === 'Enter') { onRename(e.target.value); setEditing(false); } if (e.key === 'Escape') setEditing(false); }}
               onBlur=${(e) => { onRename(e.target.value); setEditing(false); }} />`
        : html`<h1 class="chat-title" title=${conversation ? t('ask.rename') : ''}
                   onClick=${() => conversation && setEditing(true)}>${conversation?.title || t('ask.untitled')}</h1>`}
      <span class="spacer"></span>
      ${conversation ? html`
        <button class="link danger" disabled=${busy} onClick=${() => (confirming ? onDelete() : setConfirming(true))}
                onBlur=${() => setConfirming(false)}>${t(confirming ? 'ask.deleteConfirm' : 'ask.delete')}</button>` : null}
      <button class="link" aria-pressed=${sourcesOpen} onClick=${onSources}>${t(sourcesOpen ? 'ask.hideSources' : 'ask.showSources')}</button>
    </div>`;
}

// Answer text with citation numbers as buttons; numbers without a source are marked, never invented.
function Cited({ text, citations, sources, selectedN, onCite }) {
  const known = new Set((citations ?? sources ?? []).map((c) => c.n));
  const parts = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    parts.push(text.slice(last, match.index));
    for (const n of numbersIn(match[1])) {
      parts.push(known.has(n)
        ? html`<button class=${`cite ${selectedN === n ? 'active' : ''}`} onClick=${(e) => { e.stopPropagation(); onCite?.(n); }}>${n}</button>`
        : html`<span class="cite unknown" title=${t('play.unknownSource')}>${n}</span>`);
    }
    last = match.index + match[0].length;
  }
  parts.push(text.slice(last));
  return parts;
}

function Rewritten({ question }) {
  const [open, setOpen] = useState(false);
  return html`
    <button class=${`pill rewritten ${open ? 'open' : ''}`} title=${t('ask.rewrittenHint')} onClick=${() => setOpen(!open)}>
      ${t('ask.rewritten')}: <span>${question}</span>
    </button>`;
}

function Meta({ message }) {
  const meta = message.meta ?? {};
  const files = new Set((message.citations ?? []).map((c) => c.doc_id)).size;
  const parts = [];
  if (files) parts.push(t('ask.meta.files', { n: files }));
  if (meta.tokens_in !== undefined) parts.push(t('ask.meta.tokens', { in: formatNumber(meta.tokens_in), out: formatNumber(meta.tokens_out) }));
  if (meta.model) parts.push(meta.model);
  parts.push(meta.backend === 'cli' ? t('play.apiEquiv', { amount: formatMoney(meta.api_equiv_usd ?? 0) }) : formatMoney(meta.cost_usd ?? 0));
  if (meta.ms !== undefined) parts.push(`${formatNumber(meta.ms / 1000, { maximumFractionDigits: 1 })} s`);
  return html`<div class="answer-meta num">${parts.join(' · ')}</div>`;
}

function Answer({ message, selected, onCite, onShow, onPassage }) {
  const selectedN = selected?.messageId === message.id ? selected.n : null;
  return html`
    <div class=${`bubble answer ${selected?.messageId === message.id ? 'selected' : ''}`} onClick=${onShow}>
      ${message.standalone ? html`<${Rewritten} question=${message.standalone} />` : null}
      ${message.status === 'failed' ? html`<div class="notice error">${askError(message.error_code ?? 'unexpected', message.meta?.params)}</div>`
        : message.status === 'not_found' ? html`
          <div class="notice neutral">
            <strong>${t('play.notFound')}</strong>
            ${message.closest?.length ? html`
              <div class="hint">${t('ask.closest')}</div>
              <ul class="closest">${message.closest.map((p) => html`
                <li><button class="link" onClick=${(e) => { e.stopPropagation(); onPassage(p); }}>${sourceLabel(p)}</button></li>`)}</ul>` : null}
          </div>`
        : html`<div class="answer-text"><${Cited} text=${message.text} citations=${message.citations} selectedN=${selectedN} onCite=${onCite} /></div>`}
      ${message.status === 'stopped' ? html`<div class="hint">${t('ask.stopped')}</div>` : null}
      ${message.meta?.unknown?.length ? html`<div class="problem">${t('play.unknownCited', { numbers: message.meta.unknown.join(', ') })}</div>` : null}
      ${message.status !== 'failed' ? html`<${Meta} message=${message} />` : null}
    </div>`;
}

function Streaming({ pending }) {
  return html`
    <div class="bubble answer streaming">
      ${pending.condensed && pending.condensed !== pending.question ? html`<${Rewritten} question=${pending.condensed} />` : null}
      ${pending.text
        ? html`<div class="answer-text"><${Cited} text=${pending.text} sources=${pending.sources} /><span class="caret" aria-hidden="true"></span></div>`
        : html`<div class="hint">${t(pending.sources ? 'ask.writing' : 'ask.searching')}</div>`}
    </div>`;
}

function IndexNotice({ status, config, onBuild }) {
  const needsVectors = config.retrieval.method !== 'bm25' || config.routing?.top_n > 0;
  const missing = status.stale > 0 || (needsVectors && status.to_embed > 0);
  if (!missing && !(needsVectors && status.embedding_error)) return null;
  return html`
    <div class="notice warn index-notice">
      <span>${status.embedding_error && needsVectors ? errorText(`embed.${status.embedding_error}`)
        : t('ask.indexMissing', { docs: status.stale, chunks: needsVectors ? status.to_embed ?? 0 : 0 })}</span>
      ${missing ? html`<button class="btn" onClick=${onBuild}>${t('play.index.build')}</button>` : null}
    </div>`;
}

function ConfirmNotice({ estimate, onRun, onCancel }) {
  return html`
    <div class="notice confirm">
      <div>
        <strong>${t('play.confirm.title')}</strong>
        <p class="num">${t('play.confirm.cost', { input: formatMoney(estimate.cost_input_usd), max: formatMoney(estimate.cost_max_usd) })}</p>
        ${estimate.condense?.paid ? html`<p>${t('ask.confirmCondense', { model: estimate.condense.model })}</p>` : null}
        ${estimate.priced ? null : html`<p class="problem">${t('play.confirm.unpriced')}</p>`}
      </div>
      <div class="confirm-actions">
        <button class="btn" onClick=${onCancel}>${t('common.cancel')}</button>
        <button class="btn primary" onClick=${onRun}>${t('play.confirm.run', { max: formatMoney(estimate.cost_max_usd) })}</button>
      </div>
    </div>`;
}

// Composer -----------------------------------------------------------------------

function Popover({ label, title, children }) {
  const content = Array.isArray(children) && children.length === 1 ? children[0] : children;
  const [open, setOpen] = useState(false);
  const box = useRef();
  useEffect(() => {
    if (!open) return undefined;
    const close = (e) => { if (box.current && !box.current.contains(e.target)) setOpen(false); };
    const escape = (e) => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('mousedown', close);
    document.addEventListener('keydown', escape);
    return () => { document.removeEventListener('mousedown', close); document.removeEventListener('keydown', escape); };
  }, [open]);
  return html`
    <span class="popover-anchor" ref=${box}>
      <button class="pill composer-pill" aria-expanded=${open} title=${title} onClick=${() => setOpen(!open)}>${label}</button>
      ${open ? html`<div class="popover panel" role="dialog">${typeof content === 'function' ? content(() => setOpen(false)) : content}</div>` : null}
    </span>`;
}

function Composer({ current, documents, models, busy, settings, onSend, onStop, onChange }) {
  const [text, setText] = useState('');
  const active = settings['pipeline.active'];

  async function submit() {
    const question = text.trim();
    if (!question || busy || !current) return;
    setText('');
    if (!(await onSend(question))) setText(question);
  }

  const chosenDocs = current?.doc_ids;
  const generation = current?.config.generation;
  return html`
    <div class="composer">
      <textarea rows="2" value=${text} placeholder=${t('ask.placeholder')} aria-label=${t('ask.placeholder')}
                onInput=${(e) => setText(e.target.value)}
                onKeyDown=${(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); } }}></textarea>
      <div class="composer-row">
        ${current ? html`
          <${Popover} label=${t('ask.pill.config', { name: configLabel(current.label) })} title=${t('ask.pill.configHint')}>
            ${(close) => html`
              <div class="hint">${t('ask.pill.configHint')}</div>
              ${active ? html`<button class="link" onClick=${() => { onChange({ config: active.config, label: active.label }); close(); }}>
                ${t('ask.config.useActive', { name: active.label })}</button>` : html`<div class="faint">${t('ask.config.noActive')}</div>`}
              ${shared.playgroundConfig ? html`<button class="link" onClick=${() => { onChange({ config: shared.playgroundConfig, label: 'playground' }); close(); }}>
                ${t('ask.config.usePlayground')}</button>` : null}`}
          <//>
          <${Popover} label=${chosenDocs ? t('ask.pill.someDocs', { n: chosenDocs.length }) : t('ask.pill.allDocs')} title=${t('ask.pill.docsHint')}>
            <${DocumentPicker} documents=${documents} chosen=${chosenDocs} onChange=${(doc_ids) => onChange({ doc_ids })} />
          <//>
          <${Popover} label=${generation.model} title=${t('ask.pill.modelHint')}>
            ${(close) => html`
              <label class="hint" for="ask-model">${t('ask.pill.modelHint')}</label>
              <select id="ask-model" value=${`${generation.backend}|${generation.model}`}
                      onChange=${(e) => {
                        const [backend, ...rest] = e.target.value.split('|');
                        onChange({ generation: { backend, model: rest.join('|') } });
                        close();
                      }}>
                <option value=${`${generation.backend}|${generation.model}`}>${generation.model}</option>
                <${AnswerOptions} models=${models} />
              </select>
              <span class="hint">${t(`play.backendHint.${generation.backend}`)}</span>`}
          <//>` : null}
        <span class="spacer"></span>
        ${busy ? html`<button class="btn" onClick=${onStop}>${t('ask.stop')}</button>`
          : html`<button class="btn primary" disabled=${!text.trim() || !current} onClick=${submit}>${t('ask.send')}</button>`}
      </div>
    </div>`;
}

function DocumentPicker({ documents, chosen, onChange }) {
  const set = new Set(chosen ?? documents.map((d) => d.id));
  function toggle(docId) {
    const next = new Set(set);
    if (next.has(docId)) next.delete(docId); else next.add(docId);
    if (!next.size) return;
    onChange(next.size === documents.length ? null : [...next]);
  }
  return html`
    <div class="doc-picker">
      <button class="link" disabled=${chosen === null || chosen === undefined} onClick=${() => onChange(null)}>${t('ask.pill.allDocs')}</button>
      ${documents.map((d) => html`
        <label class="check"><input type="checkbox" checked=${set.has(d.id)} onChange=${() => toggle(d.id)} />${d.filename}</label>`)}
    </div>`;
}

// Sources ------------------------------------------------------------------------

function SourcesColumn({ message, selected, onSelect, onError, onClose }) {
  const passage = selected?.passage;
  const cited = new Set((message?.citations ?? []).map((c) => c.n));
  // Cited sources first, each group in source-number order.
  const sources = [...(message?.sources ?? [])].sort((a, b) => (cited.has(b.n) - cited.has(a.n)) || a.n - b.n);
  return html`
    <aside class="sources-column" aria-label=${t('ask.sources')}>
      <div class="pinned-head">
        <h2>${t('ask.sources')}</h2>
        <button class="close" aria-label=${t('common.close')} onClick=${onClose}>×</button>
      </div>
      ${passage ? html`<${SourceCard} source=${passage} open=${true} onError=${onError} />`
        : !sources.length ? html`<div class="hint">${t('ask.sourcesEmpty')}</div>`
        : sources.map((s) => {
          const citation = message.citations?.find((c) => c.n === s.n);
          return html`<${SourceCard} key=${`${message.id}-${s.n}`} source=${s} citation=${citation} cited=${cited.has(s.n)}
                                     open=${selected?.n === s.n} onToggle=${() => onSelect(selected?.n === s.n ? { messageId: message.id, n: null } : { messageId: message.id, n: s.n })}
                                     onError=${onError} />`;
        })}
    </aside>`;
}

function SourceCard({ source, citation, cited, open, onToggle, onError }) {
  const snippet = source.body.length > SNIPPET_CHARS ? `${source.body.slice(0, SNIPPET_CHARS).trimEnd()}…` : source.body;
  return html`
    <div class=${`source-card ${open ? 'open' : ''} ${cited === false ? 'uncited' : ''}`}>
      <button class="source-head" aria-expanded=${open} onClick=${onToggle}>
        ${source.n ? html`<span class="cite static">${source.n}</span>` : null}
        <span class="source-name">${sourceLabel(citation ?? source)}</span>
        ${cited === false ? html`<span class="faint">${t('ask.notCited')}</span>` : null}
      </button>
      ${source.heading ? html`<div class="hint">${source.heading}</div>` : null}
      ${open ? html`<${SourcePage} source=${source} focus=${citation?.focus_page} onError=${onError} />`
        : html`<div class="source-snippet">${snippet}</div>`}
    </div>`;
}

function SourcePage({ source, focus, onError }) {
  const [doc, setDoc] = useState(null);
  const [found, setFound] = useState(null);
  const [page, setPage] = useState(focus ?? source.page);
  useEffect(() => {
    setFound(null);
    api.get(`/api/documents/${source.doc_id}`).then(setDoc, onError);
    api.get(`/api/documents/${source.doc_id}/locate-raw?raw_start=${source.raw_start}&raw_end=${source.raw_end}`)
      .then((r) => { setFound(r); setPage(focus ?? r.page); }, onError);
  }, [source.doc_id, source.raw_start, source.raw_end]);
  if (!doc || !found) return html`<div class="hint">${t('doc.loading')}</div>`;
  if (doc.kind !== 'pdf') return html`<pre class="chunk-text">${source.body}</pre>`;
  return html`
    <div class="source-page">
      <${PageViewer} doc=${doc} page=${page} rects=${found.boxes[page] ?? []} onPage=${setPage} onError=${onError} />
    </div>`;
}
