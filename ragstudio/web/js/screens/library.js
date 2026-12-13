// Library: import, list, and a document's text beside its pages.

import { html, useState, useEffect, useRef } from '../../vendor/preact-htm.module.js';
import { api, query } from '../api.js';
import { t, formatNumber, formatDate, formatMoney } from '../i18n.js';
import { Header, Empty, Stat, codePoints } from '../ui.js';

const ACCEPT = ['.pdf', '.txt', '.md'];
const PAGE_SCALE = 1.5;

function supported(file) {
  const name = file.name.toLowerCase();
  return ACCEPT.some((ext) => name.endsWith(ext));
}

export function LibraryScreen({ version, onUpload, onJob, onError }) {
  const [listing, setListing] = useState(null);
  const [summaries, setSummaries] = useState({});
  const [summarizing, setSummarizing] = useState(null);     // the estimate shown before writing summaries
  const [openId, setOpenId] = useState(null);
  const [dragging, setDragging] = useState(false);
  const filesInput = useRef();
  const folderInput = useRef();

  async function load() {
    try {
      setListing(await api.get('/api/documents'));
      setSummaries((await api.get('/api/summaries')).summaries);
    } catch (error) {
      onError(error);
    }
  }

  useEffect(() => { load(); }, [version]);

  function send(fileList, onlySupported) {
    const files = [...fileList].filter((f) => !onlySupported || supported(f));
    if (files.length) onUpload(files);
  }

  function onDrop(event) {
    event.preventDefault();
    setDragging(false);
    send(event.dataTransfer.files, false);
  }

  async function estimateSummaries() {
    try {
      setSummarizing(await api.post('/api/summaries/estimate', {}));
    } catch (error) {
      onError(error);
    }
  }

  async function writeSummaries() {
    try {
      onJob((await api.post('/api/summaries/build', { confirmed: true })).job);
      setSummarizing(null);
    } catch (error) {
      onError(error);
    }
  }

  const pickFiles = () => filesInput.current.click();
  const dropZone = html`
    <div class=${`drop ${dragging ? 'dragging' : ''}`} role="button" tabindex="0" onClick=${pickFiles}
         onKeyDown=${(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pickFiles(); } }}>
      ${t('library.drop')}
    </div>`;

  if (openId !== null) {
    return html`<${DocumentView} id=${openId} onError=${onError}
                  onClose=${(changed) => { setOpenId(null); if (changed) load(); }} />`;
  }

  const documents = listing?.documents ?? [];
  const totals = listing?.totals;
  const unsummarized = documents.filter((d) => !summaries[d.id]).length;
  return html`
    <${Header} title=${t('nav.library')}>
      ${documents.length ? html`
        <button class="btn" disabled=${!unsummarized} title=${t('library.summaries.hint')} onClick=${estimateSummaries}>
          ${t('library.summaries.write', { n: unsummarized })}</button>` : null}
      <button class="btn" onClick=${() => folderInput.current.click()}>${t('library.import.folder')}</button>
      <button class="btn primary" onClick=${pickFiles}>${t('library.import.files')}</button>
    <//>
    <input type="file" ref=${filesInput} multiple accept=${ACCEPT.join(',')} hidden
           onChange=${(e) => { send(e.target.files, false); e.target.value = ''; }} />
    <input type="file" ref=${folderInput} webkitdirectory=${true} multiple hidden
           onChange=${(e) => { send(e.target.files, true); e.target.value = ''; }} />
    <div class="content library" onDragOver=${(e) => { e.preventDefault(); setDragging(true); }}
         onDragLeave=${(e) => { if (e.currentTarget === e.target) setDragging(false); }} onDrop=${onDrop}>
      ${listing && !documents.length
        ? html`<${Empty} icon="▤" heading=${t('screen.library.empty.heading')} body=${t('screen.library.empty.body')}>
                 ${dropZone}
               <//>`
        : html`
          ${summarizing ? html`
            <div class="notice confirm">
              <div>
                <strong>${t('library.summaries.title', { n: summarizing.calls })}</strong>
                <p class="num">${t('library.summaries.estimate', { model: summarizing.model, tokens: formatNumber(summarizing.input_tokens + summarizing.output_tokens) })}</p>
                <p class="num">${summarizing.paid ? t('play.confirm.cost', { input: formatMoney(summarizing.cost_usd), max: formatMoney(summarizing.cost_max_usd) })
                  : summarizing.backend === 'cli' ? t('evals.gen.costCli', { cost: formatMoney(summarizing.cost_usd) }) : t('evals.gen.costFree')}</p>
              </div>
              <div class="confirm-actions">
                <button class="btn" onClick=${() => setSummarizing(null)}>${t('common.cancel')}</button>
                <button class="btn primary" onClick=${writeSummaries}>${summarizing.paid
                  ? t('play.confirm.run', { max: formatMoney(summarizing.cost_max_usd) }) : t('library.summaries.start')}</button>
              </div>
            </div>` : null}
          <div class="stats">
            <${Stat} value=${totals ? formatNumber(totals.documents) : '—'} label=${t('library.stat.documents')} />
            <${Stat} value=${totals ? formatNumber(totals.pages) : '—'} label=${t('library.stat.pages')} />
            <${Stat} value=${totals ? formatNumber(totals.tokens_est) : '—'} label=${t('library.stat.tokens')} />
            <${Stat} value=${totals ? formatNumber(totals.chars) : '—'} label=${t('library.stat.chars')} />
          </div>
          ${dropZone}
          <div class="panel table-panel">
            <table>
              <thead><tr>
                <th>${t('library.col.document')}</th>
                <th class="right">${t('library.col.pages')}</th>
                <th class="right">${t('library.col.tokens')}</th>
                <th>${t('library.col.language')}</th>
                <th>${t('library.col.added')}</th>
                <th>${t('library.col.summary')}</th>
              </tr></thead>
              <tbody>
                ${documents.map((d) => html`
                  <tr key=${d.id} class="clickable" tabindex="0" onClick=${() => setOpenId(d.id)}
                      onKeyDown=${(e) => { if (e.key === 'Enter') setOpenId(d.id); }}>
                    <td><span class="kind">${t(`kind.${d.kind}`)}</span>${d.filename}</td>
                    <td class="num right">${formatNumber(d.page_count)}</td>
                    <td class="num right">${formatNumber(d.tokens_est)}</td>
                    <td>${t(`docLanguage.${d.language ?? 'unknown'}`)}</td>
                    <td class="faint">${formatDate(d.added_at)}</td>
                    <td class="summary-cell" title=${summaries[d.id]?.summary ?? ''}>${summaries[d.id]?.summary ?? html`<span class="faint">—</span>`}</td>
                  </tr>`)}
              </tbody>
            </table>
          </div>`}
    </div>`;
}

function DocumentView({ id, onClose, onError }) {
  const [doc, setDoc] = useState(null);
  const [view, setView] = useState('clean');
  const [options, setOptions] = useState({ headers: true, dehyphenate: true, whitespace: true });
  const [text, setText] = useState(null);
  const [page, setPage] = useState(1);
  const [rects, setRects] = useState([]);
  const [confirming, setConfirming] = useState(false);
  const pre = useRef();

  useEffect(() => {
    api.get(`/api/documents/${id}`).then(setDoc, onError);
  }, [id]);

  const textQuery = query({ view, ...options });
  useEffect(() => {
    setText(null);
    setRects([]);
    api.get(`/api/documents/${id}/text?${textQuery}`).then((r) => setText(r.text), onError);
  }, [id, textQuery]);

  useEffect(() => {
    if (!confirming) return undefined;
    const timer = setTimeout(() => setConfirming(false), 4000);
    return () => clearTimeout(timer);
  }, [confirming]);

  // A selection in the text becomes a span, the span a page and highlight boxes.
  async function locateSelection() {
    const selection = window.getSelection();
    if (!selection.rangeCount || selection.isCollapsed || !pre.current) return;
    const range = selection.getRangeAt(0);
    if (!pre.current.contains(range.startContainer)) return;
    const before = document.createRange();
    before.selectNodeContents(pre.current);
    before.setEnd(range.startContainer, range.startOffset);
    const start16 = before.toString().length;
    const end16 = start16 + range.toString().length;
    const start = codePoints(text, start16);
    const end = start + codePoints(text.slice(start16), end16 - start16);
    try {
      const found = await api.get(`/api/documents/${id}/locate?${query({ start, end, view, ...options })}`);
      setPage(found.page);
      setRects(found.rects);
    } catch (error) {
      onError(error);
    }
  }

  async function remove() {
    if (!confirming) {
      setConfirming(true);
      return;
    }
    try {
      await api.del(`/api/documents/${id}`);
      onClose(true);
    } catch (error) {
      onError(error);
    }
  }

  const toggle = (key) => setOptions((o) => ({ ...o, [key]: !o[key] }));
  return html`
    <${Header} title=${doc?.filename ?? ''}>
      ${doc ? html`
        <span class="pill">${t(`kind.${doc.kind}`)}</span>
        <span class="pill">${t('doc.pages', { n: doc.page_count })}</span>
        <span class="pill">${t(`docLanguage.${doc.language ?? 'unknown'}`)}</span>` : null}
      <button class=${`btn ${confirming ? 'danger' : ''}`} onClick=${remove}>
        ${!confirming ? t('doc.remove')
          : doc?.citing_questions ? t('doc.removeConfirmQuestions', { n: doc.citing_questions }) : t('doc.removeConfirm')}
      </button>
      <button class="btn" onClick=${() => onClose(false)}><span aria-hidden="true">← </span>${t('doc.back')}</button>
    <//>
    <div class="docview">
      <section class="panel doctext-panel">
        <div class="toolbar">
          <div class="segmented" role="group">
            ${['clean', 'raw'].map((mode) => html`
              <button aria-pressed=${view === mode} onClick=${() => setView(mode)}>${t(`doc.view.${mode}`)}</button>`)}
          </div>
          ${view === 'clean' ? ['headers', 'dehyphenate', 'whitespace'].map((key) => html`
            <label class="check"><input type="checkbox" checked=${options[key]} onChange=${() => toggle(key)} />
              ${t(`doc.opt.${key}`)}</label>`) : null}
          <span class="spacer"></span>
          <span class="faint">${t('doc.locateHint')}</span>
        </div>
        ${text === null
          ? html`<div class="loading faint">${t('doc.loading')}</div>`
          : html`<pre class="doctext" ref=${pre} onMouseUp=${locateSelection}>${text}</pre>`}
      </section>
      <section class="panel pages-panel">
        ${doc?.kind === 'pdf'
          ? html`<${PageViewer} doc=${doc} page=${page} rects=${rects}
                   onPage=${(n) => { setPage(n); setRects([]); }} onError=${onError} />`
          : html`<div class="faint pad">${doc ? t('doc.noPages') : ''}</div>`}
      </section>
    </div>`;
}

export function PageViewer({ doc, page, rects, onPage, onError }) {
  const [src, setSrc] = useState(null);
  const scroller = useRef();
  const sheet = useRef();
  const info = doc.pages[page - 1];

  // Bring the highlight into view, centred. The sheet's aspect ratio is set from
  // the page size, so its height is right before the image has even loaded.
  useEffect(() => {
    if (!rects.length || !scroller.current || !sheet.current) return;
    const top = Math.min(...rects.map((r) => r[1]));
    const bottom = Math.max(...rects.map((r) => r[3]));
    const scale = sheet.current.offsetHeight / info.height;
    const middle = sheet.current.offsetTop + ((top + bottom) / 2) * scale;
    scroller.current.scrollTo({ top: middle - scroller.current.clientHeight / 2, behavior: 'smooth' });
  }, [rects, page]);

  useEffect(() => {
    let url = null;
    let cancelled = false;
    setSrc(null);
    api.blobUrl(`/api/documents/${doc.id}/pages/${page}/image?scale=${PAGE_SCALE}`).then((u) => {
      if (cancelled) URL.revokeObjectURL(u);
      else setSrc((url = u));
    }, onError);
    return () => { cancelled = true; if (url) URL.revokeObjectURL(url); };
  }, [doc.id, page]);

  const percent = (value, total) => `${(value / total) * 100}%`;
  return html`
    <div class="pager">
      <button class="btn" aria-label=${t('doc.prev')} title=${t('doc.prev')}
              onClick=${() => page > 1 && onPage(page - 1)}>‹</button>
      <span class="num">${t('doc.page', { n: page, total: doc.page_count })}</span>
      <button class="btn" aria-label=${t('doc.next')} title=${t('doc.next')}
              onClick=${() => page < doc.page_count && onPage(page + 1)}>›</button>
    </div>
    <div class="page-scroll" ref=${scroller}>
      <div class="page" ref=${sheet} style=${{ aspectRatio: `${info.width} / ${info.height}` }}>
        ${src ? html`<img src=${src} alt=${t('doc.page', { n: page, total: doc.page_count })} />` : null}
        ${rects.map(([x0, y0, x1, y1], i) => html`
          <div class="hl" key=${i} style=${{
            left: percent(x0, info.width), top: percent(y0, info.height),
            width: percent(x1 - x0, info.width), height: percent(y1 - y0, info.height),
          }}></div>`)}
      </div>
    </div>`;
}
