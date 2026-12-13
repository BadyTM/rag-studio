// Chunking Lab: parameters · chunked text · statistics.
//
// The cleaned text is fetched once per parsing setting; every chunking change
// only fetches chunk positions (debounced) and repaints the bands over it.

import { html, useState, useEffect, useRef, useMemo } from '../../vendor/preact-htm.module.js';
import { api, query } from '../api.js';
import { t, formatNumber, formatDate } from '../i18n.js';
import { Header, Empty, Stat, Group, utf16Offsets } from '../ui.js';
import { handoff } from '../state.js';

const STRATEGIES = ['fixed', 'recursive', 'sentence', 'paragraph', 'heading', 'semantic'];
const PARSING = ['headers', 'dehyphenate', 'whitespace'];
const DEBOUNCE_MS = 150;
const BANDS = 6;
const BINS = 12;
// Slider ranges and steps per unit; overlap and minimum size go up to half the size.
const RANGE = {
  tokens: { min: 32, max: 2048, step: 16, smallStep: 8 },
  chars: { min: 100, max: 8000, step: 50, smallStep: 10 },
};

// Survives switching screens, not restarting the app.
const remembered = {
  docId: null,
  parsing: { headers: true, dehyphenate: true, whitespace: true },
  params: { strategy: 'recursive', unit: 'tokens', size: 512, overlap: 64, min_size: 64,
            prepend_title: false, prepend_heading: false, breakpoint: 90 },
};

export function ChunkingScreen({ onError, onNavigate }) {
  const [documents, setDocuments] = useState(null);
  const [docId, setDocId] = useState(remembered.docId);
  const [parsing, setParsing] = useState(remembered.parsing);
  const [params, setParams] = useState(remembered.params);
  const [content, setContent] = useState(null);       // { key, text }
  const [result, setResult] = useState(null);         // { key, ...chunks response }
  const [pinned, setPinned] = useState(null);
  const sequence = useRef(0);

  remembered.docId = docId;
  remembered.parsing = parsing;
  remembered.params = params;

  useEffect(() => {
    api.get('/api/documents').then(({ documents: list }) => {
      setDocuments(list);
      if (!list.some((d) => d.id === docId)) setDocId(list[0]?.id ?? null);
    }, onError);
  }, []);

  const textKey = docId === null ? null : `${docId}?${query(parsing)}`;
  useEffect(() => {
    if (textKey === null) return;
    setContent(null);
    setPinned(null);
    api.get(`/api/documents/${docId}/text?${query({ view: 'clean', ...parsing })}`)
      .then((r) => setContent({ key: textKey, text: r.text }), onError);
  }, [textKey]);

  const [measured, setMeasured] = useState(0);        // bumped after a measurement
  useEffect(() => {
    if (textKey === null) return undefined;
    const mine = ++sequence.current;
    const timer = setTimeout(async () => {
      try {
        const r = await api.get(`/api/documents/${docId}/chunks?${query({ ...parsing, ...params })}`);
        if (mine === sequence.current) setResult({ key: textKey, ...r });
      } catch (error) {
        if (mine === sequence.current) onError(error);
      }
    }, DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [textKey, query(params), measured]);

  const doc = documents?.find((d) => d.id === docId);
  const header = html`
    <${Header} title=${t('nav.chunking')}>
      ${documents?.length ? html`
        <label class="sr-only" for="lab-doc">${t('lab.document')}</label>
        <select id="lab-doc" class="doc-select" value=${docId ?? ''}
                onChange=${(e) => { setDocId(Number(e.target.value)); setResult(null); }}>
          ${documents.map((d) => html`<option value=${d.id}>${d.filename}</option>`)}
        </select>
        <button class="btn primary" onClick=${() => {
          handoff.pipeline = { parsing, chunking: params };
          onNavigate('playground');
        }}>${t('lab.tryInPlayground')}</button>` : null}
    <//>`;

  if (documents && !documents.length) {
    return html`${header}
      <div class="content">
        <${Empty} icon="▭" heading=${t('screen.chunking.empty.heading')} body=${t('lab.noDocuments')} />
      </div>`;
  }

  const ready = content && result && content.key === result.key;
  return html`${header}
    <div class="lab">
      <${ParamsPanel} parsing=${parsing} setParsing=${setParsing} params=${params} setParams=${setParams}
                      ratio=${result?.ratio} doc=${doc} onMeasured=${() => setMeasured((n) => n + 1)} />
      <section class="panel lab-text" aria-label=${t('lab.textLabel')}>
        ${ready
          ? html`<${ChunkedText} text=${content.text} result=${result} pinned=${pinned} onPin=${setPinned} />`
          : html`<div class="loading faint">${t('doc.loading')}</div>`}
      </section>
      <${StatsPanel} result=${ready ? result : null} text=${content?.text} pinned=${pinned}
                     onUnpin=${() => setPinned(null)} />
    </div>`;
}

// Parameters -------------------------------------------------------------------

export function Range({ id, label, value, min, max, step, unit, onInput }) {
  return html`
    <div class="range-field">
      <div class="range-head">
        <label for=${id}>${label}</label>
        <span class="num">${formatNumber(value)} ${t(`lab.unitShort.${unit}`)}</span>
      </div>
      <input type="range" id=${id} min=${min} max=${max} step=${step} value=${value}
             onInput=${(e) => onInput(Number(e.target.value))} />
    </div>`;
}

function ParamsPanel({ parsing, setParsing, params, setParams, ratio, doc, onMeasured }) {
  const range = RANGE[params.unit];
  const half = Math.floor(params.size / 2);

  function update(changes) {
    setParams((p) => {
      const next = { ...p, ...changes };
      const limit = Math.floor(next.size / 2);
      next.overlap = Math.min(next.overlap, limit);
      next.min_size = Math.min(next.min_size, limit);
      return next;
    });
  }

  // Switching unit keeps the sizes, converted with the document's ratio.
  function changeUnit(unit) {
    if (unit === params.unit || !ratio) return;
    const factor = unit === 'chars' ? ratio.chars_per_token : 1 / ratio.chars_per_token;
    const r = RANGE[unit];
    const convert = (value, step) => Math.round((value * factor) / step) * step;
    const size = Math.min(r.max, Math.max(r.min, convert(params.size, r.step)));
    update({ unit, size, overlap: convert(params.overlap, r.smallStep), min_size: convert(params.min_size, r.smallStep) });
  }

  const toggle = (key) => setParsing((o) => ({ ...o, [key]: !o[key] }));
  return html`
    <aside class="panel lab-params">
      <${Group} id="lab.parsing" title=${t('lab.group.parsing')} tag=${t('lab.tag.rechunk')}
               summary=${PARSING.filter((key) => parsing[key]).map((key) => t(`doc.opt.${key}`)).join(' · ') || '—'}>
        ${PARSING.map((key) => html`
          <label class="check"><input type="checkbox" checked=${parsing[key]} onChange=${() => toggle(key)} />
            ${t(`doc.opt.${key}`)}</label>`)}
      <//>

      <${Group} id="lab.chunking" title=${t('lab.group.chunking')} tag=${t('lab.tag.rechunk')}
               summary=${`${t(`lab.strategy.${params.strategy}`)} · ${formatNumber(params.size)} / ${formatNumber(params.overlap)} ${t(`lab.unitShort.${params.unit}`)}`}>
        <div class="field">
          <label for="lab-strategy">${t('lab.strategy')}</label>
          <select id="lab-strategy" value=${params.strategy} onChange=${(e) => update({ strategy: e.target.value })}>
            ${STRATEGIES.map((s) => html`<option value=${s}>${t(`lab.strategy.${s}`)}</option>`)}
          </select>
          <span class="hint">${t(`lab.strategyHint.${params.strategy}`)}</span>
        </div>
        ${params.strategy === 'semantic' ? html`
          <${Range} id="lab-breakpoint" label=${t('lab.breakpoint')} value=${params.breakpoint} unit="none"
                    min=${50} max=${99} step=${1} onInput=${(breakpoint) => update({ breakpoint })} />
          <span class="hint">${t('lab.breakpointHint')}</span>` : null}
        <div class="field">
          <span class="label">${t('lab.unit')}</span>
          <div class="segmented" role="group" aria-label=${t('lab.unit')}>
            ${['tokens', 'chars'].map((unit) => html`
              <button aria-pressed=${params.unit === unit} onClick=${() => changeUnit(unit)}>${t(`lab.unit.${unit}`)}</button>`)}
          </div>
        </div>
        <${Range} id="lab-size" label=${t('lab.size')} value=${params.size} unit=${params.unit}
                  min=${range.min} max=${range.max} step=${range.step} onInput=${(size) => update({ size })} />
        <${Range} id="lab-overlap" label=${t('lab.overlap')} value=${params.overlap} unit=${params.unit}
                  min=${0} max=${half} step=${range.smallStep} onInput=${(overlap) => update({ overlap })} />
        <${Range} id="lab-min" label=${t('lab.minSize')} value=${params.min_size} unit=${params.unit}
                  min=${0} max=${half} step=${range.smallStep} onInput=${(min_size) => update({ min_size })} />
        ${params.strategy === 'fixed' ? html`<span class="hint">${t('lab.minSizeFixed')}</span>` : null}
        <div class="field">
          <span class="label">${t('lab.prepend')}</span>
          <label class="check"><input type="checkbox" checked=${params.prepend_title}
            onChange=${() => update({ prepend_title: !params.prepend_title })} />${t('lab.prepend.title')}</label>
          <label class="check"><input type="checkbox" checked=${params.prepend_heading}
            onChange=${() => update({ prepend_heading: !params.prepend_heading })} />${t('lab.prepend.heading')}</label>
        </div>
      <//>

      <${TokenRatio} ratio=${ratio} doc=${doc} onMeasured=${onMeasured} />
    </aside>`;
}

function TokenRatio({ ratio, doc, onMeasured }) {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState(null);

  async function measure() {
    setBusy(true);
    setProblem(null);
    try {
      await api.post(`/api/documents/${doc.id}/calibrate`);
      onMeasured();
    } catch (error) {
      setProblem(error.code?.startsWith('llm.') ? error.code.slice(4) : 'unexpected');
    } finally {
      setBusy(false);
    }
  }

  return html`
    <${Group} id="lab.tokens" title=${t('lab.group.tokens')}
             summary=${ratio ? `${formatNumber(ratio.chars_per_token, { maximumFractionDigits: 2 })} ${t('lab.charsPerToken')}` : null}>
      ${ratio ? html`
        <div class="ratio"><span class="num">${formatNumber(ratio.chars_per_token, { maximumFractionDigits: 2 })}</span>
          ${t('lab.charsPerToken')}</div>
        <div class="hint">${ratio.source === 'measured'
          ? t('lab.ratio.measured', { model: ratio.model, date: formatDate(ratio.measured_at) })
          : t('lab.ratio.estimate', { language: t(`docLanguage.${doc?.language ?? 'unknown'}`) })}</div>` : null}
      <button class="btn" disabled=${busy || !doc} onClick=${measure}>
        ${busy ? t('lab.measuring') : t(ratio?.source === 'measured' ? 'lab.remeasure' : 'lab.measure')}
      </button>
      <span class="hint">${t('lab.measureHint')}</span>
      ${problem ? html`<div class="problem">${t(`llmError.${problem}`)}</div>` : null}
    <//>`;
}

// Chunked text -------------------------------------------------------------------

// The text cut at every chunk and heading boundary; each piece knows which chunks cover it.
function segmentsOf(text, chunks, headings) {
  const map = utf16Offsets(text);
  const at = (cp) => (map ? map[cp] : cp);
  const length = map ? map.length - 1 : text.length;
  const points = new Set([0, length]);
  for (const c of chunks) { points.add(c.start); points.add(c.end); }
  for (const h of headings) { points.add(h.start); points.add(h.end); }
  const sorted = [...points].sort((a, b) => a - b);

  const segments = [];
  let next = 0;
  let active = [];
  let heading = 0;
  for (let i = 0; i < sorted.length - 1; i++) {
    const a = sorted[i];
    const b = sorted[i + 1];
    while (next < chunks.length && chunks[next].start <= a) active.push(chunks[next++]);
    active = active.filter((c) => c.end > a);
    while (heading < headings.length && headings[heading].end <= a) heading++;
    const inHeading = heading < headings.length && headings[heading].start <= a;
    segments.push({ a, text: text.slice(at(a), at(b)), chunks: active.slice(), heading: inHeading });
  }
  return segments;
}

function ChunkedText({ text, result, pinned, onPin }) {
  const segments = useMemo(() => segmentsOf(text, result.chunks, result.headings), [text, result]);

  function onClick(event) {
    if (!window.getSelection().isCollapsed) return;
    const band = event.target.closest('[data-n]');
    if (band) onPin(Number(band.dataset.n));
  }

  return html`
    <pre class="chunked" onClick=${onClick}>${segments.map((s) => {
      const [first, second] = s.chunks;
      if (!first) return html`<span class=${s.heading ? 'hline' : ''}>${s.text}</span>`;
      const band = (c) => `var(--c${((c.n - 1) % BANDS) + 1})`;
      const classes = ['band', second ? 'overlap' : '', s.heading ? 'hline' : '',
                       s.chunks.some((c) => c.n === pinned) ? 'pinned' : ''].join(' ');
      const style = { '--band': band(first), '--band2': second ? band(second) : null };
      const tip = second
        ? t('lab.overlapTip', { a: first.n, b: second.n })
        : t('lab.chunkTip', { n: first.n, tokens: first.tokens, chars: first.chars });
      const starts = s.chunks.filter((c) => c.start === s.a);
      return html`<span class=${classes} style=${style} data-n=${(second && second.n === pinned ? second : first).n}
                        title=${tip}>${starts.map((c) => html`<sup class="cn">${c.n}</sup>`)}${s.text}</span>`;
    })}</pre>`;
}

// Statistics -------------------------------------------------------------------

function Histogram({ chunks, limitTokens }) {
  const counts = chunks.map((c) => c.tokens);
  const top = Math.max(limitTokens, ...counts, 1);
  const width = Math.ceil(top / BINS);
  const bins = Array.from({ length: BINS }, (_, i) => ({ from: i * width, to: (i + 1) * width, n: 0 }));
  for (const value of counts) bins[Math.min(BINS - 1, Math.floor(value / width))].n++;
  const tallest = Math.max(...bins.map((b) => b.n), 1);
  return html`
    <figure class="hist-figure">
      <figcaption>${t('lab.hist.title')}</figcaption>
      <div class="hist">
        ${bins.map((b) => html`
          <div class="col" title=${t('lab.hist.bin', { from: b.from, to: b.to, n: b.n })}>
            <i style=${{ height: `${(b.n / tallest) * 100}%` }}></i>
          </div>`)}
        <div class="target" style=${{ left: `${(limitTokens / (width * BINS)) * 100}%` }}
             title=${t('lab.hist.target', { n: limitTokens })}></div>
      </div>
      <div class="hist-axis num"><span>0</span><span>${formatNumber(width * BINS)}</span></div>
    </figure>`;
}

function StatsPanel({ result, text, pinned, onUnpin }) {
  if (!result) return html`<aside class="panel lab-stats"></aside>`;
  const { stats, chunks, limits, ratio } = result;
  const limitTokens = Math.round(limits.size_chars / ratio.chars_per_token);
  const chunk = chunks.find((c) => c.n === pinned);
  return html`
    <aside class="panel lab-stats">
      <div class="lab-tiles">
        <${Stat} value=${formatNumber(stats.count)} label=${t('lab.stat.chunks')} />
        <${Stat} value=${formatNumber(stats.tokens_avg)} label=${t('lab.stat.avgTokens')} />
        <${Stat} value=${formatNumber(stats.tokens_total)} label=${t('lab.stat.toEmbed')} />
        <${Stat} value=${formatNumber(stats.overlap_tokens)} label=${t('lab.stat.overlap')} />
      </div>
      <dl class="facts">
        <dt>${t('lab.stat.range')}</dt><dd class="num">${formatNumber(stats.tokens_min)} – ${formatNumber(stats.tokens_max)}</dd>
        <dt>${t('lab.stat.duplication')}</dt>
        <dd class="num">${formatNumber(stats.text_tokens ? stats.tokens_total / stats.text_tokens : 0, { maximumFractionDigits: 2 })}×</dd>
        <dt>${t('lab.stat.headings')}</dt><dd class="num">${formatNumber(result.headings.length)}</dd>
      </dl>
      ${chunks.length ? html`<${Histogram} chunks=${chunks} limitTokens=${limitTokens} />` : null}
      ${chunk ? html`<${PinnedChunk} chunk=${chunk} text=${text} onUnpin=${onUnpin} />`
              : html`<p class="hint">${t('lab.pinHint')}</p>`}
    </aside>`;
}

function PinnedChunk({ chunk, text, onUnpin }) {
  const map = utf16Offsets(text);
  const at = (cp) => (map ? map[cp] : cp);
  return html`
    <div class="pinned-chunk">
      <div class="pinned-head">
        <strong>${t('lab.chunkN', { n: chunk.n })}</strong>
        <button class="close" aria-label=${t('common.close')} onClick=${onUnpin}>×</button>
      </div>
      <dl class="facts">
        <dt>${t('lab.size')}</dt><dd class="num">${t('lab.sizeValue', { tokens: chunk.tokens, chars: chunk.chars })}</dd>
        <dt>${t('lab.page')}</dt><dd class="num">${formatNumber(chunk.page)}</dd>
        <dt>${t('lab.rawSpan')}</dt><dd class="num">${formatNumber(chunk.raw_start)}–${formatNumber(chunk.raw_end)}</dd>
        ${chunk.heading ? html`<dt>${t('lab.section')}</dt><dd>${chunk.heading}</dd>` : null}
      </dl>
      <pre class="chunk-text">${chunk.prefix ? html`<span class="prefix">${chunk.prefix}</span>` : null}${text.slice(at(chunk.start), at(chunk.end))}</pre>
    </div>`;
}
