// Playground: one question through the whole pipeline, every stage visible.

import { html, useState, useEffect } from '../../vendor/preact-htm.module.js';
import { api } from '../api.js';
import { t, formatNumber, formatMoney } from '../i18n.js';
import { Header, Group, errorText } from '../ui.js';
import { handoff, shared } from '../state.js';
import { Range } from './chunking.js';
import { PageViewer } from './library.js';
import { AnswerOptions, EmbeddingOptions } from './models.js';

const STAGES = ['condense', 'transform', 'embed', 'route', 'retrieve', 'rerank', 'context', 'answer'];
const EFFORTS = ['low', 'medium', 'high', 'xhigh', 'max'];
const STRATEGIES = ['fixed', 'recursive', 'sentence', 'paragraph', 'heading', 'semantic'];
export const CITATION = /\[(\d+(?:\s*[,–-]\s*\d+)*)\]/g;

// Survives switching screens within a session.
const remembered = { config: null, question: '', docIds: null, result: null };

// "file, p. 93" or, for a passage over several pages, "file, pp. 93–97".
export function sourceLabel(x) {
  return x.page_end && x.page_end > x.page
    ? t('play.sourceLabelRange', { file: x.filename, page: x.page, page_end: x.page_end })
    : t('play.sourceLabel', { file: x.filename, page: x.page });
}

export function numbersIn(group) {
  const found = [];
  for (const part of group.split(/\s*,\s*/)) {
    const [low, high = low] = part.split(/\s*[–-]\s*/).map(Number);
    for (let n = low; n <= Math.min(high, low + 50); n++) found.push(n);
  }
  return found;
}

export function PlaygroundScreen({ version, onJob, onError }) {
  const [config, setConfig] = useState(remembered.config);
  const [question, setQuestion] = useState(remembered.question);
  const [docIds, setDocIds] = useState(remembered.docIds);
  const [result, setResult] = useState(remembered.result);
  const [models, setModels] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [status, setStatus] = useState(null);
  const [running, setRunning] = useState(false);
  const [problem, setProblem] = useState(null);
  const [confirm, setConfirm] = useState(null);
  const [viewing, setViewing] = useState(null);

  Object.assign(remembered, { config, question, docIds, result });
  shared.playgroundConfig = config;

  // Asked again whenever a model list is opened: Ollama may have started (or a model been
  // pulled) since the screen opened. The quick list takes a few tens of milliseconds.
  function refreshModels() {
    api.get('/api/models?quick=1').then(setModels, () => {});
  }

  useEffect(() => {
    refreshModels();
    api.get('/api/documents').then((r) => setDocuments(r.documents), onError);
    const carried = handoff.pipeline;
    handoff.pipeline = null;
    if (config && !carried) return;
    api.get('/api/pipeline/defaults').then((defaults) => {
      // Stage by stage, so settings saved before a stage or field existed get its default.
      const base = config ?? defaults;
      setConfig(Object.fromEntries(Object.keys(defaults).map((stage) => [stage,
        { ...defaults[stage], ...(base[stage] ?? {}), ...(carried?.[stage] ?? {}) }])));
    }, onError);
  }, []);

  // How far the index for these settings is; refreshed when they change or a job ends.
  const indexKey = config ? JSON.stringify([config.parsing, config.chunking, config.embedding, config.contextual]) : null;
  useEffect(() => {
    if (!indexKey) return undefined;
    const timer = setTimeout(() => {
      api.post('/api/index/status', { config }).then(setStatus, (error) => setStatus({ error: error.code }));
    }, 300);
    return () => clearTimeout(timer);
  }, [indexKey, version]);

  async function build() {
    try {
      const { job } = await api.post('/api/index/build', { config });
      onJob(job);
    } catch (error) {
      setProblem({ code: error.code, params: error.params });
    }
  }

  async function run(confirmed = false) {
    if (!question.trim() || running) return;
    setRunning(true);
    setProblem(null);
    try {
      const body = { config, question, doc_ids: docIds, confirmed };
      setResult(await api.post('/api/playground/run', body));
      setConfirm(null);
      setViewing(null);
    } catch (error) {
      if (error.code === 'confirm_required') setConfirm(error.params.estimate);
      else setProblem({ code: error.code, params: error.params });
    } finally {
      setRunning(false);
    }
  }

  const set = (stage, changes) => setConfig((c) => ({ ...c, [stage]: { ...c[stage], ...changes } }));
  const ready = config && status && !status.error && status.stale === 0
    && (config.retrieval.method === 'bm25' || status.to_embed === 0);
  return html`
    <${Header} title=${t('nav.playground')}>
      <input type="text" class="question" value=${question} placeholder=${t('play.question')}
             aria-label=${t('play.question')} onInput=${(e) => setQuestion(e.target.value)}
             onKeyDown=${(e) => { if (e.key === 'Enter') run(); }} />
      <button class="btn primary" disabled=${!ready || running || !question.trim()} onClick=${() => run()}>
        ${running ? t('play.running') : t('play.run')}
      </button>
    <//>
    ${config ? html`
      <div class="playground">
        <${ConfigPanel} config=${config} set=${set} models=${models} refreshModels=${refreshModels} status=${status} onBuild=${build}
                        documents=${documents} docIds=${docIds} setDocIds=${setDocIds} />
        <div class="play-main">
          ${confirm ? html`<${Confirm} estimate=${confirm} onRun=${() => run(true)} onCancel=${() => setConfirm(null)}
                                       running=${running} />` : null}
          ${problem ? html`<div class="notice error">${errorText(problem.code, problem.params)}</div>` : null}
          ${result ? html`
            <${Stages} stages=${result.stages} />
            ${result.error ? html`<div class="notice error">${errorText(result.error.code, result.error.params)}</div>` : null}
            <div class=${`answer-row ${viewing ? 'with-source' : ''}`}>
              ${result.answer ? html`<${Answer} answer=${result.answer} retrieved=${result.retrieved}
                                                onCite=${setViewing} viewing=${viewing} />` : null}
              ${viewing ? html`<${SourceViewer} citation=${viewing} retrieved=${result.retrieved}
                                                onClose=${() => setViewing(null)} onError=${onError} />` : null}
            </div>
            <${Retrieved} rows=${result.retrieved} method=${config.retrieval.method} />
            <${Prompt} prompt=${result.prompt} />`
          : html`<div class="empty"><div class="icon" aria-hidden="true">▷</div>
                   <h2>${t('screen.playground.empty.heading')}</h2><p>${t('play.emptyBody')}</p></div>`}
        </div>
      </div>` : html`<div class="content"><div class="loading faint">${t('doc.loading')}</div></div>`}`;
}

// Parameters ---------------------------------------------------------------------

function Check({ label, checked, onChange, disabled = false }) {
  return html`<label class=${`check ${disabled ? 'disabled' : ''}`}>
    <input type="checkbox" checked=${checked} disabled=${disabled} onChange=${() => onChange(!checked)} />${label}</label>`;
}

function IndexStatus({ status, method, onBuild }) {
  if (!status) return html`<div class="hint">${t('doc.loading')}</div>`;
  if (status.error) return html`<div class="problem">${errorText(status.error)}</div>`;
  const chunked = status.documents - status.stale;
  return html`
    <dl class="facts">
      <dt>${t('play.index.documents')}</dt><dd class="num">${formatNumber(chunked)} / ${formatNumber(status.documents)}</dd>
      <dt>${t('play.index.chunks')}</dt><dd class="num">${formatNumber(status.chunks)}</dd>
      <dt>${t('play.index.toEmbed')}</dt><dd class="num">${status.to_embed === null ? '—' : formatNumber(status.to_embed)}</dd>
    </dl>
    ${status.embedding_error ? (method === 'bm25'
      ? html`<div class="hint">${t('play.index.vectorsLater')}</div>`
      : html`<div class="problem">${errorText(`embed.${status.embedding_error}`)}</div>`) : null}
    ${status.stale || (status.to_embed && method !== 'bm25') ? html`<button class="btn" onClick=${onBuild}>${t('play.index.build')}</button>` : null}`;
}

function techniquesSummary(q, rr) {
  const on = [];
  if (q.transform !== 'none') on.push(t(`play.transform.${q.transform}`));
  if (rr.method !== 'none') on.push(t(`play.rerank.${rr.method}`));
  return on.length ? on.join(' · ') : t('play.techniquesOff');
}

function ConfigPanel({ config, set, models, refreshModels, status, onBuild, documents, docIds, setDocIds }) {
  const { chunking, retrieval: r, context: c, generation: g, query: q, rerank: rr } = config;
  const unit = chunking.unit === 'tokens' ? 'tokens' : 'chars';
  return html`
    <aside class="panel lab-params">
      <${Group} id="play.index" title=${t('play.group.index')} tag=${t('play.tag.embed')} tone="warn"
               summary=${`${t(`lab.strategy.${chunking.strategy}`)} · ${formatNumber(chunking.size)} ${t(`lab.unitShort.${unit}`)} · ${config.embedding.model}${config.contextual.method === 'llm' ? ` · ${t('play.contextual')}` : ''}`}>
        <div class="field">
          <label for="play-strategy">${t('lab.strategy')}</label>
          <select id="play-strategy" value=${chunking.strategy} onChange=${(e) => set('chunking', { strategy: e.target.value })}>
            ${STRATEGIES.map((s) => html`<option value=${s}>${t(`lab.strategy.${s}`)}</option>`)}
          </select>
        </div>
        <${Range} id="play-size" label=${t('lab.size')} value=${chunking.size} unit=${unit}
                  min=${unit === 'tokens' ? 32 : 100} max=${unit === 'tokens' ? 2048 : 8000} step=${unit === 'tokens' ? 16 : 50}
                  onInput=${(size) => set('chunking', { size, overlap: Math.min(chunking.overlap, size >> 1), min_size: Math.min(chunking.min_size, size >> 1) })} />
        <${Range} id="play-overlap" label=${t('lab.overlap')} value=${chunking.overlap} unit=${unit}
                  min=${0} max=${chunking.size >> 1} step=${unit === 'tokens' ? 8 : 10} onInput=${(overlap) => set('chunking', { overlap })} />
        <div class="field">
          <label for="play-embedding">${t('models.slot.embedding')}</label>
          <select id="play-embedding" value=${config.embedding.model} onFocus=${refreshModels} onChange=${(e) => set('embedding', { model: e.target.value })}>
            <option value=${config.embedding.model}>${config.embedding.model}</option>
            <${EmbeddingOptions} models=${models} />
          </select>
        </div>
        ${chunking.strategy === 'semantic' ? html`
          <${Range} id="play-breakpoint" label=${t('lab.breakpoint')} value=${chunking.breakpoint} unit="none"
                    min=${50} max=${99} step=${1} onInput=${(breakpoint) => set('chunking', { breakpoint })} />` : null}
        <${Check} label=${t('play.contextual')} checked=${config.contextual.method === 'llm'}
                  onChange=${(on) => set('contextual', { method: on ? 'llm' : 'none' })} />
        ${config.contextual.method === 'llm' ? html`
          <div class="field">
            <label for="play-contextual-model">${t('play.contextualModel')}</label>
            <select id="play-contextual-model" value=${`${config.contextual.backend}|${config.contextual.model}`} onFocus=${refreshModels} onChange=${(e) => {
              const [backend, ...rest] = e.target.value.split('|');
              set('contextual', { backend, model: rest.join('|') });
            }}>
              <option value=${`${config.contextual.backend}|${config.contextual.model}`}>${config.contextual.model}</option>
              <${AnswerOptions} models=${models} paid=${false} />
            </select>
          </div>` : null}
        <span class="hint">${t(config.contextual.method === 'llm' ? 'play.contextualHint' : 'play.contextualOff')}</span>
        <${IndexStatus} status=${status} method=${r.method} onBuild=${onBuild} />
      <//>

      <${Group} id="play.retrieval" title=${t('play.group.retrieval')} tag=${t('play.tag.free')} tone="success"
               summary=${`${t(`play.method.${r.method}`)} · top-k ${r.top_k}${r.mmr ? ' · MMR' : ''}`}>
        <div class="segmented" role="group" aria-label=${t('play.method')}>
          ${['dense', 'bm25', 'hybrid'].map((m) => html`
            <button aria-pressed=${r.method === m} onClick=${() => set('retrieval', { method: m })}>${t(`play.method.${m}`)}</button>`)}
        </div>
        <${Range} id="play-topk" label=${t('play.topK')} value=${r.top_k} unit="none" min=${1} max=${20} step=${1}
                  onInput=${(top_k) => set('retrieval', { top_k })} />
        <${Range} id="play-route" label=${t('play.routeTopN')} value=${config.routing?.top_n ?? 0} unit="none" min=${0} max=${10} step=${1}
                  onInput=${(top_n) => set('routing', { top_n })} />
        <div class="hint">${t('play.routeHint')}</div>
        ${r.method !== 'bm25' ? html`
          <${Range} id="play-min" label=${t('play.minScore')} value=${r.min_score} unit="none" min=${0} max=${0.9} step=${0.05}
                    onInput=${(min_score) => set('retrieval', { min_score })} />` : null}
        ${r.method === 'hybrid' ? html`
          <div class="field">
            <label for="play-fusion">${t('play.fusion')}</label>
            <select id="play-fusion" value=${r.fusion} onChange=${(e) => set('retrieval', { fusion: e.target.value })}>
              <option value="rrf">${t('play.fusion.rrf')}</option><option value="weighted">${t('play.fusion.weighted')}</option>
            </select>
          </div>
          ${r.fusion === 'rrf'
            ? html`<${Range} id="play-rrfk" label=${t('play.rrfK')} value=${r.rrf_k} unit="none" min=${1} max=${200} step=${1}
                              onInput=${(rrf_k) => set('retrieval', { rrf_k })} />`
            : html`<${Range} id="play-alpha" label=${t('play.alpha')} value=${r.alpha} unit="none" min=${0} max=${1} step=${0.05}
                              onInput=${(alpha) => set('retrieval', { alpha })} />`}` : null}
        ${r.method !== 'dense' ? html`
          <${Check} label=${t('play.fold')} checked=${r.fold} onChange=${(fold) => set('retrieval', { fold })} />
          <${Range} id="play-stem" label=${t('play.stem')} value=${r.stem} unit="none" min=${0} max=${10} step=${1}
                    onInput=${(stem) => set('retrieval', { stem })} />
          <span class="hint">${t('play.stemHint')}</span>` : null}
        <${Check} label=${t('play.mmr')} checked=${r.mmr} onChange=${(mmr) => set('retrieval', { mmr })} />
        ${r.mmr ? html`
          <${Range} id="play-lambda" label=${t('play.mmrLambda')} value=${r.mmr_lambda} unit="none" min=${0} max=${1} step=${0.05}
                    onInput=${(mmr_lambda) => set('retrieval', { mmr_lambda })} />` : null}
      <//>

      <${Group} id="play.techniques" title=${t('play.group.techniques')} tag=${t('play.tag.llm')} tone="danger"
               summary=${techniquesSummary(q, rr)}>
        <div class="field">
          <label for="play-transform">${t('play.transform')}</label>
          <select id="play-transform" value=${q.transform} onChange=${(e) => set('query', { transform: e.target.value })}>
            ${['none', 'multi', 'hyde'].map((x) => html`<option value=${x}>${t(`play.transform.${x}`)}</option>`)}
          </select>
          <span class="hint">${t(`play.transformHint.${q.transform}`)}</span>
        </div>
        ${q.transform === 'multi' ? html`
          <${Range} id="play-variants" label=${t('play.variants')} value=${q.variants} unit="none" min=${1} max=${6} step=${1}
                    onInput=${(variants) => set('query', { variants })} />` : null}
        <div class="field">
          <label for="play-rerank">${t('play.rerank')}</label>
          <select id="play-rerank" value=${rr.method} onChange=${(e) => set('rerank', { method: e.target.value })}>
            ${['none', 'llm'].map((x) => html`<option value=${x}>${t(`play.rerank.${x}`)}</option>`)}
          </select>
          <span class="hint">${t(`play.rerankHint.${rr.method}`)}</span>
        </div>
        ${rr.method === 'llm' ? html`
          <${Range} id="play-candidates" label=${t('play.candidates')} value=${rr.candidates} unit="none" min=${Math.max(2, r.top_k)} max=${50} step=${1}
                    onInput=${(candidates) => set('rerank', { candidates })} />` : null}
        <div class="hint">${t('play.techniquesHint', { model: g.model })}</div>
      <//>

      <${Group} id="play.context" title=${t('play.group.context')} tag=${t('play.tag.free')} tone="success"
               summary=${`${formatNumber(c.max_tokens)} ${t('lab.unitShort.tokens')} · ${t(`play.order.${c.order}`)}`}>
        <${Range} id="play-ctx" label=${t('play.maxContext')} value=${c.max_tokens} unit="tokens" min=${500} max=${32000} step=${500}
                  onInput=${(max_tokens) => set('context', { max_tokens })} />
        <div class="field">
          <label for="play-order">${t('play.order')}</label>
          <select id="play-order" value=${c.order} onChange=${(e) => set('context', { order: e.target.value })}>
            ${['score', 'document', 'edges'].map((o) => html`<option value=${o}>${t(`play.order.${o}`)}</option>`)}
          </select>
        </div>
        <${Check} label=${t('play.merge')} checked=${c.merge_adjacent || c.neighbors > 0} disabled=${c.neighbors > 0}
                  onChange=${(merge_adjacent) => set('context', { merge_adjacent })} />
        ${c.neighbors > 0 ? html`<div class="hint">${t('play.mergeForced')}</div>` : null}
        <${Range} id="play-neighbors" label=${t('play.neighbors')} value=${c.neighbors} unit="none" min=${0} max=${3} step=${1}
                  onInput=${(neighbors) => set('context', { neighbors })} />
        <div class="hint">${t('play.neighborsHint')}</div>
      <//>

      <${Group} id="play.generation" title=${t('play.group.generation')} tag=${t('play.tag.llm')} tone="danger"
               summary=${`${g.model} · ${formatNumber(g.max_tokens)} ${t('lab.unitShort.tokens')}`}>
        <div class="field">
          <label for="play-model">${t('models.slot.answer')}</label>
          <select id="play-model" value=${`${g.backend}|${g.model}`} onFocus=${refreshModels} onChange=${(e) => {
            const [backend, ...rest] = e.target.value.split('|');
            set('generation', { backend, model: rest.join('|') });
          }}>
            <option value=${`${g.backend}|${g.model}`}>${g.model}</option>
            <${AnswerOptions} models=${models} />
          </select>
          <span class="hint">${t(`play.backendHint.${g.backend}`)}</span>
        </div>
        <${Range} id="play-maxout" label=${t('play.maxOutput')} value=${g.max_tokens} unit="tokens" min=${128} max=${8192} step=${128}
                  onInput=${(max_tokens) => set('generation', { max_tokens })} />
        ${g.backend === 'ollama' ? html`
          <${Range} id="play-numctx" label=${t('play.numCtx')} value=${g.num_ctx} unit="tokens" min=${2048} max=${32768} step=${1024}
                    onInput=${(num_ctx) => set('generation', { num_ctx })} />
          <${Range} id="play-temp" label=${t('play.temperature')} value=${g.temperature ?? 0} unit="none" min=${0} max=${1.5} step=${0.05}
                    onInput=${(temperature) => set('generation', { temperature })} />` : html`
          <div class="field">
            <label for="play-effort">${t('play.effort')}</label>
            <select id="play-effort" value=${g.effort ?? ''} onChange=${(e) => set('generation', { effort: e.target.value || null })}>
              <option value="">${t('play.effort.default')}</option>
              ${EFFORTS.map((x) => html`<option value=${x}>${t(`play.effort.${x}`)}</option>`)}
            </select>
          </div>`}
        <${Check} label=${t('play.strict')} checked=${g.strict} onChange=${(strict) => set('generation', { strict })} />
      <//>

      <${Group} id="play.documents" title=${t('play.group.documents')}
               summary=${docIds === null ? t('play.allDocuments') : `${formatNumber(docIds.length)} / ${formatNumber(documents.length)}`}>
        <${Check} label=${t('play.allDocuments')} checked=${docIds === null}
                  onChange=${(all) => setDocIds(all ? null : documents.map((d) => d.id))} />
        ${docIds !== null ? documents.map((d) => html`
          <${Check} label=${d.filename} checked=${docIds.includes(d.id)}
                    onChange=${(on) => setDocIds(on ? [...docIds, d.id] : docIds.filter((x) => x !== d.id))} />`) : null}
      <//>
    </aside>`;
}

// Results ------------------------------------------------------------------------

function Confirm({ estimate, onRun, onCancel, running }) {
  return html`
    <div class="notice confirm">
      <div>
        <strong>${t('play.confirm.title')}</strong>
        <p>${t('play.confirm.body', { model: estimate.model, tokens: estimate.input_tokens, output: estimate.max_output_tokens })}
          ${estimate.extra_calls ? ` ${t('play.confirm.extra', { n: estimate.extra_calls })}` : ''}</p>
        <p class="num">${t('play.confirm.cost', { input: formatMoney(estimate.cost_input_usd), max: formatMoney(estimate.cost_max_usd) })}</p>
        ${estimate.priced ? null : html`<p class="problem">${t('play.confirm.unpriced')}</p>`}
      </div>
      <div class="confirm-actions">
        <button class="btn" onClick=${onCancel}>${t('common.cancel')}</button>
        <button class="btn primary" disabled=${running} onClick=${onRun}>
          ${t('play.confirm.run', { max: formatMoney(estimate.cost_max_usd) })}</button>
      </div>
    </div>`;
}

function Stages({ stages }) {
  const byName = Object.fromEntries(stages.map((s) => [s.stage, s]));
  return html`
    <div class="stages">
      ${STAGES.map((name) => {
        const s = byName[name] ?? { status: 'skipped' };
        const lines = [];
        if (s.ms !== undefined) lines.push(t('play.ms', { ms: s.ms }));
        if (s.model) lines.push(s.model);
        if (s.cached !== undefined) lines.push(t(s.cached ? 'play.cached' : 'play.embedded'));
        if (s.reused) lines.push(t('play.reused'));
        if (s.kind) lines.push(t(`play.transform.${s.kind}`));
        for (const query of s.queries ?? []) lines.push(`“${query.length > 90 ? `${query.slice(0, 90)}…` : query}”`);
        if (s.of !== undefined) lines.push(t('play.routed', { n: s.documents, total: s.of }));
        if (s.missing) lines.push(t('play.unsummarized', { n: s.missing }));
        if (s.selected !== undefined) lines.push(t('play.selected', { n: s.selected, total: s.candidates }));
        if (s.sources !== undefined) lines.push(t('play.sources', { n: s.sources, tokens: s.tokens }));
        if (s.tokens_in !== undefined) lines.push(t('play.tokensInOut', { input: s.tokens_in, output: s.tokens_out }));
        if (s.backend === 'api') lines.push(formatMoney(s.cost_usd));
        if (s.backend === 'cli') lines.push(t('play.apiEquiv', { amount: formatMoney(s.api_equiv_usd) }));
        if (s.backend === 'ollama') lines.push(formatMoney(0));
        for (const w of s.warnings ?? []) lines.push(t(`play.warning.${w}`));
        return html`
          <div class=${`stage ${s.status}`}>
            <div class="stage-name">${t(`play.stage.${name}`)}</div>
            ${s.status === 'skipped' ? html`<div class="hint">${t('play.skipped')}</div>`
              : lines.map((line) => html`<div class="stage-line num">${line}</div>`)}
          </div>`;
      })}
    </div>`;
}

function Answer({ answer, retrieved, onCite, viewing }) {
  if (answer.not_found) {
    const near = retrieved.filter((r) => !r.used).slice(0, 3);
    return html`
      <section class="panel answer not-found">
        <h2>${t('play.answer')}</h2>
        <p>${t(answer.reason === 'no_sources' ? 'play.noSources' : 'play.notFound')}</p>
        ${near.length ? html`<p class="hint">${t('play.closest')}</p>
          <ul>${near.map((r) => html`<li>${sourceLabel(r)}</li>`)}</ul>` : null}
      </section>`;
  }
  const byNumber = Object.fromEntries(answer.citations.map((c) => [c.n, c]));
  const parts = [];
  let last = 0;
  for (const match of answer.text.matchAll(CITATION)) {
    parts.push(answer.text.slice(last, match.index));
    for (const n of numbersIn(match[1])) {
      const citation = byNumber[n];
      parts.push(citation
        ? html`<button class=${`cite ${viewing?.n === n ? 'active' : ''}`} title=${sourceLabel(citation)}
                       onClick=${() => onCite(citation)}>${n}</button>`
        : html`<span class="cite unknown" title=${t('play.unknownSource')}>${n}</span>`);
    }
    last = match.index + match[0].length;
  }
  parts.push(answer.text.slice(last));
  const files = new Set(answer.citations.map((c) => c.filename));
  return html`
    <section class="panel answer">
      <h2>${t('play.answer')}</h2>
      <div class="answer-text">${parts}</div>
      <div class="hint">${t('play.citedFrom', { n: files.size })}</div>
      ${answer.unknown.length ? html`<div class="problem">${t('play.unknownCited', { numbers: answer.unknown.join(', ') })}</div>` : null}
    </section>`;
}

function SourceViewer({ citation, retrieved, onClose, onError }) {
  const [doc, setDoc] = useState(null);
  const [found, setFound] = useState(null);
  const [page, setPage] = useState(citation.focus_page ?? citation.page);

  useEffect(() => {
    setFound(null);
    api.get(`/api/documents/${citation.doc_id}`).then(setDoc, onError);
    api.get(`/api/documents/${citation.doc_id}/locate-raw?raw_start=${citation.raw_start}&raw_end=${citation.raw_end}`)
      .then((r) => { setFound(r); setPage(citation.focus_page ?? r.page); }, onError);
  }, [citation]);

  const text = retrieved.filter((r) => r.source === citation.n).map((r) => r.body).join('\n…\n');
  return html`
    <section class="panel source-view">
      <div class="pinned-head">
        <strong>${t('play.sourceN', { n: citation.n })} · ${sourceLabel(citation)}</strong>
        <button class="close" aria-label=${t('common.close')} onClick=${onClose}>×</button>
      </div>
      <pre class="chunk-text">${text}</pre>
      ${doc?.kind === 'pdf' && found ? html`
        <div class="source-page">
          <${PageViewer} doc=${doc} page=${page} rects=${found.boxes[page] ?? []}
                         onPage=${setPage} onError=${onError} />
        </div>` : null}
    </section>`;
}

function Retrieved({ rows, method }) {
  const [open, setOpen] = useState(null);
  if (!rows.length) return null;
  const top = Math.max(...rows.map((r) => r.score), 1e-9);
  return html`
    <section class="panel table-panel">
      <table class="retrieved">
        <thead><tr>
          <th class="right">${t('play.col.rank')}</th><th>${t('play.col.chunk')}</th>
          ${method !== 'bm25' ? html`<th class="right">${t('play.col.dense')}</th>` : null}
          ${method !== 'dense' ? html`<th class="right">${t('play.col.bm25')}</th>` : null}
          <th>${t('play.col.score')}</th><th>${t('play.col.status')}</th>
        </tr></thead>
        <tbody>${rows.map((r) => html`
          <tr key=${r.id} class="clickable" onClick=${() => setOpen(open === r.id ? null : r.id)}>
            <td class="num right">${r.rank}</td>
            <td class="chunk-cell">
              ${r.source ? html`<span class="cite static">${r.source}</span>` : null}
              ${sourceLabel(r)}
              ${r.heading ? html`<span class="faint"> · ${r.heading}</span>` : null}
              ${open === r.id ? html`<pre class="chunk-text">${r.body}</pre>` : null}
            </td>
            ${method !== 'bm25' ? html`<td class="num right">${r.dense === null ? '—' : formatNumber(r.dense, { maximumFractionDigits: 3 })}</td>` : null}
            ${method !== 'dense' ? html`<td class="num right">${r.bm25 === null ? '—' : formatNumber(r.bm25, { maximumFractionDigits: 2 })}</td>` : null}
            <td><span class="bar"><i style=${{ width: `${Math.max(0, r.score / top) * 100}%` }}></i></span></td>
            <td><span class=${`pill ${r.used ? 'accent' : r.reason === 'below_threshold' ? 'warn' : ''}`}>
              ${t(r.used ? 'play.used' : `play.reason.${r.reason}`)}</span></td>
          </tr>`)}</tbody>
      </table>
    </section>`;
}

function Prompt({ prompt }) {
  return html`
    <details class="panel prompt">
      <summary>${t('play.prompt')}
        <span class="num faint"> · ${prompt.num_ctx
          ? t('play.promptFit', { tokens: prompt.tokens_est, num_ctx: prompt.num_ctx })
          : t('play.promptTokens', { tokens: prompt.tokens_est })}</span>
      </summary>
      <h2>${t('play.system')}</h2>
      <pre class="chunk-text">${prompt.system}</pre>
      <h2>${t('play.user')}</h2>
      <pre class="chunk-text">${prompt.user}</pre>
    </details>`;
}
