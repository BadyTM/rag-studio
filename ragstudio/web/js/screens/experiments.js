// Experiments: sweep configurations over an eval set, see quality against cost with
// confidence intervals, and confirm the winner on held-out questions.

import { html, useState, useEffect, useRef } from '../../vendor/preact-htm.module.js';
import { api } from '../api.js';
import { t, has, formatNumber, formatMoney, formatDuration } from '../i18n.js';
import { Header, Empty, errorText } from '../ui.js';
import { handoff, shared } from '../state.js';
import { configLine, JUDGED } from './evals.js';
import { JudgePicker, CallsLine, PaidConfirm, answerModels } from './models.js';

const QUALITY = ['recall', 'hit', 'mrr', 'ndcg', 'doc_hit', 'precision'];
const RATES = new Set(['recall', 'hit', 'doc_hit', 'precision', ...JUDGED]);
const COSTS = ['context', 'latency_ms', 'usd'];
const POLL_MS = 1500;
const ESTIMATE_DEBOUNCE_MS = 300;

// What a sweep can vary: how its values are entered and shown. `labels` prefixes a choice's label key.
const PARAMS = {
  'chunking.strategy': { label: 'lab.strategy', kind: 'choice', options: ['fixed', 'recursive', 'sentence', 'paragraph', 'heading', 'semantic'], labels: 'lab.strategy.' },
  'chunking.breakpoint': { label: 'lab.breakpoint', kind: 'int', start: [80, 90, 95] },
  'contextual.method': { label: 'play.contextual', kind: 'choice', options: ['none', 'llm'], labels: 'play.contextual.' },
  'chunking.size': { label: 'lab.size', kind: 'int', start: [150, 300, 512] },
  'chunking.overlap': { label: 'lab.overlap', kind: 'int', start: [0, 64] },
  'chunking.min_size': { label: 'lab.minSize', kind: 'int', start: [0, 64] },
  'chunking.unit': { label: 'lab.unit', kind: 'choice', options: ['tokens', 'chars'], labels: 'lab.unit.' },
  'chunking.prepend_title': { label: 'lab.prepend.title', kind: 'bool' },
  'chunking.prepend_heading': { label: 'lab.prepend.heading', kind: 'bool' },
  'parsing.headers': { label: 'doc.opt.headers', kind: 'bool' },
  'parsing.dehyphenate': { label: 'doc.opt.dehyphenate', kind: 'bool' },
  'embedding.model': { label: 'models.slot.embedding', kind: 'model' },
  'retrieval.method': { label: 'play.method', kind: 'choice', options: ['bm25', 'dense', 'hybrid'], labels: 'play.method.' },
  'retrieval.top_k': { label: 'play.topK', kind: 'int', start: [3, 6, 10] },
  'retrieval.min_score': { label: 'play.minScore', kind: 'number', start: [0, 0.3] },
  'retrieval.fusion': { label: 'play.fusion', kind: 'choice', options: ['rrf', 'weighted'], labels: 'play.fusion.' },
  'retrieval.rrf_k': { label: 'play.rrfK', kind: 'int', start: [10, 60] },
  'retrieval.alpha': { label: 'play.alpha', kind: 'number', start: [0.3, 0.5, 0.7] },
  'retrieval.k1': { label: 'exp.param.k1', kind: 'number', start: [0.9, 1.2, 1.5] },
  'retrieval.b': { label: 'exp.param.b', kind: 'number', start: [0.5, 0.75] },
  'retrieval.fold': { label: 'play.fold', kind: 'bool' },
  'retrieval.stem': { label: 'play.stem', kind: 'int', start: [0, 5] },
  'retrieval.mmr': { label: 'play.mmr', kind: 'bool' },
  'retrieval.mmr_lambda': { label: 'play.mmrLambda', kind: 'number', start: [0.5, 0.7] },
  'retrieval.fetch_k': { label: 'exp.param.fetchK', kind: 'int', start: [20, 40] },
  'query.transform': { label: 'play.transform', kind: 'choice', options: ['none', 'multi', 'hyde'], labels: 'play.transform.' },
  'query.variants': { label: 'play.variants', kind: 'int', start: [2, 4] },
  'rerank.method': { label: 'play.rerank', kind: 'choice', options: ['none', 'llm'], labels: 'play.rerank.' },
  'rerank.candidates': { label: 'play.candidates', kind: 'int', start: [10, 20] },
  'context.max_tokens': { label: 'play.maxContext', kind: 'int', start: [1500, 3000] },
  'context.order': { label: 'play.order', kind: 'choice', options: ['score', 'document', 'edges'], labels: 'play.order.' },
  'context.merge_adjacent': { label: 'play.merge', kind: 'bool' },
  'context.neighbors': { label: 'play.neighbors', kind: 'int', start: [0, 1] },
  // Answers are written only in a judged sweep, so only there do these make runs differ.
  'generation.model': { label: 'models.slot.answer', kind: 'answerModel', judged: true },
  'generation.strict': { label: 'play.strict', kind: 'bool', judged: true },
  'generation.temperature': { label: 'play.temperature', kind: 'number', start: [0.2, 0.7], judged: true },
  'generation.max_tokens': { label: 'play.maxOutput', kind: 'int', start: [512, 1024], judged: true },
};
// A first sweep that answers the usual question: chunk size × method × how many chunks.
const STARTER = [
  { key: 'chunking.size', text: '150, 300, 512' },
  { key: 'retrieval.method', values: ['bm25', 'dense', 'hybrid'] },
  { key: 'retrieval.top_k', text: '3, 6' },
];

// Survives switching screens within a session.
const remembered = { id: null, metric: 'recall', axis: 'context' };

function expError(code, params = {}) {
  const rest = code.startsWith('experiment.') ? code.slice('experiment.'.length) : code;
  const shown = params.parameter ? { ...params, parameter: paramLabel(params.parameter) } : params;
  if (has(`expError.${rest}`)) return t(`expError.${rest}`, shown);
  return has(`evalError.${code}`) ? t(`evalError.${code}`, shown) : errorText(code, shown);
}

function paramLabel(key) {
  return PARAMS[key] ? t(PARAMS[key].label) : key;
}

function valueLabel(key, value) {
  const spec = PARAMS[key];
  if (typeof value === 'boolean') return t(value ? 'exp.yes' : 'exp.no');
  if (spec?.kind === 'choice') return t(`${spec.labels}${value}`);
  if (typeof value === 'number') return formatNumber(value);
  return String(value);
}

function quality(metric, number) {
  if (number === null || number === undefined) return '—';
  if (RATES.has(metric)) return formatNumber(number, { style: 'percent', maximumFractionDigits: 0 });
  return formatNumber(number, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function signed(metric, number) {
  const text = RATES.has(metric)
    ? `${formatNumber(number * 100, { minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: 'always' })} pp`
    : formatNumber(number, { maximumFractionDigits: 2, minimumFractionDigits: 2, signDisplay: 'always' });
  return text;
}

function cost(axis, value) {
  if (value === null || value === undefined) return '—';
  if (axis === 'usd') return t('exp.cost.usdValue', { amount: formatMoney(value) });
  if (axis === 'latency_ms') return `${formatNumber(Math.round(value))} ms`;
  return `${formatNumber(Math.round(value))} ${t('evals.unit.tokens')}`;
}

function Changes({ changes }) {
  const keys = Object.keys(changes);
  if (!keys.length) return html`<span class="faint">${t('exp.base')}</span>`;
  return html`<span class="changes">${keys.map((key) => html`
    <span class="chip" title=${paramLabel(key)}>${paramLabel(key)} <b>${valueLabel(key, changes[key])}</b></span>`)}</span>`;
}

export function ExperimentsScreen({ version, settings, onJob, onActive, onNavigate, onError }) {
  const [list, setList] = useState(null);
  const [id, setId] = useState(remembered.id);
  const [metric, setMetric] = useState(remembered.metric);
  const [axis, setAxis] = useState(remembered.axis);
  const [detail, setDetail] = useState(null);
  const [sets, setSets] = useState([]);
  const [creating, setCreating] = useState(false);
  const [compare, setCompare] = useState({ a: null, b: null });
  const [selected, setSelected] = useState(null);
  const [problem, setProblem] = useState(null);
  const [confirming, setConfirming] = useState(false);
  const [exported, setExported] = useState(null);
  const [paying, setPaying] = useState(null);       // {path, body, estimate}: a paid run waiting for a yes

  remembered.id = id;
  remembered.metric = metric;
  remembered.axis = axis;

  function loadList(select) {
    return api.get('/api/experiments').then((found) => {
      setList(found.experiments);
      const wanted = select ?? id;
      setId(found.experiments.some((e) => e.id === wanted) ? wanted : found.experiments[0]?.id ?? null);
    }, onError);
  }

  function loadDetail() {
    if (id === null) { setDetail(null); return Promise.resolve(); }
    return api.get(`/api/experiments/${id}?metric=${metric}&axis=${axis}`).then(setDetail, onError);
  }

  useEffect(() => {
    loadList();
    api.get('/api/evals').then((found) => setSets(found.sets), onError);
  }, [version]);
  useEffect(() => { setCompare({ a: null, b: null }); setSelected(null); setProblem(null); setConfirming(false); setExported(null); setPaying(null); }, [id]);
  useEffect(() => { loadDetail(); }, [id, metric, axis, version]);

  // While runs are going, refresh so the table and the plot fill in as they finish.
  const running = detail?.experiment.running;
  useEffect(() => {
    if (!running) return undefined;
    const timer = setInterval(() => { loadDetail(); loadList(); }, POLL_MS);
    return () => clearInterval(timer);
  }, [running, id, metric, axis]);

  async function start(path, body) {
    setProblem(null);
    setPaying(null);
    try {
      const started = await api.post(path, body);
      onJob(started.job);
      await loadDetail();
      await loadList();
    } catch (error) {
      if (error.code === 'confirm_required') setPaying({ path, body, estimate: error.params.estimate });
      else setProblem(error);
    }
  }

  async function activate(run) {
    try {
      const { active } = await api.post(`/api/experiments/runs/${run.id}/activate`, {});
      onActive(active);
    } catch (error) {
      onError(error);
    }
  }

  function openInPlayground(run) {
    handoff.pipeline = run.config;
    onNavigate('playground');
  }

  async function remove() {
    try {
      await api.del(`/api/experiments/${id}`);
      await loadList(null);
    } catch (error) {
      setProblem(error);
    }
  }

  async function exportJson() {
    try {
      setExported((await api.post(`/api/experiments/${id}/export`, {})).path);
    } catch (error) {
      onError(error);
    }
  }

  const current = list?.find((e) => e.id === id);
  const analysis = detail?.analysis;
  const pending = detail ? detail.runs.filter((r) => r.status !== 'done').length : 0;
  // Once per leader: a different metric can have a different leader, which is confirmed on its own.
  const canConfirm = analysis?.leader && !running && detail.test_questions > 0 && detail.confirmation?.status === 'not_run';
  const activeConfig = settings['pipeline.active']?.config;
  const judge = detail?.experiment.judge;
  const metrics = judge ? [...QUALITY, ...JUDGED] : QUALITY;

  // A retrieval-only sweep has no judged metric to show.
  useEffect(() => { if (detail && !metrics.includes(metric)) setMetric('recall'); }, [detail?.experiment.id, judge]);

  return html`
    <${Header} title=${t('nav.experiments')}>
      ${list?.length ? html`
        <select class="set-select" aria-label=${t('exp.sweep')} value=${id ?? ''} onChange=${(e) => setId(Number(e.target.value))}>
          ${list.map((e) => html`<option value=${e.id}>${e.name}</option>`)}
        </select>
        ${current ? html`<span class="pill num">${t('exp.runsDone', { done: current.done, n: current.runs })}</span>` : null}
        ${judge ? html`<span class="pill" title=${t('judge.fixedHint')}>${t('judge.by', { model: judge.model })}</span>` : null}
        ${detail?.experiment.condense?.slot ? html`<span class="pill" title=${t('exp.condenseFixedHint')}>
          ${t('exp.condenseBy', { model: detail.experiment.condense.slot.model })}</span>` : null}` : null}
      <button class=${`btn ${list?.length ? '' : 'primary'}`} onClick=${() => setCreating(true)}>${t('exp.new')}</button>
      ${list?.length ? html`
        <button class="btn primary" disabled=${!canConfirm} title=${detail && !detail.test_questions ? t('exp.confirm.noTest') : ''}
                onClick=${() => start(`/api/experiments/${id}/confirm`, { metric })}>${t('exp.confirm')}</button>` : null}
    <//>
    ${list === null ? html`<div class="content"><div class="loading faint">${t('doc.loading')}</div></div>`
      : !list.length ? html`
        <div class="content">
          <${Empty} icon="▲" heading=${t('screen.experiments.empty.heading')} body=${t('exp.emptyBody')} />
        </div>`
      : html`
        <div class="experiments">
          <section class="panel exp-bar">
            <div class="segmented" role="group" aria-label=${t('exp.metric')}>
              ${metrics.map((m) => html`<button aria-pressed=${metric === m} title=${t(`evals.metric.${m}.hint`)}
                                                onClick=${() => setMetric(m)}>${t(`evals.metric.${m}`)}</button>`)}
            </div>
            <div class="segmented" role="group" aria-label=${t('exp.costAxis')}>
              ${COSTS.map((c) => html`<button aria-pressed=${axis === c} onClick=${() => setAxis(c)}>${t(`exp.cost.${c}`)}</button>`)}
            </div>
            <span class="spacer"></span>
            ${detail ? html`
              <span class="faint">${t('exp.meta', { set: detail.experiment.eval_set_name, train: detail.runs.find((r) => r.status === 'done' && r.split === 'train')?.summary.n ?? '—', test: detail.test_questions })}</span>
              ${pending && !running ? html`<button class="link" onClick=${() => start(`/api/experiments/${id}/run`, {})}>${t('exp.resume', { n: pending })}</button>` : null}
              <button class="link" onClick=${exportJson}>${t('exp.export')}</button>
              <button class="link danger" disabled=${running} onClick=${() => (confirming ? remove() : setConfirming(true))}
                      onBlur=${() => setConfirming(false)}>${t(confirming ? 'exp.deleteConfirm' : 'exp.delete')}</button>` : null}
          </section>
          ${problem ? html`<div class="notice error">${expError(problem.code, problem.params)}</div>` : null}
          ${paying ? html`<${PaidConfirm} estimate=${paying.estimate} onCancel=${() => setPaying(null)}
                                         onRun=${() => start(paying.path, { ...paying.body, confirmed: true })} />` : null}
          ${exported ? html`<div class="notice">${t('exp.exported', { path: exported })}</div>` : null}
          ${detail ? html`<${Notices} detail=${detail} metric=${metric} running=${running} />` : null}
          ${detail && analysis ? html`
            <div class="exp-grid">
              <div class="exp-left">
                <section class="panel">
                  <h2>${t('exp.scatter', { metric: t(`evals.metric.${metric}`), cost: t(`exp.cost.${axis}`) })}</h2>
                  ${analysis.cost_available
                    ? html`<${Scatter} runs=${detail.runs} analysis=${analysis} metric=${metric} axis=${axis}
                                       selected=${selected} onSelect=${setSelected} />`
                    : html`<div class="hint">${t('exp.cost.usdUnavailable')}</div>`}
                </section>
                ${detail.curves.length ? html`
                  <section class="panel">
                    <h2>${t('exp.curves')}</h2>
                    <div class="hint">${t('exp.curvesHint')}</div>
                    <${Curves} curves=${detail.curves} metric=${metric} leader=${analysis.leader} />
                  </section>` : null}
              </div>
              ${compare.a !== null && compare.b !== null
                ? html`<${Comparison} id=${id} a=${compare.a} b=${compare.b} metric=${metric} runs=${detail.runs} judged=${Boolean(judge)}
                                       onClose=${() => setCompare({ a: null, b: null })} onError=${onError} />`
                : html`<${Results} detail=${detail} metric=${metric} axis=${axis} compare=${compare} selected=${selected}
                                    activeConfig=${activeConfig} onSelect=${setSelected} onCompare=${setCompare}
                                    onActivate=${activate} onPlayground=${openInPlayground} />`}
            </div>` : html`<div class="loading faint">${t('doc.loading')}</div>`}
        </div>`}
    ${creating ? html`<${SweepDialog} sets=${sets} settings=${settings} onCancel=${() => setCreating(false)} onError=${onError}
                                     onStarted=${(started) => { setCreating(false); onJob(started.job); loadList(started.id); }} />` : null}`;
}

// What the numbers mean: progress, whether the leader is really ahead, what test said.
function Notices({ detail, metric, running }) {
  const { analysis, confirmation, runs } = detail;
  const train = runs.filter((r) => r.split === 'train');
  const done = train.filter((r) => r.status === 'done').length;
  const failed = runs.filter((r) => r.status === 'failed').length;
  const notes = [];
  if (running) notes.push(html`<div class="notice">${t('exp.running', { done, n: train.length })}</div>`);
  if (failed && !running) notes.push(html`<div class="notice error">${t('exp.failedRuns', { n: failed })}</div>`);
  if (analysis.leader && analysis.same) {
    notes.push(html`<div class="notice warn">${t('exp.notMeasurable', { n: analysis.same })}</div>`);
  }
  if (analysis.mixed_summaries) notes.push(html`<div class="notice warn">${t('exp.mixedSummaries')}</div>`);
  if (confirmation?.status === 'done') {
    const winner = runs.find((r) => r.id === confirmation.winner);
    const challenger = runs.find((r) => r.id === confirmation.challenger);
    const d = confirmation.difference;
    notes.push(html`
      <div class=${`notice ${confirmation.verdict === 'better' ? 'success' : 'warn'}`}>
        <strong>${t(`exp.confirmed.${confirmation.verdict}`)}</strong>
        <div class="num">${t('exp.confirmed.detail', {
          winner: quality(metric, confirmation.winner_quality.mean), challenger: quality(metric, confirmation.challenger_quality.mean),
          diff: signed(metric, d.mean), low: signed(metric, d.low), high: signed(metric, d.high), n: d.n,
        })}</div>
        <div class="faint">${t('exp.confirmed.versus')} <${Changes} changes=${winner.changes} /> · <${Changes} changes=${challenger.changes} /></div>
      </div>`);
  } else if (confirmation?.status === 'failed') {
    notes.push(html`<div class="notice error">${t('exp.confirmFailed')}</div>`);
  }
  return notes;
}

function Results({ detail, metric, axis, compare, selected, activeConfig, onSelect, onCompare, onActivate, onPlayground }) {
  const { analysis } = detail;
  const train = detail.runs.filter((r) => r.split === 'train');
  const done = train.filter((r) => r.status === 'done' && analysis.rows[r.id])
    .sort((x, y) => analysis.rows[y.id].quality.mean - analysis.rows[x.id].quality.mean);
  const rest = train.filter((r) => !done.includes(r));
  const activeJson = activeConfig ? JSON.stringify(activeConfig) : null;
  const isActive = (run) => activeJson !== null && JSON.stringify(run.config) === activeJson;
  const swept = Object.keys(detail.experiment.grid);
  const chosen = done.find((r) => r.id === selected);
  const picking = compare.a !== null;

  function click(run) {
    if (picking) {
      if (run.id !== compare.a) onCompare({ a: compare.a, b: run.id });
    } else {
      onSelect(run.id === selected ? null : run.id);
    }
  }

  return html`
    <section class="panel table-panel exp-results">
      <div class="toolbar">
        ${picking ? html`
          <span>${t('exp.pickSecond', { n: detail.runs.find((r) => r.id === compare.a)?.seq })}</span>
          <span class="spacer"></span>
          <button class="link" onClick=${() => onCompare({ a: null, b: null })}>${t('common.cancel')}</button>`
        : chosen ? html`
          <strong class="num">#${chosen.seq}</strong><${Changes} changes=${chosen.changes} />
          <span class="spacer"></span>
          <button class="link" onClick=${() => onCompare({ a: chosen.id, b: null })}>${t('exp.compareWith')}</button>
          ${isActive(chosen) ? html`<span class="pill success">${t('exp.active')}</span>`
            : html`<button class="link" onClick=${() => onActivate(chosen)}>${t('exp.makeActive')}</button>`}
          <button class="link" onClick=${() => onPlayground(chosen)}>${t('exp.playground')}</button>`
        : html`<span class="faint">${t('exp.selectHint')}</span>`}
      </div>
      <table>
        <thead><tr>
          <th class="right">#</th>${swept.map((key) => html`<th title=${paramLabel(key)}>${paramLabel(key)}</th>`)}
          <th class="right">${t(`evals.metric.${metric}`)}</th><th>${t('exp.col.verdict')}</th>
          <th class="right">${t(`exp.cost.${axis}`)}</th><th class="right">${t('exp.col.chunks')}</th>
        </tr></thead>
        <tbody>
          ${done.map((run) => {
            const row = analysis.rows[run.id];
            return html`
              <tr class=${`clickable ${run.id === selected || run.id === compare.a ? 'selected' : ''}`} onClick=${() => click(run)}>
                <td class="num right">${run.seq}</td>
                ${swept.map((key) => html`<td class="num">${valueLabel(key, run.changes[key])}</td>`)}
                <td class="num right" title=${t('exp.ci')}>${quality(metric, row.quality.mean)}
                  <div class="ci">${quality(metric, row.quality.low)} – ${quality(metric, row.quality.high)}</div></td>
                <td>
                  ${row.verdict === 'best' ? html`<span class="pill accent">${t('exp.verdict.best')}</span>`
                    : row.verdict === 'same' ? html`<span class="pill" title=${t('exp.verdict.sameHint')}>${t('exp.verdict.same')}</span>`
                    : html`<span class="faint">${t('exp.verdict.worse')}</span>`}
                  ${row.pareto ? html` <span class="pill tag" title=${t('exp.paretoHint')}>${t('exp.pareto')}</span>` : null}
                  ${isActive(run) ? html` <span class="pill success">${t('exp.active')}</span>` : null}
                </td>
                <td class="num right">${cost(axis, row.cost)}</td>
                <td class="num right">${formatNumber(run.chunks)}</td>
              </tr>`;
          })}
          ${rest.map((run) => html`
            <tr>
              <td class="num right">${run.seq}</td>
              ${swept.map((key) => html`<td class="num">${valueLabel(key, run.changes[key])}</td>`)}
              <td colspan="4">${run.status === 'failed'
                ? html`<span class="problem">${expError(run.error_code ?? 'unexpected')}</span>`
                : html`<span class="faint">${t('exp.pending')}</span>`}</td>
            </tr>`)}
        </tbody>
      </table>
    </section>`;
}

// Plotting ----------------------------------------------------------------------

function niceTicks(low, high, count = 5) {
  if (!(high > low)) return [low];
  const step = 10 ** Math.floor(Math.log10((high - low) / count));
  const err = ((high - low) / count) / step;
  const nice = step * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
  const ticks = [];
  for (let v = Math.ceil(low / nice) * nice; v <= high + nice * 1e-9; v += nice) ticks.push(Number(v.toPrecision(12)));
  return ticks;
}

function logTicks(low, high) {
  const ticks = [];
  for (let e = Math.floor(Math.log10(low)); e <= Math.ceil(Math.log10(high)); e += 1) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      if (v >= low && v <= high) ticks.push(v);
    }
  }
  return ticks.length >= 2 ? ticks : [low, high];
}

// A scale from data to pixels; logarithmic when the values span more than a factor of 10.
function scale(values, from, to, { log = false, clamp = null } = {}) {
  let low = Math.min(...values);
  let high = Math.max(...values);
  const useLog = log && low > 0 && high / low >= 10;
  if (useLog) {
    low /= 1.25; high *= 1.25;
    const f = (v) => from + (Math.log(v) - Math.log(low)) / (Math.log(high) - Math.log(low)) * (to - from);
    return { at: f, ticks: logTicks(low, high), log: true };
  }
  const pad = (high - low) * 0.08 || Math.abs(high) * 0.1 || 0.05;
  low -= pad; high += pad;
  if (clamp) { low = Math.max(clamp[0], low); high = Math.min(clamp[1], high); }
  const f = (v) => from + (v - low) / (high - low) * (to - from);
  return { at: f, ticks: niceTicks(low, high), log: false };
}

function tickLabel(axis, value) {
  if (axis === 'usd') return formatMoney(value);
  return formatNumber(value, { maximumFractionDigits: 2 });
}

const W = 400;
const H = 260;
const M = { left: 46, right: 12, top: 10, bottom: 30 };

function Scatter({ runs, analysis, metric, axis, selected, onSelect }) {
  const [hover, setHover] = useState(null);
  const points = runs.filter((r) => analysis.rows[r.id]).map((r) => ({ run: r, ...analysis.rows[r.id] }));
  if (!points.length) return html`<div class="hint">${t('exp.noPoints')}</div>`;
  const rate = RATES.has(metric);
  const x = scale(points.map((p) => p.cost), M.left, W - M.right, { log: true });
  const y = scale(points.flatMap((p) => [p.quality.low, p.quality.high]), H - M.bottom, M.top, { clamp: rate ? [0, 1] : null });
  const front = points.filter((p) => p.pareto).sort((a, b) => a.cost - b.cost);
  const shown = points.find((p) => p.run.id === hover);
  return html`
    <div class="scatter">
      <svg viewBox=${`0 0 ${W} ${H}`} role="img" aria-label=${t('exp.scatterLabel')}>
        ${y.ticks.map((v) => html`
          <line class="grid" x1=${M.left} x2=${W - M.right} y1=${y.at(v)} y2=${y.at(v)} />
          <text class="tick" x=${M.left - 6} y=${y.at(v) + 3} text-anchor="end">${quality(metric, v)}</text>`)}
        ${x.ticks.map((v) => html`
          <text class="tick" x=${x.at(v)} y=${H - M.bottom + 14} text-anchor="middle">${tickLabel(axis, v)}</text>`)}
        <line class="axis" x1=${M.left} x2=${W - M.right} y1=${H - M.bottom} y2=${H - M.bottom} />
        <text class="axis-label" x=${(M.left + W - M.right) / 2} y=${H - 3} text-anchor="middle">
          ${t(`exp.cost.${axis}`)}${x.log ? ` · ${t('exp.logScale')}` : ''}</text>
        ${front.length > 1 ? html`<polyline class="front-line" points=${front.map((p) => `${x.at(p.cost)},${y.at(p.quality.mean)}`).join(' ')} />` : null}
        ${points.map((p) => html`
          <line class="whisker" x1=${x.at(p.cost)} x2=${x.at(p.cost)} y1=${y.at(p.quality.low)} y2=${y.at(p.quality.high)} />`)}
        ${points.map((p) => html`
          <g class=${`pt ${p.pareto ? 'front' : ''} ${p.verdict === 'best' ? 'best' : ''} ${hover === p.run.id || selected === p.run.id ? 'hover' : ''}`}>
            ${p.verdict === 'best' ? html`<circle class="ring" cx=${x.at(p.cost)} cy=${y.at(p.quality.mean)} r="8" />` : null}
            <circle class="dot" cx=${x.at(p.cost)} cy=${y.at(p.quality.mean)} r="4.5" />
            <circle class="hit" cx=${x.at(p.cost)} cy=${y.at(p.quality.mean)} r="11"
                    onMouseEnter=${() => setHover(p.run.id)} onMouseLeave=${() => setHover(null)}
                    onClick=${() => onSelect(selected === p.run.id ? null : p.run.id)} />
          </g>`)}
      </svg>
      ${shown ? html`
        <div class="tooltip" style=${{ left: `${(x.at(shown.cost) / W) * 100}%`, top: `${(y.at(shown.quality.mean) / H) * 100}%` }}>
          <div><b>#${shown.run.seq}</b> <${Changes} changes=${shown.run.changes} /></div>
          <div class="num">${t(`evals.metric.${metric}`)} ${quality(metric, shown.quality.mean)}
            <span class="faint">(${quality(metric, shown.quality.low)} – ${quality(metric, shown.quality.high)})</span></div>
          <div class="num">${t(`exp.cost.${axis}`)} ${cost(axis, shown.cost)}</div>
        </div>` : null}
      <div class="legend">
        <span><i class="key front"></i>${t('exp.pareto')}</span>
        <span><i class="key ring"></i>${t('exp.verdict.best')}</span>
        <span><i class="key whisker"></i>${t('exp.ciShort')}</span>
      </div>
    </div>`;
}

const CW = 190;
const CH = 104;
const CM = { left: 34, right: 22, top: 8, bottom: 24 };

function Curves({ curves, metric, leader }) {
  const all = curves.flatMap((c) => c.points.filter((p) => p.quality).flatMap((p) => [p.quality.low, p.quality.high]));
  if (!all.length) return null;
  const y = scale(all, CH - CM.bottom, CM.top, { clamp: RATES.has(metric) ? [0, 1] : null });
  return html`
    <div class="curves">
      ${curves.map((curve) => {
        const step = (CW - CM.left - CM.right) / Math.max(1, curve.points.length - 1);
        const at = (i) => (curve.points.length === 1 ? (CW + CM.left) / 2 : CM.left + i * step);
        const known = curve.points.map((p, i) => ({ ...p, i })).filter((p) => p.quality);
        return html`
          <figure class="curve">
            <figcaption>${paramLabel(curve.parameter)}</figcaption>
            <svg viewBox=${`0 0 ${CW} ${CH}`} role="img" aria-label=${paramLabel(curve.parameter)}>
              ${[y.ticks[0], y.ticks[y.ticks.length - 1]].map((v) => html`
                <line class="grid" x1=${CM.left} x2=${CW - CM.right} y1=${y.at(v)} y2=${y.at(v)} />
                <text class="tick" x=${CM.left - 4} y=${y.at(v) + 3} text-anchor="end">${quality(metric, v)}</text>`)}
              ${known.length > 1 ? html`<polyline class="line" points=${known.map((p) => `${at(p.i)},${y.at(p.quality.mean)}`).join(' ')} />` : null}
              ${known.map((p) => html`
                <line class="whisker" x1=${at(p.i)} x2=${at(p.i)} y1=${y.at(p.quality.low)} y2=${y.at(p.quality.high)} />
                <circle class=${`dot ${p.run_id === leader ? 'best' : ''}`} cx=${at(p.i)} cy=${y.at(p.quality.mean)} r="3.5">
                  <title>${valueLabel(curve.parameter, p.value)}: ${quality(metric, p.quality.mean)} (${quality(metric, p.quality.low)} – ${quality(metric, p.quality.high)})</title>
                </circle>`)}
              ${curve.points.map((p, i) => html`
                <text class="tick" x=${at(i)} y=${CH - CM.bottom + 13} text-anchor="middle">${valueLabel(curve.parameter, p.value)}</text>`)}
            </svg>
          </figure>`;
      })}
    </div>`;
}

// Comparison ----------------------------------------------------------------------

function firstRank(result) {
  return result && result.mrr > 0 ? Math.round(1 / result.mrr) : null;
}

function Comparison({ id, a, b, metric, runs, judged, onClose, onError }) {
  const [found, setFound] = useState(null);
  const [open, setOpen] = useState(null);       // question id whose two answers are shown
  useEffect(() => {
    api.get(`/api/experiments/${id}/compare?a=${a}&b=${b}&metric=${metric}`).then(setFound, onError);
  }, [id, a, b, metric]);
  const runA = runs.find((r) => r.id === a);
  const runB = runs.find((r) => r.id === b);
  const d = found?.difference;
  return html`
    <section class="panel table-panel exp-results">
      <div class="pinned-head compare-head">
        <div>
          <div><b>A</b> #${runA.seq} <${Changes} changes=${runA.changes} /></div>
          <div><b>B</b> #${runB.seq} <${Changes} changes=${runB.changes} /></div>
          ${d && d.mean !== null ? html`<div class="num">${t('exp.compare.difference', {
            metric: t(`evals.metric.${metric}`), diff: signed(metric, d.mean), low: signed(metric, d.low), high: signed(metric, d.high), n: d.n,
          })} · <b>${t(d.low > 0 ? 'exp.compare.aBetter' : d.high < 0 ? 'exp.compare.bBetter' : 'exp.verdict.same')}</b></div>` : null}
        </div>
        <button class="close" aria-label=${t('common.close')} onClick=${onClose}>×</button>
      </div>
      ${found ? html`
        ${judged ? html`<div class="hint pad">${t('exp.compare.openHint')}</div>` : null}
        <table class="compare">
          <thead><tr>
            <th>${t('evals.col.question')}</th><th>${t('evals.col.kind')}</th>
            <th class="right">A ${t(`evals.metric.${metric}`)}</th><th class="right">A ${t('exp.compare.rank')}</th>
            <th class="right">B ${t(`evals.metric.${metric}`)}</th><th class="right">B ${t('exp.compare.rank')}</th>
          </tr></thead>
          <tbody>${found.rows.map((row) => {
            const va = row.a?.[metric];
            const vb = row.b?.[metric];
            const tone = va === undefined || vb === undefined || va === vb ? '' : va > vb ? 'a-better' : 'b-better';
            return html`
              <tr class=${`${tone} ${judged ? 'clickable' : ''}`} onClick=${() => judged && setOpen(open === row.question_id ? null : row.question_id)}>
                <td class="question-cell" title=${row.question ?? ''}>${row.question ?? '—'}</td>
                <td>${t(`evals.kind.${row.kind}`)}</td>
                <td class="num right">${quality(metric, va)}</td><td class="num right">${firstRank(row.a) ?? '—'}</td>
                <td class="num right">${quality(metric, vb)}</td><td class="num right">${firstRank(row.b) ?? '—'}</td>
              </tr>
              ${open === row.question_id ? html`
                <tr class="answers-row"><td colspan="6">
                  <div class="two-answers">
                    ${[['A', row.a], ['B', row.b]].map(([side, r]) => html`
                      <div>
                        <div class="label">${t('exp.compare.answer', { side })}</div>
                        ${!r ? '—' : r.not_found ? html`<div class="faint">${t('judge.refused')}</div>` : html`<div class="answer-text">${r.answer}</div>`}
                        ${r?.verdict?.note ? html`<div class="hint">${t('judge.note', { note: r.verdict.note })}</div>` : null}
                      </div>`)}
                  </div>
                </td></tr>` : null}`;
          })}</tbody>
        </table>` : html`<div class="pad faint">${t('doc.loading')}</div>`}
    </section>`;
}

// Sweep builder -------------------------------------------------------------------

function parseValues(spec, text) {
  const parts = text.split(/[,;\s]+/).filter(Boolean);
  const values = parts.map(Number);
  if (!parts.length || values.some((v) => !Number.isFinite(v)) || (spec.kind === 'int' && values.some((v) => !Number.isInteger(v)))) {
    return null;
  }
  return values;
}

function rowValues(row) {
  const spec = PARAMS[row.key];
  if (spec.kind === 'int' || spec.kind === 'number') return parseValues(spec, row.text ?? '');
  return row.values?.length ? row.values : null;
}

function newRow(key) {
  const spec = PARAMS[key];
  if (spec.kind === 'int' || spec.kind === 'number') return { key, text: spec.start.join(', ') };
  if (spec.kind === 'bool') return { key, values: [false, true] };
  if (spec.kind === 'choice') return { key, values: [...spec.options] };
  return { key, values: [] };
}

const PICKER_HEIGHT = 360;      // px: search box and list

// The Playground group each stage's settings live in, for grouping the parameter list.
const STAGE_GROUP = {
  parsing: 'play.group.index', chunking: 'play.group.index', embedding: 'play.group.index', contextual: 'play.group.index',
  routing: 'play.group.retrieval', retrieval: 'play.group.retrieval',
  query: 'play.group.techniques', rerank: 'play.group.techniques',
  context: 'play.group.context', generation: 'play.group.generation',
};

function folded(text) {
  return text.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
}

// A parameter chooser with a search box: the list is long, and grouped like the Playground.
function ParamPicker({ value, choices, onChange }) {
  const [open, setOpen] = useState(null);       // where the list floats, while it is open
  const root = useRef(null);
  const button = useRef(null);
  const input = useRef(null);
  const [query, setQuery] = useState('');
  const [active, setActive] = useState(0);
  const words = folded(query).split(/\s+/).filter(Boolean);
  const found = Object.keys(PARAMS).filter((key) => choices.includes(key)).filter((key) => {
    const haystack = folded(`${paramLabel(key)} ${t(STAGE_GROUP[key.split('.')[0]])} ${key}`);
    return words.every((w) => haystack.includes(w));
  });

  function close() {
    setOpen(null);
    setQuery('');
    setActive(0);
  }

  // Fixed to the window, so the dialog's scrolling body cannot clip it; above the button when
  // there is no room below. Scrolling would leave it behind, so scrolling closes it; a resize moves it.
  function show() {
    // Only one list is open at a time: opening this one closes any other.
    window.dispatchEvent(new CustomEvent('picker-open', { detail: root.current }));
    const box = button.current.getBoundingClientRect();
    const width = Math.max(box.width, 320);
    const left = Math.min(box.left, window.innerWidth - width - 8);
    setOpen(window.innerHeight - box.bottom > PICKER_HEIGHT
      ? { top: box.bottom + 4, left, width } : { bottom: window.innerHeight - box.top + 4, left, width });
  }

  useEffect(() => {
    if (!open) return undefined;
    input.current?.focus({ preventScroll: true });
    const onScroll = (e) => { if (!e.target.closest?.('.picker-list')) close(); };
    const onPress = (e) => { if (!root.current?.contains(e.target)) close(); };     // a click anywhere else
    const onOther = (e) => { if (e.detail !== root.current) close(); };
    window.addEventListener('scroll', onScroll, true);
    window.addEventListener('resize', show);
    document.addEventListener('mousedown', onPress, true);
    window.addEventListener('picker-open', onOther);
    return () => {
      window.removeEventListener('scroll', onScroll, true);
      window.removeEventListener('resize', show);
      document.removeEventListener('mousedown', onPress, true);
      window.removeEventListener('picker-open', onOther);
    };
  }, [Boolean(open)]);

  function pick(key) {
    if (key !== value) onChange(key);
    close();
  }

  function onKey(e) {
    if (e.key === 'ArrowDown') { e.preventDefault(); setActive(Math.min(active + 1, found.length - 1)); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); setActive(Math.max(active - 1, 0)); }
    else if (e.key === 'Enter') { e.preventDefault(); if (found[active]) pick(found[active]); }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); }
  }

  let group = null;
  return html`
    <div class="param-picker" ref=${root} onFocusOut=${(e) => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) close(); }}>
      <button ref=${button} class="picker-button" aria-haspopup="listbox" aria-expanded=${Boolean(open)}
              onClick=${() => (open ? close() : show())}>
        <span class="picker-label" title=${paramLabel(value)}>${paramLabel(value)}</span><span class="chevron" aria-hidden="true">▾</span>
      </button>
      ${open ? html`
        <div class="picker-pop" style=${Object.fromEntries(Object.entries(open).map(([k, v]) => [k, `${v}px`]))}>
          <input type="text" placeholder=${t('exp.searchParameters')} aria-label=${t('exp.searchParameters')}
                 value=${query} onInput=${(e) => { setQuery(e.target.value); setActive(0); }} onKeyDown=${onKey} ref=${input} />
          <ul class="picker-list" role="listbox">
            ${found.map((key, i) => {
              const heading = STAGE_GROUP[key.split('.')[0]];
              const head = heading !== group ? html`<li class="picker-group" role="presentation">${t(heading)}</li>` : null;
              group = heading;
              return html`${head}
                <li role="option" aria-selected=${i === active} class=${`picker-option ${key === value ? 'current' : ''}`}
                    tabindex="-1" onMouseDown=${(e) => e.preventDefault()} onMouseEnter=${() => setActive(i)}
                    onClick=${() => pick(key)}>${paramLabel(key)}</li>`;
            })}
            ${found.length ? null : html`<li class="picker-empty faint">${t('exp.noParameterMatch')}</li>`}
          </ul>
        </div>` : null}
    </div>`;
}

function SweepDialog({ sets, settings, onCancel, onStarted, onError }) {
  const usable = sets.filter((s) => s.train > 0);
  const [setId, setSetId] = useState(usable[0]?.id ?? null);
  const [name, setName] = useState('');
  const [rows, setRows] = useState(STARTER.map((r) => ({ ...newRow(r.key), ...r })));
  const [base, setBase] = useState(shared.playgroundConfig);
  const [models, setModels] = useState(null);
  const [estimate, setEstimate] = useState(null);
  const [problem, setProblem] = useState(null);
  const [starting, setStarting] = useState(false);
  const [judge, setJudge] = useState(settings['models.judge']);
  const timer = useRef(null);

  // The eval sets may arrive after the dialog opened.
  useEffect(() => {
    if (setId === null && usable.length) setSetId(usable[0].id);
  }, [usable.length]);

  useEffect(() => {
    if (!base) api.get('/api/pipeline/defaults').then(setBase, onError);
    api.get('/api/models').then(setModels, () => {});
  }, []);

  // Without a judge nothing is answered, so generation settings cannot be swept.
  const shownRows = judge ? rows : rows.filter((r) => !PARAMS[r.key].judged);
  useEffect(() => { if (shownRows.length !== rows.length) setRows(shownRows); }, [Boolean(judge)]);
  const parsed = rows.map(rowValues);
  const valid = parsed.every(Boolean) && rows.length > 0;
  const grid = valid ? Object.fromEntries(rows.map((r, i) => [r.key, parsed[i]])) : null;
  const size = valid ? parsed.reduce((n, v) => n * v.length, 1) : 0;
  const gridJson = JSON.stringify(grid);

  useEffect(() => {
    setEstimate(null);
    setProblem(null);
    clearTimeout(timer.current);
    if (!grid || !base || setId === null) return undefined;
    // A reply for a sweep changed since is dropped: Start confirms the cost on screen.
    let current = true;
    timer.current = setTimeout(() => {
      api.post('/api/experiments/estimate', { eval_set_id: setId, base, grid, judge })
        .then((found) => { if (current) setEstimate(found); }, (error) => { if (current) setProblem(error); });
    }, ESTIMATE_DEBOUNCE_MS);
    return () => { current = false; clearTimeout(timer.current); };
  }, [gridJson, setId, base, JSON.stringify(judge)]);

  function update(index, change) {
    setRows(rows.map((r, i) => (i === index ? { ...r, ...change } : r)));
  }

  function toggle(index, value) {
    const values = rows[index].values;
    update(index, { values: values.includes(value) ? values.filter((v) => v !== value) : [...values, value] });
  }

  async function start() {
    setStarting(true);
    try {
      // The estimate with its cost is on screen next to the button: starting is the yes.
      onStarted(await api.post('/api/experiments', {
        eval_set_id: setId, base, grid, name: name.trim() || null, judge, confirmed: Boolean(estimate?.paid) }));
    } catch (error) {
      setProblem(error);
      setStarting(false);
    }
  }

  const unused = Object.keys(PARAMS).filter((key) => !rows.some((r) => r.key === key) && (judge || !PARAMS[key].judged));
  const embeddingModels = models?.ollama?.models?.filter((m) => m.kind === 'embedding').map((m) => m.name) ?? [];
  const chatModels = answerModels(models, base?.generation.backend);

  return html`
    <div class="backdrop" onClick=${(e) => { if (e.target === e.currentTarget) onCancel(); }}>
      <div class="dialog panel sweep-dialog" role="dialog" aria-modal="true" aria-labelledby="sweep-title">
        <div class="pinned-head">
          <h2 id="sweep-title">${t('exp.new')}</h2>
          <button class="close" aria-label=${t('common.close')} onClick=${onCancel}>×</button>
        </div>
        <div class="sweep-body">
          <div class="sweep-top">
            <div class="field">
              <label for="sweep-set">${t('exp.evalSet')}</label>
              <select id="sweep-set" value=${setId ?? ''} onChange=${(e) => setSetId(Number(e.target.value))}>
                ${usable.map((s) => html`<option value=${s.id}>${s.name} (${t('exp.trainCount', { n: s.train })})</option>`)}
              </select>
              ${usable.length ? null : html`<span class="problem">${t('exp.noEvalSets')}</span>`}
            </div>
            <div class="field">
              <label for="sweep-name">${t('exp.name')}</label>
              <input id="sweep-name" value=${name} maxlength="120" placeholder=${usable.find((s) => s.id === setId)?.name ?? ''}
                     onInput=${(e) => setName(e.target.value)} />
            </div>
          </div>
          <div class="hint">${t('exp.startsFrom', { config: base ? configLine(base) : '…' })}</div>
          <${JudgePicker} id="sweep-judge" models=${models} judge=${judge} answer=${base?.generation} onChange=${setJudge} />
          <table class="sweep-rows">
            <thead><tr><th>${t('exp.parameter')}</th><th>${t('exp.values')}</th><th></th></tr></thead>
            <tbody>${rows.map((row, index) => {
              const spec = PARAMS[row.key];
              const options = spec.kind === 'model' ? embeddingModels : spec.kind === 'answerModel' ? chatModels
                : spec.kind === 'bool' ? [false, true] : spec.options;
              return html`
                <tr key=${row.key}>
                  <td>
                    <${ParamPicker} value=${row.key} choices=${[row.key, ...unused]}
                                    onChange=${(key) => setRows(rows.map((r, i) => (i === index ? newRow(key) : r)))} />
                  </td>
                  <td>
                    ${spec.kind === 'int' || spec.kind === 'number' ? html`
                      <input class="num values-input" aria-label=${t('exp.values')} value=${row.text}
                             onInput=${(e) => update(index, { text: e.target.value })} />
                      ${parsed[index] ? null : html`<div class="problem">${t(spec.kind === 'int' ? 'exp.valuesInt' : 'exp.valuesNumber')}</div>`}`
                    : html`
                      <div class="value-checks">
                        ${options.map((v) => html`
                          <label class="check"><input type="checkbox" checked=${row.values.includes(v)} onChange=${() => toggle(index, v)} />
                            ${valueLabel(row.key, v)}</label>`)}
                        ${spec.kind === 'model' && !options.length ? html`<span class="faint">${t('exp.noEmbeddingModels')}</span>` : null}
                        ${spec.kind === 'answerModel' ? html`<span class="hint">${t('exp.answerModelsOf', { backend: t(`models.backend.${base?.generation.backend}`) })}</span>` : null}
                      </div>
                      ${parsed[index] ? null : html`<div class="problem">${t('exp.pickOne')}</div>`}`}
                  </td>
                  <td><button class="close" aria-label=${t('exp.removeParameter')} onClick=${() => setRows(rows.filter((_, i) => i !== index))}>×</button></td>
                </tr>`;
            })}</tbody>
          </table>
          <div><button class="btn" disabled=${!unused.length} onClick=${() => setRows([...rows, newRow(unused[0])])}>${t('exp.addParameter')}</button></div>
        </div>
        <div class="dialog-foot">
          <div class="estimate">
            <span class="num">${t('exp.gridSize', { n: size })}</span>
            ${estimate ? html`
              <span class="num">${t('exp.estimate.runs', { n: estimate.runs })} · ${t('exp.estimate.questions', { n: estimate.questions })}${estimate.duplicates ? ` · ${t('exp.estimate.duplicates', { n: estimate.duplicates })}` : ''}${estimate.skipped.length ? ` · ${t('exp.estimate.skipped', { n: estimate.skipped.length })}` : ''}</span>
              <span class="num">${t('exp.estimate.work', { sets: estimate.chunk_sets, docs: estimate.to_chunk, tokens: formatNumber(estimate.embed_tokens) })}</span>
              <${CallsLine} calls=${estimate.calls} countsOnly=${true} />
              ${estimate.calls.subscription ? html`<span class="faint">${t('judge.cost.subscription')}</span>` : null}
              <span class="num">${t('exp.estimate.time', { time: formatDuration(estimate.seconds) })} · ${estimate.paid
                ? t('judge.cost.paid', { cost: formatMoney(estimate.cost_usd), max: formatMoney(estimate.cost_max_usd) })
                : t('exp.estimate.free', { cost: formatMoney(0) })}</span>
              ${estimate.embedding_error ? html`<span class="problem">${errorText(`embed.${estimate.embedding_error}`)}</span>` : null}`
              : problem ? html`<span class="problem">${expError(problem.code, problem.params)}</span>`
              : valid && setId !== null ? html`<span class="faint">${t('evals.gen.estimating')}</span>` : null}
          </div>
          <button class="btn" onClick=${onCancel}>${t('common.cancel')}</button>
          <button class="btn primary" disabled=${!estimate || !estimate.runs || starting} onClick=${start}>
            ${estimate?.paid ? t('exp.startPaid', { n: estimate.runs, max: formatMoney(estimate.cost_max_usd) })
              : t('exp.start', { n: estimate?.runs ?? size })}</button>
        </div>
      </div>
    </div>`;
}
