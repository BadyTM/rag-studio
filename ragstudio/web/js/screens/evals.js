// Eval sets: generated and hand-written questions with verbatim evidence, and how well
// retrieval finds that evidence.

import { html, useState, useEffect } from '../../vendor/preact-htm.module.js';
import { api } from '../api.js';
import { t, has, formatNumber, formatMoney, formatDate } from '../i18n.js';
import { Header, Empty, errorText, useCollapsed } from '../ui.js';
import { shared } from '../state.js';
import { PageViewer } from './library.js';
import { AnswerOptions, JudgePicker, CallsLine, PaidConfirm } from './models.js';

const KINDS = ['factual', 'multi_hop', 'unanswerable', 'follow_up'];
const DEFAULT_COUNTS = { factual: 20, multi_hop: 6, unanswerable: 6, follow_up: 4 };
const LANGUAGES = ['document', 'en', 'cs'];
const FILTERS = ['all', 'validated', 'rejected'];

// Per-question metrics where 1 is full marks; one below it makes the question a problem.
const PERFECT_AT_ONE = ['hit', 'recall', 'faithfulness', 'correctness', 'relevance', 'citations', 'refusal'];

function shortfalls(result) {
  return PERFECT_AT_ONE.filter((id) => result[id] != null && result[id] < 1);
}

function isProblem(result) {
  return Boolean(result) && (result.status === 'failed' || shortfalls(result).length > 0);
}

// What fell short, e.g. "Correctness 50 % · Citation accuracy 0 %".
function shortfallText(result) {
  if (result.status === 'failed') return t('evals.problem.failed');
  return shortfalls(result).filter((id) => id !== 'hit' || result.recall == null)
    .map((id) => (id === 'refusal' ? t('evals.problem.answered')
      : `${t(`evals.metric.${id}`)} ${formatNumber(result[id], { style: 'percent', maximumFractionDigits: 0 })}`))
    .join(' · ');
}
// Shown as tiles, in this order; `rate` metrics are shares, shown as percentages.
const METRICS = [
  { id: 'hit', rate: true }, { id: 'recall', rate: true }, { id: 'mrr' }, { id: 'ndcg' },
  { id: 'doc_hit', rate: true }, { id: 'precision', rate: true }, { id: 'context', unit: 'tokens' },
  { id: 'wasted', unit: 'tokens' }, { id: 'latency_ms', unit: 'ms' },
];
// Graded by a judge model (all shares): shown only when the answers were judged.
export const JUDGED = ['faithfulness', 'correctness', 'relevance', 'citations', 'refusal'];
const JUDGED_METRICS = JUDGED.map((id) => ({ id, rate: true }));
const ESTIMATE_DEBOUNCE_MS = 300;

// Survives switching screens within a session.
const remembered = { setId: null, scoreJob: null, score: null };

function evalError(code, params) {
  return has(`evalError.${code}`) ? t(`evalError.${code}`, params) : errorText(code, params);
}

function value(metric, number) {
  if (number === null || number === undefined) return '—';
  if (metric.rate) return formatNumber(number, { style: 'percent', maximumFractionDigits: 0 });
  if (metric.unit) return `${formatNumber(Math.round(number))} ${t(`evals.unit.${metric.unit}`)}`;
  return formatNumber(number, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function bounds(metric, m) {
  if (m.low === null) return '';
  return `${value(metric, m.low)} – ${value(metric, m.high)}`;
}

export function EvalsScreen({ version, settings, onJob, onError }) {
  const [sets, setSets] = useState(null);
  const [setId, setSetId] = useState(remembered.setId);
  const [detail, setDetail] = useState(null);       // {set, questions, corpus}
  const [documents, setDocuments] = useState([]);
  const [selected, setSelected] = useState(null);   // question id
  const [editing, setEditing] = useState(null);     // a question (or a blank one) being edited
  const [filter, setFilter] = useState('all');
  const [generating, setGenerating] = useState(false);
  const [score, setScore] = useState(remembered.score);
  const [scoreJob, setScoreJob] = useState(remembered.scoreJob);

  Object.assign(remembered, { setId, score, scoreJob });

  async function loadSets() {
    try {
      const found = (await api.get('/api/evals')).sets;
      setSets(found);
      if (!found.some((s) => s.id === setId)) setSetId(found[0]?.id ?? null);
    } catch (error) {
      onError(error);
    }
  }

  async function loadSet(id = setId) {
    if (id === null) { setDetail(null); return; }
    try {
      setDetail(await api.get(`/api/evals/${id}`));
    } catch (error) {
      onError(error);
    }
  }

  useEffect(() => { api.get('/api/documents').then((r) => setDocuments(r.documents), onError); }, [version]);
  useEffect(() => { loadSets(); }, [version]);
  useEffect(() => { loadSet(); }, [setId, version]);

  // A score job reports through the job list; pick up its summary once it is done.
  useEffect(() => {
    if (!scoreJob) return;
    api.get('/api/jobs').then(({ jobs }) => {
      const job = jobs.find((j) => j.id === scoreJob.id);
      if (job?.status === 'done' && job.summary) {
        setScore({ ...scoreJob, summary: job.summary, results: job.results });
        setScoreJob(null);
      } else if (!job || job.status === 'failed' || job.status === 'stopped') {
        setScoreJob(null);
      }
    }, onError);
  }, [version]);

  function changeSet(id) {
    setSetId(id);
    setSelected(null);
    setEditing(null);
    setScore(null);
  }

  async function onGenerated(started) {
    setGenerating(false);
    onJob(started.job);
    changeSet(started.set_id);
    await loadSets();
  }

  async function deleteSet() {
    try {
      await api.del(`/api/evals/${detail.set.id}`);
      changeSet(null);
      await loadSets();
    } catch (error) {
      onError(error);
    }
  }

  const current = sets?.find((s) => s.id === setId);
  const questions = detail?.questions ?? [];
  // This session's score, else the one kept from the set's last scoring.
  const shownScore = score ?? (detail?.set.id === setId ? detail.last_score : null);
  const perQuestion = Object.fromEntries((shownScore?.results ?? []).filter((r) => r.question_id).map((r) => [r.question_id, r]));
  const filters = shownScore ? [...FILTERS, 'problems'] : FILTERS;
  const showing = filters.includes(filter) ? filter : 'all';
  const shown = questions.filter((q) => {
    if (showing === 'problems') return isProblem(perQuestion[q.id]);
    return showing === 'all' || (showing === 'rejected') === (q.status === 'rejected');
  });
  const question = questions.find((q) => q.id === selected);

  return html`
    <${Header} title=${t('nav.evals')}>
      ${sets?.length ? html`
        <select class="set-select" aria-label=${t('evals.set')} value=${setId ?? ''}
                onChange=${(e) => changeSet(Number(e.target.value))}>
          ${sets.map((s) => html`<option value=${s.id}>${s.name}</option>`)}
        </select>
        ${current ? html`<span class="pill num">${t('evals.splitCounts', { train: current.train, test: current.test })}</span>` : null}
        <button class="btn" disabled=${!detail} onClick=${() => { setSelected(null); setEditing(blankQuestion(documents)); }}>
          ${t('evals.add')}</button>` : null}
      <button class="btn primary" onClick=${() => setGenerating(true)}>${t('evals.generate')}</button>
    <//>
    ${generating ? html`<${GenerateDialog} documents=${documents} settings=${settings} setId=${null}
                                           onDone=${onGenerated} onCancel=${() => setGenerating(false)} />` : null}
    ${sets === null ? html`<div class="content"><div class="loading faint">${t('doc.loading')}</div></div>`
      : !sets.length ? html`
        <div class="content">
          <${Empty} icon="✓" heading=${t('screen.evals.empty.heading')} body=${t('evals.emptyBody')} />
        </div>`
      : html`
        <div class=${`evals ${question || editing ? 'with-detail' : ''}`}>
          <div class="evals-main">
            ${detail ? html`
              <${ScorePanel} detail=${detail} documents=${documents} score=${shownScore} running=${scoreJob !== null}
                             settings=${settings}
                             onScore=${(job) => { setScoreJob(job); onJob(job); }}
                             onCorpus=${setDetail} onDelete=${deleteSet} onError=${onError} />
              <section class="panel table-panel">
                <div class="toolbar">
                  <div class="segmented" role="group" aria-label=${t('evals.filter')}>
                    ${filters.map((f) => html`
                      <button aria-pressed=${showing === f} onClick=${() => setFilter(f)}>${t(`evals.filter.${f}`)}</button>`)}
                  </div>
                  <span class="faint">${t('evals.questionCount', { n: shown.length })}</span>
                  <span class="spacer"></span>
                  <button class="btn" onClick=${async () => {
                    try { setDetail(await api.post(`/api/evals/${detail.set.id}/split`, {})); } catch (error) { onError(error); }
                  }}>${t('evals.resplit')}</button>
                </div>
                <${QuestionTable} questions=${shown} selected=${selected} perQuestion=${perQuestion} problems=${showing === 'problems'}
                                  onSelect=${(id) => { setEditing(null); setSelected(id === selected ? null : id); }} />
              </section>` : html`<div class="loading faint">${t('doc.loading')}</div>`}
          </div>
          ${editing ? html`
            <${QuestionEditor} key=${editing.id ?? 'new'} question=${editing} documents=${documents} setId=${setId}
                               onSaved=${async (saved) => { setEditing(null); setSelected(saved.id); await loadSet(); await loadSets(); }}
                               onCancel=${() => setEditing(null)} />`
            : question ? html`
            <${QuestionDetail} key=${question.id} question=${question} result=${perQuestion[question.id]}
                               onEdit=${() => setEditing(question)} onClose=${() => setSelected(null)}
                               onChanged=${async (deleted) => { if (deleted) setSelected(null); await loadSet(); await loadSets(); }}
                               onError=${onError} />` : null}
        </div>`}`;
}

// Score ---------------------------------------------------------------------------

export function configLine(config) {
  if (!config) return t('evals.score.defaults');
  const r = config.retrieval;
  const unit = t(`lab.unitShort.${config.chunking.unit}`);
  const q = config.query ?? { transform: 'none' };
  const rerank = config.rerank ?? { method: 'none' };
  const neighbors = config.context?.neighbors ?? 0;
  // Techniques that call a model are named, with the model, so nothing runs that the line hides.
  const techniques = [
    q.transform === 'multi' ? `${t('play.transform.multi')} ×${q.variants}` : q.transform === 'hyde' ? t('play.transform.hyde') : null,
    rerank.method === 'llm' ? `${t('play.rerank.llm')} (${rerank.candidates})` : null,
  ].filter(Boolean);
  return [t(`play.method.${r.method}`), `top-k ${r.top_k}`, t(`lab.strategy.${config.chunking.strategy}`),
    `${formatNumber(config.chunking.size)} ${unit}`, r.method === 'bm25' ? null : config.embedding.model,
    neighbors ? t('evals.config.neighbors', { n: neighbors }) : null,
    techniques.length ? `${techniques.join(' + ')} ${t('evals.config.by', { model: config.generation.model })}` : null]
    .filter(Boolean).join(' · ');
}

function ScorePanel({ detail, documents, score, running, settings, onScore, onCorpus, onDelete, onError }) {
  const [split, setSplit] = useState('train');
  const [problem, setProblem] = useState(null);
  const [corpusOpen, setCorpusOpen] = useState(false);
  const [confirming, setConfirming] = useState(false);
  // The judge of the last score, else the Judge slot.
  const [judge, setJudge] = useState(score?.summary ? score.summary.judge : settings['models.judge']);
  const [models, setModels] = useState(null);
  const [calls, setCalls] = useState(null);
  const [paying, setPaying] = useState(null);    // the estimate of a paid scoring, waiting for a yes
  const [collapsed, setCollapsed] = useCollapsed('evals.score');
  const config = shared.playgroundConfig;
  const sources = detail.corpus.filter((c) => c.role === 'source').length;
  const distractors = detail.corpus.length - sources;

  useEffect(() => { api.get('/api/models').then(setModels, () => {}); }, []);

  async function body() {
    return { config: config ?? (await api.get('/api/pipeline/defaults')), split: split === 'all' ? null : split, judge };
  }

  // What scoring will ask models to do (rewriting follow-ups; answering and judging with a judge).
  useEffect(() => {
    setCalls(null);
    setPaying(null);
    const timer = setTimeout(async () => {
      try { setCalls(await api.post(`/api/evals/${detail.set.id}/score/estimate`, await body())); } catch { /* shown on run */ }
    }, ESTIMATE_DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [detail.set.id, split, JSON.stringify(judge), JSON.stringify(config)]);

  async function run(confirmed = false) {
    setProblem(null);
    setPaying(null);
    setCollapsed(false);
    try {
      const request = { ...(await body()), confirmed };
      const { job } = await api.post(`/api/evals/${detail.set.id}/score`, request);
      onScore({ id: job.id, split, config: request.config });
    } catch (error) {
      if (error.code === 'confirm_required') setPaying(error.params.estimate);
      else setProblem({ code: error.code, params: error.params });
    }
  }

  const summary = score?.summary;
  const judged = Boolean(summary?.judge);
  // Collapsed, the header keeps the headline numbers of the last score.
  const headline = summary ? [...METRICS, ...(judged ? JUDGED_METRICS : [])]
    .filter((metric) => HEADLINE.includes(metric.id) && summary.metrics[metric.id]?.mean != null)
    .map((metric) => `${t(`evals.metric.${metric.id}`)} ${value(metric, summary.metrics[metric.id].mean)}`)
    .join(' · ') : '';
  return html`
    <section class=${`panel score-panel ${collapsed ? 'collapsed' : ''}`}>
      <div class="score-head">
        <div>
          <h2>
            <button class="group-toggle" aria-expanded=${!collapsed} aria-controls="score-body" onClick=${() => setCollapsed(!collapsed)}>
              <span class="group-title"><span class="chevron" aria-hidden="true">▾</span>${t('evals.score.title')}</span>
              ${collapsed && headline ? html`<span class="group-summary num">${headline}</span>` : null}
            </button>
          </h2>
          ${collapsed ? null : html`
          <div class="faint">${t('evals.score.with', { config: configLine(config) })}</div>
          <div class="score-meta faint">
            <span>${t('evals.corpus', { sources: t('evals.corpus.sources', { n: sources }),
                                        distractors: t('evals.corpus.distractors', { n: distractors }) })}</span>
            <button class="link" onClick=${() => setCorpusOpen(!corpusOpen)}>${t(corpusOpen ? 'common.close' : 'evals.corpus.edit')}</button>
            <span aria-hidden="true">·</span>
            <span>${detail.set.generator ? t('evals.generatedBy', { model: detail.set.generator.model, date: formatDate(detail.set.created_at) })
                                         : t('evals.handMade')}</span>
            <span aria-hidden="true">·</span>
            <button class="link danger" onClick=${() => (confirming ? onDelete() : setConfirming(true))}
                    onBlur=${() => setConfirming(false)}>${t(confirming ? 'evals.deleteSetConfirm' : 'evals.deleteSet')}</button>
          </div>`}
        </div>
        <span class="spacer"></span>
        <div class="segmented" role="group" aria-label=${t('evals.split')}>
          ${['train', 'test', 'all'].map((s) => html`
            <button aria-pressed=${split === s} onClick=${() => setSplit(s)}>${t(`evals.split.${s}`)}</button>`)}
        </div>
        <button class="btn" disabled=${running} onClick=${() => run()}>${t(running ? 'evals.score.running' : 'evals.score.run')}</button>
      </div>
      ${collapsed ? null : html`<div class="score-body" id="score-body">
      <div class="score-judge">
        <${JudgePicker} id="score-judge" models=${models} judge=${judge} answer=${config?.generation} onChange=${setJudge} />
        <span class="faint"><${CallsLine} calls=${calls} /></span>
      </div>
      ${paying ? html`<${PaidConfirm} estimate=${paying} onRun=${() => run(true)} onCancel=${() => setPaying(null)} />` : null}
      ${corpusOpen ? html`<${CorpusEditor} detail=${detail} documents=${documents} onSaved=${onCorpus} onError=${onError} />` : null}
      ${problem ? html`<div class="notice error">${evalError(problem.code, problem.params)}</div>` : null}
      ${summary ? html`
        <div class="faint">${t('evals.score.summary', {
          n: summary.n, split: t(`evals.split.${score.split}`), k: summary.k, chunks: formatNumber(summary.chunks),
          config: configLine(score.config) })}
          ${judged ? html` · ${t('judge.by', { model: summary.judge.model })}` : null}
          ${score.created_at ? html` · ${t('evals.score.when', { date: formatDate(score.created_at) })}` : null}
          ${summary.failed ? html` · <span class="problem">${t('evals.score.failed', { n: summary.failed })}</span>` : null}</div>
        <div class="metric-tiles">
          ${[...METRICS, ...(judged ? JUDGED_METRICS : [])].map((metric) => {
            const m = summary.metrics[metric.id];
            return html`
              <div class="stat metric" title=${t(`evals.metric.${metric.id}.hint`)}>
                <div class="value num">${value(metric, m.mean)}</div>
                <div class="label">${t(`evals.metric.${metric.id}`)}</div>
                <div class="ci num">${bounds(metric, m)}</div>
                ${m.n != null && m.mean != null ? html`<div class="ci">${counted(metric, m)}</div>` : null}
              </div>`;
          })}
        </div>
        <div class="faint">${t('evals.score.ci')}</div>
        <table class="by-kind">
          <thead><tr><th>${t('evals.col.kind')}</th><th class="right">${t('evals.col.n')}</th>
            ${byKindColumns(judged).map((id) => html`<th class="right">${t(`evals.metric.${id}`)}</th>`)}</tr></thead>
          <tbody>${Object.entries(summary.by_kind).map(([kind, row]) => html`
            <tr><td>${t(`evals.kind.${kind}`)}</td><td class="num right">${row.n}</td>
              ${byKindColumns(judged).map((id) => {
                const metric = [...METRICS, ...JUDGED_METRICS].find((x) => x.id === id);
                return html`<td class="num right" title=${bounds(metric, row.metrics[id])}>${value(metric, row.metrics[id].mean)}</td>`;
              })}</tr>`)}</tbody>
        </table>
        ${summary.by_kind.follow_up ? html`<div class="hint">${t('evals.score.followUpNote')}</div>` : null}` : null}
      </div>`}
    </section>`;
}

// The metrics a collapsed score panel still shows.
const HEADLINE = ['hit', 'recall', 'faithfulness', 'correctness'];

// Metrics that are yes or no per question; their mean times n is how many said yes.
const YES_NO = new Set(['hit', 'refusal']);

// "7 of 8 questions" for a yes/no metric, else how many questions the value is over.
function counted(metric, m) {
  if (YES_NO.has(metric.id)) return t('evals.metric.countOf', { k: Math.round(m.mean * m.n), n: m.n });
  return t('evals.metric.count', { n: m.n });
}

function byKindColumns(judged) {
  return judged ? ['recall', 'faithfulness', 'correctness', 'citations', 'refusal'] : ['hit', 'recall', 'mrr', 'doc_hit'];
}

function CorpusEditor({ detail, documents, onSaved, onError }) {
  const roles = Object.fromEntries(detail.corpus.map((c) => [c.doc_id, c.role]));
  const [chosen, setChosen] = useState(detail.corpus.filter((c) => c.role === 'distractor').map((c) => c.doc_id));

  async function save() {
    try {
      onSaved(await api.put(`/api/evals/${detail.set.id}/corpus`, { distractors: chosen }));
    } catch (error) {
      onError(error);
    }
  }

  return html`
    <div class="corpus">
      <div class="hint">${t('evals.corpus.hint')}</div>
      <div class="corpus-list">
        ${documents.map((d) => roles[d.id] === 'source'
          ? html`<label class="check"><input type="checkbox" checked disabled />${d.filename}
                   <span class="pill tag">${t('evals.corpus.source')}</span></label>`
          : html`<label class="check"><input type="checkbox" checked=${chosen.includes(d.id)}
                   onChange=${(e) => setChosen(e.target.checked ? [...chosen, d.id] : chosen.filter((x) => x !== d.id))} />
                   ${d.filename}</label>`)}
      </div>
      <div><button class="btn" onClick=${save}>${t('evals.corpus.save')}</button></div>
    </div>`;
}

// Questions -----------------------------------------------------------------------

function evidenceLabel(question) {
  const e = question.evidence[0];
  if (!e) return '—';
  const more = question.evidence.length > 1 ? ` +${question.evidence.length - 1}` : '';
  return `${t('play.sourceLabel', { file: e.filename, page: e.page ?? '?' })}${more}`;
}

function StatusPill({ question }) {
  // An unanswerable question has no quote, so there was nothing to validate.
  if (question.kind === 'unanswerable' && question.status === 'validated') {
    return html`<span class="pill" title=${t('evals.status.uncheckedHint')}>${t('evals.status.unchecked')}</span>`;
  }
  const tone = { validated: 'success', edited: 'accent', rejected: 'danger' }[question.status];
  return html`<span class=${`pill ${tone}`}>${t(`evals.status.${question.status}`)}</span>`;
}

function QuestionTable({ questions, selected, perQuestion, problems, onSelect }) {
  if (!questions.length) return html`<div class="pad faint">${t(problems ? 'evals.noProblems' : 'evals.noQuestions')}</div>`;
  const scored = Object.keys(perQuestion).length > 0;
  const judgedRows = Object.values(perQuestion).some((r) => r.answer !== undefined);
  return html`
    <table class="questions">
      <thead><tr>
        <th>${t('evals.col.question')}</th><th>${t('evals.col.kind')}</th><th>${t('evals.col.evidence')}</th>
        <th>${t('evals.col.split')}</th><th>${t('evals.col.status')}</th>
        ${scored ? html`<th class="right">${t('evals.metric.recall')}</th>` : null}
        ${judgedRows ? html`<th class="right">${t('evals.metric.correctness')}</th>` : null}
        ${problems ? html`<th>${t('evals.col.problem')}</th>` : null}
      </tr></thead>
      <tbody>${questions.map((q) => {
        const r = perQuestion[q.id];
        return html`
          <tr key=${q.id} class=${`clickable ${selected === q.id ? 'selected' : ''}`} tabindex="0"
              onClick=${() => onSelect(q.id)} onKeyDown=${(e) => { if (e.key === 'Enter') onSelect(q.id); }}>
            <td class="question-cell" title=${q.question}>${q.question}</td>
            <td>${t(`evals.kind.${q.kind}`)}</td>
            <td class="faint">${evidenceLabel(q)}</td>
            <td>${t(`evals.split.${q.split}`)}</td>
            <td><${StatusPill} question=${q} /></td>
            ${scored ? html`<td class="num right">${r?.recall != null ? formatNumber(r.recall, { style: 'percent', maximumFractionDigits: 0 }) : '—'}</td>` : null}
            ${judgedRows ? html`<td class="num right">${judgedCell(r)}</td>` : null}
            ${problems ? html`<td class="problem">${shortfallText(r)}</td>` : null}
          </tr>`;
      })}</tbody>
    </table>`;
}

// The answer the last judged scoring wrote, and what the judge said of it.
function JudgedAnswer({ result }) {
  const verdict = result.verdict;
  const tick = (ok) => html`<span class=${`pill ${ok ? 'success' : 'danger'}`}>${t(ok ? 'judge.supported' : 'judge.unsupported')}</span>`;
  return html`
    <div class="turn judged">
      <div class="label">${t('judge.answer')}</div>
      ${result.not_found ? html`<div class="faint">${t('judge.refused')}</div>` : html`<div class="answer-text">${result.answer}</div>`}
      ${verdict ? html`
        ${verdict.note ? html`<div class="hint">${t('judge.note', { note: verdict.note })}</div>` : null}
        ${verdict.claims.length ? html`
          <div class="label">${t('judge.claims')}</div>
          <ul class="claims">${verdict.claims.map((c) => html`<li>${tick(c.supported)} ${c.claim}</li>`)}</ul>` : null}
        ${verdict.citations.length || verdict.unknown_citations ? html`
          <div class="label">${t('judge.citations')}</div>
          <ul class="claims">
            ${verdict.citations.map((c) => html`<li>${tick(c.supports)} <b class="num">[${c.n}]</b> ${c.sentences}</li>`)}
            ${verdict.unknown_citations ? html`<li>${tick(false)} ${t('judge.unknownCitations', { n: verdict.unknown_citations })}</li>` : null}
          </ul>` : null}` : null}
    </div>`;
}

// Correctness; an unanswerable question has none, only whether it was refused (yes or no).
function judgedCell(result) {
  if (!result) return '—';
  if (result.kind === 'unanswerable') {
    if (result.refusal == null) return '—';
    const refused = result.refusal === 1;
    return html`<span class=${`pill ${refused ? 'success' : 'danger'}`}>${t(refused ? 'evals.refusal.refused' : 'evals.refusal.answered')}</span>`;
  }
  return result.correctness == null ? '—' : formatNumber(result.correctness, { style: 'percent', maximumFractionDigits: 0 });
}

function QuestionDetail({ question, result, onEdit, onClose, onChanged, onError }) {
  const [evidence, setEvidence] = useState(null);
  const [viewing, setViewing] = useState(null);
  const [confirming, setConfirming] = useState(false);

  useEffect(() => {
    api.get(`/api/evals/questions/${question.id}/evidence`).then((r) => setEvidence(r.evidence), onError);
  }, [question]);

  async function move(split) {
    try {
      await api.put(`/api/evals/questions/${question.id}/split`, { split });
      onChanged(false);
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
      await api.del(`/api/evals/questions/${question.id}`);
      onChanged(true);
    } catch (error) {
      onError(error);
    }
  }

  return html`
    <aside class="panel question-detail">
      <div class="pinned-head">
        <span class="inline"><span class="pill">${t(`evals.kind.${question.kind}`)}</span><${StatusPill} question=${question} /></span>
        <button class="close" aria-label=${t('common.close')} onClick=${onClose}>×</button>
      </div>
      ${question.status === 'rejected' ? html`<div class="problem">${evalError(question.reject_code ?? 'unexpected')}</div>` : null}
      ${question.previous ? html`
        <div class="turn previous">
          <div class="label">${t('evals.previous')}</div>
          <div>${question.previous.question}</div>
          <div class="faint">${question.previous.answer}</div>
        </div>` : null}
      <div class="turn">
        <div class="label">${t('evals.col.question')}</div>
        <div class="question-text">${question.question}</div>
      </div>
      <div class="turn">
        <div class="label">${t('evals.answer')}</div>
        <div>${question.answer || html`<span class="faint">—</span>`}</div>
      </div>
      <div class="label">${t('evals.col.evidence')}</div>
      ${question.kind === 'unanswerable' ? html`<div class="hint">${t('evals.unanswerableHint')}</div>` : null}
      ${(evidence ?? question.evidence).map((e, i) => html`
        <div class="evidence">
          <div class="evidence-head">
            <span>${e.page ? t('play.sourceLabel', { file: e.filename, page: e.page }) : e.filename}</span>
            ${e.raw_start !== null ? html`
              <button class="link" onClick=${() => setViewing(viewing === i ? null : i)}>
                ${t(viewing === i ? 'evals.hidePage' : 'evals.showPage')}</button>` : null}
          </div>
          ${e.text ? html`<div class="evidence-text">…${e.before}<mark>${e.text}</mark>${e.after}…</div>`
                   : html`<div class="evidence-text missing">${e.quote}</div>`}
          ${viewing === i ? html`<${EvidencePage} evidence=${e} onError=${onError} />` : null}
        </div>`)}
      ${result?.status === 'failed' ? html`<div class="notice error">${evalError(result.code, {})}</div>` : null}
      ${result?.recall != null ? html`<div class="faint num">${t('evals.lastScore', {
        recall: formatNumber(result.recall, { style: 'percent', maximumFractionDigits: 0 }),
        rank: result.mrr ? Math.round(1 / result.mrr) : '—' })}</div>` : null}
      ${result?.asked ? html`<div class="faint">${t('ask.rewritten')}: ${result.asked}</div>` : null}
      ${result?.answer !== undefined ? html`<${JudgedAnswer} result=${result} />` : null}
      <div class="faint">${question.model ? t('evals.byModel', { model: question.model }) : t('evals.byHand')}
        ${question.evidence[0]?.raw_start != null
          ? html` · <span class="num">${t('evals.rawSpan', { start: question.evidence[0].raw_start, end: question.evidence[0].raw_end })}</span>` : null}</div>
      <div class="detail-actions">
        ${question.status !== 'rejected' ? html`
          <div class="segmented" role="group" aria-label=${t('evals.split')}>
            ${['train', 'test'].map((s) => html`
              <button aria-pressed=${question.split === s} onClick=${() => move(s)}>${t(`evals.split.${s}`)}</button>`)}
          </div>` : null}
        <span class="spacer"></span>
        <button class="btn" onClick=${onEdit}>${t('evals.edit')}</button>
        <button class="btn danger" onClick=${remove} onBlur=${() => setConfirming(false)}>
          ${t(confirming ? 'evals.deleteConfirm' : 'evals.delete')}</button>
      </div>
    </aside>`;
}

function EvidencePage({ evidence, onError }) {
  const [doc, setDoc] = useState(null);
  const [found, setFound] = useState(null);
  const [page, setPage] = useState(evidence.page);

  useEffect(() => {
    api.get(`/api/documents/${evidence.doc_id}`).then(setDoc, onError);
    api.get(`/api/documents/${evidence.doc_id}/locate-raw?raw_start=${evidence.raw_start}&raw_end=${evidence.raw_end}`)
      .then((r) => { setFound(r); setPage(r.page); }, onError);
  }, [evidence]);

  if (!doc || !found) return html`<div class="hint">${t('doc.loading')}</div>`;
  if (doc.kind !== 'pdf') return null;
  return html`
    <div class="source-page">
      <${PageViewer} doc=${doc} page=${page} rects=${found.boxes[page] ?? []} onPage=${setPage} onError=${onError} />
    </div>`;
}

function blankQuestion(documents) {
  return { id: null, kind: 'factual', question: '', answer: '', previous: null, split: null,
           evidence: [{ doc_id: documents[0]?.id ?? null, quote: '' }] };
}

function QuestionEditor({ question, documents, setId, onSaved, onCancel }) {
  const [draft, setDraft] = useState({
    ...question,
    previous: question.previous ?? { question: '', answer: '' },
    evidence: question.evidence.length ? question.evidence.map((e) => ({ doc_id: e.doc_id, quote: e.quote }))
                                       : [{ doc_id: documents[0]?.id ?? null, quote: '' }],
  });
  const [problem, setProblem] = useState(null);
  const [saving, setSaving] = useState(false);
  const change = (fields) => setDraft((d) => ({ ...d, ...fields }));
  const changeEvidence = (index, fields) => change({ evidence: draft.evidence.map((e, i) => (i === index ? { ...e, ...fields } : e)) });

  async function save() {
    setSaving(true);
    setProblem(null);
    const body = { kind: draft.kind, question: draft.question, answer: draft.answer, split: draft.split,
                   previous: draft.kind === 'follow_up' ? draft.previous : null,
                   evidence: draft.kind === 'unanswerable' ? [] : draft.evidence };
    try {
      const { question: saved } = question.id
        ? await api.put(`/api/evals/questions/${question.id}`, body)
        : await api.post(`/api/evals/${setId}/questions`, body);
      onSaved(saved);
    } catch (error) {
      setProblem({ code: error.code, params: error.params });
    } finally {
      setSaving(false);
    }
  }

  const badIndex = problem?.params?.index;
  return html`
    <aside class="panel question-detail editor">
      <div class="pinned-head">
        <strong>${t(question.id ? 'evals.editTitle' : 'evals.addTitle')}</strong>
        <button class="close" aria-label=${t('common.close')} onClick=${onCancel}>×</button>
      </div>
      <div class="field">
        <label for="q-kind">${t('evals.col.kind')}</label>
        <select id="q-kind" value=${draft.kind} onChange=${(e) => change({ kind: e.target.value })}>
          ${KINDS.map((k) => html`<option value=${k}>${t(`evals.kind.${k}`)}</option>`)}
        </select>
      </div>
      ${draft.kind === 'follow_up' ? html`
        <div class="field">
          <label for="q-prev">${t('evals.previousQuestion')}</label>
          <textarea id="q-prev" rows="2" value=${draft.previous.question}
                    onInput=${(e) => change({ previous: { ...draft.previous, question: e.target.value } })}></textarea>
          <label for="q-prev-a">${t('evals.previousAnswer')}</label>
          <textarea id="q-prev-a" rows="2" value=${draft.previous.answer}
                    onInput=${(e) => change({ previous: { ...draft.previous, answer: e.target.value } })}></textarea>
        </div>` : null}
      <div class="field">
        <label for="q-text">${t('evals.col.question')}</label>
        <textarea id="q-text" rows="3" value=${draft.question} onInput=${(e) => change({ question: e.target.value })}></textarea>
      </div>
      <div class="field">
        <label for="q-answer">${t('evals.answer')}</label>
        <textarea id="q-answer" rows="3" value=${draft.answer} onInput=${(e) => change({ answer: e.target.value })}></textarea>
      </div>
      ${draft.kind !== 'unanswerable' ? html`
        <div class="field">
          <span class="label">${t('evals.col.evidence')}</span>
          <span class="hint">${t('evals.quoteHint')}</span>
          ${draft.evidence.map((e, i) => html`
            <div class=${`evidence-edit ${badIndex === i ? 'bad' : ''}`}>
              <div class="inline">
                <select aria-label=${t('evals.document')} value=${e.doc_id ?? ''}
                        onChange=${(ev) => changeEvidence(i, { doc_id: Number(ev.target.value) })}>
                  ${documents.map((d) => html`<option value=${d.id}>${d.filename}</option>`)}
                </select>
                ${draft.evidence.length > 1 ? html`
                  <button class="btn" aria-label=${t('evals.removeQuote')}
                          onClick=${() => change({ evidence: draft.evidence.filter((_, j) => j !== i) })}>×</button>` : null}
              </div>
              <textarea rows="3" aria-label=${t('evals.quote')} value=${e.quote}
                        onInput=${(ev) => changeEvidence(i, { quote: ev.target.value })}></textarea>
            </div>`)}
          <div><button class="btn" onClick=${() => change({ evidence: [...draft.evidence, { doc_id: documents[0]?.id, quote: '' }] })}>
            ${t('evals.addQuote')}</button></div>
        </div>` : html`<div class="hint">${t('evals.unanswerableHint')}</div>`}
      ${problem ? html`<div class="problem">${evalError(problem.code, problem.params)}
        ${badIndex !== undefined ? ` (${t('evals.quoteN', { n: badIndex + 1 })})` : ''}</div>` : null}
      <div class="detail-actions">
        <span class="spacer"></span>
        <button class="btn" onClick=${onCancel}>${t('common.cancel')}</button>
        <button class="btn" disabled=${saving} onClick=${save}>${t('evals.save')}</button>
      </div>
    </aside>`;
}

// Generate -----------------------------------------------------------------------

function GenerateDialog({ documents, settings, onDone, onCancel }) {
  const preset = settings['models.generator'] ?? settings['models.answer'] ?? { backend: 'cli', model: 'claude-sonnet-5-5' };
  const [models, setModels] = useState(null);
  const [name, setName] = useState('');
  const [docIds, setDocIds] = useState(documents.map((d) => d.id));
  const [counts, setCounts] = useState(DEFAULT_COUNTS);
  const [perSection, setPerSection] = useState(2);
  const [language, setLanguage] = useState('document');
  const [generator, setGenerator] = useState(preset);
  const [estimate, setEstimate] = useState(null);
  const [problem, setProblem] = useState(null);
  const [starting, setStarting] = useState(false);

  useEffect(() => { api.get('/api/models').then(setModels, () => {}); }, []);

  const body = { doc_ids: docIds, counts, per_section: perSection, language, generator, name };
  const key = JSON.stringify(body);
  useEffect(() => {
    setEstimate(null);
    setProblem(null);
    if (!docIds.length) return undefined;
    // A reply for settings changed since is dropped: Start confirms the cost on screen.
    let current = true;
    const timer = setTimeout(() => {
      api.post('/api/evals/estimate', body).then((found) => { if (current) setEstimate(found); },
        (error) => { if (current) setProblem({ code: error.code, params: error.params }); });
    }, 300);
    return () => { current = false; clearTimeout(timer); };
  }, [key]);

  async function start() {
    setStarting(true);
    try {
      onDone(await api.post('/api/evals/generate', { ...body, confirmed: true }));
    } catch (error) {
      setProblem({ code: error.code, params: error.params });
      setStarting(false);
    }
  }

  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  return html`
    <div class="backdrop" onClick=${(e) => { if (e.target === e.currentTarget) onCancel(); }}>
      <div class="dialog panel" role="dialog" aria-modal="true" aria-labelledby="gen-title">
        <div class="pinned-head">
          <h2 id="gen-title">${t('evals.gen.title')}</h2>
          <button class="close" aria-label=${t('common.close')} onClick=${onCancel}>×</button>
        </div>
        <div class="dialog-body">
          <div class="dialog-col">
            <div class="field">
              <label for="gen-name">${t('evals.gen.name')}</label>
              <input type="text" id="gen-name" value=${name} placeholder=${t('evals.gen.namePlaceholder')}
                     onInput=${(e) => setName(e.target.value)} />
            </div>
            <div class="field">
              <span class="label">${t('evals.gen.documents')}</span>
              <div class="corpus-list">
                ${documents.map((d) => html`
                  <label class="check"><input type="checkbox" checked=${docIds.includes(d.id)}
                    onChange=${(e) => setDocIds(e.target.checked ? [...docIds, d.id] : docIds.filter((x) => x !== d.id))} />
                    ${d.filename}</label>`)}
              </div>
              <span class="hint">${t('evals.gen.distractorsHint')}</span>
            </div>
          </div>
          <div class="dialog-col">
            <div class="field">
              <span class="label">${t('evals.gen.kinds')}</span>
              <div class="kind-counts">
                ${KINDS.map((k) => html`
                  <label for=${`gen-${k}`}>${t(`evals.kind.${k}`)}</label>
                  <input type="number" id=${`gen-${k}`} min="0" max="500" value=${counts[k]}
                         onInput=${(e) => setCounts({ ...counts, [k]: Math.max(0, Math.min(500, Number(e.target.value) || 0)) })} />`)}
              </div>
              <span class="hint">${t('evals.gen.total', { n: total })}</span>
            </div>
            <div class="field">
              <label for="gen-per">${t('evals.gen.perSection')}</label>
              <input type="number" id="gen-per" min="1" max="10" value=${perSection}
                     onInput=${(e) => setPerSection(Math.max(1, Math.min(10, Number(e.target.value) || 1)))} />
            </div>
            <div class="field">
              <label for="gen-lang">${t('evals.gen.language')}</label>
              <select id="gen-lang" value=${language} onChange=${(e) => setLanguage(e.target.value)}>
                ${LANGUAGES.map((l) => html`<option value=${l}>${t(`evals.gen.language.${l}`)}</option>`)}
              </select>
            </div>
            <div class="field">
              <label for="gen-model">${t('evals.gen.model')}</label>
              <select id="gen-model" value=${`${generator.backend}|${generator.model}`} onChange=${(e) => {
                const [backend, ...rest] = e.target.value.split('|');
                setGenerator({ backend, model: rest.join('|') });
              }}>
                <option value=${`${generator.backend}|${generator.model}`}>${generator.model}</option>
                <${AnswerOptions} models=${models} />
              </select>
              <span class="hint">${t(`play.backendHint.${generator.backend}`)}</span>
            </div>
          </div>
        </div>
        <div class="dialog-foot">
          <div class="estimate">
            ${estimate ? html`
              <span class="num">${t('evals.gen.estimate', { calls: estimate.calls, tokens: formatNumber(estimate.input_tokens + estimate.output_tokens) })}</span>
              <span class="num">${estimate.paid
                ? t('evals.gen.cost', { cost: formatMoney(estimate.cost_usd), max: formatMoney(estimate.cost_max_usd) })
                : estimate.backend === 'cli' ? t('evals.gen.costCli', { cost: formatMoney(estimate.cost_usd) }) : t('evals.gen.costFree')}</span>
              ${estimate.paid && !estimate.priced ? html`<span class="problem">${t('play.confirm.unpriced')}</span>` : null}`
              : problem ? html`<span class="problem">${evalError(problem.code, problem.params)}</span>`
              : html`<span class="faint">${t('evals.gen.estimating')}</span>`}
          </div>
          <button class="btn" onClick=${onCancel}>${t('common.cancel')}</button>
          <button class="btn primary" disabled=${!estimate || starting} onClick=${start}>
            ${estimate?.paid ? t('evals.gen.startPaid', { max: formatMoney(estimate.cost_max_usd) }) : t('evals.gen.start')}</button>
        </div>
      </div>
    </div>`;
}
