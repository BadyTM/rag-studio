// Models: backends, model slots, installed Ollama models, the embedding cache.

import { html, useState, useEffect } from '../../vendor/preact-htm.module.js';
import { api } from '../api.js';
import { t, formatNumber, formatDate, formatMoney, formatDuration } from '../i18n.js';
import { Header } from '../ui.js';

const GB = 1024 ** 3;

// Every model that can answer, grouped by backend, as <optgroup>s; values are "backend|model".
export function AnswerOptions({ models, paid = true }) {
  if (!models) return null;
  const chat = models.ollama.models.filter((m) => m.kind === 'chat');
  return html`
    ${chat.length ? html`<optgroup label=${t('models.backend.ollama')}>
      ${chat.map((m) => html`<option value=${`ollama|${m.name}`}>${m.name}</option>`)}</optgroup>` : null}
    ${models.cli.found ? html`<optgroup label=${t('models.backend.cli')}>
      ${models.claude_models.map((m) => html`<option value=${`cli|${m}`}>${m}</option>`)}</optgroup>` : null}
    ${paid ? html`<optgroup label=${t('models.backend.api')}>
      ${models.claude_models.map((m) => html`<option value=${`api|${m}`}>${m}</option>`)}</optgroup>` : null}`;
}

// The model names one backend offers for answering.
export function answerModels(models, backend) {
  if (!models) return [];
  if (backend === 'ollama') return models.ollama.models.filter((m) => m.kind === 'chat').map((m) => m.name);
  return backend === 'cli' && !models.cli.found ? [] : models.claude_models;
}

// Whether answers are judged, and by which model: off (retrieval metrics only) or a model.
// A judge grading its own answers is allowed but marked: it tends to like them.
export function JudgePicker({ id, models, judge, answer, onChange }) {
  const own = judge && answer && judge.backend === answer.backend && judge.model === answer.model;
  return html`
    <div class="field">
      <label for=${id}>${t('judge.label')}</label>
      <select id=${id} value=${judge ? `${judge.backend}|${judge.model}` : ''}
              onChange=${(e) => {
                const [backend, ...rest] = e.target.value.split('|');
                onChange(backend ? { backend, model: rest.join('|') } : null);
              }}>
        <option value="">${t('judge.off')}</option>
        ${judge && !models ? html`<option value=${`${judge.backend}|${judge.model}`}>${judge.model}</option>` : null}
        <${AnswerOptions} models=${models} />
      </select>
      <span class=${own ? 'hint warn-text' : 'hint'}>${t(own ? 'judge.ownAnswers' : judge ? 'judge.hint' : 'judge.offHint')}</span>
    </div>`;
}

// What scoring or a sweep will ask models to do (from an estimate's `calls`), how long, what it costs;
// `countsOnly` where time and cost are shown beside it already.
export function CallsLine({ calls, countsOnly = false }) {
  if (!calls || !(calls.answers || calls.rewrites || calls.helpers || calls.contextual)) return null;
  const parts = [];
  if (calls.answers) parts.push(t('judge.calls.answers', { n: calls.answers }), t('judge.calls.verdicts', { n: calls.judgments }));
  if (calls.rewrites) parts.push(t('judge.calls.rewrites', { n: calls.rewrites }));
  if (calls.helpers) parts.push(t('judge.calls.helpers', { n: calls.helpers }));
  if (calls.contextual) parts.push(t('judge.calls.contextual', { n: calls.contextual }));
  if (!countsOnly) {
    parts.push(formatDuration(calls.seconds), calls.paid
      ? t('judge.cost.paid', { cost: formatMoney(calls.cost_usd), max: formatMoney(calls.cost_max_usd) })
      : t(calls.subscription ? 'judge.cost.subscription' : 'judge.cost.free'));
  }
  return html`<span class="num">${parts.join(' · ')}</span>`;
}

// Asked before anything that calls a paid model starts.
export function PaidConfirm({ estimate, onRun, onCancel }) {
  return html`
    <div class="notice confirm">
      <div>
        <strong>${t('judge.confirm.title')}</strong>
        <p class="num"><${CallsLine} calls=${estimate} /></p>
        ${estimate.priced ? null : html`<p class="problem">${t('play.confirm.unpriced')}</p>`}
      </div>
      <div class="confirm-actions">
        <button class="btn" onClick=${onCancel}>${t('common.cancel')}</button>
        <button class="btn primary" onClick=${onRun}>${t('judge.confirm.run', { max: formatMoney(estimate.cost_max_usd) })}</button>
      </div>
    </div>`;
}

export function EmbeddingOptions({ models }) {
  if (!models) return null;
  return models.ollama.models.filter((m) => m.kind === 'embedding')
    .map((m) => html`<option value=${m.name}>${m.name}</option>`);
}

function Backend({ ok, name, detail }) {
  return html`
    <div class="backend">
      <span class=${`dot ${ok ? 'ok' : 'err'}`}></span>
      <div><div class="backend-name">${name}</div><div class="hint">${detail}</div></div>
    </div>`;
}

export function ModelsScreen({ version, settings, onSetting, onJob, onError }) {
  const [models, setModels] = useState(null);

  function load() {
    api.get('/api/models').then(setModels, onError);
  }
  useEffect(load, [version]);

  async function clean() {
    try {
      onJob((await api.post('/api/embeddings/clean', {})).job);
    } catch (error) {
      onError(error);
    }
  }

  if (!models) {
    return html`<${Header} title=${t('nav.models')} /><div class="content"><div class="loading faint">${t('doc.loading')}</div></div>`;
  }
  const { ollama, cli, api: key } = models;
  const answer = settings['models.answer'];
  const embedding = settings['models.embedding'];
  const generator = settings['models.generator'];
  const embeddingModels = ollama.models.filter((m) => m.kind === 'embedding');
  return html`
    <${Header} title=${t('nav.models')}>
      <button class="btn" onClick=${load}>${t('models.refresh')}</button>
    <//>
    <div class="content models">
      <section class="panel">
        <h2>${t('models.backends')}</h2>
        <div class="backends">
          <${Backend} ok=${ollama.running} name=${t('models.backend.ollama')}
                      detail=${ollama.running ? t('models.ollama.running', { version: ollama.version, n: ollama.models.length })
                                             : t('models.ollama.down', { url: ollama.url })} />
          <${Backend} ok=${cli.found} name=${t('models.backend.cli')}
                      detail=${t(cli.found ? 'models.cli.found' : 'models.cli.missing')} />
          <${Backend} ok=${key.stored || key.env} name=${t('models.backend.api')}
                      detail=${t(key.stored ? 'settings.apiKey.stored' : key.env ? 'settings.apiKey.env' : 'models.api.none')} />
        </div>
        ${ollama.running ? null : html`<pre class="install">${t('models.ollama.install')}</pre>`}
      </section>

      <section class="panel">
        <h2>${t('models.slots')}</h2>
        <div class="field">
          <label for="slot-answer">${t('models.slot.answer')}</label>
          <select id="slot-answer" value=${answer ? `${answer.backend}|${answer.model}` : ''}
                  onChange=${(e) => {
                    const [backend, ...rest] = e.target.value.split('|');
                    onSetting('models.answer', { backend, model: rest.join('|') });
                  }}>
            <option value="" disabled>${t('models.choose')}</option>
            <${AnswerOptions} models=${models} />
          </select>
          <span class="hint">${t('models.slot.answerHint')}</span>
        </div>
        <div class="field">
          <label for="slot-generator">${t('models.slot.generator')}</label>
          <select id="slot-generator" value=${generator ? `${generator.backend}|${generator.model}` : ''}
                  onChange=${(e) => {
                    const [backend, ...rest] = e.target.value.split('|');
                    onSetting('models.generator', { backend, model: rest.join('|') });
                  }}>
            <option value="" disabled>${t('models.choose')}</option>
            <${AnswerOptions} models=${models} />
          </select>
          <span class="hint">${t('models.slot.generatorHint')}</span>
        </div>
        ${['condense', 'summaries'].map((slot) => {
          const chosen = settings[`models.${slot}`];
          return html`
            <div class="field">
              <label for=${`slot-${slot}`}>${t(`models.slot.${slot}`)}</label>
              <select id=${`slot-${slot}`} value=${chosen ? `${chosen.backend}|${chosen.model}` : ''}
                      onChange=${(e) => {
                        const [backend, ...rest] = e.target.value.split('|');
                        onSetting(`models.${slot}`, backend ? { backend, model: rest.join('|') } : null);
                      }}>
                <option value="">${t('models.sameAsAnswer')}</option>
                <${AnswerOptions} models=${models} />
              </select>
              <span class="hint">${t(`models.slot.${slot}Hint`)}</span>
            </div>`;
        })}
        <div class="field">
          <label for="slot-judge">${t('models.slot.judge')}</label>
          <select id="slot-judge" value=${settings['models.judge'] ? `${settings['models.judge'].backend}|${settings['models.judge'].model}` : ''}
                  onChange=${(e) => {
                    const [backend, ...rest] = e.target.value.split('|');
                    onSetting('models.judge', backend ? { backend, model: rest.join('|') } : null);
                  }}>
            <option value="">${t('models.judgeNone')}</option>
            <${AnswerOptions} models=${models} />
          </select>
          <span class="hint">${t('models.slot.judgeHint')}</span>
        </div>
        <div class="field">
          <label for="slot-embedding">${t('models.slot.embedding')}</label>
          <select id="slot-embedding" value=${embedding ?? ''} disabled=${!embeddingModels.length}
                  onChange=${(e) => onSetting('models.embedding', e.target.value)}>
            <option value="" disabled>${t(embeddingModels.length ? 'models.choose' : 'models.noEmbedding')}</option>
            <${EmbeddingOptions} models=${models} />
          </select>
          <span class="hint">${t('models.slot.embeddingHint')}</span>
        </div>
        <span class="hint">${t('models.pricingChecked', { date: formatDate(models.pricing_checked) })}</span>
      </section>

      ${ollama.models.length ? html`
        <section class="panel table-panel">
          <table>
            <thead><tr>
              <th>${t('models.col.name')}</th><th>${t('models.col.kind')}</th><th>${t('models.col.parameters')}</th>
              <th class="right">${t('models.col.context')}</th><th class="right">${t('models.col.size')}</th>
            </tr></thead>
            <tbody>${ollama.models.map((m) => html`
              <tr key=${m.name}>
                <td class="mono">${m.name}</td>
                <td>${t(`models.kind.${m.kind}`)}</td>
                <td>${m.parameters ?? '—'}</td>
                <td class="num right">${m.context_length ? formatNumber(m.context_length) : '—'}</td>
                <td class="num right">${t('models.gb', { size: formatNumber(m.size / GB, { maximumFractionDigits: 1 }) })}</td>
              </tr>`)}</tbody>
          </table>
        </section>` : null}

      ${models.embedding_cache.length ? html`
        <section class="panel table-panel">
          <div class="toolbar">
            <span class="hint">${t('models.clean.hint')}</span>
            <span class="spacer"></span>
            <button class="btn" onClick=${clean}>${t('models.clean.start')}</button>
          </div>
          <table>
            <thead><tr>
              <th>${t('models.cache.model')}</th><th class="right">${t('models.cache.dims')}</th>
              <th class="right">${t('models.cache.vectors')}</th><th class="right">${t('models.cache.size')}</th>
            </tr></thead>
            <tbody>${models.embedding_cache.map((c) => html`
              <tr key=${`${c.name}${c.digest}`}>
                <td class="mono" title=${c.digest}>${c.name}</td>
                <td class="num right">${c.dims ?? '—'}</td>
                <td class="num right">${formatNumber(c.vectors)}</td>
                <td class="num right">${t('models.mb', { size: formatNumber(c.bytes / 1024 ** 2, { maximumFractionDigits: 1 }) })}</td>
              </tr>`)}</tbody>
          </table>
        </section>` : null}
    </div>`;
}
