// The app shell: sidebar, screen area, status bar, toasts.
// Every word on screen comes from t(); see i18n.js.

import { html, render, useState, useEffect, useRef } from '../vendor/preact-htm.module.js';
import { api, query } from './api.js';
import { LANGUAGES, language, setLanguage, systemLanguage, t, formatMoney, formatNumber } from './i18n.js';
import { Toasts, errorText, initCollapsed } from './ui.js';
import { LibraryScreen } from './screens/library.js';
import { SettingsScreen } from './screens/settings.js';
import { ChunkingScreen } from './screens/chunking.js';
import { PlaygroundScreen } from './screens/playground.js';
import { ModelsScreen } from './screens/models.js';
import { EvalsScreen } from './screens/evals.js';
import { ExperimentsScreen } from './screens/experiments.js';
import { AskScreen } from './screens/ask.js';

// Sidebar order is also the Ctrl+1…8 order.
const SCREENS = [
  { id: 'ask', icon: '☷' },
  { id: 'library', icon: '▤' },
  { id: 'chunking', icon: '▭', group: 'studio' },
  { id: 'playground', icon: '▷', group: 'studio' },
  { id: 'evals', icon: '✓', group: 'studio' },
  { id: 'experiments', icon: '▲', group: 'studio' },
  { id: 'models', icon: '⚙', group: 'setup' },
  { id: 'settings', icon: '☰', group: 'setup' },
];

const JOB_POLL_MS = 400;
const INFO_TOAST_MS = 6000;

function applyZoom(percent) {
  document.documentElement.style.zoom = String(percent / 100);
}

function Sidebar({ current, onSelect, backendOk, active, onLanguage }) {
  let lastGroup;
  const items = [];
  for (const screen of SCREENS) {
    if (screen.group && screen.group !== lastGroup) {
      items.push(html`<div class="group">${t(`nav.group.${screen.group}`)}</div>`);
    }
    lastGroup = screen.group;
    items.push(html`
      <button class="navitem" aria-current=${current === screen.id ? 'page' : null}
              onClick=${() => onSelect(screen.id)}>
        <span class="icon" aria-hidden="true">${screen.icon}</span>${t(`nav.${screen.id}`)}
      </button>`);
  }
  return html`
    <nav class="sidebar" aria-label=${t('nav.label')}>
      ${items}
      <div class="foot">
        <div><span class=${`dot ${backendOk === null ? '' : backendOk ? 'ok' : 'err'}`}></span>
          ${t(backendOk === false ? 'backend.down' : 'backend.ok')}</div>
        <div class="active-config" title=${active?.label ?? ''}>${t('sidebar.activeConfig', { name: active?.label ?? t('sidebar.noConfig') })}</div>
        <div class="segmented" role="group" aria-label=${t('settings.language')}>
          ${LANGUAGES.map((code) => html`
            <button aria-pressed=${language() === code} title=${t(`lang.${code}`)}
                    onClick=${() => onLanguage(code)}>${code.toUpperCase()}</button>`)}
        </div>
      </div>
    </nav>`;
}

// What model calls cost since local midnight: paid, and what the API would have charged
// (the CLI subscription and Ollama pay nothing per call). Null until the first answer.
function SpendToday({ spend }) {
  if (!spend) return null;
  const equivalent = spend.api_equiv_usd > spend.cost_usd + 0.005;
  return html`<span class="num">${t(equivalent ? 'status.spendTodayEquiv' : 'status.spendToday', {
    amount: formatMoney(spend.cost_usd), equiv: formatMoney(spend.api_equiv_usd) })}</span>`;
}

function StatusBar({ jobs, spend, onStop }) {
  const running = jobs.find((job) => job.status === 'running' || job.status === 'queued');
  // Within one long item (a contextual index build), its own progress fills the bar.
  const step = running?.step;
  const share = running ? (running.done + (step ? step.done / Math.max(step.total, 1) : 0)) / Math.max(running.total, 1) : 0;
  return html`
    <footer class="statusbar">
      ${running
        ? html`<span class="progress"><i style=${{ width: `${share * 100}%` }}></i></span>
               <span>${t(`job.${running.kind}`, { done: running.done, total: running.total, file: running.current ?? '' })}
                 ${step ? ` · ${t(`job.step.${step.code}`, step)}` : ''}</span>
               ${running.stopping ? html`<span class="faint">${t('job.stopping')}</span>`
                 : html`<button class="link" onClick=${() => onStop(running.id)}>${t('job.stop')}</button>`}`
        : html`<span>${t('status.idle')}</span>`}
      <span class="spacer"></span>
      <${SpendToday} spend=${spend} />
    </footer>`;
}

// What a job did, as one toast: counts, plus a line per failed item.
function jobSummary(job) {
  const count = (status) => job.results.filter((r) => r.status === status).length;
  const parts = [];
  if (job.status === 'stopped') parts.push(t('job.stopped', { done: job.done, total: job.total }));
  if (job.kind === 'generate') {
    const sum = (field) => job.results.reduce((total, r) => total + (r[field] ?? 0), 0);
    parts.push(t('evals.job.generated', { n: sum('validated') }));
    if (sum('rejected')) parts.push(t('evals.job.rejected', { n: sum('rejected') }));
  } else if (job.kind === 'score') {
    parts.push(t('evals.job.scored', { n: count('done') }));
  } else if (job.kind === 'summarize') {
    parts.push(t('summaries.job.done', { n: count('done') }));
  } else if (job.kind === 'experiment') {
    parts.push(t('exp.job.done', { n: count('done') }));
  } else if (job.kind === 'clean') {
    const cleaned = job.results.find((r) => r.status === 'done');
    if (cleaned) {
      parts.push(t('models.clean.done', { n: cleaned.vectors, size: formatNumber(cleaned.bytes / 1024 ** 2, { maximumFractionDigits: 1 }) }));
      if (cleaned.models) parts.push(t('models.clean.models', { n: cleaned.models }));
      if (!cleaned.models_checked) parts.push(t('models.clean.unchecked'));
      if (!cleaned.vacuumed) parts.push(t('models.clean.notCompacted'));
    }
  }
  const keys = {
    import: [['imported', 'import.imported'], ['duplicate', 'import.duplicates'], ['failed', 'import.failed']],
    index: [['done', 'index.done'], ['failed', 'import.failed']],
    generate: [['failed', 'evals.job.callsFailed']],
    experiment: [['failed', 'exp.job.failed']],
  }[job.kind] ?? [['failed', 'import.failed']];
  for (const [status, key] of keys) {
    const n = count(status);
    if (n) parts.push(t(key, { n }));
  }
  const details = job.results.filter((r) => r.status === 'failed').map((r) => (job.kind === 'import'
    ? t(`importError.${r.code}`, { file: r.item })
    : `${r.item}: ${errorText(r.code)}`));
  return { kind: details.length ? 'error' : 'info', text: parts.join(' · '), details };
}

function App({ initialSettings, health }) {
  const [screen, setScreen] = useState('ask');
  const [settings, setSettings] = useState(initialSettings);
  const [, setLang] = useState(language());
  const [backendOk, setBackendOk] = useState(true);
  const [jobs, setJobs] = useState([]);
  const [watching, setWatching] = useState([]);
  const [libraryVersion, setLibraryVersion] = useState(0);
  const [toasts, setToasts] = useState([]);
  const [spend, setSpend] = useState(null);
  const toastId = useRef(0);

  function refreshSpend() {
    const midnight = new Date();
    midnight.setHours(0, 0, 0, 0);
    api.get(`/api/usage/totals?${query({ since: midnight.toISOString() })}`).then(setSpend, () => {});
  }

  function toast(kind, text, details = []) {
    const id = ++toastId.current;
    setToasts((list) => [...list, { id, kind, text, details }]);
    if (kind !== 'error') setTimeout(() => dismiss(id), INFO_TOAST_MS);
  }
  const dismiss = (id) => setToasts((list) => list.filter((x) => x.id !== id));

  function showError(error) {
    if (error?.code === 'backend_unreachable') setBackendOk(false);
    toast('error', errorText(error?.code ?? 'unknown', error?.params));
    console.error(error);
  }

  async function changeLanguage(code) {
    await setLanguage(code);
    setLang(code);
    setSettings((s) => ({ ...s, 'ui.language': code }));
    api.put('/api/settings/ui.language', { value: code }).catch(showError);
  }

  function changeZoom(percent) {
    applyZoom(percent);
    setSettings((s) => ({ ...s, 'ui.zoom': percent }));
    api.put('/api/settings/ui.zoom', { value: percent }).catch(showError);
  }

  function watch(job) {
    setJobs((list) => [...list.filter((j) => j.id !== job.id), job]);
    setWatching((ids) => [...ids, job.id]);
  }

  async function upload(files) {
    try {
      watch((await api.upload('/api/documents', files)).job);
    } catch (error) {
      showError(error);
    }
  }

  function stopJob(id) {
    api.post(`/api/jobs/${id}/stop`, {}).then(({ job }) => {
      setJobs((list) => list.map((j) => (j.id === id ? job : j)));
      setWatching((ids) => (ids.includes(id) ? ids : [...ids, id]));    // to report it once it has stopped
    }, showError);
  }

  function changeSetting(key, value) {
    setSettings((s) => ({ ...s, [key]: value }));
    api.put(`/api/settings/${key}`, { value }).catch(showError);
  }

  // Jobs run in the backend, so one started before a reload (F5) is still going: watch it too.
  useEffect(() => {
    api.get('/api/jobs').then(({ jobs: current }) => {
      const going = current.filter((j) => j.status === 'running' || j.status === 'queued');
      if (!going.length) return;
      setJobs(current);
      setWatching((ids) => [...new Set([...ids, ...going.map((j) => j.id)])]);
    }, () => {});
  }, []);

  // Poll while a job we started is running; report it once it ends.
  useEffect(() => {
    if (!watching.length) return undefined;
    const timer = setInterval(async () => {
      try {
        const { jobs: current } = await api.get('/api/jobs');
        setJobs(current);
        const finished = current.filter((j) => watching.includes(j.id) && ['done', 'failed', 'stopped'].includes(j.status));
        if (finished.length) {
          setWatching((ids) => ids.filter((id) => !finished.some((j) => j.id === id)));
          setLibraryVersion((v) => v + 1);
          refreshSpend();
          for (const job of finished) {
            const summary = jobSummary(job);
            toast(summary.kind, summary.text, summary.details);
          }
        }
      } catch (error) {
        setBackendOk(false);
      }
    }, JOB_POLL_MS);
    return () => clearInterval(timer);
  }, [watching]);

  useEffect(() => {
    function onKey(event) {
      if (!event.ctrlKey || event.altKey || event.shiftKey) return;
      const index = Number(event.key) - 1;
      if (index >= 0 && index < SCREENS.length) {
        event.preventDefault();
        setScreen(SCREENS[index].id);
      }
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // Health, and the day's spend: answers in Ask and the Playground are not jobs, so they are polled.
  useEffect(() => {
    refreshSpend();
    const timer = setInterval(() => {
      api.get('/api/health').then(() => setBackendOk(true), () => setBackendOk(false));
      refreshSpend();
    }, 10000);
    return () => clearInterval(timer);
  }, []);

  let content;
  if (screen === 'settings') {
    content = html`<${SettingsScreen} settings=${settings} health=${health}
                     onLanguage=${changeLanguage} onZoom=${changeZoom} onError=${showError} />`;
  } else if (screen === 'chunking') {
    content = html`<${ChunkingScreen} onError=${showError} onNavigate=${setScreen} />`;
  } else if (screen === 'playground') {
    content = html`<${PlaygroundScreen} version=${libraryVersion} onJob=${watch} onError=${showError} />`;
  } else if (screen === 'evals') {
    content = html`<${EvalsScreen} version=${libraryVersion} settings=${settings} onJob=${watch} onError=${showError} />`;
  } else if (screen === 'ask') {
    content = html`<${AskScreen} version=${libraryVersion} settings=${settings} onJob=${watch} onError=${showError} />`;
  } else if (screen === 'experiments') {
    content = html`<${ExperimentsScreen} version=${libraryVersion} settings=${settings} onJob=${watch} onNavigate=${setScreen}
                     onActive=${(active) => setSettings((s) => ({ ...s, 'pipeline.active': active }))} onError=${showError} />`;
  } else if (screen === 'models') {
    content = html`<${ModelsScreen} version=${libraryVersion} settings=${settings} onSetting=${changeSetting} onJob=${watch}
                                 onError=${showError} />`;
  } else if (screen === 'library') {
    content = html`<${LibraryScreen} version=${libraryVersion} onUpload=${upload} onJob=${watch} onError=${showError} />`;
  }
  return html`
    <div class="shell">
      <${Sidebar} current=${screen} onSelect=${setScreen} backendOk=${backendOk} active=${settings['pipeline.active']}
                 onLanguage=${changeLanguage} />
      <main class="main">${content}</main>
      <${StatusBar} jobs=${jobs} spend=${spend} onStop=${stopJob} />
      <${Toasts} toasts=${toasts} onDismiss=${dismiss} />
    </div>`;
}

async function start() {
  const root = document.getElementById('root');
  await setLanguage('en');
  try {
    const [settings, health] = await Promise.all([api.get('/api/settings'), api.get('/api/health')]);
    const chosen = settings['ui.language'] || systemLanguage();
    await setLanguage(chosen);
    if (!settings['ui.language']) {
      settings['ui.language'] = chosen;
      await api.put('/api/settings/ui.language', { value: chosen });
    }
    applyZoom(settings['ui.zoom']);
    initCollapsed(settings['ui.collapsed']);
    render(html`<${App} initialSettings=${settings} health=${health} />`, root);
  } catch (error) {
    render(html`<div class="fatal">${t('error.backend')}</div>`, root);
    console.error(error);
  }
}

start();
