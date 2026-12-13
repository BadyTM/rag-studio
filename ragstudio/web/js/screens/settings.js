import { html, useState, useEffect } from '../../vendor/preact-htm.module.js';
import { api } from '../api.js';
import { LANGUAGES, language, t, formatPercent } from '../i18n.js';
import { Header } from '../ui.js';

export const ZOOM_LEVELS = [90, 100, 115, 130];

export function SettingsScreen({ settings, health, onLanguage, onZoom, onError }) {
  return html`
    <${Header} title=${t('nav.settings')} />
    <div class="content">
      <div class="field">
        <label for="set-language">${t('settings.language')}</label>
        <select id="set-language" value=${language()} onChange=${(e) => onLanguage(e.target.value)}>
          ${LANGUAGES.map((code) => html`<option value=${code}>${t(`lang.${code}`)}</option>`)}
        </select>
        <span class="hint">${t('settings.languageHint')}</span>
      </div>
      <div class="field">
        <label for="set-zoom">${t('settings.zoom')}</label>
        <select id="set-zoom" value=${settings['ui.zoom']} onChange=${(e) => onZoom(Number(e.target.value))}>
          ${ZOOM_LEVELS.map((z) => html`<option value=${z}>${formatPercent(z / 100)}</option>`)}
        </select>
      </div>
      <${ApiKeyField} onError=${onError} />
      <div class="field">
        <label>${t('settings.dataFolder')}</label>
        <span class="mono">${health?.home ?? '—'}</span>
      </div>
      <div class="field">
        <span class="faint">${t('version', { version: health?.version ?? '—' })}</span>
      </div>
    </div>`;
}

// The Claude API key: stored in Windows Credential Manager, never shown again.
function ApiKeyField({ onError }) {
  const [status, setStatus] = useState(null);
  const [value, setValue] = useState('');

  useEffect(() => { api.get('/api/keys').then((r) => setStatus(r.anthropic), onError); }, []);

  async function save() {
    try {
      setStatus((await api.put('/api/keys/anthropic', { value })).anthropic);
      setValue('');
    } catch (error) {
      onError(error);
    }
  }

  async function remove() {
    try {
      setStatus((await api.del('/api/keys/anthropic')).anthropic);
    } catch (error) {
      onError(error);
    }
  }

  let state = 'none';
  if (status?.stored) state = 'stored';
  else if (status?.env) state = 'env';
  return html`
    <div class="field">
      <label for="set-key">${t('settings.apiKey')}</label>
      <div class="inline">
        <input type="password" id="set-key" autocomplete="off" spellcheck="false" value=${value}
               placeholder=${t('settings.apiKeyPlaceholder')} onInput=${(e) => setValue(e.target.value)}
               onKeyDown=${(e) => { if (e.key === 'Enter' && value.trim()) save(); }} />
        <button class="btn" disabled=${!value.trim()} onClick=${save}>${t('settings.apiKeySave')}</button>
        ${status?.stored ? html`<button class="btn" onClick=${remove}>${t('settings.apiKeyRemove')}</button>` : null}
      </div>
      <span class="hint">${t(`settings.apiKey.${state}`)}</span>
    </div>`;
}
