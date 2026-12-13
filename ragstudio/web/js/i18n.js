// UI languages: English is the default, Czech the second.
//
// Dictionaries are flat: dotted key -> string. Only plurals hold an object of
// Intl.PluralRules categories ({one, few, many, other}). A key missing from the
// current language falls back to English and is logged.

export const LANGUAGES = ['en', 'cs'];

let lang = 'en';
let dict = {};
let english = {};
let plurals = new Intl.PluralRules('en');

async function fetchDict(code) {
  const response = await fetch(`i18n/${code}.json`, { cache: 'no-store' });
  if (!response.ok) throw new Error(`i18n/${code}.json: ${response.status}`);
  return response.json();
}

export async function setLanguage(code) {
  if (!LANGUAGES.includes(code)) code = 'en';
  if (!Object.keys(english).length) english = await fetchDict('en');
  dict = code === 'en' ? english : await fetchDict(code);
  lang = code;
  plurals = new Intl.PluralRules(code);
  document.documentElement.lang = code;
}

export const language = () => lang;

// The language the OS is set to decides the default on first launch.
export function systemLanguage() {
  return (navigator.language || 'en').toLowerCase().startsWith('cs') ? 'cs' : 'en';
}

export function has(key) {
  return key in dict || key in english;
}

export function t(key, params = {}) {
  let value = dict[key];
  if (value === undefined) {
    value = english[key];
    console.warn(`i18n: "${key}" missing in ${lang}`);
    if (value === undefined) return key;
  }
  if (typeof value === 'object') {
    value = value[plurals.select(params.n ?? 0)] ?? value.other;
  }
  return value.replace(/\{(\w+)\}/g, (match, name) =>
    name in params ? (typeof params[name] === 'number' ? formatNumber(params[name]) : String(params[name])) : match);
}

export function formatNumber(value, options) {
  return new Intl.NumberFormat(lang, options).format(value);
}

export function formatPercent(fraction) {
  return new Intl.NumberFormat(lang, { style: 'percent', maximumFractionDigits: 0 }).format(fraction);
}

// Money is always USD: "$0.42" in English, "0,42 $" in Czech.
export function formatMoney(usd) {
  return new Intl.NumberFormat(lang, {
    style: 'currency', currency: 'USD', currencyDisplay: 'narrowSymbol',
    minimumFractionDigits: 2, maximumFractionDigits: usd > 0 && usd < 0.01 ? 4 : 2,
  }).format(usd);
}

// A rough length of time: "about 40 s", "12 min", "1.5 h".
export function formatDuration(seconds) {
  if (seconds < 60) return t('exp.seconds', { n: Math.max(1, Math.round(seconds)) });
  if (seconds < 3600) return t('exp.minutes', { n: Math.round(seconds / 60) });
  return t('exp.hours', { n: formatNumber(seconds / 3600, { maximumFractionDigits: 1 }) });
}

export function formatDate(iso) {
  return new Intl.DateTimeFormat(lang, { dateStyle: 'medium' }).format(new Date(iso));
}
