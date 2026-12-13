// Talking to the backend. Every /api call carries the per-launch token.
//
// The window is opened at `/#t=<token>`. The fragment never reaches the server,
// so the token is read here, kept in sessionStorage for reloads (F5), and wiped
// from the address bar.

const TOKEN_HEADER = 'X-RagStudio-Token';

function readToken() {
  const fromHash = new URLSearchParams(location.hash.slice(1)).get('t');
  try {
    if (fromHash) sessionStorage.setItem('ragstudio.token', fromHash);
    else return sessionStorage.getItem('ragstudio.token') || '';
  } catch { /* storage blocked: the hash is all we have */ }
  if (fromHash) history.replaceState(null, '', location.pathname);
  return fromHash || '';
}

const token = readToken();

// Errors carry a code and parameters, never display text.
export class ApiError extends Error {
  constructor(code, params = {}) {
    super(code);
    this.code = code;
    this.params = params;
  }
}

async function request(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: { [TOKEN_HEADER]: token, 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError('backend_unreachable');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(data?.code || `http_${response.status}`, data?.params || {});
  return data;
}

// Files go as multipart form data; the browser sets the Content-Type itself.
async function upload(path, files) {
  const form = new FormData();
  for (const file of files) form.append('files', file, file.webkitRelativePath || file.name);
  let response;
  try {
    response = await fetch(path, { method: 'POST', headers: { [TOKEN_HEADER]: token }, body: form });
  } catch {
    throw new ApiError('backend_unreachable');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(data?.code || `http_${response.status}`, data?.params || {});
  return data;
}

// A streamed reply: newline-delimited JSON events, each handed to `onEvent` as it arrives.
// Errors before the stream starts (a refused request) throw like any other call.
async function stream(path, body, onEvent) {
  let response;
  try {
    response = await fetch(path, {
      method: 'POST',
      headers: { [TOKEN_HEADER]: token, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError('backend_unreachable');
  }
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new ApiError(data?.code || `http_${response.status}`, data?.params || {});
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = '';
  for (;;) {
    const { value, done } = await reader.read();
    pending += decoder.decode(value ?? new Uint8Array(), { stream: !done });
    const lines = pending.split('\n');
    pending = lines.pop();
    for (const line of lines) if (line.trim()) onEvent(JSON.parse(line));
    if (done) break;
  }
  if (pending.trim()) onEvent(JSON.parse(pending));
}

// Images need the token too, so they are fetched and shown through an object URL.
async function blobUrl(path) {
  const response = await fetch(path, { headers: { [TOKEN_HEADER]: token } });
  if (!response.ok) throw new ApiError(`http_${response.status}`);
  return URL.createObjectURL(await response.blob());
}

export const api = {
  get: (path) => request('GET', path),
  put: (path, body) => request('PUT', path, body),
  post: (path, body) => request('POST', path, body),
  del: (path) => request('DELETE', path),
  upload,
  stream,
  blobUrl,
};

export function query(params) {
  return new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)])).toString();
}
