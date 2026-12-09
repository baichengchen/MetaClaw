// JSON responses, errors, request bodies and CORS (contract section 6).

export type ErrorCode =
  | 'unauthenticated'
  | 'forbidden'
  | 'not_found'
  | 'invalid'
  | 'too_large'
  | 'quota_exceeded'
  | 'method_not_allowed'
  | 'internal'
  | 'unavailable';

const STATUS: Record<ErrorCode, number> = {
  unauthenticated: 401,
  forbidden: 403,
  not_found: 404,
  invalid: 400,
  too_large: 413,
  quota_exceeded: 429,
  method_not_allowed: 405,
  internal: 500,
  unavailable: 503,
};

export class ApiError extends Error {
  readonly code: ErrorCode;
  readonly status: number;
  readonly extra: Record<string, unknown>;
  readonly headers: Record<string, string>;

  constructor(code: ErrorCode, message: string, extra: Record<string, unknown> = {}, headers: Record<string, string> = {}) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.status = STATUS[code];
    this.extra = extra;
    this.headers = headers;
  }
}

const BASE_HEADERS: Record<string, string> = {
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'no-referrer',
  'Cache-Control': 'no-store',
};

export function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...BASE_HEADERS, 'Content-Type': 'application/json; charset=utf-8', ...headers },
  });
}

/** A stored payload is sent as it was stored: JSON text, never sniffed. */
export function jsonText(text: string, headers: Record<string, string> = {}): Response {
  return new Response(text, {
    status: 200,
    headers: { ...BASE_HEADERS, 'Content-Type': 'application/json; charset=utf-8', ...headers },
  });
}

export function png(bytes: ArrayBuffer): Response {
  return new Response(bytes, {
    status: 200,
    headers: {
      ...BASE_HEADERS,
      'Content-Type': 'image/png',
      'Cache-Control': 'public, max-age=300',
      'Content-Security-Policy': "default-src 'none'",
    },
  });
}

export function errorResponse(error: ApiError): Response {
  return json({ error: { code: error.code, message: error.message, ...error.extra } }, error.status, error.headers);
}

// ---------------------------------------------------------------- CORS

const ALLOWED_ORIGINS: readonly RegExp[] = [
  /^https:\/\/metahz\.ai$/,
  /^https:\/\/metaclaw-ds8\.pages\.dev$/,
  /^https:\/\/[a-z0-9]+\.metaclaw-ds8\.pages\.dev$/,
  /^http:\/\/(?:localhost|127\.0\.0\.1):\d{1,5}$/,
];

export function allowedOrigin(origin: string | null): string | null {
  if (!origin || origin.length > 200) return null;
  return ALLOWED_ORIGINS.some((re) => re.test(origin)) ? origin : null;
}

/** Adds Vary: Origin to every API response and the allow header for an allowed origin. */
export function withCors(response: Response, origin: string | null): Response {
  const headers = new Headers(response.headers);
  headers.append('Vary', 'Origin');
  const allowed = allowedOrigin(origin);
  if (allowed) headers.set('Access-Control-Allow-Origin', allowed);
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

export function preflight(origin: string | null, methods: readonly string[]): Response {
  const allowed = allowedOrigin(origin);
  if (!allowed) {
    return errorResponse(new ApiError('forbidden', 'This origin may not call the MCWorld API.'));
  }
  return new Response(null, {
    status: 204,
    headers: {
      ...BASE_HEADERS,
      'Access-Control-Allow-Origin': allowed,
      'Access-Control-Allow-Methods': [...methods, 'OPTIONS'].join(', '),
      'Access-Control-Allow-Headers': 'Authorization, Content-Type',
      'Access-Control-Max-Age': '600',
    },
  });
}

/** The same status and headers without a body, for a HEAD request. */
export function withoutBody(response: Response): Response {
  if (response.body) response.body.cancel().catch(() => undefined);
  return new Response(null, { status: response.status, statusText: response.statusText, headers: response.headers });
}

// ---------------------------------------------------------------- static files

/**
 * Headers every page and file of the web app carries. `web/_headers` sets the same set for
 * answers served from static assets; the Worker adds any that are missing on the /chunks/
 * answers it passes through and on the 404 it builds (contract section 10).
 */
export const STATIC_HEADERS: Readonly<Record<string, string>> = {
  'X-Frame-Options': 'DENY',
  'Content-Security-Policy': "frame-ancestors 'none'",
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'strict-origin-when-cross-origin',
};

/** Chunk file names carry a content hash, so a chunk never changes under its name. */
export const IMMUTABLE_CACHE = 'public, max-age=31536000, immutable';

/** The answer for a /chunks/ path the asset store does not have. */
export function missingStaticFile(head: boolean): Response {
  return new Response(head ? null : 'Not found.\n', {
    status: 404,
    headers: { ...STATIC_HEADERS, 'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store' },
  });
}

// ---------------------------------------------------------------- bodies

/** Reads at most maxBytes of the body, decodes strict UTF-8 and parses JSON. */
export async function readJsonBody(request: Request, maxBytes: number): Promise<unknown> {
  const declared = request.headers.get('Content-Length');
  if (declared !== null) {
    if (!/^\d{1,15}$/.test(declared)) throw new ApiError('invalid', 'The request has an unreadable length.');
    if (Number(declared) > maxBytes) throw new ApiError('too_large', `The request is larger than ${maxBytes} bytes.`);
  }
  const bytes = await readCapped(request.body, maxBytes);
  let text: string;
  try {
    text = new TextDecoder('utf-8', { fatal: true, ignoreBOM: false }).decode(bytes);
  } catch {
    throw new ApiError('invalid', 'The request body is not valid UTF-8.');
  }
  if (text.trim() === '') throw new ApiError('invalid', 'The request body is empty.');
  try {
    return JSON.parse(text);
  } catch {
    throw new ApiError('invalid', 'The request body is not valid JSON.');
  }
}

async function readCapped(body: ReadableStream<Uint8Array> | null, maxBytes: number): Promise<Uint8Array> {
  if (!body) return new Uint8Array(0);
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel().catch(() => undefined);
      throw new ApiError('too_large', `The request is larger than ${maxBytes} bytes.`);
    }
    chunks.push(value);
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}
