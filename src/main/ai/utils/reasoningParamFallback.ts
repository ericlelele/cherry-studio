import { loggerService } from '@logger'

const logger = loggerService.withContext('aiCore.utils.reasoningParamFallback')

/**
 * Graceful fallback for OpenAI-compatible endpoints that reject reasoning
 * parameters (#24593).
 *
 * Cherry Studio sends `reasoning_effort` (chat-completions format) or
 * `reasoning` (responses format) whenever the resolved reasoning invocation
 * calls for it, but some custom OpenAI-compatible gateways do not implement
 * those fields and answer the whole turn with `400 Invalid reasoning_effort`.
 * When that happens the request body is known, the rejection names the
 * parameter, and the turn has already failed — so the wrapper retries the
 * same request exactly once with the reasoning fields removed and lets the
 * endpoint answer without them.
 *
 * Safety properties:
 *   - Only fires on HTTP 400 classified as blaming a reasoning parameter AND
 *     a request body that actually carries one; every other response is
 *     returned untouched, preserving the original error text for the
 *     diagnosis layer.
 *   - Retries at most once: if the stripped request is rejected too, that
 *     second response is returned as-is.
 *   - Non-400 responses return before the request body is parsed, so the
 *     success path pays no parse/serialize cost.
 *   - Non-JSON or non-string bodies (model listing GETs, multipart uploads)
 *     are never inspected or rewritten.
 *   - The fallback warning never logs the request URL: custom gateways can
 *     carry tenant tokens in the path or query, and string metadata persists.
 */

/** Request-body fields stripped on fallback: chat format and responses format. */
const REASONING_BODY_KEYS = ['reasoning_effort', 'reasoning'] as const

/** Structured error fields naming the rejected parameter (OpenAI-style envelopes). */
const STRUCTURED_PARAM_PATTERN = /^reasoning(?:_effort)?(?:\.[A-Za-z_]\w*|\[\d+\])*$/

/** Keep model-subject diagnostics intact even when a model's name equals a field. */
const MODEL_SUBJECT_PATTERN =
  /\bmodel(?:\s+(?:with\s+)?(?:id|name)\s*[:=]?|\s*=?)\s*["'`]?reasoning(?:_effort)?["'`]?(?=\s|[.,:;]|$)/i

/** Message-only rejection must identify the complete field or its effort value. */
const MESSAGE_REJECTION_PATTERN =
  /(?:unrecognized|unknown|invalid|unsupported|unexpected|not supported|not permitted)\s+(?:(?:request\s+)?(?:argument|parameter|field)(?:\s+(?:supplied|named))?\s*:?\s*)?["'`]?reasoning(?:_effort|\.effort)?["'`]?(?!\s+model\b)(?=\s|[.,:;]|$)|(?:^|[\s"'`])reasoning(?:_effort|\.effort)?["'`]?\s+(?:(?:(?:request\s+)?parameter|field)\s+|value\s+["'`][^"'`\r\n]+["'`]\s+)?(?:is\s+)?(?:unrecognized|unknown|invalid|unsupported|unexpected|not supported|not permitted)\b|(?:^|[\s"'`])reasoning(?:_effort|\.effort)?["'`]?\s+does not support\s+(?:["'`][^"'`\r\n]+["'`]|null\b)/i

const QUOTE_PAIRS = new Map([
  ['"', '"'],
  ["'", "'"],
  ['`', '`'],
  ['“', '”'],
  ['‘', '’']
])

const MAX_ENVELOPE_DEPTH = 6

// Cache nested pairs so unmatched outer quotes never force a rescan of the remaining text.
function findQuoteEnd(text: string, openIndex: number, ends: Map<number, number>): number {
  const open = text[openIndex]
  const close = QUOTE_PAIRS.get(open)
  if (!close) return -1
  const single = open === "'" || open === '‘'
  if (single && openIndex > 0 && /\w/.test(text[openIndex - 1])) return -1

  if (!ends.has(openIndex)) {
    const stack = [openIndex]
    for (let j = openIndex + 1; j < text.length; j++) {
      if (text[j] === '\\' && j + 1 < text.length) {
        j++
        continue
      }
      if (text[j] === close) {
        if (single && /\w/.test(text[j - 1]) && /\w/.test(text[j + 1] ?? '')) continue
        ends.set(stack.pop()!, j)
        if (!stack.length) break
      } else if (text[j] === open && !(single && /\w/.test(text[j - 1]))) {
        stack.push(j)
      }
    }
    for (const unmatched of stack) ends.set(unmatched, -1)
  }

  return ends.get(openIndex)!
}

function maskQuotedMultiWordSpans(message: string): string {
  const ends = new Map<number, number>()
  let result = ''
  let start = 0
  for (let i = 0; i < message.length; i++) {
    const open = message[i]
    if (open === '\\' && i + 1 < message.length) {
      i++
      continue
    }
    const end = findQuoteEnd(message, i, ends)
    if (end === -1) continue
    if (/\s/.test(message.slice(i + 1, end))) {
      result += message.slice(start, i + 1) + '_'
      start = end
    }
    i = end
  }
  return result + message.slice(start)
}

function isReasoningMessage(message: string): boolean {
  const sanitizedMessage = maskQuotedMultiWordSpans(message)
  const matchingMessage = sanitizedMessage.replace(
    /“(reasoning(?:_effort|\.effort)?)”(?=\s+(?:(?:request\s+)?parameter|field)\s+)/gi,
    '"$1"'
  )
  const rejection = MESSAGE_REJECTION_PATTERN.exec(matchingMessage)
  if (!rejection) return false
  // An explicit parameter subject can follow a model-ID context prefix.
  const explicitParameterRejection =
    /(?:unrecognized|unknown|invalid|unsupported|unexpected|not supported|not permitted)\s+(?:request\s+)?(?:argument|parameter|field)(?:\s+(?:supplied|named))?\s*:?\s*["'`]?reasoning(?:_effort|\.effort)?["'`]?(?!\s+model\b)(?=\s|[.,:;]|$)/i
  if (explicitParameterRejection.test(matchingMessage)) return true
  const modelSubject = MODEL_SUBJECT_PATTERN.exec(matchingMessage)
  return !modelSubject || rejection.index < modelSubject.index
}

function prefixBlamesNonReasoning(prefix: string): boolean {
  if (MODEL_SUBJECT_PATTERN.test(prefix)) return true
  const generic =
    /^(?:request|error|response|payload|body|json|api|provider|upstream|gateway|proxy|http|status|input|call)$/i
  const rejection =
    /\b(?:invalid|unsupported|unknown|unexpected|unrecognized)\s+(?:value\s+for\s+|(?:request\s+)?(?:parameter|argument|field)(?:\s+(?:supplied|named))?\s*:?\s*)?["'`“‘]?([\w.[\]]+)|(?<![\w.[\]])([\w.[\]]+)["'`”’]?\s+(?:(?:(?:field|parameter|argument)\s+(?:is\s+)?|is\s+)(?:invalid|unsupported|not supported|not permitted)\b|(?:not supported|not permitted)\b|(?:invalid|unsupported)(?=\s*[:;,.-]|$))/gi
  for (const match of prefix.matchAll(rejection)) {
    const param = match[1] ?? match[2]
    if (!generic.test(param) && !STRUCTURED_PARAM_PATTERN.test(param)) return true
  }
  return false
}

function findJsonContainerEnd(text: string, start: number, limit: number): number {
  let depth = 0
  let quoted = false
  for (let i = start; i < limit; i++) {
    const char = text[i]
    if (quoted && char === '\\') i++
    else if (char === '"') quoted = !quoted
    else if (!quoted && (char === '{' || char === '[')) depth++
    else if (!quoted && (char === '}' || char === ']') && --depth === 0) return i
  }
  return -1
}

function isErrorObject(value: unknown): boolean {
  return (
    !!value &&
    typeof value === 'object' &&
    ['error', 'errors', 'detail', 'param', 'parameter', 'message', 'msg'].some((key) => Object.hasOwn(value, key))
  )
}

function extractEmbeddedJsonEnvelopes(text: string): unknown[] {
  const envelopes: unknown[] = []
  const ends = new Map<number, number>()
  const candidate = /\{\s*"|\[\s*\{/y
  let budget = Math.max(text.length * 2, 1024)
  let attempts = 0
  let prefix = ''
  let segStart = 0
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '\\') {
      i++
      continue
    }
    const quoteEnd = findQuoteEnd(text, i, ends)
    if (quoteEnd !== -1) {
      i = quoteEnd
      continue
    }
    candidate.lastIndex = i
    if (!candidate.test(text)) continue

    // An incomplete scan could miss a second, unrelated rejection.
    if (++attempts > 8) return []
    const limit = Math.min(text.length, i + budget)
    const end = findJsonContainerEnd(text, i, limit)
    budget -= (end === -1 ? limit : end + 1) - i
    if (end === -1) {
      if (budget <= 0) return []
      continue
    }
    let value: unknown
    try {
      value = JSON.parse(text.slice(i, end + 1))
    } catch {
      continue
    }
    prefix += text.slice(segStart, i)
    segStart = end + 1
    if (Array.isArray(value) ? value.length > 0 && value.every(isErrorObject) : isErrorObject(value)) {
      if (prefixBlamesNonReasoning(prefix)) return []
      envelopes.push(value)
    }
    i = end
  }
  return envelopes
}

function isReasoningText(text: string, depth: number): boolean {
  if (isReasoningMessage(text)) return true
  if (depth >= MAX_ENVELOPE_DEPTH || (!text.includes('{') && !text.includes('['))) return false
  const envelopes = extractEmbeddedJsonEnvelopes(text)
  return envelopes.length > 0 && envelopes.every((env) => isReasoningEnvelope(env, depth + 1))
}

function nonEmptyString(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

/**
 * Classifies a 400 body as rejecting a reasoning parameter. Structured
 * envelopes win: when the provider names the rejected parameter (`error.param`
 * / `error.parameter`), only a path rooted at a reasoning field qualifies, so a
 * 400 blaming `model` is preserved even when the model id itself contains the
 * word. Message-only envelopes qualify when rejection wording directly identifies
 * the complete field as its subject.
 */
function isReasoningRejection(errorText: string): boolean {
  let envelope: unknown
  try {
    envelope = JSON.parse(errorText)
  } catch {
    return isReasoningText(errorText, 0)
  }
  return isReasoningEnvelope(envelope)
}

function isReasoningEnvelope(value: unknown, depth = 0): boolean {
  if (depth > MAX_ENVELOPE_DEPTH) return false
  if (typeof value === 'string') return isReasoningText(value, depth)
  if (Array.isArray(value)) {
    // A mixed validation failure would still fail after stripping reasoning fields.
    return value.length > 0 && value.every((entry) => isReasoningEnvelope(entry, depth + 1))
  }
  if (!value || typeof value !== 'object') return false

  const obj = value as Record<string, unknown>
  const error = obj.error
  if (Array.isArray(error) ? error.length > 0 : (error && typeof error === 'object') || nonEmptyString(error)) {
    return isReasoningEnvelope(error, depth + 1)
  }

  const param = nonEmptyString(obj.param) ?? nonEmptyString(obj.parameter)
  if (param !== undefined) return STRUCTURED_PARAM_PATTERN.test(param)

  // A validation location can rule out reasoning, but the diagnostic must still name the rejection.
  if (Array.isArray(obj.loc)) {
    const [source] = obj.loc
    if (['query', 'path', 'header', 'cookie'].includes(source)) return false
    const segments = source === 'body' ? obj.loc.slice(1) : obj.loc
    let locParam = ''
    for (const segment of segments) {
      if (typeof segment === 'number') locParam += `[${segment}]`
      else if (typeof segment === 'string' && segment) locParam += locParam ? `.${segment}` : segment
      else return false
    }
    if (locParam && !STRUCTURED_PARAM_PATTERN.test(locParam)) return false
  }

  // Only inspect diagnostic fields. Values such as FastAPI's input can echo arbitrary request text.
  const message = nonEmptyString(obj.message) ?? nonEmptyString(obj.detail) ?? nonEmptyString(obj.msg)
  if (message !== undefined) return isReasoningText(message, depth)
  if (Array.isArray(obj.detail)) return isReasoningEnvelope(obj.detail, depth + 1)
  if (Array.isArray(obj.errors)) return isReasoningEnvelope(obj.errors, depth + 1)
  return false
}

/**
 * Reads the JSON request body and reports whether it carries a reasoning
 * field, returning the stripped serialization and the removed keys when it
 * does. Returns null when the body is absent, not a string, not JSON, or has
 * no reasoning field.
 * The stripped body also drops `reasoning.encrypted_content` from `include`.
 */
function stripReasoningFields(body: BodyInit | null | undefined): { body: string; stripped: string[] } | null {
  if (typeof body !== 'string') return null

  let parsed: unknown
  try {
    parsed = JSON.parse(body)
  } catch {
    return null
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null

  const record = parsed as Record<string, unknown>
  const present = REASONING_BODY_KEYS.filter((key) => key in record)
  if (present.length === 0) return null

  for (const key of present) delete record[key]
  if (Array.isArray(record.include)) {
    const remaining = record.include.filter((entry) => entry !== 'reasoning.encrypted_content')
    if (remaining.length !== record.include.length) {
      if (remaining.length > 0) record.include = remaining
      else delete record.include
    }
  }
  return { body: JSON.stringify(record), stripped: present }
}

/**
 * Wraps a provider fetch with the one-shot reasoning-parameter fallback. The
 * wrapped fetch is otherwise identical: same input, same init, same response
 * object for every request that does not hit the fallback path.
 */
export function withReasoningParamFallback(baseFetch: FetchLike): FetchLike {
  return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const response = await baseFetch(input, init)
    if (response.status !== 400) return response

    const stripped = stripReasoningFields(init?.body)
    if (stripped === null) return response

    // Inspect a clone so an unrelated 400 keeps its body for the caller.
    let errorText: string
    try {
      errorText = await response.clone().text()
    } catch {
      return response
    }
    if (!isReasoningRejection(errorText)) return response

    logger.warn('Endpoint rejected reasoning parameters; retrying once without them', {
      status: response.status,
      strippedKeys: stripped.stripped
    })
    return baseFetch(input, { ...init, body: stripped.body })
  }
}

type FetchLike = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
