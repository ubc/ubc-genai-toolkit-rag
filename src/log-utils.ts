import { LoggerInterface } from 'ubc-genai-toolkit-core';

/**
 * Logging helpers used internally by this package.
 *
 * `redactSecrets` mirrors `redact()` in newer versions of
 * ubc-genai-toolkit-core (same key list); it is kept here so that this package
 * works with ubc-genai-toolkit-core 0.1.0.
 */

export const REDACTED = '[REDACTED]';

/** Keys (lower-cased, without `-`/`_`) whose values are always hidden. */
const EXACT_KEYS = new Set(['key', 'auth', 'pwd', 'passphrase', 'credential', 'credentials', 'setcookie']);

/** Key suffixes (lower-cased, without `-`/`_`) whose values are hidden, e.g. `openaiApiKey`, `accessToken`. */
const KEY_SUFFIXES = ['apikey', 'token', 'password', 'passwd', 'secret', 'authorization', 'cookie', 'privatekey'];

const MAX_DEPTH = 32;

export function isSecretKey(key: string): boolean {
	const normalized = key.toLowerCase().replace(/[-_]/g, '');
	return EXACT_KEYS.has(normalized) || KEY_SUFFIXES.some((suffix) => normalized.endsWith(suffix));
}

/**
 * Returns a copy of `value` with the values of secret-looking keys replaced by
 * `'[REDACTED]'`. Walks nested objects, arrays, Maps and Sets, handles
 * circular references, and never modifies the input. `undefined`/`null`
 * values are kept so that a missing setting stays visible.
 */
export function redactSecrets<T>(value: T): T {
	return redactValue(value, new WeakMap(), 0) as T;
}

function redactValue(value: unknown, seen: WeakMap<object, unknown>, depth: number): unknown {
	if (value === null || typeof value !== 'object') {
		return value;
	}
	if (seen.has(value)) {
		return seen.get(value);
	}
	if (value instanceof Date || value instanceof RegExp || value instanceof Promise || ArrayBuffer.isView(value)) {
		return value;
	}
	if (depth >= MAX_DEPTH) {
		return '[Truncated]';
	}

	const next = (v: unknown) => redactValue(v, seen, depth + 1);
	const forKey = (key: unknown, v: unknown) =>
		typeof key === 'string' && v !== undefined && v !== null && isSecretKey(key) ? REDACTED : next(v);

	if (Array.isArray(value)) {
		const out: unknown[] = [];
		seen.set(value, out);
		value.forEach((item, i) => {
			out[i] = next(item);
		});
		return out;
	}
	if (value instanceof Map) {
		const out = new Map();
		seen.set(value, out);
		value.forEach((v, k) => out.set(k, forKey(k, v)));
		return out;
	}
	if (value instanceof Set) {
		const out = new Set();
		seen.set(value, out);
		value.forEach((v) => out.add(next(v)));
		return out;
	}

	// Plain objects and class instances: copy own data properties onto an
	// object with the same prototype so the logged shape and type name match.
	const out = Object.create(Object.getPrototypeOf(value));
	seen.set(value, out);
	for (const key of Reflect.ownKeys(value)) {
		const descriptor = Object.getOwnPropertyDescriptor(value, key);
		if (!descriptor) continue;
		if ('value' in descriptor) {
			descriptor.value = forKey(key, descriptor.value);
		} else if (key === 'stack' && value instanceof Error) {
			descriptor.value = value.stack;
			delete descriptor.get;
			delete descriptor.set;
			descriptor.writable = true;
		} else if (typeof key === 'string' && isSecretKey(key)) {
			Object.defineProperty(out, key, { value: REDACTED, enumerable: descriptor.enumerable, configurable: true });
			continue;
		}
		descriptor.configurable = true;
		Object.defineProperty(out, key, descriptor);
	}
	return out;
}

/**
 * Returns a logger that forwards info/warn/error to `logger` and only forwards
 * debug messages when `debug` is true.
 */
export function gateDebugLogs(logger: LoggerInterface, debug: boolean): LoggerInterface {
	if (debug) {
		return logger;
	}
	return {
		debug: () => {},
		info: (...args: Parameters<LoggerInterface['info']>) => logger.info(...args),
		warn: (...args: Parameters<LoggerInterface['warn']>) => logger.warn(...args),
		error: (...args: Parameters<LoggerInterface['error']>) => logger.error(...args),
	};
}
