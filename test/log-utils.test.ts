import { describe, expect, it, vi } from 'vitest';
import { gateDebugLogs, redactSecrets } from '../src/log-utils';

describe('redactSecrets', () => {
	it('redacts secret-looking keys at any depth without changing the input', () => {
		const input: Record<string, any> = {
			url: 'u',
			apiKey: 'a',
			nested: { api_key: 'b', Authorization: 'c', list: [{ token: 'd', name: 'n' }] },
			password: undefined,
		};
		input.self = input;
		const out = redactSecrets(input);
		expect(out.url).toBe('u');
		expect(out.apiKey).toBe('[REDACTED]');
		expect(out.nested.api_key).toBe('[REDACTED]');
		expect(out.nested.Authorization).toBe('[REDACTED]');
		expect(out.nested.list).toEqual([{ token: '[REDACTED]', name: 'n' }]);
		expect(out.password).toBeUndefined();
		expect(out.self).toBe(out);
		expect(input.apiKey).toBe('a');
	});

	it('keeps functions and class instances usable for display', () => {
		class Holder {
			constructor(public secret: string, public label: string) {}
		}
		const fn = (s: string) => [s];
		const out = redactSecrets({ chunker: fn, holder: new Holder('s', 'l') });
		expect(out.chunker).toBe(fn);
		expect(out.holder).toBeInstanceOf(Holder);
		expect(out.holder).toMatchObject({ secret: '[REDACTED]', label: 'l' });
	});
});

describe('gateDebugLogs', () => {
	it('drops debug calls only when debug is off', () => {
		const logger = { debug: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn() };
		const gated = gateDebugLogs(logger, false);
		gated.debug('d', { a: 1 });
		gated.info('i');
		gated.warn('w', { b: 2 });
		gated.error('e');
		expect(logger.debug).not.toHaveBeenCalled();
		expect(logger.info).toHaveBeenCalledWith('i');
		expect(logger.warn).toHaveBeenCalledWith('w', { b: 2 });
		expect(logger.error).toHaveBeenCalledWith('e');
		expect(gateDebugLogs(logger, true)).toBe(logger);
	});
});
