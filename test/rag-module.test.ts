/**
 * Unit tests for RAGModule logging and metadata filters. Qdrant and the embeddings module
 * are replaced with in-memory fakes, so these run without any server or model download.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { format } from 'node:util';
import type { LoggerInterface } from 'ubc-genai-toolkit-core';
import { RAGConfig, RAGModule } from '../src';

const mocks = vi.hoisted(() => {
	const client = {
		getCollections: vi.fn(async () => ({ collections: [{ name: 'docs' }] })),
		createCollection: vi.fn(async () => true),
		upsert: vi.fn(async () => ({})),
		query: vi.fn(async () => ({ points: [{ id: 'p1', score: 0.9, payload: { content: 'chunk', course: 'C1' } }] })),
		scroll: vi.fn(async () => ({ points: [{ id: 'p1', payload: { content: 'chunk' }, vector: [0.1, 0.2] }], next_page_offset: null })),
		delete: vi.fn(async () => ({})),
		deleteCollection: vi.fn(async () => true),
	};
	return {
		client,
		clientOptions: [] as unknown[],
		embeddingsCreate: vi.fn(async (_config: any) => ({
			embed: async (input: string | string[]) => (Array.isArray(input) ? input : [input]).map(() => [0.1, 0.2]),
		})),
	};
});

vi.mock('@qdrant/js-client-rest', () => ({
	QdrantClient: class {
		constructor(options: unknown) {
			mocks.clientOptions.push(options);
			return mocks.client;
		}
	},
}));

vi.mock('ubc-genai-toolkit-embeddings', () => ({
	EmbeddingsModule: { create: mocks.embeddingsCreate },
}));

type Call = { level: keyof LoggerInterface; message: string; metadata?: any };

function recordingLogger() {
	const calls: Call[] = [];
	const logger: LoggerInterface = {
		debug: (message, metadata) => calls.push({ level: 'debug', message, metadata }),
		info: (message, metadata) => calls.push({ level: 'info', message, metadata }),
		warn: (message, metadata) => calls.push({ level: 'warn', message, metadata }),
		error: (message, metadata) => calls.push({ level: 'error', message, metadata }),
	};
	return { logger, calls };
}

function baseConfig(overrides: Partial<RAGConfig> = {}): RAGConfig {
	return {
		provider: 'qdrant',
		qdrantConfig: {
			url: 'http://qdrant.test:6333',
			apiKey: 'qdrant-key-value',
			collectionName: 'docs',
			vectorSize: 2,
			distanceMetric: 'Cosine',
		},
		embeddingsConfig: {
			providerType: 'ubc-genai-toolkit-llm',
			llmConfig: { provider: 'openai', apiKey: 'llm-key-value', endpoint: 'http://llm.test' },
		} as any,
		...overrides,
	};
}

async function exerciseAll(rag: RAGModule) {
	await rag.addDocument('Some private course text', { userId: 'student-42' });
	await rag.retrieveContext('my private question', { filter: { must: [] } });
	await rag.getDocumentsByMetadata({ course: 'C1' });
	await rag.deleteDocumentsByMetadata({ course: 'C1' });
	await rag.deleteDocumentsByIds(['p1']);
}

beforeEach(() => {
	vi.clearAllMocks();
	mocks.clientOptions.length = 0;
});

afterEach(() => {
	vi.restoreAllMocks();
});

describe('configuration logging', () => {
	it('logs the configuration with keys redacted when debug is on', async () => {
		const { logger, calls } = recordingLogger();
		const config = baseConfig({ logger, debug: true });
		await RAGModule.create(config);

		const entry = calls.find((c) => c.message === 'RAGModule configuration:');
		expect(entry?.level).toBe('debug');
		expect(entry?.metadata.qdrantConfig).toMatchObject({
			url: 'http://qdrant.test:6333',
			collectionName: 'docs',
			apiKey: '[REDACTED]',
		});
		expect(entry?.metadata.embeddingsConfig.llmConfig).toMatchObject({
			provider: 'openai',
			apiKey: '[REDACTED]',
		});
		expect(format(entry?.metadata)).not.toMatch(/qdrant-key-value|llm-key-value/);

		// The real values are still used and the caller's config is untouched.
		expect(mocks.clientOptions[0]).toEqual({ url: 'http://qdrant.test:6333', apiKey: 'qdrant-key-value' });
		expect(mocks.embeddingsCreate.mock.calls[0][0].llmConfig.apiKey).toBe('llm-key-value');
		expect(config.qdrantConfig.apiKey).toBe('qdrant-key-value');
	});

	it('keeps keys out of the default console output', async () => {
		const output: string[] = [];
		for (const method of ['debug', 'info', 'warn', 'error'] as const) {
			vi.spyOn(console, method).mockImplementation((...args: unknown[]) => {
				output.push(format(...args));
			});
		}
		await RAGModule.create(baseConfig({ debug: true }));
		const text = output.join('\n');
		expect(text).toContain('RAGModule configuration:');
		expect(text).not.toMatch(/qdrant-key-value|llm-key-value/);
	});
});

describe('debug-level logging', () => {
	it('passes no debug messages to the logger when debug is off (default)', async () => {
		const { logger, calls } = recordingLogger();
		const rag = await RAGModule.create(baseConfig({ logger }));
		await exerciseAll(rag);

		expect(calls.filter((c) => c.level === 'debug')).toEqual([]);
		expect(JSON.stringify(calls)).not.toMatch(/my private question|student-42/);
		// info/warn/error messages are unchanged.
		const infoMessages = calls.filter((c) => c.level === 'info').map((c) => c.message);
		expect(infoMessages).toContain('Initializing RAGModule...');
		expect(infoMessages).toContain('RAGModule initialized successfully.');
		expect(infoMessages.some((m) => m.startsWith('Attempting to delete documents matching filter'))).toBe(true);
	});

	it('hands the embeddings module a logger that also drops debug messages', async () => {
		const { logger, calls } = recordingLogger();
		await RAGModule.create(baseConfig({ logger }));
		const passed = mocks.embeddingsCreate.mock.calls[0][0];
		expect(passed.debug).toBe(false);
		passed.logger.debug('from embeddings');
		passed.logger.info('info from embeddings');
		expect(calls.map((c) => c.message)).not.toContain('from embeddings');
		expect(calls.map((c) => c.message)).toContain('info from embeddings');
	});

	it('does not print debug lines with the default console logger when debug is off', async () => {
		const debugSpy = vi.spyOn(console, 'debug').mockImplementation(() => {});
		vi.spyOn(console, 'info').mockImplementation(() => {});
		const rag = await RAGModule.create(baseConfig());
		await exerciseAll(rag);
		expect(debugSpy).not.toHaveBeenCalled();
	});

	it('passes debug messages through when debug is on', async () => {
		const { logger, calls } = recordingLogger();
		const rag = await RAGModule.create(baseConfig({ logger, debug: true }));
		await exerciseAll(rag);
		const debugMessages = calls.filter((c) => c.level === 'debug').map((c) => c.message);
		expect(debugMessages.some((m) => m.includes('my private question'))).toBe(true);
		expect(debugMessages).toContain('Getting documents by metadata filter:');
	});
});

describe('metadata filters', () => {
	const invalidValues: [string, unknown][] = [
		['undefined', undefined],
		['null', null],
		['an object', { $ne: 'x' }],
		['an array', ['a', 'b']],
		['a function', () => 'x'],
		['a non-integer number', 1.5],
		['a non-integer number', Number.NaN],
	];

	it.each(invalidValues)('getDocumentsByMetadata refuses %s as a value', async (label, value) => {
		const rag = await RAGModule.create(baseConfig({ logger: recordingLogger().logger }));
		await expect(rag.getDocumentsByMetadata({ courseId: value })).rejects.toThrow(
			`Metadata filter value for 'courseId' must be a string, integer or boolean, but got ${label}.`
		);
		expect(mocks.client.scroll).not.toHaveBeenCalled();
	});

	it.each(invalidValues)('deleteDocumentsByMetadata refuses %s as a value', async (_label, value) => {
		const rag = await RAGModule.create(baseConfig({ logger: recordingLogger().logger }));
		await expect(rag.deleteDocumentsByMetadata({ courseId: 'C1', userId: value })).rejects.toThrow(
			/Metadata filter value for 'userId'/
		);
		expect(mocks.client.delete).not.toHaveBeenCalled();
	});

	it('refuses a filter that is not an object', async () => {
		const rag = await RAGModule.create(baseConfig({ logger: recordingLogger().logger }));
		await expect(rag.getDocumentsByMetadata(null as any)).rejects.toThrow(/must be an object/);
		await expect(rag.getDocumentsByMetadata(['x'] as any)).rejects.toThrow(/must be an object/);
		expect(mocks.client.scroll).not.toHaveBeenCalled();
	});

	it('builds match conditions for string, integer and boolean values', async () => {
		const rag = await RAGModule.create(baseConfig({ logger: recordingLogger().logger }));
		const filter = { course: 'C1', week: 3, published: false };
		const expected = {
			must: [
				{ key: 'course', match: { value: 'C1' } },
				{ key: 'week', match: { value: 3 } },
				{ key: 'published', match: { value: false } },
			],
		};

		const docs = await rag.getDocumentsByMetadata(filter);
		expect(docs).toEqual([{ id: 'p1', content: 'chunk', metadata: { content: 'chunk' }, vector: [0.1, 0.2] }]);
		expect(mocks.client.scroll).toHaveBeenCalledWith('docs', expect.objectContaining({ filter: expected, with_vector: true }));

		await rag.deleteDocumentsByMetadata(filter);
		expect(mocks.client.delete).toHaveBeenCalledWith('docs', { filter: expected, wait: true });
	});

	it('keeps the existing empty-filter behaviour by default', async () => {
		const { logger, calls } = recordingLogger();
		const rag = await RAGModule.create(baseConfig({ logger }));

		await rag.getDocumentsByMetadata({});
		expect(mocks.client.scroll).toHaveBeenCalledWith('docs', expect.objectContaining({ filter: { must: [] } }));

		await rag.deleteDocumentsByMetadata({});
		expect(mocks.client.delete).not.toHaveBeenCalled();
		expect(calls).toContainEqual({ level: 'warn', message: 'No filter provided for deletion by metadata.', metadata: undefined });
	});

	it('refuses empty filters when strictFilters is enabled', async () => {
		const rag = await RAGModule.create(baseConfig({ logger: recordingLogger().logger, strictFilters: true }));

		await expect(rag.getDocumentsByMetadata({})).rejects.toThrow(
			'getDocumentsByMetadata requires at least one filter field when strictFilters is enabled.'
		);
		await expect(rag.deleteDocumentsByMetadata({})).rejects.toThrow(
			'deleteDocumentsByMetadata requires at least one filter field when strictFilters is enabled.'
		);
		await expect(rag.getDocumentsByMetadata(undefined as any)).rejects.toThrow(/requires at least one filter field/);
		expect(mocks.client.scroll).not.toHaveBeenCalled();
		expect(mocks.client.delete).not.toHaveBeenCalled();

		await expect(rag.getDocumentsByMetadata({ course: 'C1' })).resolves.toHaveLength(1);
	});
});
