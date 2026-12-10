/**
 * End-to-end tests for RAGModule against a real Qdrant server, using local fastembed embeddings.
 *
 * They are skipped unless RAG_TEST_QDRANT_URL is set, for example:
 *
 *   docker run -d --name rag-test-qdrant -p 127.0.0.1:16333:6333 qdrant/qdrant
 *   RAG_TEST_QDRANT_URL=http://127.0.0.1:16333 npm test
 *
 * The first run downloads the BGE-small model from Hugging Face into test/.model-cache (git-ignored).
 * Each test run uses its own collection and deletes it afterwards.
 */
import path from 'path';
import { randomUUID } from 'crypto';
import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { NoopLogger } from 'ubc-genai-toolkit-core';
import { RAGModule } from '../src';

const QDRANT_URL = process.env.RAG_TEST_QDRANT_URL;
const TIMEOUT = 300_000;

const DOCS = {
	canvas:
		'Students submit their assignments through Canvas. Late submissions lose ten percent per day.\n\n' +
		'Canvas sends a confirmation email after each successful submission.',
	library:
		'The Irving K. Barber Learning Centre is open until midnight during exam season.\n\n' +
		'Group study rooms in the library can be booked online up to one week in advance.',
	cafeteria: 'The cafeteria serves vegetarian chili on Mondays and fish tacos on Fridays.',
};

describe.skipIf(!QDRANT_URL)('RAGModule with Qdrant and fastembed', () => {
	let rag: RAGModule;
	const collectionName = `rag-test-${randomUUID()}`;

	beforeAll(async () => {
		rag = await RAGModule.create({
			provider: 'qdrant',
			logger: new NoopLogger(),
			qdrantConfig: {
				url: QDRANT_URL!,
				collectionName,
				vectorSize: 384,
				distanceMetric: 'Cosine',
			},
			embeddingsConfig: {
				providerType: 'fastembed',
				fastembedConfig: { cacheDir: path.join(__dirname, '.model-cache'), showDownloadProgress: false },
			},
			chunkingConfig: { strategy: 'recursiveCharacter', defaultOptions: { chunkSize: 200, chunkOverlap: 0 } },
		});
		await rag.addDocument(DOCS.canvas, { source: 'canvas', course: 'CPSC 110' });
		await rag.addDocument(DOCS.library, { source: 'library', course: 'CPSC 110' });
		await rag.addDocument(DOCS.cafeteria, { source: 'cafeteria', course: 'MATH 100' });
	}, TIMEOUT);

	afterAll(async () => {
		await rag?.deleteStorage();
	});

	it('retrieves the most relevant chunk first, with its metadata', async () => {
		const results = await rag.retrieveContext('How do I hand in my homework?', { limit: 3 });
		expect(results.length).toBeGreaterThan(0);
		expect(results[0].metadata?.source).toBe('canvas');
		expect(results[0].content).toMatch(/Canvas/);
		expect(results[0].score).toBeGreaterThan(0);
		// Results are ordered by descending score.
		for (let i = 1; i < results.length; i++) {
			expect(results[i - 1].score).toBeGreaterThanOrEqual(results[i].score);
		}
	});

	it('respects the limit option', async () => {
		const results = await rag.retrieveContext('university services', { limit: 2 });
		expect(results).toHaveLength(2);
	});

	it('applies a Qdrant filter to retrieval', async () => {
		const results = await rag.retrieveContext('How do I hand in my homework?', {
			limit: 5,
			filter: { must: [{ key: 'course', match: { value: 'MATH 100' } }] },
		});
		expect(results.length).toBeGreaterThan(0);
		expect(results.every((r) => r.metadata?.course === 'MATH 100')).toBe(true);
	});

	it('returns every chunk for an empty metadata filter and refuses unsupported values', async () => {
		const all = await rag.getDocumentsByMetadata({});
		const sources = new Set(all.map((d) => d.metadata?.source));
		expect(sources).toEqual(new Set(['canvas', 'library', 'cafeteria']));
		await expect(rag.getDocumentsByMetadata({ course: undefined })).rejects.toThrow(/Metadata filter value for 'course'/);
		await expect(rag.deleteDocumentsByMetadata({ course: { any: ['CPSC 110'] } })).rejects.toThrow(
			/Metadata filter value for 'course'/
		);
		expect(await rag.getDocumentsByMetadata({})).toHaveLength(all.length);
	});

	it('finds and deletes documents by metadata', async () => {
		const before = await rag.getDocumentsByMetadata({ source: 'library' });
		expect(before.length).toBeGreaterThan(0);

		await rag.deleteDocumentsByMetadata({ source: 'library' });

		const after = await rag.getDocumentsByMetadata({ source: 'library' });
		expect(after).toHaveLength(0);
		const results = await rag.retrieveContext('When is the library open?', { limit: 5 });
		expect(results.some((r) => r.metadata?.source === 'library')).toBe(false);
	});
});
