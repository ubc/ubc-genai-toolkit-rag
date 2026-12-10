import { QdrantClient } from '@qdrant/js-client-rest';
import type { Schemas as QdrantSchemas } from '@qdrant/js-client-rest';
import { EmbeddingsModule } from 'ubc-genai-toolkit-embeddings';
import { LoggerInterface } from 'ubc-genai-toolkit-core';
import { ChunkingModule, Chunk } from 'ubc-genai-toolkit-chunking';
import {
	RAGProviderInterface,
	QdrantConfig,
	RetrievedChunk,
	RetrievalOptions,
} from '../types';
import { randomUUID } from 'crypto';
import { gateDebugLogs } from '../log-utils';

const BATCH_SIZE = 50;

function describeValue(value: unknown): string {
	if (value === null) return 'null';
	if (Array.isArray(value)) return 'an array';
	if (typeof value === 'number') return 'a non-integer number';
	if (value === undefined) return 'undefined';
	return typeof value === 'object' ? 'an object' : `a ${typeof value}`;
}

/**
 * Converts a simple `{ field: value }` metadata filter into Qdrant `match`
 * conditions (all must match). Qdrant's `match` accepts keyword, integer and
 * boolean values, so anything else is refused here with a clear message.
 */
export function toMatchConditions(filter: Record<string, any>): QdrantSchemas['FieldCondition'][] {
	if (filter === null || typeof filter !== 'object' || Array.isArray(filter)) {
		throw new Error('Metadata filter must be an object mapping field names to values.');
	}
	return Object.entries(filter).map(([key, value]) => {
		const valid =
			typeof value === 'string' ||
			typeof value === 'boolean' ||
			(typeof value === 'number' && Number.isInteger(value));
		if (!valid) {
			throw new Error(
				`Metadata filter value for '${key}' must be a string, integer or boolean, but got ${describeValue(value)}.`
			);
		}
		return { key, match: { value } };
	});
}

export class QdrantProvider implements RAGProviderInterface {
	private client: QdrantClient;
	private config: QdrantConfig;
	private embeddings: EmbeddingsModule;
	private logger: LoggerInterface;
	private chunkingModule?: ChunkingModule;
	private customChunker?: (content: string) => string[];
	private isDebug: boolean;

	constructor(
		config: QdrantConfig,
		embeddingsModule: EmbeddingsModule,
		logger: LoggerInterface,
		debug = false,
		chunkingModule?: ChunkingModule,
		customChunker?: (content: string) => string[]
	) {
		this.config = config;
		this.embeddings = embeddingsModule;
		this.logger = gateDebugLogs(logger, debug);
		this.isDebug = debug;
		this.chunkingModule = chunkingModule;
		this.customChunker = customChunker;

		// Initialize Qdrant client
		this.client = new QdrantClient({
			url: this.config.url,
			apiKey: this.config.apiKey,
		});

		if (this.isDebug) {
			this.logger.debug('QdrantProvider configured:', { url: this.config.url, collectionName: this.config.collectionName });
		}
	}

	async initialize(): Promise<void> {
		try {
			this.logger.info(`Checking for Qdrant collection '${this.config.collectionName}'...`);
			const collections = await this.client.getCollections();
			const collectionExists = collections.collections.some(
				(col) => col.name === this.config.collectionName
			);

			if (!collectionExists) {
				this.logger.warn(
					`Collection '${this.config.collectionName}' not found. Attempting to create...`
				);
				await this.client.createCollection(this.config.collectionName, {
					vectors: {
						size: this.config.vectorSize,
						distance: this.config.distanceMetric,
					},
				});
				this.logger.info(`Collection '${this.config.collectionName}' created successfully.`);
			} else {
				this.logger.info(`Collection '${this.config.collectionName}' exists.`);
				// Optionally, we could verify if the existing collection's config matches
			}
		} catch (error) {
			this.logger.error('Error during Qdrant initialization:', { error });
			throw new Error(`Qdrant initialization failed: ${error instanceof Error ? error.message : String(error)}`);
		}
	}

	/**
	 * A default, simple chunker to be used as a fallback.
	 */
	private defaultSimpleChunker(text: string, chunkSize = 300, overlap = 50): string[] {
		const chunks: string[] = [];
		if (text.length <= chunkSize) {
			return [text];
		}

		let i = 0;
		while (i < text.length) {
			const end = Math.min(i + chunkSize, text.length);
			chunks.push(text.substring(i, end));
			i += chunkSize - overlap;
			if (end === text.length) break; // Exit if we reached the end
		}
		return chunks;
	}

	async addDocument(content: string, metadata: Record<string, any> = {}): Promise<string[]> {
		this.logger.debug(`Adding document with metadata:`, metadata);

		let chunks: (Chunk | string)[] = [];
		let isChunkModuleUsed = false;

		// 1. Chunk the document using the provided strategy
		if (this.chunkingModule) {
			this.logger.debug('Using ChunkingModule to split document.');
			isChunkModuleUsed = true;
			const doc = {
				content: content,
				metadata: {
					sourceId: metadata.sourceId || randomUUID(), // Use provided sourceId or generate a new one
					...metadata,
				},
			};
			const response = await this.chunkingModule.chunkDocuments([doc]);
			chunks = response.chunks;
		} else if (this.customChunker) {
			this.logger.debug('Using custom chunker function to split document.');
			chunks = this.customChunker(content);
		} else {
			this.logger.debug('Using default simple chunker to split document.');
			chunks = this.defaultSimpleChunker(content);
		}

		this.logger.debug(`Document split into ${chunks.length} chunks.`);
		if (chunks.length === 0) {
			this.logger.warn('Document content resulted in zero chunks. Nothing to add.');
			return [];
		}

		const chunkContents = isChunkModuleUsed
			? (chunks as Chunk[]).map((c) => c.text)
			: (chunks as string[]);

		// 2. Get embeddings for all chunks in one batch
		this.logger.debug(`Generating embeddings for ${chunkContents.length} chunks...`);
		const embeddings = await this.embeddings.embed(chunkContents);
		this.logger.info(`Successfully generated embeddings for ${embeddings.length}/${chunkContents.length} chunks.`);

		// 3. Create points, filtering out any that failed to embed
		const points: QdrantSchemas['PointStruct'][] = [];
		const addedChunkIds: string[] = [];
		for (let i = 0; i < chunkContents.length; i++) {
			const embedding = embeddings[i];
			if (!embedding) {
				this.logger.warn(`Skipping chunk ${i} as it failed to produce an embedding.`);
				continue;
			}
			const chunkId = randomUUID();
			addedChunkIds.push(chunkId);

			let payload: Record<string, any>;

			if (isChunkModuleUsed) {
				const chunk = chunks[i] as Chunk;
				payload = {
					content: chunk.text,
					...metadata, // Include original top-level metadata
					chunkMetadata: chunk.metadata, // Nest chunk-specific metadata
				};
			} else {
				payload = {
					...metadata,
					content: chunkContents[i],
					chunkIndex: i,
				};
			}

			points.push({
				id: chunkId,
				vector: embedding,
				payload: payload,
			});
		}

		if (points.length === 0) {
			this.logger.warn('All chunks failed to produce embeddings. Nothing to upsert.');
			return [];
		}

		// 4. Upsert points to Qdrant
		try {
			this.logger.debug(`Upserting ${points.length} points to collection '${this.config.collectionName}'...`);
			for (let i = 0; i < points.length; i += BATCH_SIZE) {
				await this.client.upsert(this.config.collectionName, {
					wait: true,
					points: points.slice(i, i + BATCH_SIZE),
				});
			}
			this.logger.info(`Successfully upserted ${points.length} points.`);
			return addedChunkIds;
		} catch (error) {
			this.logger.error('Error upserting points to Qdrant:', { error: JSON.stringify(error, null, 2) });
			throw new Error(`Qdrant upsert failed: ${error instanceof Error ? error.message : String(error)}`);
		}
	}

	async retrieveContext(queryText: string, options: RetrievalOptions = {}): Promise<RetrievedChunk[]> {
		this.logger.debug(`Retrieving context for query: "${queryText.substring(0, 50)}..." with options:`, options);
		// 1. Get query embedding
		const [queryVector] = await this.embeddings.embed(queryText);
		if (!queryVector) {
			throw new Error('Failed to generate embedding for the query text.');
		}

		// 2. Search Qdrant
		try {
			// `query` replaces `search`, which @qdrant/js-client-rest removed in 1.19 (needs Qdrant server >= 1.10).
			const { points: searchResult } = await this.client.query(this.config.collectionName, {
				query: queryVector,
				limit: options.limit ?? 5, // Use provided limit or default
				score_threshold: options.scoreThreshold, // Use provided threshold if any
				filter: options.filter, // Allow Qdrant filters to be provided
				with_payload: true, // Crucial to get the content back
				with_vector: false, // Usually don't need the vector itself back
			});

			this.logger.debug(`Qdrant search returned ${searchResult.length} results.`);

			// 3. Map results to RetrievedChunk format
			const retrievedChunks: RetrievedChunk[] = searchResult.map((point) => {
				const payload = point.payload as Record<string, any> | undefined;
				const content = payload?.content as string ?? ''; // Extract content
				// Prepare metadata, excluding the content field itself
				const metadata = { ...payload };
				delete metadata.content;

				return {
					content: content,
					score: point.score,
					metadata: Object.keys(metadata).length > 0 ? metadata : undefined,
				};
			});

			return retrievedChunks;
		} catch (error) {
			this.logger.error('Error searching Qdrant:', { error });
			throw new Error(`Qdrant search failed: ${error instanceof Error ? error.message : String(error)}`);
		}
	}

	async getDocumentsByMetadata(filter: Record<string, any>): Promise<any[]> {
		this.logger.debug('Getting all documents by metadata filter:', { filter });
		const conditions = toMatchConditions(filter);

		const allPoints: QdrantSchemas['Record'][] = [];
		let nextPageOffset: QdrantSchemas['ScrollRequest']['offset'] | null | undefined = undefined;

		try {
			do {
				const response = await this.client.scroll(this.config.collectionName, {
					filter: { must: conditions },
					limit: 250, // Sensible page size
					offset: nextPageOffset,
					with_payload: true,
					with_vector: true,
				});

				if (response.points.length > 0) {
					allPoints.push(...response.points);
				}
				nextPageOffset = response.next_page_offset;

			} while (nextPageOffset);

			this.logger.debug(`Retrieved a total of ${allPoints.length} points for the filter.`);

			return allPoints.map((point) => ({
				id: point.id,
				content: point.payload?.content,
				metadata: point.payload,
				vector: point.vector,
			}));

		} catch (error) {
			this.logger.error('Error scrolling through Qdrant points:', { error });
			throw new Error(`Qdrant scroll failed: ${error instanceof Error ? error.message : String(error)}`);
		}
	}

	async deleteDocumentsByIds(ids: string[]): Promise<void> {
		if (!ids || ids.length === 0) {
			this.logger.warn('No IDs provided for deletion.');
			return;
		}
		this.logger.info(`Attempting to delete ${ids.length} documents by ID from collection '${this.config.collectionName}'.`);
		try {
			await this.client.delete(this.config.collectionName, {
				points: ids,
				wait: true, // Wait for operation to complete
			});
			this.logger.info(`Successfully deleted ${ids.length} documents by ID.`);
		} catch (error) {
			this.logger.error(`Error deleting documents by ID from Qdrant collection '${this.config.collectionName}':`, { error });
			throw new Error(`Qdrant deletion by ID failed: ${error instanceof Error ? error.message : String(error)}`);
		}
	}

	async deleteDocumentsByMetadata(filter: Record<string, any>): Promise<void> {
		if (!filter || Object.keys(filter).length === 0) {
			this.logger.warn('No filter provided for deletion by metadata.');
			return;
		}
		// Convert simple key-value filter to Qdrant filter structure
		// This assumes a logical AND ('must') for all conditions
		const conditions = toMatchConditions(filter);
		this.logger.info(`Attempting to delete documents matching filter from collection '${this.config.collectionName}':`, { filter });

		const qdrantFilter: QdrantSchemas['Filter'] = { must: conditions };

		try {
			await this.client.delete(this.config.collectionName, {
				filter: qdrantFilter,
				wait: true,
			});
			this.logger.info(`Successfully submitted deletion request for documents matching filter.`);
			// Note: Qdrant deletion by filter is async internally, 'wait:true' ensures the operation is queued.
			// We don't get a direct count of deleted items here.
		} catch (error) {
			this.logger.error(`Error deleting documents by metadata filter from Qdrant collection '${this.config.collectionName}':`, { error });
			throw new Error(`Qdrant deletion by filter failed: ${error instanceof Error ? error.message : String(error)}`);
		}
	}

	async deleteStorage(): Promise<void> {
		this.logger.warn(`Attempting to delete Qdrant collection '${this.config.collectionName}'...`);
		try {
			const result = await this.client.deleteCollection(this.config.collectionName);
			if (result) {
				this.logger.info(`Successfully deleted collection '${this.config.collectionName}'.`);
			} else {
				// This case might indicate the collection didn't exist, which is not an error here.
				this.logger.warn(`Deletion command for collection '${this.config.collectionName}' returned false. It may not have existed.`);
			}
		} catch (error) {
			this.logger.error(`Error deleting Qdrant collection '${this.config.collectionName}':`, { error });
			// Don't throw if error is "Not Found", otherwise rethrow
			if (error instanceof Error && /not found/i.test(error.message)) {
				this.logger.warn(`Collection '${this.config.collectionName}' was not found during deletion, which is acceptable.`);
			} else {
				throw new Error(`Qdrant collection deletion failed: ${error instanceof Error ? error.message : String(error)}`);
			}
		}
	}
}