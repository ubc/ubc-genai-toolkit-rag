# UBC GenAI Toolkit - RAG Module

## Overview

This module provides a standardized interface for building Retrieval-Augmented Generation (RAG) systems. It uses the Facade pattern to simplify interactions with vector stores, such as Qdrant, allowing you to easily store, manage, and retrieve documents for use in generative AI applications.

The module handles the complexities of connecting to a vector database, creating collections, and upserting document embeddings and metadata.

## Installation

```bash
npm install ubc-genai-toolkit-rag ubc-genai-toolkit-core ubc-genai-toolkit-embeddings ubc-genai-toolkit-chunking
```

To embed locally with the `fastembed` provider, install fastembed as well:

```bash
npm install fastembed
```

fastembed is optional: apps that embed through `ubc-genai-toolkit-llm` don't need it.

## Core Concepts

-   **`RAGModule`**: The main class and entry point for interacting with a vector store.
-   **`VectorStore`**: An interface representing the operations of a vector database (e.g., Qdrant).
-   **`RAGConfig`**: The configuration object for the `RAGModule`, specifying the provider, embeddings, and chunking strategy.
-   **`Document`**: A standardized format for text data, including content and optional metadata.

## Configuration

The `RAGModule` is configured by passing a `RAGConfig` object to the static `RAGModule.create()` method. This method asynchronously initializes the module and its dependencies.

A complete configuration requires specifying the vector store provider (e.g., `qdrant`), the embeddings model, and optionally, a chunking strategy.

```typescript
import { RAGModule, RAGConfig } from 'ubc-genai-toolkit-rag';
import { ConsoleLogger } from 'ubc-genai-toolkit-core';

// Example complete configuration for the RAGModule
const ragConfig: RAGConfig = {
	provider: 'qdrant',
	qdrantConfig: {
		url: process.env.QDRANT_URL || 'http://localhost:6333',
		collectionName: 'my-test-collection',
		vectorSize: 384, // Dimensionality of the embeddings model
		distanceMetric: 'Cosine',
	},
	embeddingsConfig: {
		provider: 'fastembed',
		model: 'bge-small-en-v1.5',
	},
	// Optional: Add chunking configuration (see below)
	// chunkingConfig: { ... }

	logger: new ConsoleLogger(),
	debug: true,
};

// Asynchronously create and initialize the module
const ragModule = await RAGModule.create(ragConfig);
```

### Chunking Configuration

When adding documents, the `RAGModule` automatically splits them into smaller chunks. You can control this behavior using the `chunkingConfig` property.

#### 1. Default Behavior (No Configuration)

If you do not provide a `chunkingConfig`, the module uses a basic, internal chunker that splits text by a fixed character length. This is suitable for quick tests but is not recommended for production.

#### 2. Using the `ChunkingModule`

For more advanced chunking, you can leverage the `ubc-genai-toolkit-chunking` module. This gives you access to multiple strategies like `recursiveCharacter` or `token`-based splitting.

```typescript
import { RAGConfig } from 'ubc-genai-toolkit-rag';

const ragConfig: RAGConfig = {
	// ... other properties (provider, qdrantConfig, etc.)
	chunkingConfig: {
		strategy: 'recursiveCharacter',
		defaultOptions: {
			chunkSize: 500,
			chunkOverlap: 50,
		},
	},
};
```

#### 3. Using a Custom Chunking Function

For maximum flexibility, you can provide your own function to handle chunking. The function should accept a `string` and return an array of `string` chunks.

```typescript
import { RAGConfig } from 'ubc-genai-toolkit-rag';

const myCustomChunker = (text: string): string[] => {
	// Your custom logic to split text into chunks
	return text.split('\n\n'); // Example: split by paragraph
};

const ragConfig: RAGConfig = {
	// ... other properties (provider, qdrantConfig, etc.)
	chunkingConfig: myCustomChunker,
};
```

## Usage Examples

### Initialization

First, configure and create an instance of the `RAGModule`. The module handles the initialization of its internal dependencies, like the embeddings model.

```typescript
import { RAGModule, RAGConfig } from 'ubc-genai-toolkit-rag';
import { ConsoleLogger } from 'ubc-genai-toolkit-core';

async function initializeRagModule() {
	const ragConfig: RAGConfig = {
		provider: 'qdrant',
		qdrantConfig: {
			url: 'http://localhost:6333',
			collectionName: 'my-test-collection',
			vectorSize: 384, // e.g., for bge-small-en-v1.5
			distanceMetric: 'Cosine',
		},
		embeddingsConfig: {
			provider: 'fastembed',
			model: 'bge-small-en-v1.5',
		},
		logger: new ConsoleLogger(),
	};

	const ragModule = await RAGModule.create(ragConfig);
	return ragModule;
}

const ragModule = await initializeRagModule();
```

### Adding Documents to the Vector Store

You can add a document as a single string. The `RAGModule` will automatically handle chunking and embedding before storing the vectorized chunks.

```typescript
async function addDocument(ragModule: RAGModule) {
	const documentContent = `UBC is a public research university in British Columbia, Canada.
It was established in 1908.
The Vancouver campus is located on the traditional, ancestral, and unceded territory of the Musqueam people.`;

	console.log('Adding document to the vector store...');
	const chunkIds = await ragModule.addDocument(documentContent, {
		source: 'ubc-facts.txt',
	});
	console.log(
		`Document added successfully. Chunk IDs: ${chunkIds.join(', ')}`
	);
}
```

### Querying for Similar Documents

Use a query string to find the most relevant document chunks in the vector store.

```typescript
async function findSimilarDocuments(ragModule: RAGModule, query: string) {
	console.log(`Querying for documents similar to: "${query}"`);

	const results = await ragModule.retrieveContext(query, {
		limit: 2, // Find the top 2 most similar document chunks
	});

	console.log('Query Results:');
	results.forEach((result, index) => {
		console.log(`  ${index + 1}. Content: "${result.content}"`);
		console.log(`     Score: ${result.score}`);
		console.log(`     Metadata:`, result.metadata);
	});
}

// Example usage
await addDocument(ragModule);
await findSimilarDocuments(ragModule, 'Tell me about UBC');
```

### Finding and Deleting Documents by Metadata

`getDocumentsByMetadata` and `deleteDocumentsByMetadata` take a simple filter that maps payload fields to values. A chunk matches when every field matches. Values must be strings, integers or booleans; anything else (for example `undefined`, `null`, objects or arrays) throws an error before Qdrant is called.

```typescript
const chunks = await ragModule.getDocumentsByMetadata({ courseId: 'CPSC 110', week: 3 });
await ragModule.deleteDocumentsByMetadata({ sourceId: 'ubc-facts.txt' });
```

By default an empty filter (`{}`) makes `getDocumentsByMetadata` return every chunk in the collection and makes `deleteDocumentsByMetadata` do nothing. Set `strictFilters: true` in the `RAGConfig` to make both methods throw on an empty filter instead.

### Logging

With `debug: false` (the default), the module does not pass debug-level messages (which include the start of query text, document metadata and filters) to the logger. Info, warning and error messages are logged as before. With `debug: true`, the module also logs its configuration at startup, with API keys and other secret-looking values replaced by `[REDACTED]`.

## Error Handling

The module uses the common error types from `ubc-genai-toolkit-core`.

## Upgrading to 0.3.0

There are no API changes. The module now uses `ubc-genai-toolkit-embeddings` 0.3.0, which no longer installs fastembed:

-   If you embed through `ubc-genai-toolkit-llm` (for example OpenAI, Ollama or `ubc-llm-sandbox`), there is nothing to do. fastembed and its native ONNX runtime are no longer installed.
-   If you use the `fastembed` provider, add fastembed to your app with `npm install fastembed`. Without it, `RAGModule.create` fails with a message saying so.
-   If you import `FastEmbedModel`, import it from `ubc-genai-toolkit-embeddings` rather than from fastembed.

## Upgrading to 0.2.0

There are no API changes. The update is to dependencies:

-   **Embeddings:** uses `ubc-genai-toolkit-embeddings` 0.2.1 (fastembed 3 and `ubc-genai-toolkit-llm` 0.7.3).
    -   If you embed locally with `AllMiniLML6V2` or `MLE5Large` and already have a collection, set `legacyClsPooling: true` in `embeddingsConfig.fastembedConfig` until you re-index. The default BGE model is unaffected.
    -   If you embed through the `ubc-llm-sandbox` provider, set `embeddingModel` to a model the sandbox gateway approves (currently `qwen3-embedding-0.6b`).
-   **Chunking:** uses `ubc-genai-toolkit-chunking` 0.1.1. Chunk output is unchanged. It requires Node 20 or later.
-   **Qdrant client:** `@qdrant/js-client-rest` is held at 1.18.x. The Qdrant server must still be 1.10 or later.
-   Point IDs are now generated with Node's built-in `crypto.randomUUID()`. They are still random version 4 UUIDs.

## Upgrading to 0.1.9

-   **Embeddings:** requires `ubc-genai-toolkit-embeddings` 0.1.2 or later, which updates fastembed. Older fastembed versions can no longer download models, because their download location now returns HTTP 403. Models now download from Hugging Face. The default `BGESmallENV15` model produces the same vectors as before. If you embed with `AllMiniLML6V2` or `MLE5Large` and already have an index, read the embeddings README's upgrade section (`legacyClsPooling`) before upgrading.
-   **Qdrant:** retrieval uses Qdrant's `query` API (since 0.1.8), so the Qdrant **server** must be 1.10 or later. Earlier versions of this package call `search()`, which `@qdrant/js-client-rest` 1.19 and later removed. Upgrade to 0.1.8 or later before refreshing your lockfile.

## Running the tests

The integration tests run against a real Qdrant server and are skipped unless `RAG_TEST_QDRANT_URL` is set:

```bash
docker run -d --name rag-test-qdrant -p 127.0.0.1:16333:6333 qdrant/qdrant
RAG_TEST_QDRANT_URL=http://127.0.0.1:16333 npm test
```

The first run downloads the BGE-small embedding model from Hugging Face into `test/.model-cache`.
