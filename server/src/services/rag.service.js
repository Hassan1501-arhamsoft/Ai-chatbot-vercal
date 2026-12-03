// services/rag.service.js
import Knowledge from "../models/knowledge.model.js";
import { reciprocalRankFusion } from "../utils/rrf.js";

// OpenRouter Endpoints & Models
const OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings";
const OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions";

const OPENROUTER_EMBEDDING_MODEL =
  process.env.OPENROUTER_EMBEDDING_MODEL || "nvidia/nemotron-3.5-embed-8b:free";
export const OPENROUTER_EMBEDDING_DIMENSIONS = 4096;
const EMBEDDING_TIMEOUT_MS = 15000;

const OPENROUTER_RERANKER_MODEL =
  process.env.OPENROUTER_RERANKER_MODEL || "nvidia/nemotron-3.5-rerank-8b:free";
const RERANK_TIMEOUT_MS = 6000;
const MAX_RERANK_PASSAGE_CHARS = 1200;

// Retrieval Configurations
const VECTOR_INDEX_NAME = process.env.OPENROUTER_VECTOR_INDEX || "vector_index";
const VECTOR_PATH = process.env.OPENROUTER_VECTOR_PATH || "embedding";
const TEXT_INDEX_NAME = "text_index";

const NUM_CANDIDATES = 20;
const VECTOR_LIMIT = 10;
const FINAL_RESULT_LIMIT = 3;

const ALLOWED_CATEGORIES = new Set(["portfolio_data", "stranger_things"]);

const getOpenRouterHeaders = () => {
  const apiKey = process.env.OPENROUTER_API_KEY;
  if (!apiKey) {
    throw new Error("OPENROUTER_API_KEY is not configured.");
  }

  return {
    Authorization: `Bearer ${apiKey}`,
    "Content-Type": "application/json",
    ...(process.env.CLIENT_URL ? { "HTTP-Referer": process.env.CLIENT_URL } : {}),
    ...(process.env.APP_NAME ? { "X-Title": process.env.APP_NAME } : {}),
  };
};

/**
 * Single-query OpenRouter embedding (4096-dim) for runtime retrieval
 */
export const generateOpenRouterEmbedding = async (text) => {
  if (typeof text !== "string" || !text.trim()) {
    throw new Error("Embedding input must be a non-empty string.");
  }

  const [embedding] = await generateOpenRouterEmbeddingsBatch([text]);
  return embedding;
};

/**
 * Batched OpenRouter embeddings: embeds up to `batchSize` chunks in 1 HTTP request
 */
export const generateOpenRouterEmbeddingsBatch = async (
  texts,
  { batchSize = 25, delayBetweenBatchesMs = 3500 } = {}
) => {
  if (!Array.isArray(texts) || texts.length === 0) {
    throw new Error("Embedding batch input must be a non-empty array of strings.");
  }

  const allEmbeddings = [];

  for (let start = 0; start < texts.length; start += batchSize) {
    if (start > 0) {
      await new Promise((resolve) => setTimeout(resolve, delayBetweenBatchesMs));
    }

    const batch = texts.slice(start, start + batchSize);
    const response = await fetch(OPENROUTER_EMBEDDINGS_URL, {
      method: "POST",
      headers: getOpenRouterHeaders(),
      body: JSON.stringify({
        model: OPENROUTER_EMBEDDING_MODEL,
        input: batch,
      }),
      signal: AbortSignal.timeout(EMBEDDING_TIMEOUT_MS),
    });

    if (!response.ok) {
      const errorBody = await response.text().catch(() => "");
      throw new Error(`OpenRouter embedding failed (${response.status}): ${errorBody}`);
    }

    const payload = await response.json();
    const items = Array.isArray(payload?.data)
      ? [...payload.data].sort((a, b) => a.index - b.index)
      : [];

    if (items.length !== batch.length) {
      throw new Error(
        `Expected ${batch.length} embeddings from OpenRouter batch, got ${items.length}.`
      );
    }

    for (const item of items) {
      const vec = item?.embedding;
      if (!Array.isArray(vec) || vec.length !== OPENROUTER_EMBEDDING_DIMENSIONS) {
        throw new Error(
          `Expected ${OPENROUTER_EMBEDDING_DIMENSIONS} OpenRouter embedding dimensions, ` +
          `but received ${Array.isArray(vec) ? vec.length : "invalid payload"}.`
        );
      }
      allEmbeddings.push(vec);
    }
  }

  return allEmbeddings;
};

/**
 * Paragraph/sentence chunker that isolates [SECRET] blocks so private text never bleeds into public chunks
 */
export const chunkTextForRag = (
  text,
  { maxChunkSize = 1000, overlap = 150 } = {}
) => {
  const paragraphs = text
    .replace(/\r\n/g, "\n")
    .split(/\n\s*\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const units = [];
  for (const para of paragraphs) {
    if (para.length <= maxChunkSize) {
      units.push(para);
      continue;
    }
    const sentences = para.split(/(?<=[.!?])\s+/);
    for (const sentence of sentences) {
      if (sentence.length <= maxChunkSize) {
        units.push(sentence);
      } else {
        for (let i = 0; i < sentence.length; i += maxChunkSize) {
          units.push(sentence.slice(i, i + maxChunkSize).trim());
        }
      }
    }
  }

  const chunks = [];
  let current = "";
  let currentIsSecret = false;

  const flush = () => {
    if (current.trim()) {
      chunks.push(current.trim());
    }
    current = "";
    currentIsSecret = false;
  };

  for (const unit of units) {
    const unitIsSecret = unit.includes("[SECRET]");

    // Never mix public and [SECRET] units in the same chunk
    if (current && unitIsSecret !== currentIsSecret) {
      flush();
    }

    if (!current) {
      current = unit;
      currentIsSecret = unitIsSecret;
      continue;
    }

    if (current.length + 2 + unit.length <= maxChunkSize) {
      current += `\n\n${unit}`;
    } else {
      const prevChunk = current;
      flush();

      // Add clean word-boundary overlap only within the same visibility tier
      if (!unitIsSecret && overlap > 0 && prevChunk.length > overlap) {
        const tail = prevChunk.slice(-overlap).replace(/^\S*\s+/, "");
        if (tail && tail.length + 2 + unit.length <= maxChunkSize) {
          current = `${tail}\n\n${unit}`;
          currentIsSecret = unitIsSecret;
          continue;
        }
      }

      current = unit;
      currentIsSecret = unitIsSecret;
    }
  }

  flush();
  return chunks;
};

/**
 * Serialized rate-limited wrapper (aborts immediately if daily free quota is exhausted)
 */
export const createRateLimitedEmbedder = ({
  minIntervalMs = 3300,
  maxRetries = 3,
} = {}) => {
  let queue = Promise.resolve();
  let lastRequestTime = 0;

  const executeWithBackoff = async (text) => {
    for (let attempt = 1; attempt <= maxRetries; attempt++) {
      const elapsed = Date.now() - lastRequestTime;
      if (elapsed < minIntervalMs) {
        await new Promise((resolve) => setTimeout(resolve, minIntervalMs - elapsed));
      }

      lastRequestTime = Date.now();

      try {
        return await generateOpenRouterEmbedding(text);
      } catch (error) {
        if (error.message.includes("free-models-per-day")) {
          throw error;
        }

        const isPerMinLimit =
          error.message.includes("(429)") ||
          error.message.toLowerCase().includes("rate limit");

        if (!isPerMinLimit || attempt === maxRetries) {
          throw error;
        }

        const resetMatch = error.message.match(/"X-RateLimit-Reset"\s*:\s*"(\d+)"/);
        const resetTimestamp = resetMatch ? Number(resetMatch[1]) : 0;
        const waitMs =
          resetTimestamp > Date.now()
            ? Math.min(resetTimestamp - Date.now() + 1500, 65000)
            : 15000 * attempt;

        console.warn(
          `[OpenRouter 429] Per-minute limit hit. Waiting ${Math.ceil(waitMs / 1000)}s (retry ${attempt}/${maxRetries})...`
        );
        await new Promise((resolve) => setTimeout(resolve, waitMs));
      }
    }
  };

  return (text) => {
    const task = queue.then(() => executeWithBackoff(text));
    queue = task.catch(() => { });
    return task;
  };
};

export const generateEmbeddingWithMeta = async (text) => {
  return {
    embedding: await generateOpenRouterEmbedding(text),
    provider: "openrouter",
  };
};

export const generateEmbedding = async (text) => {
  return generateOpenRouterEmbedding(text);
};

/**
 * Listwise Re-ranking via OpenRouter Chat Completions (1 API call for all candidates)
 */
const rerankWithOpenRouter = async (queryText, candidates) => {
  const formattedPassages = candidates
    .map((doc, idx) => {
      const trimmed = String(doc.content || "").slice(0, MAX_RERANK_PASSAGE_CHARS);
      return `[${idx}] ${trimmed}`;
    })
    .join("\n\n");

  const systemPrompt =
    "You are a search relevance scorer. Score each candidate passage from 0 to 10 based on how directly it answers the user query. " +
    'Return ONLY valid JSON in this exact format: {"scores":[{"index":0,"score":8.5}]}. No markdown, no explanation.';

  const userPrompt = `Query: ${queryText}\n\nPassages:\n${formattedPassages}`;

  const response = await fetch(OPENROUTER_CHAT_URL, {
    method: "POST",
    headers: getOpenRouterHeaders(),
    body: JSON.stringify({
      model: OPENROUTER_RERANKER_MODEL,
      temperature: 0,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt },
      ],
    }),
    signal: AbortSignal.timeout(RERANK_TIMEOUT_MS),
  });

  if (!response.ok) {
    const errorBody = await response.text().catch(() => "");
    throw new Error(`OpenRouter rerank failed (${response.status}): ${errorBody}`);
  }

  const payload = await response.json();
  const rawContent = payload?.choices?.[0]?.message?.content;

  if (typeof rawContent !== "string" || !rawContent.trim()) {
    throw new Error("OpenRouter reranker returned an empty response.");
  }

  const cleanedJson = rawContent
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();

  const parsed = JSON.parse(cleanedJson);
  const scoreEntries = Array.isArray(parsed) ? parsed : parsed?.scores;

  if (!Array.isArray(scoreEntries)) {
    throw new Error("OpenRouter reranker returned invalid JSON schema.");
  }

  const scoreMap = new Map();
  for (const entry of scoreEntries) {
    const idx = Number(entry?.index);
    const score = Number(entry?.score);
    if (Number.isInteger(idx) && idx >= 0 && idx < candidates.length && Number.isFinite(score)) {
      scoreMap.set(idx, score);
    }
  }

  if (scoreMap.size === 0) {
    throw new Error("OpenRouter reranker returned zero valid scores.");
  }

  const scoredCandidates = candidates.map((doc, idx) => ({
    ...doc,
    relevanceScore: scoreMap.has(idx) ? scoreMap.get(idx) : -1,
  }));

  scoredCandidates.sort((a, b) => b.relevanceScore - a.relevanceScore);
  return scoredCandidates;
};

/**
 * Advanced Retrieval Pipeline: Hybrid Search + RRF + OpenRouter Re-ranking
 */
export const retrieveRelevantContext = async (
  queryText,
  categoryFilter = "portfolio_data",
  userRole = "user"
) => {
  if (typeof queryText !== "string" || !queryText.trim()) {
    throw new Error("The retrieval query must be a non-empty string.");
  }

  if (!ALLOWED_CATEGORIES.has(categoryFilter)) {
    throw new Error("Invalid knowledge category.");
  }

  const queryVector = await generateOpenRouterEmbedding(queryText);

  const vectorSecurityFilter = {
    "metadata.category": { $eq: categoryFilter },
  };

  if (userRole !== "admin") {
    vectorSecurityFilter["metadata.visibility"] = { $eq: "public" };
  }

  const [vectorResults, textResults] = await Promise.all([
    Knowledge.aggregate([
      {
        $vectorSearch: {
          index: VECTOR_INDEX_NAME,
          path: VECTOR_PATH,
          queryVector,
          numCandidates: NUM_CANDIDATES,
          filter: vectorSecurityFilter,
          limit: VECTOR_LIMIT,
        },
      },
      {
        $project: {
          _id: 1,
          content: 1,
          metadata: 1,
        },
      },
    ]),
    Knowledge.aggregate([
      {
        $search: {
          index: TEXT_INDEX_NAME,
          text: {
            query: queryText,
            path: "content",
          },
        },
      },
      {
        $match:
          userRole === "admin"
            ? { "metadata.category": categoryFilter }
            : { "metadata.category": categoryFilter, "metadata.visibility": "public" },
      },
      { $limit: VECTOR_LIMIT },
      {
        $project: {
          _id: 1,
          content: 1,
          metadata: 1,
        },
      },
    ]),
  ]);

  const fusedCandidates = reciprocalRankFusion(vectorResults, textResults);

  if (fusedCandidates.length === 0) {
    return [];
  }

  let rankedCandidates = fusedCandidates.slice(0, 10);

  if (rankedCandidates.length > 1) {
    try {
      rankedCandidates = await rerankWithOpenRouter(queryText, rankedCandidates);
    } catch (rerankError) {
      console.warn("Re-ranking fallback to RRF order due to error:", rerankError.message);
    }
  }

  return rankedCandidates.slice(0, FINAL_RESULT_LIMIT).map((item) => ({
    content: item.content,
    source: item.metadata?.source ?? null,
    category: item.metadata?.category ?? null,
    chunkIndex: item.metadata?.chunkIndex ?? null,
    score: item.relevanceScore ?? item.rrfScore,
  }));
};