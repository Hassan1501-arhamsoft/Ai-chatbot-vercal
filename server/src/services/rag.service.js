// services/rag.service.js
import Knowledge from "../models/knowledge.model.js";
import { reciprocalRankFusion } from "../utils/rrf.js";

// OpenRouter Endpoints & Models
const OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings";
const OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions";

const OPENROUTER_EMBEDDING_MODEL =
  process.env.OPENROUTER_EMBEDDING_MODEL || "nvidia/nemotron-3.5-embed-8b:free";
const OPENROUTER_EMBEDDING_DIMENSIONS = 4096;
const EMBEDDING_TIMEOUT_MS = 8000;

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
 * OpenRouter embedding via nvidia/nemotron-3.5-embed-8b:free (4096-dim)
 */
export const generateOpenRouterEmbedding = async (text) => {
  if (typeof text !== "string" || !text.trim()) {
    throw new Error("Embedding input must be a non-empty string.");
  }

  const response = await fetch(OPENROUTER_EMBEDDINGS_URL, {
    method: "POST",
    headers: getOpenRouterHeaders(),
    body: JSON.stringify({
      model: OPENROUTER_EMBEDDING_MODEL,
      input: text,
    }),
    signal: AbortSignal.timeout(EMBEDDING_TIMEOUT_MS),
  });

  if (!response.ok) {
    const errorBody = await response.text().catch(() => "");
    throw new Error(`OpenRouter embedding failed (${response.status}): ${errorBody}`);
  }

  const payload = await response.json();
  const embedding = payload?.data?.[0]?.embedding;

  if (!Array.isArray(embedding) || embedding.length !== OPENROUTER_EMBEDDING_DIMENSIONS) {
    throw new Error(
      `Expected ${OPENROUTER_EMBEDDING_DIMENSIONS} OpenRouter embedding dimensions, ` +
      `but received ${Array.isArray(embedding) ? embedding.length : "invalid payload"}.`
    );
  }

  return embedding;
};

/**
 * Backwards-compatible embedding helpers for ingestion scripts
 */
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

  // Strip accidental markdown code fences if the model wraps JSON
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

  // 1. Run Vector Search and Text Search in parallel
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

  // 2. Combine rankings using RRF utility
  const fusedCandidates = reciprocalRankFusion(vectorResults, textResults);

  if (fusedCandidates.length === 0) {
    return [];
  }

  let rankedCandidates = fusedCandidates.slice(0, 10);

  // 3. Re-rank only when there are at least 2 candidates to reorder
  if (rankedCandidates.length > 1) {
    try {
      rankedCandidates = await rerankWithOpenRouter(queryText, rankedCandidates);
    } catch (rerankError) {
      console.warn("Re-ranking fallback to RRF order due to error:", rerankError.message);
    }
  }

  // 4. Return top formatted results
  return rankedCandidates.slice(0, FINAL_RESULT_LIMIT).map((item) => ({
    content: item.content,
    source: item.metadata?.source ?? null,
    category: item.metadata?.category ?? null,
    chunkIndex: item.metadata?.chunkIndex ?? null,
    score: item.relevanceScore ?? item.rrfScore,
  }));
};