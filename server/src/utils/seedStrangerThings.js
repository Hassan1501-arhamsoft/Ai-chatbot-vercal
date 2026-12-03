import "dotenv/config";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import mongoose from "mongoose";
import dns from "node:dns";
import net from "node:net";
import Knowledge from "../models/knowledge.model.js";
import {
  chunkTextForRag,
  generateOpenRouterEmbeddingsBatch,
  OPENROUTER_EMBEDDING_DIMENSIONS,
} from "../services/rag.service.js";
import { cleanText } from "./cleanText.js";

dns.setDefaultResultOrder("ipv4first");
if (net.setDefaultAutoSelectFamily) {
  net.setDefaultAutoSelectFamily(false);
}

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const TXT_FILE = path.resolve(__dirname, "../data/stranger_things.txt");

async function seedStrangerThings() {
  try {
    if (!process.env.MONGO_URI) {
      throw new Error("MONGO_URI is missing from your .env file");
    }
    await mongoose.connect(process.env.MONGO_URI);

    const rawText = await fs.readFile(TXT_FILE, "utf8");
    const text = cleanText(rawText);

    if (!text.trim()) {
      throw new Error("The TXT file is empty or no usable text found after cleaning");
    }

    const chunks = chunkTextForRag(text, { maxChunkSize: 450, overlap: 80 });
    console.log(`Split stranger_things.txt into ${chunks.length} chunks. Embedding in batch...`);

    const embeddings = await generateOpenRouterEmbeddingsBatch(chunks);

    const documents = chunks.map((chunkContent, chunkIndex) => {
      const embedding = embeddings[chunkIndex];
      if (embedding.length !== OPENROUTER_EMBEDDING_DIMENSIONS) {
        throw new Error(
          `Unexpected embedding dimensions: expected ${OPENROUTER_EMBEDDING_DIMENSIONS}, got ${embedding.length}`
        );
      }

      const visibility = chunkContent.includes("[SECRET]") ? "private" : "public";

      return {
        content: chunkContent,
        embedding,
        metadata: {
          source: path.basename(TXT_FILE),
          category: "stranger_things",
          chunkIndex,
          totalChunks: chunks.length,
          visibility,
        },
      };
    });

    await Knowledge.deleteMany({ "metadata.category": "stranger_things" });
    await Knowledge.insertMany(documents);

    console.log(`Successfully seeded ${documents.length} Stranger Things chunks into MongoDB.`);
  } catch (error) {
    console.error("Stranger Things seeding failed:", error);
    process.exitCode = 1;
  } finally {
    await mongoose.disconnect();
  }
}

seedStrangerThings();