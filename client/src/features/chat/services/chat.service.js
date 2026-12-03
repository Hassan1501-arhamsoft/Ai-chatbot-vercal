import api from "../../../api/axios.js";

const API_BASE_URL = (
  api.defaults.baseURL ||
  import.meta.env.VITE_API_URL ||
  "/api"
).replace(/\/$/, "");

export const getConversation = async (conversationId) => {
  const response = await api.get(`/conversations/${conversationId}`);
  return response.data;
};

export const getConversations = async () => {
  const response = await api.get("/conversations");
  return response.data;
};

export const deleteConversation = async (conversationId) => {
  const response = await api.delete(`/conversations/${conversationId}`);
  return response.data;
};

const processSseLine = (line, { onInit, onChunk, onError }) => {
  const trimmedLine = line.trim();
  if (!trimmedLine || !trimmedLine.startsWith("data: ")) return;

  try {
    const dataStr = trimmedLine.slice(6);
    if (dataStr === "[DONE]") return;

    const parsed = JSON.parse(dataStr);

    if (parsed.event === "init" && onInit) {
      onInit(parsed.conversationId);
    } else if (parsed.event === "chunk" && onChunk) {
      onChunk(parsed.content);
    } else if (parsed.event === "error" && onError) {
      onError(parsed.message);
    }
  } catch (e) {
    console.error("Stream parsing error:", e);
  }
};

export const sendMessageStream = async ({
  conversationId,
  message,
  category,
  onInit,
  onChunk,
  onError,
}) => {
  try {
    const response = await fetch(`${API_BASE_URL}/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      credentials: "include",
      body: JSON.stringify({ conversationId, message, category }),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(
        errorData.error || errorData.message || "Failed to connect to chat service."
      );
    }

    if (!response.body) {
      throw new Error("Streaming is not supported by this browser.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const line of lines) {
        processSseLine(line, { onInit, onChunk, onError });
      }
    }

    if (buffer.trim()) {
      processSseLine(buffer, { onInit, onChunk, onError });
    }
  } catch (error) {
    if (onError) onError(error.message);
  }
};