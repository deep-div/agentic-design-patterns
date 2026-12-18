import { useCallback, useRef, useState } from "react";
import { streamChat } from "@/lib/api";
import type { ChatMessage } from "@/types/chat";

interface UseSendMessageArgs {
  activeId: string | null;
  createConversation: () => string;
  startExchange: (conversationId: string, query: string) => string;
  appendAssistantText: (
    conversationId: string,
    messageId: string,
    field: "text" | "reasoning",
    delta: string,
  ) => void;
  patchAssistantMessage: (conversationId: string, messageId: string, patch: Partial<ChatMessage>) => void;
}

export function useSendMessage({
  activeId,
  createConversation,
  startExchange,
  appendAssistantText,
  patchAssistantMessage,
}: UseSendMessageArgs) {
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const sendMessage = useCallback(
    async (query: string) => {
      const trimmed = query.trim();
      if (!trimmed || isStreaming) return;

      const conversationId = activeId ?? createConversation();
      const assistantMessageId = startExchange(conversationId, trimmed);

      const controller = new AbortController();
      abortRef.current = controller;
      setIsStreaming(true);

      try {
        await streamChat({
          query: trimmed,
          conversationId,
          signal: controller.signal,
          onEvent: (event) => {
            if (typeof event.value === "string" && (event.type === "reasoning" || event.type === "text")) {
              appendAssistantText(conversationId, assistantMessageId, event.type, event.value);
            } else if (event.type === "final" && typeof event.value === "object") {
              patchAssistantMessage(conversationId, assistantMessageId, { text: event.value.answer });
            }
          },
        });
        patchAssistantMessage(conversationId, assistantMessageId, { status: "done" });
      } catch (error) {
        if ((error as Error).name === "AbortError") {
          patchAssistantMessage(conversationId, assistantMessageId, { status: "done" });
        } else {
          patchAssistantMessage(conversationId, assistantMessageId, {
            status: "error",
            text: "Something went wrong while generating a response. Please try again.",
          });
        }
      } finally {
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [activeId, createConversation, startExchange, appendAssistantText, patchAssistantMessage, isStreaming],
  );

  return { sendMessage, stop, isStreaming };
}
