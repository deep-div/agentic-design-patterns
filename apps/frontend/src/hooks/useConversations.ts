import { useCallback, useEffect, useMemo, useState } from "react";
import { loadConversations, saveConversations } from "@/lib/storage";
import { truncate } from "@/lib/utils";
import type { ChatMessage, Conversation, MessagePartType } from "@/types/chat";

const PERSIST_DEBOUNCE_MS = 400;

export function useConversations() {
  const [conversations, setConversations] = useState<Conversation[]>(() => loadConversations());
  const [activeId, setActiveId] = useState<string | null>(null);

  // Debounced persistence: streaming can patch a conversation many times a
  // second, and writing to localStorage on every token would be wasteful.
  useEffect(() => {
    const handle = setTimeout(() => {
      const saved = saveConversations(conversations);
      if (saved.length !== conversations.length) {
        setConversations(saved);
      }
    }, PERSIST_DEBOUNCE_MS);
    return () => clearTimeout(handle);
  }, [conversations]);

  const activeConversation = useMemo(
    () => conversations.find((c) => c.id === activeId) ?? null,
    [conversations, activeId],
  );

  const createConversation = useCallback(() => {
    const conversation: Conversation = {
      id: crypto.randomUUID(),
      title: "New chat",
      messages: [],
      pinned: false,
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    setConversations((current) => [conversation, ...current]);
    setActiveId(conversation.id);
    return conversation.id;
  }, []);

  const selectConversation = useCallback((id: string) => {
    setActiveId(id);
  }, []);

  const renameConversation = useCallback((id: string, title: string) => {
    const trimmed = title.trim();
    if (!trimmed) return;
    setConversations((current) =>
      current.map((c) => (c.id === id ? { ...c, title: trimmed, updatedAt: Date.now() } : c)),
    );
  }, []);

  const togglePin = useCallback((id: string) => {
    setConversations((current) => current.map((c) => (c.id === id ? { ...c, pinned: !c.pinned } : c)));
  }, []);

  const deleteConversation = useCallback(
    (id: string) => {
      setConversations((current) => current.filter((c) => c.id !== id));
      setActiveId((current) => (current === id ? null : current));
    },
    [],
  );

  /** Adds the user's message plus an empty streaming assistant placeholder; returns the assistant message id. */
  const startExchange = useCallback((conversationId: string, query: string): string => {
    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      text: query,
      parts: [],
      status: "done",
      createdAt: Date.now(),
    };
    const assistantMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "assistant",
      text: "",
      reasoning: "",
      parts: [],
      status: "streaming",
      createdAt: Date.now(),
    };

    setConversations((current) =>
      current.map((c) => {
        if (c.id !== conversationId) return c;
        const isFirstMessage = c.messages.length === 0;
        return {
          ...c,
          title: isFirstMessage ? truncate(query, 48) : c.title,
          messages: [...c.messages, userMessage, assistantMessage],
          updatedAt: Date.now(),
        };
      }),
    );

    return assistantMessage.id;
  }, []);

  const patchAssistantMessage = useCallback(
    (conversationId: string, messageId: string, patch: Partial<ChatMessage>) => {
      setConversations((current) =>
        current.map((c) => {
          if (c.id !== conversationId) return c;
          return {
            ...c,
            messages: c.messages.map((m) => (m.id === messageId ? { ...m, ...patch } : m)),
            updatedAt: Date.now(),
          };
        }),
      );
    },
    [],
  );

  /** Replaces (or adds) the trailing text part with the server's final answer. */
  const finalizeAssistantText = useCallback((conversationId: string, messageId: string, finalText: string) => {
    setConversations((current) =>
      current.map((c) => {
        if (c.id !== conversationId) return c;
        return {
          ...c,
          messages: c.messages.map((m) => {
            if (m.id !== messageId) return m;
            const parts = m.parts ?? [];
            const last = parts[parts.length - 1];
            const nextParts =
              last && last.type === "text"
                ? [...parts.slice(0, -1), { ...last, text: finalText }]
                : [...parts, { id: crypto.randomUUID(), type: "text" as const, text: finalText }];
            return { ...m, text: finalText, parts: nextParts };
          }),
        };
      }),
    );
  }, []);

  /**
   * Appends an ordered chunk to the assistant message's part timeline.
   * reasoning/text deltas merge into the last part when it's the same type
   * (so consecutive tokens read as one flowing block); tool_call events are
   * discrete labels and always start a new part, since each announces a
   * distinct step rather than extending the previous one.
   */
  const appendMessagePart = useCallback(
    (conversationId: string, messageId: string, type: MessagePartType, value: string) => {
      setConversations((current) =>
        current.map((c) => {
          if (c.id !== conversationId) return c;
          return {
            ...c,
            messages: c.messages.map((m) => {
              if (m.id !== messageId) return m;
              const parts = m.parts ?? [];
              const last = parts[parts.length - 1];
              if (last && last.type === type && type !== "tool_call") {
                return {
                  ...m,
                  parts: [...parts.slice(0, -1), { ...last, text: last.text + value }],
                };
              }
              return {
                ...m,
                parts: [...parts, { id: crypto.randomUUID(), type, text: value }],
              };
            }),
          };
        }),
      );
    },
    [],
  );

  return {
    conversations,
    activeConversation,
    activeId,
    createConversation,
    selectConversation,
    renameConversation,
    togglePin,
    deleteConversation,
    startExchange,
    patchAssistantMessage,
    appendMessagePart,
    finalizeAssistantText,
  };
}
