import { useCallback, useEffect, useMemo, useState } from "react";
import { loadConversations, saveConversations } from "@/lib/storage";
import { truncate } from "@/lib/utils";
import type { ChatMessage, Conversation } from "@/types/chat";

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
      status: "done",
      createdAt: Date.now(),
    };
    const assistantMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "assistant",
      text: "",
      reasoning: "",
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

  const appendAssistantText = useCallback(
    (conversationId: string, messageId: string, field: "text" | "reasoning", delta: string) => {
      setConversations((current) =>
        current.map((c) => {
          if (c.id !== conversationId) return c;
          return {
            ...c,
            messages: c.messages.map((m) =>
              m.id === messageId ? { ...m, [field]: (m[field] ?? "") + delta } : m,
            ),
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
    appendAssistantText,
  };
}
