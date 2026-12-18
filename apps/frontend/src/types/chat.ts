export type MessageRole = "user" | "assistant";

export type MessageStatus = "streaming" | "done" | "error";

export type MessagePartType = "reasoning" | "tool_call" | "text";

export interface MessagePart {
  id: string;
  type: MessagePartType;
  text: string;
}

export interface ChatMessage {
  id: string;
  role: MessageRole;
  text: string;
  reasoning?: string;
  parts: MessagePart[];
  status: MessageStatus;
  createdAt: number;
}

export interface Conversation {
  id: string;
  title: string;
  messages: ChatMessage[];
  pinned: boolean;
  createdAt: number;
  updatedAt: number;
}
