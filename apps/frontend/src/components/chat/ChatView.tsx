import { ChatInput } from "@/components/chat/ChatInput";
import { EmptyState } from "@/components/chat/EmptyState";
import { MessageList } from "@/components/chat/MessageList";
import type { Conversation } from "@/types/chat";

interface ChatViewProps {
  conversation: Conversation | null;
  onSend: (text: string) => void;
  onStop: () => void;
  isStreaming: boolean;
}

export function ChatView({ conversation, onSend, onStop, isStreaming }: ChatViewProps) {
  const hasMessages = (conversation?.messages.length ?? 0) > 0;

  if (!hasMessages) {
    return <EmptyState onSend={onSend} onStop={onStop} isStreaming={isStreaming} />;
  }

  return (
    <div className="flex h-full flex-1 flex-col overflow-hidden">
      <MessageList messages={conversation!.messages} />
      <div className="border-t border-border bg-background px-4 pb-4 pt-3">
        <div className="mx-auto w-full max-w-3xl">
          <ChatInput onSend={onSend} onStop={onStop} isStreaming={isStreaming} />
        </div>
      </div>
    </div>
  );
}
