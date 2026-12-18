import { ChatInput } from "@/components/chat/ChatInput";

interface EmptyStateProps {
  onSend: (text: string) => void;
  onStop: () => void;
  isStreaming: boolean;
}

export function EmptyState({ onSend, onStop, isStreaming }: EmptyStateProps) {
  return (
    <div className="flex h-full flex-1 flex-col items-center justify-center px-4">
      <h1 className="mb-6 text-3xl font-semibold text-foreground">What can I help with?</h1>
      <div className="w-full max-w-2xl">
        <ChatInput onSend={onSend} onStop={onStop} isStreaming={isStreaming} autoFocus />
      </div>
    </div>
  );
}
