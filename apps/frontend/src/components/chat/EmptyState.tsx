import { Sparkles } from "lucide-react";
import { ChatInput } from "@/components/chat/ChatInput";

interface EmptyStateProps {
  onSend: (text: string) => void;
  onStop: () => void;
  isStreaming: boolean;
}

export function EmptyState({ onSend, onStop, isStreaming }: EmptyStateProps) {
  return (
    <div className="flex h-full flex-1 flex-col items-center justify-center px-4">
      <div className="mb-6 flex flex-col items-center gap-3 text-center">
        <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-primary/10 text-primary">
          <Sparkles size={22} />
        </div>
        <h1 className="text-xl font-semibold text-foreground">What can I help with?</h1>
      </div>
      <div className="w-full max-w-2xl">
        <ChatInput onSend={onSend} onStop={onStop} isStreaming={isStreaming} autoFocus />
      </div>
    </div>
  );
}
