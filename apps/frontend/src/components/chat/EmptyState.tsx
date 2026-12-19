import { useEffect, useState } from "react";
import { ChatInput } from "@/components/chat/ChatInput";

interface EmptyStateProps {
  onSend: (text: string) => void;
  onStop: () => void;
  isStreaming: boolean;
}

export function EmptyState({ onSend, onStop, isStreaming }: EmptyStateProps) {
  const intro = "What can ";
  const highlighted = "I help you with?";
  const totalLength = intro.length + highlighted.length;
  const [typedLength, setTypedLength] = useState(0);

  useEffect(() => {
    if (typedLength >= totalLength) return;

    const timer = window.setTimeout(() => {
      setTypedLength((length) => length + 1);
    }, 65);

    return () => window.clearTimeout(timer);
  }, [typedLength, totalLength]);

  const introText = intro.slice(0, typedLength);
  const highlightedText = highlighted.slice(0, Math.max(0, typedLength - intro.length));

  return (
    <div className="flex h-full flex-1 flex-col items-center justify-center px-4">
      <h1 aria-live="polite" className="mb-6 text-3xl font-semibold text-foreground">
        {introText}
        <span className="text-primary">{highlightedText}</span>
        {typedLength < totalLength && (
          <span className="ml-1 inline-block h-7 w-0.5 translate-y-1 animate-pulse bg-primary align-baseline" aria-hidden="true" />
        )}
      </h1>
      <div className="w-full max-w-2xl">
        <ChatInput onSend={onSend} onStop={onStop} isStreaming={isStreaming} autoFocus />
      </div>
    </div>
  );
}
