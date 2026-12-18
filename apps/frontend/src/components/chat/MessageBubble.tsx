import { AlertTriangle, Sparkles } from "lucide-react";
import { Markdown } from "@/components/chat/Markdown";
import { ReasoningBlock } from "@/components/chat/ReasoningBlock";
import type { ChatMessage } from "@/types/chat";

interface MessageBubbleProps {
  message: ChatMessage;
}

function TypingDots() {
  return (
    <span className="flex items-center gap-1 py-1.5">
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="animate-pulse-dot h-1.5 w-1.5 rounded-full bg-muted-foreground"
          style={{ animationDelay: `${i * 0.15}s` }}
        />
      ))}
    </span>
  );
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === "user";
  const isStreamingEmpty = message.status === "streaming" && !message.text && !message.reasoning;

  if (isUser) {
    return (
      <div className="animate-fade-in flex justify-end">
        <div className="max-w-[75%] rounded-2xl bg-primary px-4 py-2.5 text-sm text-primary-foreground">
          <p className="whitespace-pre-wrap">{message.text}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="animate-fade-in flex gap-3">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-primary/10 text-primary">
        <Sparkles size={14} />
      </div>
      <div className="min-w-0 flex-1">
        {message.reasoning && (
          <ReasoningBlock
            reasoning={message.reasoning}
            streaming={message.status === "streaming" && !message.text}
          />
        )}
        {message.status === "error" ? (
          <div className="flex items-center gap-1.5 text-sm text-destructive">
            <AlertTriangle size={14} />
            {message.text}
          </div>
        ) : isStreamingEmpty ? (
          <TypingDots />
        ) : (
          <Markdown text={message.text} />
        )}
      </div>
    </div>
  );
}
