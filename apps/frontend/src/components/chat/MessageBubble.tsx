import { useState } from "react";
import { AlertTriangle, Check, Copy, Sparkles } from "lucide-react";
import { Markdown } from "@/components/chat/Markdown";
import { ThinkingBlock } from "@/components/chat/ThinkingBlock";
import type { ChatMessage, MessagePart } from "@/types/chat";

interface MessageBubbleProps {
  message: ChatMessage;
}

type Segment = { kind: "thinking"; steps: MessagePart[] } | { kind: "text"; part: MessagePart };

/** Groups consecutive reasoning/tool_call steps into one "Thinking" segment; text parts stay standalone. */
function groupParts(parts: MessagePart[]): Segment[] {
  const segments: Segment[] = [];
  for (const part of parts) {
    if (part.type === "text") {
      segments.push({ kind: "text", part });
      continue;
    }
    const last = segments[segments.length - 1];
    if (last?.kind === "thinking") {
      last.steps.push(part);
    } else {
      segments.push({ kind: "thinking", steps: [part] });
    }
  }
  return segments;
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
  const parts = message.parts ?? [];
  const isStreamingEmpty = message.status === "streaming" && parts.length === 0;
  const [copied, setCopied] = useState(false);

  async function copyMessage() {
    try {
      await navigator.clipboard.writeText(message.text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  }

  if (isUser) {
    return (
      <div className="group animate-fade-in flex flex-col items-end">
        <div className="max-w-[75%] select-text rounded-2xl bg-primary px-4 py-2.5 text-sm text-primary-foreground">
          <p className="select-text cursor-text whitespace-pre-wrap">{message.text}</p>
        </div>
        <button
          type="button"
          onClick={copyMessage}
          aria-label={copied ? "Copied question" : "Copy question"}
          className="mr-1 mt-1 rounded-md p-1 text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-foreground focus-visible:opacity-100 focus-visible:outline-none group-hover:opacity-100"
        >
          {copied ? <Check size={14} /> : <Copy size={14} />}
        </button>
      </div>
    );
  }

  const segments = groupParts(parts);

  return (
    <div className="animate-fade-in flex gap-3">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-primary/10 text-primary">
        <Sparkles size={14} />
      </div>
      <div className="min-w-0 flex-1 select-text space-y-2">
        {message.status === "error" ? (
          <div className="flex items-center gap-1.5 text-sm text-destructive">
            <AlertTriangle size={14} />
            {message.text}
          </div>
        ) : isStreamingEmpty ? (
          <TypingDots />
        ) : (
          segments.map((segment, index) => {
            const isLastSegment = index === segments.length - 1;
            const stillActive = message.status === "streaming" && isLastSegment;

            if (segment.kind === "thinking") {
              return (
                <ThinkingBlock
                  key={segment.steps[0].id}
                  steps={segment.steps}
                  active={stillActive}
                  messageDone={message.status !== "streaming"}
                />
              );
            }
            return <Markdown key={segment.part.id} text={segment.part.text} />;
          })
        )}
      </div>
    </div>
  );
}
