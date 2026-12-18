import { useEffect, useState } from "react";
import { ChevronDown, Loader2, Sparkles, Wrench } from "lucide-react";
import { Markdown } from "@/components/chat/Markdown";
import { cn } from "@/lib/utils";
import type { MessagePart } from "@/types/chat";

interface ThinkingBlockProps {
  steps: MessagePart[];
  /** This segment is currently receiving new reasoning/tool-call chunks. */
  active: boolean;
  /** The assistant message has finished streaming entirely (final answer included). */
  messageDone: boolean;
}

export function ThinkingBlock({ steps, active, messageDone }: ThinkingBlockProps) {
  const [open, setOpen] = useState(active);

  // Auto-expand the moment this segment starts receiving chunks, and
  // auto-collapse once the whole answer has finished streaming.
  useEffect(() => {
    if (active) setOpen(true);
    else if (messageDone) setOpen(false);
  }, [active, messageDone]);

  if (steps.length === 0) return null;

  return (
    <div className="mb-2">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground"
      >
        <Sparkles size={12} className={cn(active && "animate-pulse")} />
        {active ? "Thinking…" : "Thinking"}
        <ChevronDown size={13} className={cn("transition-transform", !open && "-rotate-90")} />
      </button>
      {open && (
        <div className="scrollbar-none mt-1.5 max-h-64 space-y-2 overflow-y-auto border-l-2 border-border pl-3">
          {steps.map((step, index) => {
            const isLastStep = index === steps.length - 1;
            if (step.type === "tool_call") {
              return (
                <div
                  key={step.id}
                  className={cn(
                    "flex w-fit items-center gap-1.5 text-xs text-muted-foreground",
                    active && isLastStep && "text-foreground",
                  )}
                >
                  {active && isLastStep ? <Loader2 size={12} className="animate-spin" /> : <Wrench size={12} />}
                  {step.text}
                </div>
              );
            }
            return (
              <div key={step.id} className="text-xs leading-relaxed text-muted-foreground [&_*]:text-xs [&_*]:text-muted-foreground">
                <Markdown text={step.text} />
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
