import { useState } from "react";
import { ChevronDown, Sparkles } from "lucide-react";
import { cn } from "@/lib/utils";

interface ReasoningBlockProps {
  reasoning: string;
  streaming: boolean;
}

export function ReasoningBlock({ reasoning, streaming }: ReasoningBlockProps) {
  const [open, setOpen] = useState(true);
  if (!reasoning) return null;

  return (
    <div className="mb-2">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground"
      >
        <Sparkles size={12} className={cn(streaming && "animate-pulse")} />
        {streaming ? "Reasoning…" : "Reasoning"}
        <ChevronDown size={13} className={cn("transition-transform", !open && "-rotate-90")} />
      </button>
      {open && (
        <p className="scrollbar-thin mt-1.5 max-h-48 overflow-y-auto whitespace-pre-wrap text-xs leading-relaxed text-muted-foreground">
          {reasoning}
        </p>
      )}
    </div>
  );
}
