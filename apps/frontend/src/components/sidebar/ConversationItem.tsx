import { useEffect, useRef, useState } from "react";
import { Check, Pencil, Trash2, X } from "lucide-react";
import { cn } from "@/lib/utils";
import type { Conversation } from "@/types/chat";

interface ConversationItemProps {
  conversation: Conversation;
  active: boolean;
  onSelect: () => void;
  onRename: (title: string) => void;
  onDelete: () => void;
}

export function ConversationItem({
  conversation,
  active,
  onSelect,
  onRename,
  onDelete,
}: ConversationItemProps) {
  const [isRenaming, setIsRenaming] = useState(false);
  const [draftTitle, setDraftTitle] = useState(conversation.title);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (isRenaming) {
      inputRef.current?.focus();
      inputRef.current?.select();
    }
  }, [isRenaming]);

  function commitRename() {
    onRename(draftTitle);
    setIsRenaming(false);
  }

  function cancelRename() {
    setDraftTitle(conversation.title);
    setIsRenaming(false);
  }

  if (isRenaming) {
    return (
      <div className="flex items-center gap-1 rounded-lg bg-muted px-2 py-1.5">
        <input
          ref={inputRef}
          value={draftTitle}
          onChange={(e) => setDraftTitle(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") commitRename();
            if (e.key === "Escape") cancelRename();
          }}
          className="min-w-0 flex-1 bg-transparent text-sm text-foreground outline-none"
        />
        <button
          type="button"
          onClick={commitRename}
          aria-label="Save name"
          className="cursor-pointer rounded p-1 text-muted-foreground hover:text-foreground"
        >
          <Check size={14} />
        </button>
        <button
          type="button"
          onClick={cancelRename}
          aria-label="Cancel rename"
          className="cursor-pointer rounded p-1 text-muted-foreground hover:text-foreground"
        >
          <X size={14} />
        </button>
      </div>
    );
  }

  return (
    <div
      className={cn(
        "group relative flex items-center rounded-lg transition-colors",
        active ? "bg-selected" : "hover:bg-muted/70",
      )}
    >
      <button
        type="button"
        onClick={onSelect}
        className="min-w-0 flex-1 cursor-pointer truncate px-2.5 py-2 text-left text-sm text-foreground"
        title={conversation.title}
      >
        {conversation.title}
      </button>

      <div
        className={cn(
          "flex shrink-0 items-center gap-0.5 pr-1.5 opacity-0 transition-opacity",
          "group-hover:opacity-100 group-focus-within:opacity-100",
        )}
      >
        <button
          type="button"
          onClick={() => setIsRenaming(true)}
          aria-label="Rename chat"
          className="cursor-pointer rounded p-1.5 text-muted-foreground hover:bg-background hover:text-foreground"
        >
          <Pencil size={13} />
        </button>
        <button
          type="button"
          onClick={onDelete}
          aria-label="Delete chat"
          className="cursor-pointer rounded p-1.5 text-muted-foreground hover:bg-background hover:text-destructive"
        >
          <Trash2 size={13} />
        </button>
      </div>
    </div>
  );
}
