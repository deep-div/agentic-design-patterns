import { useEffect, useRef, useState } from "react";
import { Check, Pencil, Pin, PinOff, Trash2, X } from "lucide-react";
import { cn } from "@/lib/utils";
import type { Conversation } from "@/types/chat";

interface ConversationItemProps {
  conversation: Conversation;
  active: boolean;
  onSelect: () => void;
  onRename: (title: string) => void;
  onDelete: () => void;
  onTogglePin: () => void;
}

export function ConversationItem({
  conversation,
  active,
  onSelect,
  onRename,
  onDelete,
  onTogglePin,
}: ConversationItemProps) {
  const [isRenaming, setIsRenaming] = useState(false);
  const [draftTitle, setDraftTitle] = useState(conversation.title);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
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
        active ? "bg-muted" : "hover:bg-muted/70",
      )}
    >
      <button
        type="button"
        onClick={onSelect}
        className="min-w-0 flex-1 cursor-pointer truncate px-2.5 py-2 text-left text-sm text-foreground"
        title={conversation.title}
      >
        {conversation.pinned && <Pin size={11} className="mr-1.5 inline-block shrink-0 text-primary" />}
        {conversation.title}
      </button>

      <div
        className={cn(
          "flex shrink-0 items-center gap-0.5 pr-1.5 opacity-0 transition-opacity",
          "group-hover:opacity-100 group-focus-within:opacity-100",
          confirmingDelete && "opacity-100",
        )}
      >
        {!confirmingDelete && (
          <>
            <button
              type="button"
              onClick={onTogglePin}
              aria-label={conversation.pinned ? "Unpin chat" : "Pin chat"}
              className="cursor-pointer rounded p-1.5 text-muted-foreground hover:bg-background hover:text-foreground"
            >
              {conversation.pinned ? <PinOff size={13} /> : <Pin size={13} />}
            </button>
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
              onClick={() => setConfirmingDelete(true)}
              aria-label="Delete chat"
              className="cursor-pointer rounded p-1.5 text-muted-foreground hover:bg-background hover:text-destructive"
            >
              <Trash2 size={13} />
            </button>
          </>
        )}
        {confirmingDelete && (
          <>
            <button
              type="button"
              onClick={onDelete}
              className="cursor-pointer rounded bg-destructive px-1.5 py-1 text-[11px] font-medium text-destructive-foreground"
            >
              Delete
            </button>
            <button
              type="button"
              onClick={() => setConfirmingDelete(false)}
              aria-label="Cancel delete"
              className="cursor-pointer rounded p-1.5 text-muted-foreground hover:bg-background hover:text-foreground"
            >
              <X size={13} />
            </button>
          </>
        )}
      </div>
    </div>
  );
}
