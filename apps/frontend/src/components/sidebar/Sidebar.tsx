import { useMemo, useState } from "react";
import { ChevronDown, MessageSquarePlus, Search, Sparkles } from "lucide-react";
import { cn } from "@/lib/utils";
import { ThemeToggle } from "@/components/ThemeToggle";
import { ConversationItem } from "@/components/sidebar/ConversationItem";
import type { Theme } from "@/lib/storage";
import type { Conversation } from "@/types/chat";

interface SidebarProps {
  conversations: Conversation[];
  activeId: string | null;
  theme: Theme;
  onToggleTheme: () => void;
  onNewChat: () => void;
  onSelect: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;
}

export function Sidebar({
  conversations,
  activeId,
  theme,
  onToggleTheme,
  onNewChat,
  onSelect,
  onRename,
  onDelete,
}: SidebarProps) {
  const [query, setQuery] = useState("");
  const [recentCollapsed, setRecentCollapsed] = useState(false);

  const recent = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q ? conversations.filter((c) => c.title.toLowerCase().includes(q)) : conversations;
    return [...filtered].sort((a, b) => b.updatedAt - a.updatedAt);
  }, [conversations, query]);

  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-border bg-sidebar">
      <div className="flex items-center gap-2 px-4 pt-4 pb-2">
        <Sparkles size={18} className="text-primary" />
        <span className="text-sm font-semibold text-foreground">Agentic Chat</span>
      </div>

      <div className="px-3 pt-2">
        <button
          type="button"
          onClick={onNewChat}
          className="flex w-full cursor-pointer items-center gap-2 rounded-lg border border-border bg-card px-3 py-2 text-sm font-medium text-foreground shadow-sm transition-colors hover:bg-muted"
        >
          <MessageSquarePlus size={16} />
          New chat
        </button>
      </div>

      <div className="px-3 pt-5">
        <div className="flex items-center gap-2 rounded-lg border border-border bg-card px-2.5 py-1.5">
          <Search size={14} className="shrink-0 text-muted-foreground" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search chats"
            className="w-full min-w-0 bg-transparent text-sm text-foreground placeholder:text-muted-foreground focus:outline-none"
          />
        </div>
      </div>

      <div className="scrollbar-thin mt-5 flex-1 overflow-y-auto px-3 pb-3">
        <button
          type="button"
          onClick={() => setRecentCollapsed((v) => !v)}
          className="flex w-full cursor-pointer items-center gap-1 px-2 pb-3 text-xs font-medium text-muted-foreground hover:text-foreground"
        >
          <ChevronDown size={13} className={cn("transition-transform", recentCollapsed && "-rotate-90")} />
          Recent
        </button>

        {!recentCollapsed && (
          <div className="flex flex-col gap-0.5">
            {recent.map((c) => (
              <ConversationItem
                key={c.id}
                conversation={c}
                active={c.id === activeId}
                onSelect={() => onSelect(c.id)}
                onRename={(title) => onRename(c.id, title)}
                onDelete={() => onDelete(c.id)}
              />
            ))}
            {recent.length === 0 && (
              <p className="px-2 py-4 text-center text-xs text-muted-foreground">
                {query ? "No chats match your search." : "No conversations yet."}
              </p>
            )}
          </div>
        )}
      </div>

      <div className="border-t border-border p-2">
        <ThemeToggle theme={theme} onToggle={onToggleTheme} />
      </div>
    </aside>
  );
}
