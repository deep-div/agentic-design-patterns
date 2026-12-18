import { Sidebar } from "@/components/sidebar/Sidebar";
import { ChatView } from "@/components/chat/ChatView";
import { useConversations } from "@/hooks/useConversations";
import { useSendMessage } from "@/hooks/useSendMessage";
import { useTheme } from "@/hooks/useTheme";

export default function App() {
  const { theme, toggleTheme } = useTheme();
  const {
    conversations,
    activeConversation,
    activeId,
    createConversation,
    selectConversation,
    renameConversation,
    togglePin,
    deleteConversation,
    startExchange,
    patchAssistantMessage,
    appendMessagePart,
    finalizeAssistantText,
  } = useConversations();

  const { sendMessage, stop, isStreaming } = useSendMessage({
    activeId,
    createConversation,
    startExchange,
    appendMessagePart,
    finalizeAssistantText,
    patchAssistantMessage,
  });

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-background">
      <Sidebar
        conversations={conversations}
        activeId={activeId}
        theme={theme}
        onToggleTheme={toggleTheme}
        onNewChat={createConversation}
        onSelect={selectConversation}
        onRename={renameConversation}
        onDelete={deleteConversation}
        onTogglePin={togglePin}
      />
      <main className="flex min-w-0 flex-1 flex-col">
        <ChatView conversation={activeConversation} onSend={sendMessage} onStop={stop} isStreaming={isStreaming} />
      </main>
    </div>
  );
}
