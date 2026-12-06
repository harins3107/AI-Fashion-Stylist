import React, { useState, useRef, useEffect } from "react"
import {
  Send,
  Sparkles,
  User,
  Lightbulb,
  AlertCircle,
} from "lucide-react"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { AiModelStatus } from "../components/shared/AiModelStatus"
import {
  INITIAL_STYLIST_MESSAGES,
  SUGGESTED_STYLIST_PROMPTS,
} from "../data/mockData"
import { getStoredProfile, sendStylistChat } from "../services/api"
import type { StylistMessage } from "../types/stylist"
import type { WardrobeItem } from "../types/wardrobe"
import { useAuth } from "../context/AuthContext"
import {
  getOrCreateConversation,
  getConversationMessages,
  saveChatMessage,
} from "../services/chatService"
import { getWardrobeItems } from "../services/wardrobeService"

export const StylistPage: React.FC = () => {
  const { user, session, profile: userProfile, preferences, isAuthenticated, isConfigured } = useAuth()
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [messages, setMessages] = useState<StylistMessage[]>(INITIAL_STYLIST_MESSAGES)
  const [inputQuery, setInputQuery] = useState("")
  const [isTyping, setIsTyping] = useState(false)
  const [activeModel, setActiveModel] = useState<string>("qwen3.5:4b")
  const [wardrobePieces, setWardrobePieces] = useState<WardrobeItem[]>([])
  const messagesEndRef = useRef<HTMLDivElement | null>(null)

  const { profile } = getStoredProfile()
  const faceShape = profile?.face_analysis?.face_shape?.category || undefined
  const bodyType = profile?.body_analysis?.proportion_analysis?.category || undefined
  const skinTone = profile?.face_analysis?.skin_tone || undefined

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }

  // Load wardrobe items from Supabase when authenticated
  useEffect(() => {
    async function loadWardrobe() {
      if (!isAuthenticated || !user || !isConfigured) return
      try {
        const { items } = await getWardrobeItems(user.id)
        if (items && items.length > 0) {
          setWardrobePieces(items)
        }
      } catch (err) {
        console.warn("Could not load wardrobe items for stylist context:", err)
      }
    }
    loadWardrobe()
  }, [isAuthenticated, user, isConfigured])

  // Load active conversation & history from Supabase
  useEffect(() => {
    async function loadChatHistory() {
      if (!isAuthenticated || !user || !isConfigured) return

      try {
        const { conversation } = await getOrCreateConversation(user.id)
        if (conversation) {
          setConversationId(conversation.id)
          const { messages: dbMsgs } = await getConversationMessages(conversation.id)
          if (dbMsgs.length > 0) {
            setMessages(dbMsgs)
          }
        }
      } catch (err) {
        console.error("Failed to load chat history:", err)
      }
    }

    loadChatHistory()
  }, [isAuthenticated, user, isConfigured])

  useEffect(() => {
    scrollToBottom()
  }, [messages, isTyping])

  const handleSendPrompt = async (promptText: string) => {
    const text = promptText.trim()
    if (!text || isTyping) return

    const userMsg: StylistMessage = {
      id: `usr-${Date.now()}`,
      sender: "user",
      content: text,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    }

    setMessages((prev) => [...prev, userMsg])
    setInputQuery("")

    // If user is not authenticated, require login for local AI
    if (!isAuthenticated || !session?.access_token) {
      const authNotice: StylistMessage = {
        id: `notice-${Date.now()}`,
        sender: "stylist",
        content: "To consult your private AI Stylist powered by local Qwen 3.5 and incorporate your saved wardrobe & profile, please sign in or create an account.",
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        tags: ["Authentication Required"],
      }
      setMessages((prev) => [...prev, authNotice])
      return
    }

    setIsTyping(true)

    // Save user message to Supabase
    if (user && isConfigured && conversationId) {
      await saveChatMessage(user.id, conversationId, "user", text, {
        source: "stylist_consultation",
      })
    }

    // Prepare contextual conversation history (last 8 messages for token efficiency)
    const historyPayload = messages
      .slice(-8)
      .map((m) => ({
        role: (m.sender === "stylist" ? "assistant" : "user") as "assistant" | "user",
        content: m.content,
      }))
    historyPayload.push({ role: "user", content: text })

    // Build real user context
    const userContext = {
      name: userProfile?.display_name || user?.email?.split("@")[0] || "Client",
      face_shape: faceShape,
      body_type: bodyType,
      skin_tone: skinTone ? {
        shade: skinTone.individual_typology_angle?.category,
        undertone: skinTone.undertone?.indicative_undertone,
      } : undefined,
      preferred_styles: preferences?.preferred_styles || [],
      preferred_occasions: preferences?.preferred_occasions || [],
      wardrobe_items: wardrobePieces.map((w) => ({
        name: w.name,
        category: w.category,
        colors: (w as any).colors || (w.color ? [w.color] : ["Neutral"]),
        brand: w.brand,
      })),
    }

    try {
      const result = await sendStylistChat(
        {
          messages: historyPayload,
          user_context: userContext,
        },
        session.access_token
      )

      setIsTyping(false)

      if (result.ok && result.reply) {
        if (result.model) setActiveModel(result.model)

        // Find mentioned wardrobe items to attach
        const lowerReply = result.reply.toLowerCase()
        const matchedItems = wardrobePieces.filter((item) =>
          lowerReply.includes(item.name.toLowerCase())
        ).slice(0, 3)

        const stylistReply: StylistMessage = {
          id: `sty-${Date.now()}`,
          sender: "stylist",
          content: result.reply,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          recommendedItems: matchedItems.length > 0 ? matchedItems : undefined,
          tags: [`Model: ${result.model || activeModel}`, "Local Qwen 3.5"],
        }

        setMessages((prev) => [...prev, stylistReply])

        // Persist assistant message into Supabase
        if (user && isConfigured && conversationId) {
          await saveChatMessage(user.id, conversationId, "assistant", result.reply, {
            model: result.model || activeModel,
            matched_items_count: matchedItems.length,
          })
        }
      } else {
        // Honest error reporting — never replace failed responses with fake text
        const errorReply: StylistMessage = {
          id: `err-${Date.now()}`,
          sender: "stylist",
          content: `Stylist Service Notice: ${result.error || "Unable to contact local Qwen model. Please verify Ollama is running."}`,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          tags: ["Connection Error"],
        }
        setMessages((prev) => [...prev, errorReply])
      }
    } catch (err: any) {
      setIsTyping(false)
      const errorReply: StylistMessage = {
        id: `err-${Date.now()}`,
        sender: "stylist",
        content: `Error contacting local AI: ${err.message || err}. Ensure backend server is running on port 5000 and Ollama is active.`,
        timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        tags: ["Error"],
      }
      setMessages((prev) => [...prev, errorReply])
    }
  }

  return (
    <div className="space-y-6 max-w-4xl mx-auto animate-in fade-in duration-300">
      <SectionHeading
        eyebrow="Conversational Fashion Intelligence"
        title="AI <i>Stylist</i>"
        subtitle="Consult your virtual atelier advisor for occasion dressing, color harmony, and silhouette recommendations tailored to your proportions."
        italicAccents
      />

      {/* Real Model Status Indicator */}
      <AiModelStatus className="mb-2" />

      {/* Chat Container */}
      <div className="rounded-2xl border border-[#E6E0D4] bg-white shadow-sm flex flex-col h-[650px] overflow-hidden">
        {/* Messages Stream */}
        <div className="flex-1 p-6 overflow-y-auto space-y-6 bg-[#FAF7F1]/30">
          {messages.map((msg) => {
            const isUser = msg.sender === "user"
            const isError = msg.tags?.includes("Connection Error") || msg.tags?.includes("Error")

            return (
              <div
                key={msg.id}
                className={`flex gap-3.5 ${isUser ? "flex-row-reverse" : "flex-row"}`}
              >
                {/* Avatar */}
                <div
                  className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 text-xs font-semibold ${
                    isUser
                      ? "bg-[#211D22] text-white"
                      : isError
                      ? "bg-rose-900 text-white"
                      : "bg-[#842D40] text-white shadow-sm"
                  }`}
                >
                  {isUser ? (
                    <User className="w-4 h-4" />
                  ) : isError ? (
                    <AlertCircle className="w-4 h-4" />
                  ) : (
                    <Sparkles className="w-4 h-4" />
                  )}
                </div>

                {/* Message Content */}
                <div className={`space-y-3 max-w-[85%] sm:max-w-[75%]`}>
                  <div
                    className={`p-4 rounded-2xl text-sm leading-relaxed shadow-sm ${
                      isUser
                        ? "bg-[#842D40] text-white rounded-tr-none"
                        : isError
                        ? "bg-rose-950/20 border border-rose-900/40 text-rose-200 rounded-tl-none"
                        : "bg-white border border-[#E6E0D4] text-[#211D22] rounded-tl-none whitespace-pre-line"
                    }`}
                  >
                    <p>{msg.content}</p>
                    <div
                      className={`text-[10px] mt-2 text-right ${
                        isUser ? "text-white/70" : "text-[#766E79]"
                      }`}
                    >
                      {msg.timestamp}
                    </div>
                  </div>

                  {/* Recommendation Card Attachment if items matched */}
                  {msg.recommendedItems && msg.recommendedItems.length > 0 && (
                    <div className="p-4 rounded-2xl bg-white border border-[#E6E0D4] shadow-sm space-y-3">
                      <div className="flex items-center justify-between">
                        <span className="font-serif text-sm font-semibold text-[#842D40]">
                          {msg.suggestedLookTitle || "Wardrobe Capsule Matches"}
                        </span>
                        <Badge variant="rose" className="text-[10px]">
                          Matched from Your Closet
                        </Badge>
                      </div>

                      <div className="grid grid-cols-3 gap-2">
                        {msg.recommendedItems.map((item) => (
                          <div
                            key={item.id}
                            className="aspect-[3/4] rounded-lg overflow-hidden bg-[#FAF7F1] border border-[#E6E0D4] relative group"
                          >
                            {item.image ? (
                              <img
                                src={item.image}
                                alt={item.name}
                                className="w-full h-full object-cover group-hover:scale-105 transition-transform"
                              />
                            ) : (
                              <div className="w-full h-full flex items-center justify-center text-xs text-stone-400 p-2 text-center bg-stone-900/40">
                                {item.name}
                              </div>
                            )}
                            <div className="absolute inset-x-0 bottom-0 p-1 bg-black/60 backdrop-blur-xs text-[10px] text-white truncate">
                              {item.name}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Message Tags */}
                  {msg.tags && msg.tags.length > 0 && !isUser && (
                    <div className="flex items-center gap-1.5 flex-wrap">
                      {msg.tags.map((tag, tIdx) => (
                        <span
                          key={tIdx}
                          className="text-[10px] px-2 py-0.5 rounded-full bg-stone-100 dark:bg-stone-800 text-stone-600 dark:text-stone-400 border border-stone-200 dark:border-stone-700"
                        >
                          {tag}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )
          })}

          {/* Typing Indicator */}
          {isTyping && (
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-full bg-[#842D40] text-white flex items-center justify-center shrink-0">
                <Sparkles className="w-4 h-4" />
              </div>
              <div className="p-3.5 rounded-2xl bg-white border border-[#E6E0D4] rounded-tl-none flex items-center gap-1.5 text-[#766E79]">
                <div className="w-2 h-2 rounded-full bg-[#842D40] animate-bounce" />
                <div className="w-2 h-2 rounded-full bg-[#842D40] animate-bounce [animation-delay:0.2s]" />
                <div className="w-2 h-2 rounded-full bg-[#842D40] animate-bounce [animation-delay:0.4s]" />
                <span className="text-xs ml-1 font-medium">Qwen 3.5 is formulating advice...</span>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Suggested Prompts Shelf */}
        <div className="px-4 py-2 bg-[#FAF7F1] border-t border-[#E6E0D4] flex items-center gap-2 overflow-x-auto scrollbar-none">
          <Lightbulb className="w-3.5 h-3.5 text-[#842D40] shrink-0" />
          {SUGGESTED_STYLIST_PROMPTS.map((prompt, idx) => (
            <button
              key={idx}
              onClick={() => handleSendPrompt(prompt)}
              disabled={isTyping}
              className="px-3 py-1 rounded-full text-xs bg-white border border-[#E6E0D4] text-[#766E79] hover:text-[#211D22] hover:border-[#842D40] whitespace-nowrap transition-colors cursor-pointer shrink-0 disabled:opacity-50"
            >
              {prompt}
            </button>
          ))}
        </div>

        {/* Input Bar */}
        <div className="p-4 bg-white border-t border-[#E6E0D4] flex items-center gap-3">
          <input
            type="text"
            placeholder={
              !isAuthenticated
                ? "Please sign in to converse with your local AI Stylist..."
                : "Ask your stylist (e.g. 'Recommend an outfit for a casual college day')..."
            }
            value={inputQuery}
            onChange={(e) => setInputQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && handleSendPrompt(inputQuery)}
            disabled={isTyping}
            className="flex-1 px-4 py-2.5 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] placeholder-[#766E79] focus:outline-none focus:ring-2 focus:ring-[#842D40] disabled:opacity-60"
          />
          <Button
            variant="burgundy"
            onClick={() => handleSendPrompt(inputQuery)}
            disabled={!inputQuery.trim() || isTyping}
            className="h-10 px-4"
          >
            <Send className="w-4 h-4" />
          </Button>
        </div>
      </div>
    </div>
  )
}
