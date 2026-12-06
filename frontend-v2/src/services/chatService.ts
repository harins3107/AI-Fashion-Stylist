import { supabase, isSupabaseConfigured } from '../lib/supabase'
import type { ConversationRecord, ChatMessageRecord } from '../types/database'
import type { StylistMessage } from '../types/stylist'

/**
 * Maps database message record to UI StylistMessage format.
 */
function mapRecordToStylistMessage(record: ChatMessageRecord): StylistMessage {
  return {
    id: record.id,
    sender: record.role === 'user' ? 'user' : 'stylist',
    content: record.content,
    timestamp: new Date(record.created_at).toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
    }),
    tags: record.metadata?.tags || undefined,
    suggestedLookTitle: record.metadata?.suggestedLookTitle || undefined,
    palette: record.metadata?.palette || undefined,
  }
}

/**
 * Retrieve or create an active consultation conversation for the user.
 */
export async function getOrCreateConversation(
  userId: string,
  title: string = 'Atelier Consultation'
): Promise<{ conversation: ConversationRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { conversation: null, error: null }
  }

  try {
    // 1. Look for existing conversation
    const { data: existing, error: fetchError } = await supabase
      .from('conversations')
      .select('*')
      .eq('user_id', userId)
      .order('updated_at', { ascending: false })
      .limit(1)
      .maybeSingle()

    if (fetchError) throw fetchError
    if (existing) return { conversation: existing, error: null }

    // 2. Create new conversation if none exists
    const { data: created, error: createError } = await supabase
      .from('conversations')
      .insert({
        user_id: userId,
        title,
        metadata: { client: 'frontend-v2' },
      })
      .select()
      .single()

    if (createError) throw createError
    return { conversation: created, error: null }
  } catch (err: any) {
    console.error('Error in getOrCreateConversation:', err)
    return { conversation: null, error: err }
  }
}

/**
 * Fetch chronological messages for a conversation.
 */
export async function getConversationMessages(
  conversationId: string
): Promise<{ messages: StylistMessage[]; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { messages: [], error: null }
  }

  try {
    const { data, error } = await supabase
      .from('chat_messages')
      .select('*')
      .eq('conversation_id', conversationId)
      .order('created_at', { ascending: true })

    if (error) throw error

    const mapped = (data || []).map(mapRecordToStylistMessage)
    return { messages: mapped, error: null }
  } catch (err: any) {
    console.error('Error fetching chat messages:', err)
    return { messages: [], error: err }
  }
}

/**
 * Save a message into Supabase.
 */
export async function saveChatMessage(
  userId: string,
  conversationId: string,
  role: 'user' | 'assistant' | 'system',
  content: string,
  metadata: Record<string, any> = {}
): Promise<{ message: ChatMessageRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { message: null, error: new Error('Supabase is not configured.') }
  }

  try {
    const { data, error } = await supabase
      .from('chat_messages')
      .insert({
        user_id: userId,
        conversation_id: conversationId,
        role,
        content,
        metadata,
      })
      .select()
      .single()

    if (error) throw error

    // Update conversation timestamp
    await supabase
      .from('conversations')
      .update({ updated_at: new Date().toISOString() })
      .eq('id', conversationId)

    return { message: data, error: null }
  } catch (err: any) {
    console.error('Error saving chat message:', err)
    return { message: null, error: err }
  }
}
