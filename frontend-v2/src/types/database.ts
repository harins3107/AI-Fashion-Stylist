// ==============================================================================
// Database Types for Supabase PostgreSQL Schema
// ==============================================================================

export type Json =
  | string
  | number
  | boolean
  | null
  | { [key: string]: Json | undefined }
  | Json[]

export interface ProfileRecord {
  id: string
  display_name: string | null
  avatar_path: string | null
  onboarding_completed: boolean
  created_at: string
  updated_at: string
}

export interface UserPreferencesRecord {
  id: string
  user_id: string
  preferred_styles: string[]
  favorite_colors: string[]
  clothing_sizes: {
    top?: string
    bottom?: string
    shoes?: string
    dress?: string
    outerwear?: string
  } & Record<string, any>
  fit_preferences: string[]
  preferred_occasions: string[]
  preferred_seasons: string[]
  budget_tier: string
  shopping_preferences: Record<string, any>
  accessibility_preferences: Record<string, any>
  created_at: string
  updated_at: string
}

export type MediaAssetCategory =
  | 'profile'
  | 'body_analysis'
  | 'face_analysis'
  | 'skin_tone'
  | 'skin_analysis'
  | 'wardrobe'
  | 'try_on'

export interface MediaAssetRecord {
  id: string
  user_id: string
  bucket_name: string
  object_path: string
  category: MediaAssetCategory
  mime_type: string
  file_size: number
  width: number | null
  height: number | null
  created_at: string
}

export type AnalysisType = 'face' | 'body' | 'full' | 'skin' | 'skin_tone'

export interface AnalysisResultRecord {
  id: string
  user_id: string
  analysis_type: AnalysisType
  media_asset_id: string | null
  classification: string | null
  measurements: Record<string, any>
  recommendations: Record<string, any>
  raw_output: Record<string, any>
  model_version: string | null
  created_at: string
}

export interface WardrobeItemRecord {
  id: string
  user_id: string
  name: string
  category: string
  subcategory: string | null
  media_asset_id: string | null
  colors: string[]
  brand: string | null
  description: string | null
  seasons: string[]
  occasions: string[]
  is_favorite: boolean
  purchase_info: Record<string, any>
  created_at: string
  updated_at: string
}

export interface OutfitRecord {
  id: string
  user_id: string
  name: string
  description: string | null
  occasions: string[]
  seasons: string[]
  style_tags: string[]
  cover_media_asset_id: string | null
  is_favorite: boolean
  created_at: string
  updated_at: string
}

export interface OutfitItemRecord {
  id: string
  outfit_id: string
  wardrobe_item_id: string
  role: string | null
  item_order: number
  created_at: string
}

export interface ConversationRecord {
  id: string
  user_id: string
  title: string
  metadata: Record<string, any>
  created_at: string
  updated_at: string
}

export interface ChatMessageRecord {
  id: string
  conversation_id: string
  user_id: string
  role: 'user' | 'assistant' | 'system'
  content: string
  metadata: Record<string, any>
  created_at: string
}

export type TryOnStatus = 'pending' | 'processing' | 'completed' | 'failed'

export interface TryOnRequestRecord {
  id: string
  user_id: string
  person_media_asset_id: string | null
  garment_media_asset_id: string | null
  wardrobe_item_id: string | null
  status: TryOnStatus
  result_media_asset_id: string | null
  error_message: string | null
  created_at: string
  updated_at: string
}
