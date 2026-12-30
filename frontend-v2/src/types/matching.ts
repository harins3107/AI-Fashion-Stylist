import type { ShoppingProductItem, RetailerSearchStatus } from "./shopping"

export interface UncertainAttribute {
  value: string | null
  confidence: number
  uncertain: boolean
  note?: string | null
}

export interface ImageQualityDiagnostics {
  width: number
  height: number
  blur_score: number
  is_blurry: boolean
  mean_brightness: number
  lighting_quality: "good" | "low_light" | "overexposed" | string
  multiple_garments_detected: boolean
  estimated_garment_regions: number
  warnings: string[]
}

export interface GarmentAnalysis {
  garment_id: string
  source_type: "upload" | "wardrobe" | string
  title: string
  main_category: string
  subcategory?: string | null
  primary_color: string
  primary_color_hex?: string | null
  secondary_colors: string[]
  pattern: string
  fabric_appearance: UncertainAttribute
  silhouette?: string | null
  neckline?: string | null
  sleeve_type?: string | null
  length?: string | null
  embellishments: string[]
  formality: string
  style: string
  cultural_context: string
  suitable_occasions: string[]
  overall_confidence: number
  uncertain_attributes: string[]
  quality?: ImageQualityDiagnostics | null
  visual_representation?: Record<string, any>
  provider: string
  model: string
  fallback_used: boolean
  latency_ms: number
  notes: string[]
}

export interface StylingSpecification {
  raw_request: string
  required_categories: string[]
  occasion?: string | null
  style?: string | null
  color_preferences: string[]
  color_harmony_preference: string
  budget_min_inr?: number | null
  budget_max_inr?: number | null
  budget_scope: "per_item" | "total_outfit" | string
  comfort_constraints: string[]
  excluded_colors: string[]
  excluded_styles: string[]
  preferred_retailers: string[]
  personalization_notes: string[]
  needs_clarification: boolean
  clarification_question?: string | null
  conflict_notes: string[]
  provider: string
  model: string
  fallback_used: boolean
}

export interface CompatibilityBreakdown {
  color_harmony: number
  style_compatibility: number
  occasion_compatibility: number
  visual_compatibility: number
  personal_profile_fit: number
  user_preferences: number
  budget_availability: number
  weights_used: Record<string, number>
  harmony_rule: string
  hard_constraints_passed: boolean
  silhouette_compatibility?: number | null
  fabric_compatibility?: number | null
  outfit_compatibility_score?: number | null
  occasion_context_score?: number | null
  personal_preference_score?: number | null
  confidence_score?: number | null
  conflict_flags?: string[]
  engine_version?: string
}

export interface WholeOutfitEvaluation {
  outfit_id?: string
  label?: string
  engine_version?: string
  overall_score: number
  outfit_compatibility_score: number
  occasion_context_score: number
  personal_preference_score: number
  color_harmony_score: number
  silhouette_coordination_score: number
  fabric_coordination_score: number
  pattern_coordination_score?: number
  footwear_accessory_score?: number
  confidence_score: number
  accessory_impact?: number | null
  hard_constraints_passed: boolean
  conflicts: string[]
  strengths: string[]
  explanation: string
  styling_tip?: string | null
  total_estimated_price_inr?: number | null
  recommended_combination?: Array<{
    target_category: string
    product_id?: string
    title?: string
    formatted_price?: string
    price?: number | null
    retailer?: string
    retailer_id?: string
    product_url?: string
    image_url?: string
  }>
}

export interface MatchedProductRecommendation {
  product: ShoppingProductItem
  target_category: string
  compatibility_score: number
  breakdown: CompatibilityBreakdown
  why_it_matches: string
  styling_tip?: string | null
  cautions: string[]
}

export interface MatchCustomizationsInput {
  required_categories?: string[]
  occasion?: string
  style?: string
  color_preferences?: string[]
  color_harmony_preference?: string
  budget_min_inr?: number | null
  budget_max_inr?: number | null
  comfort_constraints?: string[]
  excluded_colors?: string[]
  excluded_styles?: string[]
  preferred_retailers?: string[]
}

export interface MatchRecommendationResponse {
  ok: boolean
  session_id: string
  garment_analysis?: GarmentAnalysis | null
  styling_spec?: StylingSpecification | null
  profile_summary?: {
    profile_available?: boolean
    signals_applied?: string[]
    palette_name?: string | null
    undertone_code?: string | null
    face_shape?: string | null
    body_proportion?: string | null
    suggestions?: string[]
    override_note?: string
  }
  recommendations_by_category: Record<string, MatchedProductRecommendation[]>
  all_recommendations: MatchedProductRecommendation[]
  search_queries_used: Record<string, string>
  retailer_statuses: Array<RetailerSearchStatus & { target_category?: string }>
  outfit_presentation?: {
    headline?: string
    styling_overview?: string
    color_story?: string
    profile_note?: string | null
  }
  whole_outfit_evaluation?: WholeOutfitEvaluation | null
  recommended_outfits?: WholeOutfitEvaluation[]
  knowledge_topics_applied?: string[]
  alternatives_offset: number
  has_more_alternatives: boolean
  ai_metadata?: Record<string, any>
  error?: string
  error_code?: string
}

export type MatchFeedbackType =
  | "like"
  | "dislike"
  | "save_outfit"
  | "choose_preferred_outfit"
  | "request_alternatives"
  | "reject_recommendation"
  | "fit_comfort_mismatch"
  | "color_style_unsuitable"
