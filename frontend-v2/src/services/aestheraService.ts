const API_BASE_URL = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "")

export interface AestheraDetectedPiece {
  piece_id: string
  part: string
  category: string
  colour: string
  colour_hex: string
  area_ratio: number
  tags: {
    fit: string
    fabric: string
    pattern: string
    mood: string
  }
  adapter_prediction?: {
    category: string
    category_confidence: number
    top3_categories: Array<{ category: string; confidence: number }>
    gender: string
    gender_confidence: number
    usage: string
    usage_confidence: number
    indian_wear_probability: number
    is_indian_wear: boolean
  } | null
  indian_wear_upgraded?: boolean
  crop_data_url?: string
}

export interface AestheraLookSummary {
  headline: string
  summary: string
  aesthetic_notes: string[]
  ai_provider: string
  ai_model: string
}

export interface AestheraHitlSuggestion {
  id: string
  type: "colour_clarification" | "colour_palette_twist" | "add_companion" | string
  title: string
  message: string
  piece_id?: string
  suggested_colour?: string
  suggested_colours?: string[]
  target_category?: string
  action_label?: string
}

export interface AestheraAnalyzeResponse {
  ok: boolean
  look_id?: string
  items?: AestheraDetectedPiece[]
  inferred_gender?: "women" | "men" | "unisex" | string
  inferred_usage?: string
  indian_wear_detected?: boolean
  hitl_suggestions?: AestheraHitlSuggestion[]
  models_used?: {
    segmenter: string
    backbone: string
    adapter: string
  }
  latency_ms?: number
  ai_look_summary?: AestheraLookSummary
  error?: string
}

export interface AestheraMatchVerification {
  verdict: "verified_match" | "partial_match" | "mismatch_warning" | string
  colour_match: boolean
  category_match: boolean
  pattern_match: boolean
  detected_colour: string
  detected_colour_hex: string
  detected_category: string
  detected_pattern: string
  colour_delta_e: number
  issues: string[]
}

export interface AestheraProductMatch {
  id: string
  title: string
  price: number
  formatted_price: string
  url: string
  image_url?: string | null
  source: string
  retailer_id: string
  brand?: string | null
  target_category: string
  closest: number
  yours: number
  match_label: string
  visual_reranked: boolean
  ai_reason?: string
  match_verification?: AestheraMatchVerification
}

export interface AestheraRouteResult {
  items: AestheraProductMatch[]
  total: number
  formatted_total: string
  within_budget: boolean
}

export interface AestheraOutfitExplanation {
  overall_summary: string
  route_explanations: {
    closest: string
    smart_budget: string
    your_version: string
  }
  piece_explanations: Record<string, string>
  styling_tips: string[]
  ai_provider: string
  ai_model: string
}

export interface AestheraHitlTuningProfile {
  blocked_count: number
  liked_count: number
  avoid_keywords: string[]
  positive_cues: string[]
  penalized_brands: string[]
  recent_reasons: string[]
}

export interface AestheraFeedbackResponse {
  ok: boolean
  is_negative?: boolean
  learned_adjustments?: string[]
  avoid_keywords_added?: string[]
  positive_cues_added?: string[]
  profile?: AestheraHitlTuningProfile
  error?: string
}

export interface AestheraRecommendResponse {
  ok: boolean
  look_id?: string
  closest: AestheraRouteResult | null
  smart_budget: AestheraRouteResult | null
  your_version: AestheraRouteResult | null
  missing: string[]
  candidates_by_category: Record<string, AestheraProductMatch[]>
  queries_used: Record<string, string>
  verification_summary?: {
    total_compared: number
    verified_matches: number
    partial_matches: number
    retailers_checked: string[]
    added_companions?: string[]
    applied_preferred_colors?: string[]
    applied_palette_colors?: string[]
  }
  hitl_suggestions?: AestheraHitlSuggestion[]
  hitl_tuning_profile?: AestheraHitlTuningProfile
  ai_explanation?: AestheraOutfitExplanation
  latency_ms?: number
  error?: string
}

export async function analyzeAestheraLook(imageDataUrl: string): Promise<AestheraAnalyzeResponse> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/aesthera/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: imageDataUrl }),
    })
    const data = await res.json().catch(() => null)
    if (!data) {
      return { ok: false, error: `AESTHÉRA analyze returned HTTP ${res.status}.` }
    }
    return data
  } catch (err: any) {
    return {
      ok: false,
      error: `Could not reach AESTHÉRA vision endpoint: ${err.message || err}. Ensure backend is running on port 5000.`,
    }
  }
}

export async function recommendAestheraOutfits(params: {
  lookId: string
  gender: string
  budget?: number | null
  preference?: string
  categories?: Record<string, string>
  tagOverrides?: Record<string, Record<string, string>>
  customizations?: Record<string, any> | null
  userContext?: Record<string, any> | null
  excludedProductIds?: string[]
  alternativesOffset?: number
  userId?: string | null
  perPieceLimit?: number
}): Promise<AestheraRecommendResponse> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/aesthera/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        look_id: params.lookId,
        gender: params.gender,
        budget: params.budget ?? null,
        preference: params.preference || "",
        categories: params.categories || {},
        tag_overrides: params.tagOverrides || {},
        customizations: params.customizations || undefined,
        user_context: params.userContext || undefined,
        excluded_product_ids: params.excludedProductIds || [],
        alternatives_offset: params.alternativesOffset ?? 0,
        user_id: params.userId || undefined,
        per_piece_limit: params.perPieceLimit ?? 16,
      }),
    })
    const data = await res.json().catch(() => null)
    if (!data) {
      return {
        ok: false,
        closest: null,
        smart_budget: null,
        your_version: null,
        missing: [],
        candidates_by_category: {},
        queries_used: {},
        error: `AESTHÉRA recommend returned HTTP ${res.status}.`,
      }
    }
    return data
  } catch (err: any) {
    return {
      ok: false,
      closest: null,
      smart_budget: null,
      your_version: null,
      missing: [],
      candidates_by_category: {},
      queries_used: {},
      error: `AESTHÉRA recommendation failed: ${err.message || err}`,
    }
  }
}

export async function submitAestheraFeedback(params: {
  productId: string
  productTitle: string
  feedbackType: string
  reasonNote?: string
  productUrl?: string
  imageUrl?: string
  brand?: string
  retailerId?: string
  targetCategory?: string
  detectedColour?: string
  detectedPattern?: string
  price?: number
  userId?: string | null
}): Promise<AestheraFeedbackResponse> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/aesthera/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        product_id: params.productId,
        product_title: params.productTitle,
        feedback_type: params.feedbackType,
        reason_note: params.reasonNote || "",
        product_url: params.productUrl || "",
        image_url: params.imageUrl || "",
        brand: params.brand || "",
        retailer_id: params.retailerId || "",
        target_category: params.targetCategory || "",
        detected_colour: params.detectedColour || "",
        detected_pattern: params.detectedPattern || "",
        price: params.price ?? 0,
        user_id: params.userId || undefined,
      }),
    })
    const data = await res.json().catch(() => null)
    return data || { ok: false, error: `HTTP ${res.status}` }
  } catch (err: any) {
    return { ok: false, error: `Feedback request failed: ${err.message || err}` }
  }
}

export async function getAestheraFeedbackProfile(
  userId?: string | null
): Promise<AestheraHitlTuningProfile | null> {
  try {
    const q = userId ? `?user_id=${encodeURIComponent(userId)}` : ""
    const res = await fetch(`${API_BASE_URL}/api/aesthera/feedback/profile${q}`)
    const data = await res.json().catch(() => null)
    return data?.ok ? data.profile : null
  } catch {
    return null
  }
}

export async function resetAestheraFeedback(userId?: string | null): Promise<boolean> {
  try {
    const q = userId ? `?user_id=${encodeURIComponent(userId)}` : ""
    const res = await fetch(`${API_BASE_URL}/api/aesthera/feedback/reset${q}`, { method: "DELETE" })
    const data = await res.json().catch(() => null)
    return Boolean(data?.ok)
  } catch {
    return false
  }
}
