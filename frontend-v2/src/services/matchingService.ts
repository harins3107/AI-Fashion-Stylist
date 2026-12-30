import type {
  GarmentAnalysis,
  MatchCustomizationsInput,
  MatchFeedbackType,
  MatchRecommendationResponse,
} from "../types/matching"
import type { UserShoppingProfileContext } from "./shoppingService"
import type { WardrobeItem } from "../types/wardrobe"

const API_BASE_URL = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "")

export async function analyzeMatchGarment(params: {
  sessionId?: string
  imageDataUrl?: string | null
  additionalImages?: string[]
  wardrobeItem?: WardrobeItem | null
}): Promise<{
  ok: boolean
  session_id?: string
  garment_analysis?: GarmentAnalysis
  error?: string
  error_code?: string
}> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/match/analyze-garment`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: params.sessionId,
        image: params.imageDataUrl || undefined,
        additional_images: params.additionalImages?.length ? params.additionalImages : undefined,
        wardrobe_item_id: params.wardrobeItem?.id,
        wardrobe_item: params.wardrobeItem || undefined,
      }),
    })
    const data = await res.json().catch(() => null)
    if (!data) {
      return { ok: false, error: `Invalid response from garment analysis (HTTP ${res.status}).` }
    }
    return data
  } catch (err: any) {
    return {
      ok: false,
      error: `Garment analysis failed: ${err.message || err}. Ensure the FastAPI backend is running on port 5000.`,
    }
  }
}

export async function generateMatchRecommendations(params: {
  sessionId?: string
  imageDataUrl?: string | null
  additionalImages?: string[]
  wardrobeItem?: WardrobeItem | null
  garmentAnalysis?: GarmentAnalysis | null
  stylingRequest: string
  customizations?: MatchCustomizationsInput
  userContext?: UserShoppingProfileContext | null
  excludeProductIds?: string[]
  alternativesOffset?: number
  perCategoryLimit?: number
  authToken?: string | null
}): Promise<MatchRecommendationResponse> {
  const headers: Record<string, string> = { "Content-Type": "application/json" }
  if (params.authToken) {
    headers["Authorization"] = `Bearer ${params.authToken}`
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/match/recommend`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        session_id: params.sessionId,
        image: params.garmentAnalysis ? undefined : params.imageDataUrl || undefined,
        additional_images: params.garmentAnalysis ? undefined : params.additionalImages,
        wardrobe_item_id: params.wardrobeItem?.id,
        wardrobe_item: params.wardrobeItem || undefined,
        garment_analysis: params.garmentAnalysis || undefined,
        styling_request: params.stylingRequest,
        customizations: params.customizations,
        user_context: params.userContext || undefined,
        exclude_product_ids: params.excludeProductIds || [],
        alternatives_offset: params.alternativesOffset || 0,
        per_category_limit: params.perCategoryLimit || 6,
      }),
    })

    const data = await res.json().catch(() => null)
    if (!data) {
      return {
        ok: false,
        session_id: params.sessionId || "",
        recommendations_by_category: {},
        all_recommendations: [],
        search_queries_used: {},
        retailer_statuses: [],
        alternatives_offset: 0,
        has_more_alternatives: false,
        error: `Match My Outfit server error (HTTP ${res.status}).`,
      }
    }
    return data
  } catch (err: any) {
    return {
      ok: false,
      session_id: params.sessionId || "",
      recommendations_by_category: {},
      all_recommendations: [],
      search_queries_used: {},
      retailer_statuses: [],
      alternatives_offset: 0,
      has_more_alternatives: false,
      error: `Match My Outfit connection error: ${err.message || err}. Ensure backend is running on port 5000.`,
    }
  }
}

export async function submitMatchFeedback(params: {
  sessionId: string
  productId: string
  productTitle: string
  targetCategory: string
  retailerId?: string
  feedbackType: MatchFeedbackType
  reasonNote?: string
  rejectionReason?: string
  garmentCategory?: string
  garmentColor?: string
  compatibilityScore?: number
  outfitId?: string
  selectedProductIds?: string[]
  outfitSnapshot?: Record<string, any> | null
  metadata?: Record<string, any>
  authToken?: string | null
}): Promise<{ ok: boolean; error?: string }> {
  const headers: Record<string, string> = { "Content-Type": "application/json" }
  if (params.authToken) {
    headers["Authorization"] = `Bearer ${params.authToken}`
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/match/feedback`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        session_id: params.sessionId,
        product_id: params.productId,
        product_title: params.productTitle,
        target_category: params.targetCategory,
        retailer_id: params.retailerId,
        feedback_type: params.feedbackType,
        reason_note: params.reasonNote,
        rejection_reason: params.rejectionReason,
        garment_category: params.garmentCategory,
        garment_color: params.garmentColor,
        compatibility_score: params.compatibilityScore,
        outfit_id: params.outfitId,
        selected_product_ids: params.selectedProductIds,
        outfit_snapshot: params.outfitSnapshot || undefined,
        metadata: params.metadata,
      }),
    })
    const data = await res.json().catch(() => null)
    return data || { ok: false, error: `Feedback request failed (HTTP ${res.status}).` }
  } catch (err: any) {
    return { ok: false, error: err.message || "Failed to save feedback." }
  }
}
