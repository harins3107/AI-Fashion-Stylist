import { supabase, isSupabaseConfigured } from "../lib/supabase"
import type { ShoppingProductItem, ShoppingProviderStatus, ShoppingFilterState } from "../types/shopping"
import { createWardrobeItem } from "./wardrobeService"
import { getUserPreferences } from "./profileService"
import { getUserStyleProfileRecords } from "./analysisService"

const API_BASE_URL = "http://localhost:5000"

export interface UserShoppingProfileContext {
  user_id?: string
  skin_tone_category?: string
  undertone_code?: string
  palette_name?: string
  palette_core_colors?: Array<{ name: string; hex: string }>
  palette_avoid_colors?: Array<{ name: string; hex: string }>
  face_shape?: string
  body_proportion?: string
  preferred_styles?: string[]
  favorite_colors?: string[]
  clothing_sizes?: Record<string, string>
  fit_preferences?: string[]
  budget_tier?: string
  wardrobe_categories?: string[]
}

/**
 * Fetch search provider configuration and active status from backend.
 */
export async function getShoppingConfig(): Promise<{
  config: ShoppingProviderStatus | null
  error: Error | null
}> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/shopping/config`)
    const contentType = res.headers.get("content-type") || ""

    if (!res.ok) {
      if (contentType.includes("application/json")) {
        const errJson = await res.json().catch(() => null)
        throw new Error(errJson?.error || `Config error (HTTP ${res.status})`)
      }
      throw new Error(`Shopping server error (HTTP ${res.status}). Ensure backend is reachable.`)
    }

    if (!contentType.includes("application/json")) {
      throw new Error(`Invalid response format from config endpoint (expected JSON, received ${contentType}).`)
    }

    const data = await res.json()
    if (!data.ok) throw new Error(data.error || "Failed to load shopping configuration")

    return { config: data, error: null }
  } catch (err: any) {
    console.error("Error fetching shopping config:", err)
    return { config: null, error: err }
  }
}

/**
 * Execute profile-aware shopping product search.
 */
export async function searchShoppingProducts(
  filters: ShoppingFilterState,
  userContext?: UserShoppingProfileContext | null,
  authToken?: string | null
): Promise<{
  products: ShoppingProductItem[]
  provider: ShoppingProviderStatus | null
  error: Error | null
}> {
  try {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    }
    if (authToken) {
      headers["Authorization"] = `Bearer ${authToken}`
    }

    const payload = {
      query: filters.query.trim() || undefined,
      category: filters.category.toLowerCase(),
      retailer_id: filters.retailer_id.toLowerCase(),
      color: filters.color !== "all" ? filters.color : undefined,
      min_price: filters.min_price,
      max_price: filters.max_price,
      user_context: userContext || undefined,
    }

    const res = await fetch(`${API_BASE_URL}/api/shopping/search`, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    })

    const contentType = res.headers.get("content-type") || ""

    if (!res.ok) {
      if (contentType.includes("application/json")) {
        const errJson = await res.json().catch(() => null)
        throw new Error(errJson?.error || `Search failed (HTTP ${res.status})`)
      }
      throw new Error(`Shopping backend error (HTTP ${res.status}). Check server status.`)
    }

    if (!contentType.includes("application/json")) {
      throw new Error(`Invalid response format from search endpoint (expected JSON, received ${contentType}).`)
    }

    const data = await res.json()
    if (!data.ok) throw new Error(data.error || "Search returned an error")

    return {
      products: data.products || [],
      provider: data.provider || null,
      error: null,
    }
  } catch (err: any) {
    console.error("Error searching shopping products:", err)
    return { products: [], provider: null, error: err }
  }
}

/**
 * Retrieve genuine user profile context from Supabase for personalized shopping.
 */
export async function fetchUserShoppingProfileContext(
  userId: string
): Promise<{ context: UserShoppingProfileContext | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { context: null, error: null }
  }

  try {
    const [{ preferences }, { biometric, skin }] = await Promise.all([
      getUserPreferences(userId),
      getUserStyleProfileRecords(userId),
    ])

    const ctx: UserShoppingProfileContext = {
      user_id: userId,
      preferred_styles: preferences?.preferred_styles || [],
      favorite_colors: preferences?.favorite_colors || [],
      clothing_sizes: (preferences?.clothing_sizes as Record<string, string>) || {},
      fit_preferences: preferences?.fit_preferences || [],
      budget_tier: preferences?.budget_tier || "mid",
    }

    if (skin) {
      ctx.skin_tone_category = skin.classification || undefined
      const meas = skin.measurements || {}
      const recom = skin.recommendations || {}
      const raw = skin.raw_output || {}

      const undertone = meas.undertone || raw.undertone || {}
      ctx.undertone_code = undertone.undertone_code || undefined

      const palette = recom.palette || raw.palette || {}
      ctx.palette_name = palette.palette_name || undefined
      ctx.palette_core_colors = palette.core_colors || []
      ctx.palette_avoid_colors = palette.avoid_colors || []
    }

    if (biometric) {
      const aType = biometric.analysis_type
      if (aType === "face" || aType === "full") {
        ctx.face_shape = biometric.classification || undefined
      }
      if (aType === "body" || aType === "full") {
        ctx.body_proportion = biometric.classification || undefined
      }
    }

    // Fetch user's existing wardrobe categories for coordination
    const { data: wardrobeData } = await supabase
      .from("wardrobe_items")
      .select("category")
      .eq("user_id", userId)

    if (wardrobeData && Array.isArray(wardrobeData)) {
      const uniqueCats = Array.from(new Set(wardrobeData.map((w) => (w.category || "").toLowerCase()).filter(Boolean)))
      ctx.wardrobe_categories = uniqueCats
    }

    return { context: ctx, error: null }
  } catch (err: any) {
    console.error("Error fetching user shopping profile context:", err)
    return { context: null, error: err }
  }
}

/**
 * Save a shopping product directly into the user's wardrobe capsule.
 */
export async function saveShoppingProductToWardrobe(
  product: ShoppingProductItem,
  userId: string
): Promise<{ success: boolean; error: Error | null }> {
  try {
    const { item, error } = await createWardrobeItem(userId, {
      name: product.title,
      category: product.category,
      brand: product.brand,
      description: product.description || undefined,
      colors: [product.color],
      isFavorite: false,
      purchaseInfo: {
        price: product.price,
        formatted_price: product.formatted_price,
        retailer: product.retailer,
        product_url: product.product_url,
        source: "shopping_studio",
        saved_at: new Date().toISOString(),
      },
    })

    if (error) throw error
    return { success: Boolean(item), error: null }
  } catch (err: any) {
    console.error("Error saving product to wardrobe:", err)
    return { success: false, error: err }
  }
}

/**
 * Attach a shopping product to an existing outfit look in Supabase.
 */
export async function saveShoppingProductToOutfit(
  product: ShoppingProductItem,
  outfitId: string,
  userId: string
): Promise<{ success: boolean; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { success: false, error: new Error("Supabase is not configured.") }
  }

  try {
    // 1. Create a wardrobe item for the product
    const { item, error: wardrobeErr } = await createWardrobeItem(userId, {
      name: product.title,
      category: product.category,
      brand: product.brand,
      colors: [product.color],
      purchaseInfo: {
        price: product.price,
        formatted_price: product.formatted_price,
        retailer: product.retailer,
        product_url: product.product_url,
        source: "shopping_studio_outfit",
      },
    })

    if (wardrobeErr || !item) {
      throw wardrobeErr || new Error("Failed to create wardrobe item for outfit.")
    }

    // 2. Link into public.outfit_items
    const { error: linkErr } = await supabase.from("outfit_items").insert({
      outfit_id: outfitId,
      wardrobe_item_id: item.id,
      role: product.category,
    })

    if (linkErr) throw linkErr
    return { success: true, error: null }
  } catch (err: any) {
    console.error("Error saving product to outfit:", err)
    return { success: false, error: err }
  }
}
