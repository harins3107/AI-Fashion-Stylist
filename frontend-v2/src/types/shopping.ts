export interface ShoppingProductItem {
  id: string
  title: string
  retailer: string
  retailer_id: string
  category?: string | null
  product_url: string
  url_type?:
    | "direct_product_page"
    | "google_shopping_offer"
    | "retailer_category_page"
    | "retailer_search_page"
    | "invalid_url"
    | string
  image_url?: string | null
  price: number | null
  original_price?: number | null
  currency: string
  formatted_price: string
  formatted_original_price?: string | null
  color?: string | null
  color_hex?: string | null
  brand?: string | null
  description?: string | null
  in_stock?: boolean | null
  availability?: string | null
  rating?: number | null
  reviews?: number | null
  asin?: string | null
  has_variations?: boolean | null
  retrieval_timestamp: string
  source_provider: string
  raw_attributes?: {
    source?: string
    link_type?: "direct" | "google_shopping" | string
    raw_price?: string
    delivery?: string
    [key: string]: any
  }
  match_score?: number
  match_reason?: string
  match_details?: {
    color_harmony?: string
    favorite_color?: string
    color_note?: string
    style_match?: string[]
    budget?: string
    wardrobe_pairing?: string
    silhouette_guidance?: string
  }
}

export interface RetailerOption {
  id: string
  name: string
  domain?: string
}

export interface RetailerSearchStatus {
  retailer_id: string
  retailer_name: string
  status: "success" | "empty" | "error" | "timeout" | "unconfigured"
  product_count: number
  error?: string | null
  error_category?: string | null
  duration_ms?: number | null
  query_mode?: string
}

export interface ParsedShoppingFilters {
  raw_query: string
  cleaned_query: string
  min_price: number | null
  max_price: number | null
  extracted_min_price?: number | null
  extracted_max_price?: number | null
  color: string | null
  extracted_color?: string | null
  category: string
  extracted_category?: string | null
  retailers: string[]
}

export interface ShoppingSearchMetadata {
  provider_id: string
  provider_name: string
  is_live: boolean
  cache_hit: boolean
  api_calls_made: number
  fallback_activated?: boolean
  fallback_provider_id?: string | null
  dedupe_stats?: {
    input_count?: number
    output_count?: number
    merged_duplicates?: number
    asin_merges?: number
    url_merges?: number
    title_merges?: number
  }
  retailers_requested: string[]
  retailers_succeeded: string[]
  retailers_empty: string[]
  retailers_failed: string[]
}

export interface ShoppingProviderStatus {
  active_provider_id: string
  active_provider_name: string
  is_configured: boolean
  is_live?: boolean
  cache_ttl_seconds?: number
  supported_providers: Array<{
    id: string
    name: string
    status: string
    mode: string
  }>
  setup_instructions?: string
  supported_retailers: RetailerOption[]
  supported_categories: string[]
}

export interface ShoppingFilterState {
  query: string
  category: string
  retailer_id: string
  retailers: string[]
  color: string
  min_price?: number
  max_price?: number
  budget_tier?: string
}
