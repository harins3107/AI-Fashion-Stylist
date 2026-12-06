export interface ShoppingProductItem {
  id: string
  title: string
  retailer: string
  retailer_id: string
  category: string
  product_url: string
  image_url: string
  price: number | null
  currency: string
  formatted_price: string
  color: string
  color_hex?: string | null
  brand: string
  description?: string | null
  in_stock?: boolean | null
  rating?: number | null
  retrieval_timestamp: string
  source_provider: string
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

export interface ShoppingProviderStatus {
  active_provider_id: string
  active_provider_name: string
  is_configured: boolean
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
  color: string
  min_price?: number
  max_price?: number
  budget_tier?: string
}
