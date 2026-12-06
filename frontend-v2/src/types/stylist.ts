import type { WardrobeItem } from "./wardrobe"

export interface StylistMessage {
  id: string
  sender: "user" | "stylist"
  content: string
  timestamp: string
  recommendedItems?: WardrobeItem[]
  suggestedLookTitle?: string
  palette?: { name: string; hex: string }[]
  tags?: string[]
}

export interface OutfitLook {
  id: string
  title: string
  description?: string
  occasion: string
  season: string
  items: WardrobeItem[]
  createdAt: string
  isFavorite: boolean
  tags: string[]
}

export interface ShoppingProduct {
  id: string
  name: string
  category: string
  brand: string
  price: string
  image: string
  rating: number
  color: string
  matchReason?: string
  tags: string[]
  isFavorite: boolean
}
