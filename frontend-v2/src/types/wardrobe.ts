export type ClothingCategory =
  | "All"
  | "Tops"
  | "Bottoms"
  | "Dresses"
  | "Outerwear"
  | "Shoes"
  | "Bags"
  | "Accessories"

export interface WardrobeItem {
  id: string
  name: string
  category: ClothingCategory
  subcategory?: string
  color: string
  colorHex?: string
  brand?: string
  image: string
  season: ("Spring" | "Summer" | "Fall" | "Winter" | "All-Season")[]
  occasions: ("Casual" | "Work/Office" | "Evening/Cocktail" | "Party" | "Formal" | "Athletic")[]
  isFavorite: boolean
  dateAdded: string
  tags?: string[]
}

export interface StylingSuggestion {
  id: string
  title: string
  description: string
  suitableForFace?: string[]
  suitableForBody?: string[]
  colorPalette: { name: string; hex: string }[]
  recommendedPieces: string[]
  piecesToAvoid: string[]
}
