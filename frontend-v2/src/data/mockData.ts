import type { WardrobeItem } from "../types/wardrobe"
import type { OutfitLook, StylistMessage } from "../types/stylist"

export const INITIAL_WARDROBE_ITEMS: WardrobeItem[] = []

export const INITIAL_LOOKS: OutfitLook[] = []

export const GARMENT_PLACEHOLDER_IMAGE =
  "data:image/svg+xml;utf8," +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 400"><rect width="300" height="400" fill="#FAF7F1"/><path d="M115 135l-35 20 15 30 20-10v95h70v-95l20 10 15-30-35-20c-8 14-20 20-35 20s-27-6-35-20z" fill="none" stroke="#C6BBAE" stroke-width="6" stroke-linejoin="round"/></svg>'
  )

const LEGACY_DEMO_WARDROBE_IDS = new Set(["w-1", "w-2", "w-3", "w-4", "w-5", "w-6", "w-7", "w-8"])
const LEGACY_DEMO_LOOK_IDS = new Set(["look-1", "look-2"])

/**
 * Filters out legacy pre-seeded demo wardrobe items that may have been cached
 * in localStorage during earlier sessions.
 */
export function filterOutLegacyDemoWardrobe(items: unknown): WardrobeItem[] {
  if (!Array.isArray(items)) return []
  return items.filter((item): item is WardrobeItem => {
    if (!item || typeof item !== "object") return false
    const id = String((item as WardrobeItem).id || "")
    const brand = String((item as WardrobeItem).brand || "")
    if (LEGACY_DEMO_WARDROBE_IDS.has(id) && brand.includes("(Demo)")) return false
    if (brand.endsWith("(Demo)")) return false
    return true
  })
}

/**
 * Filters out legacy pre-seeded demo looks from localStorage.
 */
export function filterOutLegacyDemoLooks(looks: unknown): OutfitLook[] {
  if (!Array.isArray(looks)) return []
  return looks.filter((look): look is OutfitLook => {
    if (!look || typeof look !== "object") return false
    const id = String((look as OutfitLook).id || "")
    const title = String((look as OutfitLook).title || "")
    if (
      LEGACY_DEMO_LOOK_IDS.has(id) &&
      (title === "Executive Modernism" || title === "Gallery Opening & Evening Soirée")
    ) {
      return false
    }
    return true
  })
}

export const INITIAL_STYLIST_MESSAGES: StylistMessage[] = [
  {
    id: "m-1",
    sender: "stylist",
    content:
      "Welcome to your AI Stylist Studio. I'm your dedicated fashion curator. Whether you're dressing for a keynote, refining your everyday capsule, or harmonizing outfits with your natural face & body proportions, I'm here to advise you.",
    timestamp: "10:00 AM",
    tags: ["Introduction", "Style Advisor"],
  },
  {
    id: "m-2",
    sender: "stylist",
    content: "Here are a few quick ways to begin our session today. Select one or type your custom query below:",
    timestamp: "10:01 AM",
  },
]

export const SUGGESTED_STYLIST_PROMPTS = [
  "Help me style an outfit for college.",
  "What can I wear for an evening dinner?",
  "Suggest outfits using items from my wardrobe.",
  "What neckline best complements my face shape?",
  "How can I balance a shoulder-dominant silhouette?",
]
