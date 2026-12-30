import React, { useEffect, useMemo, useState } from "react"
import { useLocation, Link } from "react-router-dom"
import {
  Sparkles,
  Upload,
  Shirt,
  SlidersHorizontal,
  ExternalLink,
  Heart,
  FolderPlus,
  ThumbsUp,
  ThumbsDown,
  RefreshCw,
  AlertTriangle,
  CheckCircle2,
  X,
  ImageOff,
  ChevronDown,
  ChevronUp,
  Wand2,
  ShoppingBag,
  Info,
  Bookmark,
  Star,
  Ban,
  Lock,
  Unlock,
  ArrowLeftRight,
  ShieldCheck,
  Edit3,
  IndianRupee,
  Compass,
  Wallet,
  UserCheck,
} from "lucide-react"

import { Card, CardContent } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { Modal } from "../components/ui/dialog"
import { AiModelStatus } from "../components/shared/AiModelStatus"
import { useAuth } from "../context/AuthContext"
import { filterOutLegacyDemoWardrobe } from "../data/mockData"
import { fileToDataUrl } from "../services/api"
import { getWardrobeItems } from "../services/wardrobeService"
import { getOutfits } from "../services/outfitService"
import {
  fetchUserShoppingProfileContext,
  saveShoppingProductToOutfit,
  saveShoppingProductToWardrobe,
  type UserShoppingProfileContext,
} from "../services/shoppingService"
import {
  analyzeMatchGarment,
  generateMatchRecommendations,
  submitMatchFeedback,
} from "../services/matchingService"
import {
  analyzeAestheraLook,
  getAestheraFeedbackProfile,
  recommendAestheraOutfits,
  resetAestheraFeedback,
  submitAestheraFeedback,
  type AestheraDetectedPiece,
  type AestheraHitlSuggestion,
  type AestheraHitlTuningProfile,
  type AestheraLookSummary,
  type AestheraMatchVerification,
  type AestheraOutfitExplanation,
  type AestheraProductMatch,
} from "../services/aestheraService"
import type { WardrobeItem } from "../types/wardrobe"
import type { ShoppingProductItem } from "../types/shopping"
import type { OutfitLook } from "../types/stylist"
import type {
  GarmentAnalysis,
  MatchCustomizationsInput,
  MatchFeedbackType,
  MatchedProductRecommendation,
  MatchRecommendationResponse,
  WholeOutfitEvaluation,
} from "../types/matching"

// ── AESTHÉRA Taxonomy & Tag Vocabularies (Western + Indian Wear) ──────────────

const DETECTED_CATEGORY_GROUPS = [
  {
    group: "Indian Wear (Manual Override Recommended)",
    options: [
      { value: "saree", label: "Saree" },
      { value: "kurta", label: "Kurta / Kurti" },
      { value: "lehenga", label: "Lehenga" },
      { value: "sherwani", label: "Sherwani" },
      { value: "dupatta", label: "Dupatta" },
      { value: "anarkali", label: "Anarkali" },
      { value: "salwar suit", label: "Salwar Suit" },
    ],
  },
  {
    group: "Western & Everyday Wear",
    options: [
      { value: "blouse_top", label: "Blouse / Stylish Top" },
      { value: "shirt", label: "Tailored / Formal Shirt" },
      { value: "tshirt", label: "T-Shirt / Tee" },
      { value: "sweater_knit", label: "Sweater / Knit Top" },
      { value: "outerwear", label: "Blazer / Jacket / Coat" },
      { value: "dress", label: "Dress" },
      { value: "trousers", label: "Trousers / Pants" },
      { value: "jeans", label: "Denim Jeans" },
      { value: "skirt", label: "Skirt" },
      { value: "heels_flats", label: "Heels / Flats / Sandals" },
      { value: "casual_shoes", label: "Sneakers / Casual Shoes" },
      { value: "bag", label: "Bag / Clutch" },
      { value: "jewellery", label: "Jewellery / Earrings / Necklace" },
      { value: "accessories", label: "Belt / Watch / Accessories" },
    ],
  },
]

const FIT_OPTIONS = ["oversized", "relaxed", "regular", "slim", "tailored", "flared"]
const FABRIC_OPTIONS = ["cotton", "silk", "satin", "linen", "denim", "knit", "leather", "georgette", "chiffon", "wool"]
const PATTERN_OPTIONS = ["solid", "striped", "checked", "floral", "embroidered", "printed", "textured"]
const MOOD_OPTIONS = ["minimalist", "streetwear", "vintage", "formal", "festive", "bohemian", "elegant", "casual"]

type GenderOption = "women" | "men" | "all"
type OutfitRouteKey = "closest" | "smart_budget" | "your_version"

const GENDER_OPTIONS: Array<{ id: GenderOption; label: string }> = [
  { id: "women", label: "Women's" },
  { id: "men", label: "Men's" },
  { id: "all", label: "All" },
]

const BUDGET_PRESETS_INR = [1500, 3000, 5000, 8000]

const PREFERENCE_CHIPS = [
  "more casual",
  "more festive",
  "minimalist workwear",
  "streetwear twist",
  "ethnic fusion",
  "no high heels",
]

const TARGET_CATEGORY_OPTIONS = [
  { id: "footwear", label: "Footwear" },
  { id: "dupatta", label: "Dupatta" },
  { id: "scarf", label: "Scarf / Stole" },
  { id: "bottoms", label: "Bottoms" },
  { id: "tops", label: "Tops" },
  { id: "outerwear", label: "Outerwear" },
  { id: "bags", label: "Bags & Clutches" },
  { id: "jewellery", label: "Jewellery" },
  { id: "accessories", label: "Accessories" },
]

const HARMONY_OPTIONS = [
  { id: "balanced", label: "Balanced Harmony" },
  { id: "neutral_accent", label: "Subtle Neutral / Metallic" },
  { id: "monochrome", label: "Monochrome Tonal" },
  { id: "complementary", label: "Complementary Pop" },
  { id: "contrast", label: "Bold Contrast" },
  { id: "analogous", label: "Warm / Analogous" },
]

const STYLE_OPTIONS = [
  "",
  "Minimalist",
  "Streetwear",
  "Vintage",
  "Formal",
  "Festive",
  "Bohemian",
  "Elegant",
  "Traditional Ethnic",
  "Indo-Western Fusion",
  "Casual",
]

const OCCASION_OPTIONS = [
  "",
  "College Cultural Event",
  "Wedding / Festive",
  "Work / Office",
  "Casual / Daytime",
  "Evening / Cocktail",
  "Party",
  "Formal",
]

const COMFORT_CHIPS = ["no high heels", "all-day comfort", "breathable lightweight"]

const RETAILER_OPTIONS = [
  { id: "amazon_in", name: "Amazon India" },
  { id: "westside", name: "Westside" },
  { id: "meesho", name: "Meesho" },
  { id: "max_fashion", name: "Max Fashion" },
  { id: "savana", name: "Savana" },
]

const PROGRESS_STAGES = [
  "Segmenting garments from inspiration image...",
  "Tagging aesthetic, fit, fabric & colour...",
  "Searching connected Indian shopping APIs...",
  "Re-ranking matches & building 3 outfit routes...",
]

// ── Qualitative Match Labeling (AESTHÉRA Section 12: never raw % on cards) ────

function getQualitativeMatchLabel(
  score: number,
  explicitLabel?: string
): {
  label: string
  badgeClass: string
} {
  if (explicitLabel) {
    if (explicitLabel === "Close Match") return { label: explicitLabel, badgeClass: "bg-[#842D40] text-white" }
    if (explicitLabel === "Strong Match") return { label: explicitLabel, badgeClass: "bg-[#211D22] text-white" }
    if (explicitLabel === "Good Match") return { label: explicitLabel, badgeClass: "bg-[#4F3C88] text-white" }
    return { label: explicitLabel, badgeClass: "bg-[#766E79] text-white" }
  }
  if (score >= 82) {
    return { label: "Close Match", badgeClass: "bg-[#842D40] text-white" }
  }
  if (score >= 68) {
    return { label: "Strong Match", badgeClass: "bg-[#211D22] text-white" }
  }
  if (score >= 52) {
    return { label: "Good Match", badgeClass: "bg-[#4F3C88] text-white" }
  }
  return { label: "Style Alternative", badgeClass: "bg-[#766E79] text-white" }
}

// ── Client-Side AESTHÉRA 3-Route Outfit Builder ──────────────────────────────

interface BuiltOutfitRoute {
  key: OutfitRouteKey
  title: string
  subtitle: string
  pieces: MatchedProductRecommendation[]
  totalInr: number
  budgetCapInr: number | null
  withinBudget: boolean
  isNull: boolean
  missingCategories: string[]
}

function getNumericPrice(rec: MatchedProductRecommendation): number {
  const raw = rec.product.price
  if (typeof raw === "number" && !Number.isNaN(raw) && raw > 0) return raw
  const cleaned = String(rec.product.formatted_price || "").replace(/[^\d.]/g, "")
  const parsed = Number(cleaned)
  return !Number.isNaN(parsed) && parsed > 0 ? parsed : 0
}

function scoreForYourVersion(rec: MatchedProductRecommendation): number {
  // Use backend AESTHÉRA `yours` score directly when available (already blends visual + preferred colours + palette + style)
  if (typeof rec.breakdown?.personal_preference_score === "number") {
    return rec.breakdown.personal_preference_score
  }
  const closest = rec.compatibility_score || 0
  const pref =
    ((rec.breakdown?.user_preferences ?? closest) + (rec.breakdown?.personal_profile_fit ?? closest)) / 2
  return 0.7 * closest + 0.3 * pref
}

function buildBestCombination(
  groups: Array<{ category: string; candidates: MatchedProductRecommendation[] }>,
  scoreFn: (rec: MatchedProductRecommendation) => number,
  budgetCapInr: number | null,
  lockedByCategory: Record<string, string>,
  swappedIndexByCategory: Record<string, number>
): { pieces: MatchedProductRecommendation[]; totalInr: number; isNull: boolean } {
  const nonEmpty = groups.filter((g) => g.candidates.length > 0)
  if (nonEmpty.length === 0) {
    return { pieces: [], totalInr: 0, isNull: true }
  }

  // Sort each category's candidates by route score (top 5 per AESTHÉRA search.py)
  const sortedGroups = nonEmpty.map((g) => {
    const sorted = [...g.candidates].sort((a, b) => scoreFn(b) - scoreFn(a))
    const lockedId = lockedByCategory[g.category]
    if (lockedId) {
      const lockedItem = sorted.find((c) => c.product.id === lockedId)
      if (lockedItem) return { category: g.category, options: [lockedItem] }
    }
    const swapIdx = swappedIndexByCategory[g.category]
    if (typeof swapIdx === "number" && swapIdx >= 0 && sorted.length > 0) {
      const picked = sorted[swapIdx % sorted.length]
      return { category: g.category, options: [picked] }
    }
    return { category: g.category, options: sorted.slice(0, 5) }
  })

  // Cartesian product capped safely for instant UI responsiveness
  let bestCombo: MatchedProductRecommendation[] | null = null
  let bestScore = -Infinity
  let bestTotal = 0

  const current: MatchedProductRecommendation[] = []
  let evaluated = 0
  const MAX_COMBOS = 2500

  function dfs(idx: number, runningTotal: number, runningScore: number) {
    if (evaluated >= MAX_COMBOS) return
    if (budgetCapInr !== null && runningTotal > budgetCapInr) return

    if (idx === sortedGroups.length) {
      evaluated += 1
      if (runningScore > bestScore) {
        bestScore = runningScore
        bestTotal = runningTotal
        bestCombo = [...current]
      }
      return
    }

    for (const candidate of sortedGroups[idx].options) {
      const price = getNumericPrice(candidate)
      current.push(candidate)
      dfs(idx + 1, runningTotal + price, runningScore + scoreFn(candidate))
      current.pop()
    }
  }

  dfs(0, 0, 0)

  if (!bestCombo) {
    return { pieces: [], totalInr: 0, isNull: true }
  }
  return { pieces: bestCombo, totalInr: bestTotal, isNull: false }
}

const ProductThumb: React.FC<{ src?: string | null; alt: string }> = ({ src, alt }) => {
  const [failed, setFailed] = useState(false)
  if (!src || failed) {
    return (
      <div className="w-full h-full flex flex-col items-center justify-center bg-[#FAF7F1] text-[#766E79] p-4 text-center">
        <ImageOff className="w-6 h-6 mb-1.5 opacity-40" />
        <span className="text-[11px] line-clamp-2 opacity-75">{alt}</span>
      </div>
    )
  }
  return (
    <img
      src={src}
      alt={alt}
      onError={() => setFailed(true)}
      className="w-full h-full object-cover"
      loading="lazy"
    />
  )
}

export const MatchOutfitPage: React.FC = () => {
  const location = useLocation()
  const { user, session, isAuthenticated, isConfigured } = useAuth()

  // Step 1: Input source (Inspiration Upload or Digital Wardrobe)
  const [inputMode, setInputMode] = useState<"upload" | "wardrobe">("upload")
  const [uploadedPreviewUrl, setUploadedPreviewUrl] = useState<string | null>(null)
  const [uploadedDataUrl, setUploadedDataUrl] = useState<string | null>(null)
  const [wardrobeItems, setWardrobeItems] = useState<WardrobeItem[]>(() => {
    try {
      const stored = localStorage.getItem("ai_fashion_wardrobe_items")
      return stored ? filterOutLegacyDemoWardrobe(JSON.parse(stored)) : []
    } catch {
      return []
    }
  })
  const [selectedWardrobeItem, setSelectedWardrobeItem] = useState<WardrobeItem | null>(null)

  // Step 2: Editable Detected Piece(s) & Aesthetic Tags (AESTHÉRA SegFormer + FashionSigLIP + Kaggle Adapter)
  const [aestheraLookId, setAestheraLookId] = useState<string>("")
  const [aestheraItems, setAestheraItems] = useState<AestheraDetectedPiece[]>([])
  const [aestheraLookSummary, setAestheraLookSummary] = useState<AestheraLookSummary | null>(null)
  const [aestheraModelsUsed, setAestheraModelsUsed] = useState<{ segmenter: string; backbone: string; adapter: string } | null>(null)
  const [aestheraCategoryOverrides, setAestheraCategoryOverrides] = useState<Record<string, string>>({})
  const [aestheraTagOverrides, setAestheraTagOverrides] = useState<Record<string, Record<string, string>>>({})
  const [aiExplanation, setAiExplanation] = useState<AestheraOutfitExplanation | null>(null)
  const [verificationMap, setVerificationMap] = useState<Record<string, AestheraMatchVerification>>({})
  const [matchLabelMap, setMatchLabelMap] = useState<Record<string, string>>({})
  const [hitlSuggestions, setHitlSuggestions] = useState<AestheraHitlSuggestion[]>([])
  const [hitlTuningProfile, setHitlTuningProfile] = useState<AestheraHitlTuningProfile | null>(null)
  const [verificationSummary, setVerificationSummary] = useState<{
    total_compared: number
    verified_matches: number
    partial_matches: number
    retailers_checked: string[]
    added_companions?: string[]
    applied_preferred_colors?: string[]
    applied_palette_colors?: string[]
  } | null>(null)

  const [garmentAnalysis, setGarmentAnalysis] = useState<GarmentAnalysis | null>(null)
  const [editedCategory, setEditedCategory] = useState<string>("")
  const [editedColor, setEditedColor] = useState<string>("")
  const [editedFit, setEditedFit] = useState<string>("regular")
  const [editedFabric, setEditedFabric] = useState<string>("")
  const [editedPattern, setEditedPattern] = useState<string>("solid")
  const [editedMood, setEditedMood] = useState<string>("minimalist")
  const [editingPieceTags, setEditingPieceTags] = useState<boolean>(false)

  // Step 3: Gender, Total Budget (INR) & Preference Twist (AESTHÉRA Step 3)
  const [gender, setGender] = useState<GenderOption>("women")
  const [totalBudgetInr, setTotalBudgetInr] = useState<string>("3500")
  const [preferenceTwist, setPreferenceTwist] = useState<string>("")
  const [stylingRequest, setStylingRequest] = useState<string>(
    "Recreate this look with compatible pieces and footwear"
  )

  // Optional Advanced Customisation controls (preserved 100%)
  const [showCustomControls, setShowCustomControls] = useState<boolean>(false)
  const [customCategories, setCustomCategories] = useState<string[]>([])
  const [customOccasion, setCustomOccasion] = useState<string>("")
  const [customStyle, setCustomStyle] = useState<string>("")
  const [customHarmony, setCustomHarmony] = useState<string>("balanced")
  const [customPreferredColors, setCustomPreferredColors] = useState<string>("")
  const [customExcludedColors, setCustomExcludedColors] = useState<string>("")
  const [customComfort, setCustomComfort] = useState<string[]>([])
  const [customRetailers, setCustomRetailers] = useState<string[]>([])

  // User profile & saved outfits
  const [userProfileCtx, setUserProfileCtx] = useState<UserShoppingProfileContext | null>(null)
  const [userOutfits, setUserOutfits] = useState<OutfitLook[]>([])

  // Step 4: Active Match Session, 3 Outfit Routes, Lock & Swap
  const [sessionId, setSessionId] = useState<string>("")
  const [matchResult, setMatchResult] = useState<MatchRecommendationResponse | null>(null)
  const [activeRouteTab, setActiveRouteTab] = useState<OutfitRouteKey>("closest")
  const [lockedByCategory, setLockedByCategory] = useState<Record<string, string>>({})
  const [swappedIndexByCategory, setSwappedIndexByCategory] = useState<Record<string, number>>({})
  const [activeResultTab, setActiveResultTab] = useState<string>("all")
  const [expandedBreakdownId, setExpandedBreakdownId] = useState<string | null>(null)
  const [alternativesOffset, setAlternativesOffset] = useState<number>(0)
  const [seenProductIds, setSeenProductIds] = useState<string[]>([])
  const [rejectedProductIds, setRejectedProductIds] = useState<string[]>([])

  // Status, Progress & Feedback State
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false)
  const [isMatching, setIsMatching] = useState<boolean>(false)
  const [progressStageIdx, setProgressStageIdx] = useState<number>(0)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [noticeMessage, setNoticeMessage] = useState<string | null>(null)
  const [feedbackMap, setFeedbackMap] = useState<Record<string, MatchFeedbackType>>({})
  const [preferredOutfitId, setPreferredOutfitId] = useState<string | null>(null)
  const [savedOutfitIds, setSavedOutfitIds] = useState<Record<string, boolean>>({})
  const [rejectingProductId, setRejectingProductId] = useState<string | null>(null)
  const [rejectionReasonDraft, setRejectionReasonDraft] = useState<string>("")
  const [submittingFeedbackKey, setSubmittingFeedbackKey] = useState<string | null>(null)
  const [outfitModalProduct, setOutfitModalProduct] = useState<ShoppingProductItem | null>(null)
  const [savingActionId, setSavingActionId] = useState<string | null>(null)

  // Cycle CPU progress indicator smoothly while analyzing or matching
  useEffect(() => {
    if (!isAnalyzing && !isMatching) {
      setProgressStageIdx(0)
      return
    }
    setProgressStageIdx(isAnalyzing ? 0 : 2)
    const timer = setInterval(() => {
      setProgressStageIdx((prev) => (prev + 1) % PROGRESS_STAGES.length)
    }, 1800)
    return () => clearInterval(timer)
  }, [isAnalyzing, isMatching])

  // Sync editable tag fields whenever Vision AI returns a new garment analysis
  const syncEditableFieldsFromAnalysis = (ga: GarmentAnalysis) => {
    setEditedCategory((ga.subcategory || ga.main_category || "").toLowerCase())
    setEditedColor(ga.primary_color || "")
    setEditedFit((ga.silhouette || "regular").toLowerCase())
    setEditedFabric((ga.fabric_appearance?.value || "").toLowerCase())
    setEditedPattern((ga.pattern || "solid").toLowerCase())
    setEditedMood((ga.style || "minimalist").toLowerCase())
  }

  // Pre-select garment if navigated from WardrobePage ("Match This Piece")
  useEffect(() => {
    const navState = location.state as { preselectedWardrobeItem?: WardrobeItem } | null
    if (navState?.preselectedWardrobeItem) {
      setInputMode("wardrobe")
      setSelectedWardrobeItem(navState.preselectedWardrobeItem)
      setGarmentAnalysis(null)
      setMatchResult(null)
      setSessionId("")
    }
  }, [location.state])

  // Load user wardrobe, profile context, outfits, and persistent AESTHÉRA HITL review profile
  useEffect(() => {
    let active = true
    async function hydrateUserData() {
      const fbProf = await getAestheraFeedbackProfile(user?.id)
      if (active && fbProf) setHitlTuningProfile(fbProf)
      if (!isAuthenticated || !user) return
      const [{ context }, { outfits }, { items, error: wErr }] = await Promise.all([
        fetchUserShoppingProfileContext(user.id),
        getOutfits(user.id),
        isConfigured ? getWardrobeItems(user.id) : Promise.resolve({ items: [], error: null }),
      ])
      if (!active) return
      if (context) setUserProfileCtx(context)
      if (outfits) setUserOutfits(outfits)
      if (!wErr) setWardrobeItems(items)
    }
    hydrateUserData()
    return () => {
      active = false
    }
  }, [isAuthenticated, user?.id, isConfigured])

  // Build effective GarmentAnalysis incorporating user's inline category & tag edits
  const effectiveGarmentAnalysis: GarmentAnalysis | null = useMemo(() => {
    if (!garmentAnalysis) return null
    return {
      ...garmentAnalysis,
      main_category: editedCategory || garmentAnalysis.main_category,
      subcategory: editedCategory || garmentAnalysis.subcategory,
      primary_color: editedColor || garmentAnalysis.primary_color,
      silhouette: editedFit || garmentAnalysis.silhouette,
      pattern: editedPattern || garmentAnalysis.pattern,
      style: editedMood || garmentAnalysis.style,
      fabric_appearance: {
        ...garmentAnalysis.fabric_appearance,
        value: editedFabric || garmentAnalysis.fabric_appearance?.value || null,
        uncertain: editedFabric ? false : garmentAnalysis.fabric_appearance?.uncertain ?? true,
      },
    }
  }, [garmentAnalysis, editedCategory, editedColor, editedFit, editedFabric, editedPattern, editedMood])

  const parsedBudgetInr: number | null = useMemo(() => {
    const num = Number(totalBudgetInr)
    return totalBudgetInr.trim() && !Number.isNaN(num) && num > 0 ? num : null
  }, [totalBudgetInr])

  const buildComposedPrompt = (): string => {
    const parts: string[] = []
    if (gender === "women") parts.push("Women's styling.")
    else if (gender === "men") parts.push("Men's styling.")

    if (stylingRequest.trim()) parts.push(stylingRequest.trim())
    if (preferenceTwist.trim()) parts.push(`Preference: ${preferenceTwist.trim()}.`)
    if (editedMood) parts.push(`Aesthetic mood: ${editedMood}.`)
    if (parsedBudgetInr) {
      parts.push(`Keep total outfit budget around ₹${Math.round(parsedBudgetInr)}.`)
    }
    return parts.join(" ")
  }

  const buildCustomizationsPayload = (): MatchCustomizationsInput | undefined => {
    const payload: MatchCustomizationsInput = {}
    if (customCategories.length > 0) payload.required_categories = customCategories
    if (customOccasion.trim()) payload.occasion = customOccasion.trim()
    if (customStyle.trim() || editedMood) payload.style = customStyle.trim() || editedMood
    if (customHarmony && customHarmony !== "balanced") payload.color_harmony_preference = customHarmony
    // Note: Keep per-item API budget slightly generous so Closest Match still retrieves uncapped items
    // while Smart Budget & Your Version enforce the exact total INR budget across combined pieces.
    if (parsedBudgetInr) {
      payload.budget_max_inr = Math.round(parsedBudgetInr * 1.5)
    }
    const prefColors = customPreferredColors
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
    if (prefColors.length > 0) payload.color_preferences = prefColors

    const exclColors = customExcludedColors
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
    if (exclColors.length > 0) payload.excluded_colors = exclColors

    const comfortList = [...customComfort]
    if (preferenceTwist.toLowerCase().includes("no high heels") && !comfortList.includes("no high heels")) {
      comfortList.push("no high heels")
    }
    if (comfortList.length > 0) payload.comfort_constraints = comfortList
    if (customRetailers.length > 0) payload.preferred_retailers = customRetailers

    return Object.keys(payload).length > 0 ? payload : undefined
  }

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    // AESTHÉRA Section 8: 8 MB max upload limit
    if (file.size > 8 * 1024 * 1024) {
      setErrorMessage("Image must be under 8 MB. Please choose a smaller inspiration photo or screenshot.")
      return
    }
    setErrorMessage(null)
    setNoticeMessage(null)
    setSelectedWardrobeItem(null)
    setGarmentAnalysis(null)
    setMatchResult(null)
    setAestheraLookId("")
    setAestheraItems([])
    setAestheraLookSummary(null)
    setAestheraModelsUsed(null)
    setAestheraCategoryOverrides({})
    setAestheraTagOverrides({})
    setAiExplanation(null)
    setVerificationMap({})
    setMatchLabelMap({})
    setHitlSuggestions([])
    setVerificationSummary(null)
    setLockedByCategory({})
    setSwappedIndexByCategory({})
    setSeenProductIds([])
    setRejectedProductIds([])
    setAlternativesOffset(0)

    const preview = URL.createObjectURL(file)
    setUploadedPreviewUrl(preview)
    const dataUrl = await fileToDataUrl(file)
    setUploadedDataUrl(dataUrl)

    setIsAnalyzing(true)
    // Run full AESTHÉRA Hugging Face pipeline: SegFormer-B2 + Marqo-FashionSigLIP + Kaggle Adapter + AI Look Explanation
    const aesRes = await analyzeAestheraLook(dataUrl)
    setIsAnalyzing(false)
    if (aesRes.ok && aesRes.look_id && aesRes.items && aesRes.items.length > 0) {
      setAestheraLookId(aesRes.look_id)
      setSessionId(aesRes.look_id)
      setAestheraItems(aesRes.items)
      setAestheraLookSummary(aesRes.ai_look_summary || null)
      setAestheraModelsUsed(aesRes.models_used || null)
      setHitlSuggestions(aesRes.hitl_suggestions || [])
      const initCats: Record<string, string> = {}
      const initTags: Record<string, Record<string, string>> = {}
      for (const it of aesRes.items) {
        initCats[it.piece_id] = it.category
        initTags[it.piece_id] = {
          colour: it.colour || "",
          fit: it.tags?.fit || "regular",
          fabric: it.tags?.fabric || "",
          pattern: it.tags?.pattern || "solid",
          mood: it.tags?.mood || "minimalist",
        }
      }
      setAestheraCategoryOverrides(initCats)
      setAestheraTagOverrides(initTags)
      if (aesRes.inferred_gender === "men" || aesRes.inferred_gender === "women") {
        setGender(aesRes.inferred_gender)
      }
      const first = aesRes.items[0]
      setEditedCategory(first.category)
      setEditedColor(first.colour)
      setEditedFit(first.tags?.fit || "regular")
      setEditedFabric(first.tags?.fabric || "")
      setEditedPattern(first.tags?.pattern || "solid")
      setEditedMood(first.tags?.mood || "minimalist")
    } else {
      setErrorMessage(aesRes.error || "Could not analyze uploaded inspiration image.")
    }
  }

  const handleSelectWardrobeItem = async (item: WardrobeItem) => {
    setSelectedWardrobeItem(item)
    setUploadedDataUrl(null)
    setUploadedPreviewUrl(null)
    setAestheraLookId("")
    setAestheraItems([])
    setAestheraLookSummary(null)
    setAiExplanation(null)
    setErrorMessage(null)
    setNoticeMessage(null)
    setMatchResult(null)
    setLockedByCategory({})
    setSwappedIndexByCategory({})
    setSeenProductIds([])
    setRejectedProductIds([])
    setAlternativesOffset(0)

    setIsAnalyzing(true)
    const res = await analyzeMatchGarment({ wardrobeItem: item })
    setIsAnalyzing(false)
    if (res.ok && res.garment_analysis) {
      setSessionId(res.session_id || "")
      setGarmentAnalysis(res.garment_analysis)
      syncEditableFieldsFromAnalysis(res.garment_analysis)
    } else {
      setErrorMessage(res.error || "Could not inspect selected wardrobe item.")
    }
  }

  const _aestheraProductToMatchedRec = (p: AestheraProductMatch): MatchedProductRecommendation => {
    const score = Math.round(Math.max(15, Math.min(98, (p.closest || 0) * 100)))
    const yoursScore = Math.round(Math.max(15, Math.min(98, (p.yours || 0) * 100)))
    const ver = p.match_verification
    const colourScore = ver
      ? Math.round(Math.max(15, Math.min(98, 100 - (ver.colour_delta_e || 0) * 1.3)))
      : score
    return {
      product: {
        id: p.id,
        title: p.title,
        brand: p.brand || p.source,
        category: p.target_category,
        price: p.price,
        formatted_price: p.formatted_price,
        retailer: p.source,
        retailer_id: p.retailer_id,
        product_url: p.url,
        image_url: p.image_url || undefined,
      } as ShoppingProductItem,
      target_category: p.target_category,
      compatibility_score: score,
      breakdown: {
        color_harmony: colourScore,
        style_compatibility: score,
        occasion_compatibility: yoursScore,
        visual_compatibility: score,
        personal_profile_fit: yoursScore,
        user_preferences: yoursScore,
        budget_availability: parsedBudgetInr && p.price > parsedBudgetInr ? 45 : 88,
        weights_used: { visual: 0.58, colour_lab: 0.22, adapter_check: 0.12, quality: 0.08 },
        harmony_rule: "Marqo-FashionSigLIP + Kaggle v2 Contrastive Style + Live CIELAB Colour Verification",
        hard_constraints_passed: ver ? ver.verdict !== "mismatch_warning" : true,
        conflict_flags: ver?.issues && ver.issues.length > 0 ? ver.issues : undefined,
        personal_preference_score: yoursScore,
      },
      why_it_matches: p.ai_reason || `${p.match_label} verified visually across live shopping sites.`,
      styling_tip: null,
      cautions: ver?.issues || [],
    }
  }

  const handleGenerateMatches = async (opts?: { isAlternatives?: boolean; extraExcludedIds?: string[] }) => {
    // Path A: AESTHÉRA Hugging Face + Kaggle Adapter + Online HITL Self-Tuning + AI Explanation pipeline
    if (inputMode === "upload" && aestheraLookId) {
      setIsMatching(true)
      setErrorMessage(null)
      if (!opts?.extraExcludedIds?.length) setNoticeMessage(null)

      const nextOffset = opts?.isAlternatives ? alternativesOffset + 1 : 0
      const exclusions = Array.from(
        new Set([
          ...rejectedProductIds,
          ...(opts?.extraExcludedIds || []),
          ...(opts?.isAlternatives ? seenProductIds : []),
        ])
      )

      const aesRec = await recommendAestheraOutfits({
        lookId: aestheraLookId,
        gender,
        budget: parsedBudgetInr,
        preference: [preferenceTwist.trim(), stylingRequest.trim()].filter(Boolean).join(". "),
        categories: aestheraCategoryOverrides,
        tagOverrides: aestheraTagOverrides,
        customizations: buildCustomizationsPayload(),
        userContext: userProfileCtx || undefined,
        excludedProductIds: exclusions,
        alternativesOffset: nextOffset,
        userId: user?.id,
        perPieceLimit: 16,
      })

      setIsMatching(false)
      if (!aesRec.ok) {
        setErrorMessage(aesRec.error || "AESTHÉRA recommendation failed.")
        return
      }

      setAiExplanation(aesRec.ai_explanation || null)
      setVerificationSummary(aesRec.verification_summary || null)
      if (aesRec.hitl_tuning_profile) {
        setHitlTuningProfile(aesRec.hitl_tuning_profile)
      }
      if (aesRec.hitl_suggestions && aesRec.hitl_suggestions.length > 0) {
        setHitlSuggestions(aesRec.hitl_suggestions)
      }

      const vMap: Record<string, AestheraMatchVerification> = {}
      const lMap: Record<string, string> = {}
      // Map AESTHÉRA candidates into unified MatchRecommendationResponse structure so Lock/Swap,
      // 3-Route Tabs, Category Explorer, Feedback & Wardrobe saving work seamlessly!
      const recsByCat: Record<string, MatchedProductRecommendation[]> = {}
      const allRecs: MatchedProductRecommendation[] = []
      for (const [cat, items] of Object.entries(aesRec.candidates_by_category || {})) {
        for (const item of items) {
          if (item.match_verification) vMap[item.id] = item.match_verification
          if (item.match_label) lMap[item.id] = item.match_label
        }
        const mapped = items.map(_aestheraProductToMatchedRec)
        recsByCat[cat] = mapped
        allRecs.push(...mapped)
      }
      setVerificationMap(vMap)
      setMatchLabelMap(lMap)
      for (const missingCat of aesRec.missing || []) {
        if (!recsByCat[missingCat]) recsByCat[missingCat] = []
      }

      setMatchResult({
        ok: true,
        session_id: aestheraLookId,
        recommendations_by_category: recsByCat,
        all_recommendations: allRecs,
        search_queries_used: aesRec.queries_used || {},
        retailer_statuses: [],
        outfit_presentation: {
          headline: aestheraLookSummary?.headline || "AESTHÉRA Recreated Outfit",
          styling_overview: aesRec.ai_explanation?.overall_summary || "",
          color_story: aestheraItems.map((i) => `${i.colour} ${aestheraCategoryOverrides[i.piece_id] || i.category}`).join(" + "),
          profile_note: userProfileCtx?.palette_name
            ? `Blended with your ${userProfileCtx.palette_name} colour profile.`
            : null,
        },
        alternatives_offset: nextOffset,
        has_more_alternatives: true,
      })
      setAlternativesOffset(nextOffset)
      const newlyShown = allRecs.map((r) => r.product.id)
      setSeenProductIds((prev) =>
        opts?.isAlternatives ? Array.from(new Set([...prev, ...newlyShown])) : newlyShown
      )
      setSwappedIndexByCategory({})
      setPreferredOutfitId(null)
      setRejectingProductId(null)
      setRejectionReasonDraft("")
      setActiveResultTab("all")
      return
    }

    // Path B: Digital Wardrobe matching flow
    const hasGarment = Boolean(uploadedDataUrl || selectedWardrobeItem || effectiveGarmentAnalysis)
    if (!hasGarment) {
      setErrorMessage("Please upload an inspiration image or select a piece from your Digital Wardrobe first.")
      return
    }

    setIsMatching(true)
    setErrorMessage(null)
    setNoticeMessage(null)

    const nextOffset = opts?.isAlternatives ? alternativesOffset + 1 : 0
    const exclusions = opts?.isAlternatives
      ? Array.from(new Set([...rejectedProductIds, ...seenProductIds]))
      : [...rejectedProductIds]

    if (opts?.isAlternatives && sessionId && matchResult?.all_recommendations?.length) {
      const topPrev = matchResult.all_recommendations[0]
      void submitMatchFeedback({
        sessionId,
        productId: topPrev.product.id,
        productTitle: topPrev.product.title,
        targetCategory: topPrev.target_category,
        retailerId: topPrev.product.retailer_id,
        feedbackType: "request_alternatives",
        garmentCategory: effectiveGarmentAnalysis?.main_category,
        garmentColor: effectiveGarmentAnalysis?.primary_color,
        compatibilityScore: topPrev.compatibility_score,
        outfitId: matchResult.whole_outfit_evaluation?.outfit_id,
        selectedProductIds: seenProductIds.slice(0, 12),
        outfitSnapshot: matchResult.whole_outfit_evaluation || undefined,
        metadata: {
          previous_offset: alternativesOffset,
          next_offset: nextOffset,
          excluded_count: exclusions.length,
        },
        authToken: session?.access_token,
      })
    }

    const res = await generateMatchRecommendations({
      sessionId: sessionId || undefined,
      imageDataUrl: effectiveGarmentAnalysis ? null : uploadedDataUrl,
      wardrobeItem: selectedWardrobeItem,
      garmentAnalysis: effectiveGarmentAnalysis,
      stylingRequest: buildComposedPrompt(),
      customizations: buildCustomizationsPayload(),
      userContext: userProfileCtx,
      excludeProductIds: exclusions,
      alternativesOffset: nextOffset,
      perCategoryLimit: 6,
      authToken: session?.access_token,
    })

    setIsMatching(false)

    if (!res.ok) {
      setErrorMessage(res.error || "Failed to generate outfit matches.")
      return
    }

    setSessionId(res.session_id)
    if (res.garment_analysis && !garmentAnalysis) {
      setGarmentAnalysis(res.garment_analysis)
      syncEditableFieldsFromAnalysis(res.garment_analysis)
    }
    setMatchResult(res)
    setSwappedIndexByCategory({})
    setPreferredOutfitId(null)
    setRejectingProductId(null)
    setRejectionReasonDraft("")
    setActiveResultTab("all")
    setAlternativesOffset(nextOffset)

    const newlyShown = (res.all_recommendations || []).map((r) => r.product.id)
    setSeenProductIds((prev) =>
      opts?.isAlternatives ? Array.from(new Set([...prev, ...newlyShown])) : newlyShown
    )
  }

  // Compute the 3 AESTHÉRA Outfit Routes dynamically (Closest Match / Smart Budget / Your Version)
  const outfitRoutes: Record<OutfitRouteKey, BuiltOutfitRoute> = useMemo(() => {
    const byCat = matchResult?.recommendations_by_category || {}
    const categories = Object.keys(byCat)
    const groups = categories.map((category) => ({
      category,
      candidates: byCat[category] || [],
    }))
    const missingCategories = groups.filter((g) => g.candidates.length === 0).map((g) => g.category)

    const closestBuilt = buildBestCombination(
      groups,
      (r) => r.compatibility_score || 0,
      null,
      lockedByCategory,
      swappedIndexByCategory
    )

    const smartBudgetBuilt = buildBestCombination(
      groups,
      (r) => r.compatibility_score || 0,
      parsedBudgetInr,
      lockedByCategory,
      swappedIndexByCategory
    )

    const yourVersionBuilt = buildBestCombination(
      groups,
      scoreForYourVersion,
      parsedBudgetInr,
      lockedByCategory,
      swappedIndexByCategory
    )

    return {
      closest: {
        key: "closest",
        title: "Closest Match",
        subtitle: "Highest visual & aesthetic similarity to your inspiration, ignoring budget cap.",
        pieces: closestBuilt.pieces,
        totalInr: closestBuilt.totalInr,
        budgetCapInr: null,
        withinBudget: true,
        isNull: closestBuilt.isNull,
        missingCategories,
      },
      smart_budget: {
        key: "smart_budget",
        title: "Smart Budget",
        subtitle: parsedBudgetInr
          ? `Best visual similarity staying within your ₹${Math.round(parsedBudgetInr).toLocaleString("en-IN")} total budget.`
          : "Best similarity optimized for value across categories (set a budget cap above to enforce).",
        pieces: smartBudgetBuilt.pieces,
        totalInr: smartBudgetBuilt.totalInr,
        budgetCapInr: parsedBudgetInr,
        withinBudget: !smartBudgetBuilt.isNull && (parsedBudgetInr === null || smartBudgetBuilt.totalInr <= parsedBudgetInr),
        isNull: smartBudgetBuilt.isNull,
        missingCategories,
      },
      your_version: {
        key: "your_version",
        title: "Your Version",
        subtitle: preferenceTwist.trim()
          ? `Blended with "${preferenceTwist.trim()}" & your style profile${parsedBudgetInr ? ` under ₹${Math.round(parsedBudgetInr).toLocaleString("en-IN")}` : ""}.`
          : `Blended with your personal style profile & preferences${parsedBudgetInr ? ` under ₹${Math.round(parsedBudgetInr).toLocaleString("en-IN")}` : ""}.`,
        pieces: yourVersionBuilt.pieces,
        totalInr: yourVersionBuilt.totalInr,
        budgetCapInr: parsedBudgetInr,
        withinBudget: !yourVersionBuilt.isNull && (parsedBudgetInr === null || yourVersionBuilt.totalInr <= parsedBudgetInr),
        isNull: yourVersionBuilt.isNull,
        missingCategories,
      },
    }
  }, [matchResult, parsedBudgetInr, preferenceTwist, lockedByCategory, swappedIndexByCategory])

  const activeRoute = outfitRoutes[activeRouteTab]

  const handleToggleLockPiece = (category: string, productId: string) => {
    setLockedByCategory((prev) => {
      const next = { ...prev }
      if (next[category] === productId) {
        delete next[category]
      } else {
        next[category] = productId
      }
      return next
    })
  }

  const handleSwapPiece = (category: string) => {
    const candidates = matchResult?.recommendations_by_category?.[category] || []
    if (candidates.length <= 1) {
      setNoticeMessage(`No additional alternatives available in ${category}. Click "Show Alternatives" to fetch fresh options.`)
      setTimeout(() => setNoticeMessage(null), 3500)
      return
    }
    // Unlock category if locked so swap applies immediately
    setLockedByCategory((prev) => {
      if (!prev[category]) return prev
      const next = { ...prev }
      delete next[category]
      return next
    })
    setSwappedIndexByCategory((prev) => ({
      ...prev,
      [category]: ((prev[category] ?? 0) + 1) % candidates.length,
    }))
  }

  const handleRaiseBudget = (deltaInr: number) => {
    const nextBudget = (parsedBudgetInr || 2000) + deltaInr
    setTotalBudgetInr(String(nextBudget))
    setNoticeMessage(`Budget raised to ₹${nextBudget.toLocaleString("en-IN")} — outfit routes updated immediately.`)
    setTimeout(() => setNoticeMessage(null), 3500)
  }

  const handleFeedback = async (
    rec: MatchedProductRecommendation,
    feedbackType: MatchFeedbackType,
    reasonNote?: string,
    autoRefreshAfterReject: boolean = false
  ) => {
    if (!sessionId) return
    const actionKey = `${rec.product.id}:${feedbackType}`
    if (submittingFeedbackKey === actionKey) return
    setSubmittingFeedbackKey(actionKey)
    setFeedbackMap((prev) => ({ ...prev, [rec.product.id]: feedbackType }))

    const isNegative =
      feedbackType === "dislike" ||
      feedbackType === "reject_recommendation" ||
      feedbackType === "fit_comfort_mismatch" ||
      feedbackType === "color_style_unsuitable"

    if (isNegative) {
      setRejectedProductIds((prev) => Array.from(new Set([...prev, rec.product.id])))
      setSeenProductIds((prev) => Array.from(new Set([...prev, rec.product.id])))
      // Unlock if the user disapproved a previously locked piece
      setLockedByCategory((prev) => {
        if (prev[rec.target_category] !== rec.product.id) return prev
        const next = { ...prev }
        delete next[rec.target_category]
        return next
      })
    }

    const ver = verificationMap[rec.product.id]
    // 1. Send to AESTHÉRA Online HITL Self-Tuning Engine (permanently blocks item + visual repulsion + review parsing!)
    const aesFbPromise = submitAestheraFeedback({
      productId: rec.product.id,
      productTitle: rec.product.title,
      feedbackType,
      reasonNote: reasonNote?.trim() || "",
      productUrl: rec.product.product_url || undefined,
      imageUrl: rec.product.image_url || undefined,
      brand: rec.product.brand || undefined,
      retailerId: rec.product.retailer_id,
      targetCategory: rec.target_category,
      detectedColour: ver?.detected_colour || "",
      detectedPattern: ver?.detected_pattern || "",
      price: getNumericPrice(rec),
      userId: user?.id,
    })

    // 2. Also persist in legacy match feedback log when available
    const legacyPromise = submitMatchFeedback({
      sessionId,
      productId: rec.product.id,
      productTitle: rec.product.title,
      targetCategory: rec.target_category,
      retailerId: rec.product.retailer_id,
      feedbackType,
      reasonNote: reasonNote?.trim() || undefined,
      garmentCategory: effectiveGarmentAnalysis?.main_category,
      garmentColor: effectiveGarmentAnalysis?.primary_color,
      compatibilityScore: rec.compatibility_score,
      metadata: {
        ...(reasonNote?.trim() ? { rejection_reason: reasonNote.trim() } : {}),
        ...(matchResult?.styling_spec?.occasion ? { occasion: matchResult.styling_spec.occasion } : {}),
        ...(typeof rec.product.in_stock === "boolean" ? { in_stock: rec.product.in_stock } : {}),
      },
      authToken: session?.access_token,
    }).catch(() => ({ ok: false, error: undefined }))

    const [aesFb] = await Promise.all([aesFbPromise, legacyPromise])
    setSubmittingFeedbackKey(null)

    if (aesFb.ok) {
      if (aesFb.profile) {
        setHitlTuningProfile(aesFb.profile)
      }
      if (!isNegative) {
        setNoticeMessage(`Liked "${rec.product.title}" — AESTHÉRA boosted similar visual styles in your taste profile.`)
        setTimeout(() => setNoticeMessage(null), 4500)
        return
      }

      if (rejectingProductId === rec.product.id) {
        setRejectingProductId(null)
        setRejectionReasonDraft("")
      }

      // Immediately remove the rejected/disapproved item from current displayed routes & browse list!
      let remainingInSlot = 0
      setMatchResult((prev) => {
        if (!prev) return prev
        const nextByCat: Record<string, MatchedProductRecommendation[]> = {}
        for (const [cat, list] of Object.entries(prev.recommendations_by_category)) {
          nextByCat[cat] = list.filter((item) => item.product.id !== rec.product.id)
        }
        remainingInSlot = (nextByCat[rec.target_category] || []).length
        return {
          ...prev,
          recommendations_by_category: nextByCat,
          all_recommendations: prev.all_recommendations.filter((item) => item.product.id !== rec.product.id),
        }
      })

      const learnedTxt = (aesFb.learned_adjustments || []).slice(0, 3).join(" · ")
      const shouldRefresh = autoRefreshAfterReject || remainingInSlot < 2

      if (shouldRefresh && inputMode === "upload" && aestheraLookId) {
        setNoticeMessage(
          `AESTHÉRA learned from your review (${learnedTxt}). Fetching freshly tuned replacements...`
        )
        void handleGenerateMatches({ isAlternatives: true, extraExcludedIds: [rec.product.id] })
      } else {
        setNoticeMessage(
          `Removed & learned: ${learnedTxt}. This item won't be shown again.`
        )
        setTimeout(() => setNoticeMessage(null), 6000)
      }
    } else {
      setFeedbackMap((prev) => {
        const next = { ...prev }
        delete next[rec.product.id]
        return next
      })
      setErrorMessage(aesFb.error || "Could not save your review. Please try again.")
    }
  }

  const handleResetHitlReviews = async () => {
    const ok = await resetAestheraFeedback(user?.id)
    if (ok) {
      setHitlTuningProfile({
        blocked_count: 0,
        liked_count: 0,
        avoid_keywords: [],
        positive_cues: [],
        penalized_brands: [],
        recent_reasons: [],
      })
      setRejectedProductIds([])
      setSeenProductIds([])
      setNoticeMessage("Cleared learned rejection memory. Click Rebuild 3 Outfit Routes for a fresh search.")
      setTimeout(() => setNoticeMessage(null), 4000)
    }
  }

  const handleSaveRouteAsLook = async (
    route: BuiltOutfitRoute,
    feedbackType: "save_outfit" | "choose_preferred_outfit"
  ) => {
    if (!sessionId || route.isNull || route.pieces.length === 0) return
    const outfitId = `aesthera_${route.key}`
    const actionKey = `${outfitId}:${feedbackType}`
    if (submittingFeedbackKey === actionKey) return
    setSubmittingFeedbackKey(actionKey)

    const pieceIds = route.pieces.map((p) => p.product.id)
    const primaryPiece = route.pieces[0]

    if (feedbackType === "choose_preferred_outfit") {
      setPreferredOutfitId(outfitId)
    } else {
      setSavedOutfitIds((prev) => ({ ...prev, [outfitId]: true }))
    }

    const avgScore =
      route.pieces.reduce((acc, p) => acc + (p.compatibility_score || 0), 0) / route.pieces.length

    const syntheticSnapshot: WholeOutfitEvaluation = {
      outfit_id: outfitId,
      label: route.title,
      overall_score: Math.round(avgScore),
      outfit_compatibility_score: Math.round(avgScore),
      occasion_context_score: Math.round(avgScore),
      personal_preference_score: Math.round(avgScore),
      color_harmony_score: Math.round(avgScore),
      silhouette_coordination_score: Math.round(avgScore),
      fabric_coordination_score: Math.round(avgScore),
      confidence_score: 0.85,
      hard_constraints_passed: route.withinBudget,
      conflicts: [],
      strengths: [route.subtitle],
      explanation: route.subtitle,
      total_estimated_price_inr: route.totalInr,
      recommended_combination: route.pieces.map((p) => ({
        target_category: p.target_category,
        product_id: p.product.id,
        title: p.product.title,
        formatted_price: p.product.formatted_price,
        price: p.product.price ?? null,
        retailer: p.product.retailer,
        retailer_id: p.product.retailer_id,
        product_url: p.product.product_url,
        image_url: p.product.image_url || undefined,
      })),
    }

    const res = await submitMatchFeedback({
      sessionId,
      productId: primaryPiece.product.id,
      productTitle: `${route.title} — ${primaryPiece.product.title}`,
      targetCategory: "complete_outfit",
      retailerId: primaryPiece.product.retailer_id,
      feedbackType,
      garmentCategory: effectiveGarmentAnalysis?.main_category,
      garmentColor: effectiveGarmentAnalysis?.primary_color,
      compatibilityScore: Math.round(avgScore),
      outfitId,
      selectedProductIds: pieceIds,
      outfitSnapshot: syntheticSnapshot,
      metadata: {
        route_key: route.key,
        gender,
        budget_cap_inr: route.budgetCapInr,
        total_estimated_price_inr: route.totalInr,
        piece_count: route.pieces.length,
        locked_categories: Object.keys(lockedByCategory),
      },
      authToken: session?.access_token,
    })
    setSubmittingFeedbackKey(null)

    if (res.ok) {
      setNoticeMessage(
        feedbackType === "choose_preferred_outfit"
          ? `Marked "${route.title}" as your preferred outfit route.`
          : `Saved "${route.title}" look snapshot (₹${Math.round(route.totalInr).toLocaleString("en-IN")}).`
      )
      setTimeout(() => setNoticeMessage(null), 4000)
    } else {
      if (feedbackType === "choose_preferred_outfit") setPreferredOutfitId(null)
      else setSavedOutfitIds((prev) => ({ ...prev, [outfitId]: false }))
      setErrorMessage(res.error || "Could not save outfit feedback.")
    }
  }

  const handleSaveToWardrobe = async (product: ShoppingProductItem) => {
    if (!isAuthenticated || !user) {
      setErrorMessage("Please sign in to save matched items to your Digital Wardrobe.")
      return
    }
    setSavingActionId(product.id)
    const { success, error } = await saveShoppingProductToWardrobe(product, user.id)
    setSavingActionId(null)
    if (error || !success) {
      setErrorMessage(error?.message || "Could not save item to wardrobe.")
      return
    }
    setNoticeMessage(`"${product.title}" saved to your Digital Wardrobe!`)
    setTimeout(() => setNoticeMessage(null), 3500)
  }

  const handleSaveToOutfit = async (product: ShoppingProductItem, outfitId: string) => {
    if (!isAuthenticated || !user) return
    setSavingActionId(product.id)
    const { success, error } = await saveShoppingProductToOutfit(product, outfitId, user.id)
    setSavingActionId(null)
    if (error || !success) {
      setErrorMessage(error?.message || "Could not add item to outfit.")
      return
    }
    setOutfitModalProduct(null)
    setNoticeMessage(`Added "${product.title}" to your outfit look!`)
    setTimeout(() => setNoticeMessage(null), 3500)
  }

  const toggleChip = (list: string[], value: string, setter: (next: string[]) => void) => {
    if (list.includes(value)) setter(list.filter((v) => v !== value))
    else setter([...list, value])
  }

  const activePreviewImage =
    inputMode === "upload" ? uploadedPreviewUrl : selectedWardrobeItem?.image || null

  const categoryTabs = matchResult ? Object.keys(matchResult.recommendations_by_category || {}) : []

  const visibleRecommendations: MatchedProductRecommendation[] = matchResult
    ? activeResultTab === "all"
      ? matchResult.all_recommendations || []
      : matchResult.recommendations_by_category[activeResultTab] || []
    : []

  // Current active step for the 4-step AESTHÉRA progress rail
  const currentWorkflowStep = matchResult ? 4 : (aestheraItems.length > 0 || garmentAnalysis) ? 3 : activePreviewImage ? 2 : 1

  return (
    <div className="space-y-8 animate-in fade-in duration-300">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-[#E6E0D4] pb-6">
        <SectionHeading
          eyebrow="AESTHÉRA • Visual Fashion Intelligence"
          title="Match My <i>Outfit</i>"
          subtitle="Upload an inspiration photo (Pinterest pin, movie still, screenshot) or choose a wardrobe piece, refine detected garments & tags, set gender and INR budget, and explore Closest Match, Smart Budget, and Your Version."
          italicAccents
        />
        <div className="flex flex-wrap items-center gap-2.5">
          <AiModelStatus compact />
          <Link to="/shopping">
            <Button variant="outline" size="sm">
              <ShoppingBag className="w-3.5 h-3.5 mr-1.5" />
              Shopping Studio
            </Button>
          </Link>
        </div>
      </div>

      {/* 4-Step AESTHÉRA Journey Stepper */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5">
        {[
          { step: 1, label: "1. Upload Look", desc: "Pin, still or wardrobe" },
          { step: 2, label: "2. Review & Edit Tags", desc: "Category, Indian wear, fit" },
          { step: 3, label: "3. Gender & Budget", desc: "INR cap & style twist" },
          { step: 4, label: "4. 3 Outfit Routes", desc: "Closest, Budget & Yours" },
        ].map((item) => {
          const completed = currentWorkflowStep > item.step
          const active = currentWorkflowStep === item.step
          return (
            <div
              key={item.step}
              className={`px-3.5 py-2.5 rounded-xl border text-xs transition ${
                active
                  ? "bg-[#842D40] text-white border-[#842D40] shadow-xs"
                  : completed
                  ? "bg-[#EBF5EE] text-[#2D5A27] border-[#B7E4C7]"
                  : "bg-white text-[#766E79] border-[#E6E0D4]"
              }`}
            >
              <div className="font-semibold flex items-center justify-between">
                <span>{item.label}</span>
                {completed && <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />}
              </div>
              <p className={`text-[11px] mt-0.5 ${active ? "text-white/80" : "opacity-80"}`}>
                {item.desc}
              </p>
            </div>
          )
        })}
      </div>

      {/* Live CPU Pipeline Progress Banner */}
      {(isAnalyzing || isMatching) && (
        <div className="p-4 rounded-2xl bg-[#FAF0E6] border border-[#E6E0D4] flex items-center gap-3.5 text-sm text-[#842D40] shadow-xs">
          <RefreshCw className="w-5 h-5 animate-spin shrink-0" />
          <div className="flex-1">
            <p className="font-semibold">{PROGRESS_STAGES[progressStageIdx]}</p>
            <p className="text-xs text-[#766E79] mt-0.5">
              Running visual intelligence & live retailer matching — hang tight, prices are verified in INR.
            </p>
          </div>
        </div>
      )}

      {/* Notices & Errors */}
      {noticeMessage && (
        <div className="p-4 rounded-xl bg-[#EBF5EE] border border-[#B7E4C7] text-[#2D5A27] text-sm flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            <span>{noticeMessage}</span>
          </div>
          <button onClick={() => setNoticeMessage(null)}>
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {errorMessage && (
        <div className="p-4 rounded-xl bg-[#FDF2F2] border border-[#F8B4B4] text-[#842D40] text-sm flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{errorMessage}</span>
          </div>
          <button onClick={() => setErrorMessage(null)}>
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Top 2-Column Workspace: Steps 1 & 2 (Left) + Step 3 Controls (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* LEFT COLUMN: Step 1 (Upload/Wardrobe) + Step 2 (Detected Pieces & Editable Tags) */}
        <Card className="lg:col-span-5 rounded-2xl border-[#E6E0D4] bg-white shadow-2xs">
          <CardContent className="p-5 space-y-5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-serif text-lg font-semibold text-[#211D22]">
                1. Inspiration Look
              </h2>
              <div className="inline-flex rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] p-1">
                <button
                  type="button"
                  onClick={() => setInputMode("upload")}
                  className={`px-3 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
                    inputMode === "upload"
                      ? "bg-[#842D40] text-white"
                      : "text-[#766E79] hover:text-[#211D22]"
                  }`}
                >
                  <Upload className="w-3 h-3 inline mr-1" />
                  Upload
                </button>
                <button
                  type="button"
                  onClick={() => setInputMode("wardrobe")}
                  className={`px-3 py-1 rounded-lg text-xs font-medium transition cursor-pointer ${
                    inputMode === "wardrobe"
                      ? "bg-[#842D40] text-white"
                      : "text-[#766E79] hover:text-[#211D22]"
                  }`}
                >
                  <Shirt className="w-3 h-3 inline mr-1" />
                  Wardrobe ({wardrobeItems.length})
                </button>
              </div>
            </div>

            {inputMode === "upload" ? (
              <label className="block border-2 border-dashed border-[#E6E0D4] hover:border-[#842D40] rounded-2xl p-5 text-center cursor-pointer bg-[#FAF7F1]/70 transition">
                <Upload className="w-6 h-6 text-[#842D40] mx-auto mb-2" />
                <p className="text-sm font-medium text-[#211D22]">
                  {uploadedPreviewUrl
                    ? "Replace inspiration image"
                    : "Upload Pinterest pin, movie still, or screenshot"}
                </p>
                <p className="text-xs text-[#766E79] mt-1">
                  JPG, PNG, or WEBP (max 8 MB) — Western &amp; Indian wear supported
                </p>
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </label>
            ) : wardrobeItems.length === 0 ? (
              <div className="p-5 rounded-2xl border border-dashed border-[#E6E0D4] bg-[#FAF7F1]/60 text-center space-y-2.5">
                <Shirt className="w-7 h-7 text-[#C5BAF3] mx-auto" />
                <p className="text-sm font-medium text-[#211D22]">No Wardrobe Pieces Yet</p>
                <p className="text-xs text-[#766E79]">
                  Upload an inspiration photo above or add garments to your Digital Wardrobe first.
                </p>
                <Link to="/wardrobe">
                  <Button variant="outline" size="sm" className="text-xs mt-1">
                    Open Wardrobe
                  </Button>
                </Link>
              </div>
            ) : (
              <div className="grid grid-cols-3 gap-2.5 max-h-56 overflow-y-auto pr-1">
                {wardrobeItems.map((item) => {
                  const selected = selectedWardrobeItem?.id === item.id
                  return (
                    <button
                      type="button"
                      key={item.id}
                      onClick={() => handleSelectWardrobeItem(item)}
                      className={`text-left rounded-xl overflow-hidden border transition cursor-pointer ${
                        selected
                          ? "border-[#842D40] ring-2 ring-[#842D40]/25 bg-[#FAF7F1]"
                          : "border-[#E6E0D4] hover:border-[#842D40]/50 bg-white"
                      }`}
                    >
                      <div className="aspect-square bg-[#FAF7F1] overflow-hidden">
                        <img src={item.image} alt={item.name} className="w-full h-full object-cover" />
                      </div>
                      <div className="p-1.5">
                        <p className="text-[11px] font-medium text-[#211D22] truncate">{item.name}</p>
                        <p className="text-[10px] text-[#766E79] truncate">{item.color}</p>
                      </div>
                    </button>
                  )
                })}
              </div>
            )}

            {/* Step 2: Detected Pieces & Editable Category / Tags (SegFormer-B2 + FashionSigLIP + Kaggle Adapter) */}
            {activePreviewImage && (
              <div className="rounded-2xl bg-[#FAF7F1] border border-[#E6E0D4] p-4 space-y-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-[#842D40]">
                    2. Detected Piece{aestheraItems.length > 1 ? `s (${aestheraItems.length})` : ""} &amp; Editable Tags
                  </span>
                  {(garmentAnalysis || aestheraItems.length > 0) && (
                    <button
                      type="button"
                      onClick={() => setEditingPieceTags((v) => !v)}
                      className="text-[11px] font-medium text-[#842D40] hover:underline inline-flex items-center gap-1 cursor-pointer"
                    >
                      <Edit3 className="w-3 h-3" />
                      {editingPieceTags ? "Done Editing" : "Correct Tags"}
                    </button>
                  )}
                </div>

                {/* Multi-Piece AESTHÉRA SegFormer-B2 + Kaggle Adapter Output */}
                {aestheraItems.length > 0 ? (
                  <div className="space-y-3">
                    {/* AI Stylist Look Breakdown */}
                    {aestheraLookSummary && (
                      <div className="p-3 rounded-xl bg-white border border-[#E6E0D4] space-y-1.5 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-serif font-semibold text-[#211D22] flex items-center gap-1.5">
                            <Sparkles className="w-3.5 h-3.5 text-[#842D40]" />
                            {aestheraLookSummary.headline}
                          </span>
                          <Badge variant="lavender" className="text-[9px] shrink-0">
                            AI: {aestheraLookSummary.ai_provider === "structured_fallback" ? "Stylist Engine" : aestheraLookSummary.ai_provider}
                          </Badge>
                        </div>
                        <p className="text-[#4F4A52] leading-relaxed">{aestheraLookSummary.summary}</p>
                        {aestheraModelsUsed && (
                          <div className="flex flex-wrap gap-1 pt-0.5 text-[9px] text-[#766E79]">
                            <span className="px-1.5 py-0.5 rounded bg-[#FAF7F1] border border-[#E6E0D4]">
                              SegFormer-B2
                            </span>
                            <span className="px-1.5 py-0.5 rounded bg-[#FAF7F1] border border-[#E6E0D4]">
                              Marqo-FashionSigLIP
                            </span>
                            <span className="px-1.5 py-0.5 rounded bg-[#EBF5EE] text-[#2D5A27] border border-[#B7E4C7]">
                              Kaggle Indian+Western Adapter
                            </span>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Segmented Piece Cards with Inline Category & Tag Overrides */}
                    <div className="space-y-2.5 max-h-80 overflow-y-auto pr-1">
                      {aestheraItems.map((piece) => {
                        const catVal = aestheraCategoryOverrides[piece.piece_id] ?? piece.category
                        const tagVal = aestheraTagOverrides[piece.piece_id] || {
                          colour: piece.colour,
                          fit: piece.tags?.fit || "regular",
                          fabric: piece.tags?.fabric || "",
                          pattern: piece.tags?.pattern || "solid",
                          mood: piece.tags?.mood || "minimalist",
                        }
                        const updatePieceTag = (field: string, value: string) => {
                          setAestheraTagOverrides((prev) => ({
                            ...prev,
                            [piece.piece_id]: { ...tagVal, [field]: value },
                          }))
                        }

                        return (
                          <div
                            key={piece.piece_id}
                            className="p-2.5 rounded-xl bg-white border border-[#E6E0D4] space-y-2 text-xs"
                          >
                            <div className="flex gap-3 items-start">
                              <img
                                src={piece.crop_data_url || activePreviewImage}
                                alt={catVal}
                                className="w-16 h-20 object-contain rounded-lg border border-[#E6E0D4] bg-[#FAF7F1] shrink-0"
                              />
                              <div className="flex-1 min-w-0 space-y-1.5">
                                <div className="flex items-center justify-between gap-1.5 flex-wrap">
                                  <span className="text-[10px] uppercase font-semibold text-[#766E79]">
                                    Mask: {piece.part}
                                  </span>
                                  {piece.indian_wear_upgraded && (
                                    <Badge variant="rose" className="text-[9px]">
                                      Indian Wear Auto-Detected
                                    </Badge>
                                  )}
                                </div>

                                <select
                                  value={catVal}
                                  onChange={(e) =>
                                    setAestheraCategoryOverrides((prev) => ({
                                      ...prev,
                                      [piece.piece_id]: e.target.value,
                                    }))
                                  }
                                  className="w-full px-2 py-1 rounded-lg bg-[#FAF7F1] border border-[#E6E0D4] text-xs font-medium text-[#211D22] capitalize"
                                >
                                  {catVal &&
                                    !DETECTED_CATEGORY_GROUPS.some((g) =>
                                      g.options.some((o) => o.value === catVal)
                                    ) && <option value={catVal}>Detected: {catVal.replace(/_/g, " ")}</option>}
                                  {DETECTED_CATEGORY_GROUPS.map((grp) => (
                                    <optgroup key={grp.group} label={grp.group}>
                                      {grp.options.map((opt) => (
                                        <option key={opt.value} value={opt.value}>
                                          {opt.label}
                                        </option>
                                      ))}
                                    </optgroup>
                                  ))}
                                </select>

                                <div className="flex flex-wrap gap-1">
                                  <Badge variant="outline" className="text-[10px] flex items-center gap-1">
                                    <span
                                      className="w-2.5 h-2.5 rounded-full border border-black/20 inline-block"
                                      style={{ backgroundColor: piece.colour_hex || "#888" }}
                                    />
                                    {tagVal.colour || piece.colour}
                                  </Badge>
                                  <Badge variant="lavender" className="text-[10px] capitalize">
                                    {tagVal.fit}
                                  </Badge>
                                  <Badge variant="outline" className="text-[10px] capitalize">
                                    {tagVal.fabric || "fabric"}
                                  </Badge>
                                  <Badge variant="outline" className="text-[10px] capitalize">
                                    {tagVal.pattern}
                                  </Badge>
                                  <Badge variant="sage" className="text-[10px] capitalize">
                                    {tagVal.mood}
                                  </Badge>
                                </div>
                              </div>
                            </div>

                            {editingPieceTags && (
                              <div className="pt-2 border-t border-[#E6E0D4] grid grid-cols-2 gap-2 text-[11px]">
                                <input
                                  type="text"
                                  value={tagVal.colour}
                                  onChange={(e) => updatePieceTag("colour", e.target.value)}
                                  placeholder="Colour"
                                  className="px-2 py-1 rounded bg-[#FAF7F1] border border-[#E6E0D4]"
                                />
                                <select
                                  value={tagVal.fit}
                                  onChange={(e) => updatePieceTag("fit", e.target.value)}
                                  className="px-2 py-1 rounded bg-[#FAF7F1] border border-[#E6E0D4] capitalize"
                                >
                                  {FIT_OPTIONS.map((f) => (
                                    <option key={f} value={f}>{f}</option>
                                  ))}
                                </select>
                                <select
                                  value={tagVal.fabric}
                                  onChange={(e) => updatePieceTag("fabric", e.target.value)}
                                  className="px-2 py-1 rounded bg-[#FAF7F1] border border-[#E6E0D4] capitalize"
                                >
                                  {FABRIC_OPTIONS.map((f) => (
                                    <option key={f} value={f}>{f}</option>
                                  ))}
                                </select>
                                <select
                                  value={tagVal.mood}
                                  onChange={(e) => updatePieceTag("mood", e.target.value)}
                                  className="px-2 py-1 rounded bg-[#FAF7F1] border border-[#E6E0D4] capitalize"
                                >
                                  {MOOD_OPTIONS.map((m) => (
                                    <option key={m} value={m}>{m}</option>
                                  ))}
                                </select>
                              </div>
                            )}
                          </div>
                        )
                      })}
                    </div>

                    {/* Step 2 HITL Suggestions (Colour clarifications & missing companion prompts) */}
                    {hitlSuggestions.length > 0 && (
                      <div className="p-3 rounded-xl bg-amber-50/70 border border-amber-200/80 space-y-2 text-xs">
                        <div className="flex items-center gap-1.5 font-semibold text-amber-900 text-[11px] uppercase tracking-wider">
                          <Sparkles className="w-3.5 h-3.5 text-[#842D40]" />
                          HITL Quick Suggestions
                        </div>
                        <div className="space-y-1.5">
                          {hitlSuggestions.slice(0, 4).map((sug) => (
                            <div
                              key={sug.id}
                              className="flex flex-wrap items-center justify-between gap-2 bg-white/90 px-2.5 py-2 rounded-lg border border-amber-200/60"
                            >
                              <span className="text-[11px] text-[#211D22] flex-1 min-w-[160px]">
                                <strong>{sug.title}:</strong> {sug.message}
                              </span>
                              {sug.type === "colour_clarification" && sug.piece_id && sug.suggested_colour && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    const pid = sug.piece_id!
                                    const col = sug.suggested_colour!
                                    setAestheraTagOverrides((prev) => ({
                                      ...prev,
                                      [pid]: { ...(prev[pid] || {}), colour: col },
                                    }))
                                    setNoticeMessage(`Updated piece colour to "${col}". Click Rebuild 3 Outfit Routes to apply.`)
                                  }}
                                  className="px-2.5 py-1 rounded-lg bg-[#842D40] text-white text-[10px] font-semibold cursor-pointer hover:opacity-90"
                                >
                                  {sug.action_label || `Switch to ${sug.suggested_colour}`}
                                </button>
                              )}
                              {sug.type === "add_companion" && sug.target_category && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    const tc = sug.target_category!
                                    if (!customCategories.includes(tc)) {
                                      setCustomCategories((prev) => [...prev, tc])
                                    }
                                    setShowCustomControls(true)
                                    setNoticeMessage(`Added "${tc}" to Target Categories — click Recreate / Rebuild to include it in all 3 Outfit Routes!`)
                                  }}
                                  className={`px-2.5 py-1 rounded-lg text-[10px] font-semibold cursor-pointer border ${
                                    customCategories.includes(sug.target_category)
                                      ? "bg-emerald-600 text-white border-emerald-600"
                                      : "bg-white text-[#842D40] border-[#842D40] hover:bg-[#842D40] hover:text-white"
                                  }`}
                                >
                                  {customCategories.includes(sug.target_category) ? `✓ Added` : sug.action_label || `+ Add ${sug.target_category}`}
                                </button>
                              )}
                              {sug.type === "colour_palette_twist" && sug.suggested_colours && (
                                <div className="flex flex-wrap gap-1">
                                  {sug.suggested_colours.map((col) => (
                                    <button
                                      key={col}
                                      type="button"
                                      onClick={() => {
                                        const firstPid = aestheraItems[0]?.piece_id
                                        if (firstPid) {
                                          setAestheraTagOverrides((prev) => ({
                                            ...prev,
                                            [firstPid]: { ...(prev[firstPid] || {}), colour: col },
                                          }))
                                          setNoticeMessage(`Restyled primary piece to "${col}". Click Rebuild 3 Outfit Routes to fetch ${col} options!`)
                                        }
                                      }}
                                      className="px-2 py-0.5 rounded-md bg-white border border-[#842D40]/40 text-[#842D40] text-[10px] capitalize hover:bg-[#842D40] hover:text-white cursor-pointer"
                                    >
                                      Try {col}
                                    </button>
                                  ))}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                <>
                <div className="flex gap-3.5 items-start">
                  <img
                    src={activePreviewImage}
                    alt="Selected inspiration preview"
                    className="w-22 h-28 object-cover rounded-xl border border-[#E6E0D4] shrink-0 bg-white"
                  />
                  <div className="flex-1 min-w-0 space-y-2 text-xs">
                    {isAnalyzing ? (
                      <div className="flex items-center gap-2 text-[#842D40] py-4">
                        <RefreshCw className="w-4 h-4 animate-spin" />
                        <span>Segmenting &amp; tagging garment attributes...</span>
                      </div>
                    ) : garmentAnalysis ? (
                      <>
                        <p className="font-serif text-sm font-semibold text-[#211D22] line-clamp-1">
                          {garmentAnalysis.title}
                        </p>

                        {/* Quick Inline Category Override (always visible for Indian wear support!) */}
                        <div>
                          <label className="block text-[10px] font-semibold uppercase tracking-wider text-[#766E79] mb-1">
                            Category (pick Indian wear if needed)
                          </label>
                          <select
                            value={editedCategory}
                            onChange={(e) => setEditedCategory(e.target.value)}
                            className="w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6E0D4] text-xs font-medium text-[#211D22] capitalize focus:outline-none focus:ring-2 focus:ring-[#842D40]"
                          >
                            {editedCategory &&
                              !DETECTED_CATEGORY_GROUPS.some((g) =>
                                g.options.some((o) => o.value === editedCategory)
                              ) && (
                                <option value={editedCategory}>Detected: {editedCategory}</option>
                              )}
                            {DETECTED_CATEGORY_GROUPS.map((grp) => (
                              <optgroup key={grp.group} label={grp.group}>
                                {grp.options.map((opt) => (
                                  <option key={opt.value} value={opt.value}>
                                    {opt.label}
                                  </option>
                                ))}
                              </optgroup>
                            ))}
                          </select>
                        </div>

                        {/* Tag Pills Summary */}
                        <div className="flex flex-wrap gap-1.5 pt-0.5">
                          <Badge variant="outline" className="text-[10px] flex items-center gap-1 bg-white">
                            {garmentAnalysis.primary_color_hex && (
                              <span
                                className="w-2.5 h-2.5 rounded-full border border-black/20 inline-block"
                                style={{ backgroundColor: garmentAnalysis.primary_color_hex }}
                              />
                            )}
                            {editedColor || garmentAnalysis.primary_color}
                          </Badge>
                          <Badge variant="lavender" className="text-[10px] capitalize">
                            Fit: {editedFit || "regular"}
                          </Badge>
                          <Badge variant="outline" className="text-[10px] capitalize bg-white">
                            {editedPattern || "solid"}
                          </Badge>
                          {editedFabric && (
                            <Badge variant="outline" className="text-[10px] capitalize bg-white">
                              {editedFabric}
                            </Badge>
                          )}
                          <Badge variant="sage" className="text-[10px] capitalize">
                            {editedMood || "minimalist"}
                          </Badge>
                        </div>
                      </>
                    ) : (
                      <p className="text-[#766E79]">
                        Image ready. Click <strong>Recreate This Look</strong> to analyze &amp; match.
                      </p>
                    )}
                  </div>
                </div>

                {/* Expanded Inline Tag Correction Controls */}
                {garmentAnalysis && editingPieceTags && (
                  <div className="pt-3 border-t border-[#E6E0D4] grid grid-cols-2 gap-2.5 text-xs">
                    <div>
                      <label className="block text-[10px] font-semibold uppercase text-[#766E79] mb-1">
                        Colour
                      </label>
                      <input
                        type="text"
                        value={editedColor}
                        onChange={(e) => setEditedColor(e.target.value)}
                        placeholder="e.g. maroon, ivory, navy"
                        className="w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22]"
                      />
                    </div>
                    <div>
                      <label className="block text-[10px] font-semibold uppercase text-[#766E79] mb-1">
                        Fit
                      </label>
                      <select
                        value={editedFit}
                        onChange={(e) => setEditedFit(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22] capitalize"
                      >
                        {FIT_OPTIONS.map((f) => (
                          <option key={f} value={f}>{f}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] font-semibold uppercase text-[#766E79] mb-1">
                        Fabric
                      </label>
                      <select
                        value={editedFabric}
                        onChange={(e) => setEditedFabric(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22] capitalize"
                      >
                        <option value="">Auto / Unspecified</option>
                        {FABRIC_OPTIONS.map((f) => (
                          <option key={f} value={f}>{f}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[10px] font-semibold uppercase text-[#766E79] mb-1">
                        Pattern
                      </label>
                      <select
                        value={editedPattern}
                        onChange={(e) => setEditedPattern(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22] capitalize"
                      >
                        {PATTERN_OPTIONS.map((p) => (
                          <option key={p} value={p}>{p}</option>
                        ))}
                      </select>
                    </div>
                    <div className="col-span-2">
                      <label className="block text-[10px] font-semibold uppercase text-[#766E79] mb-1">
                        Aesthetic Mood
                      </label>
                      <div className="flex flex-wrap gap-1.5">
                        {MOOD_OPTIONS.map((m) => (
                          <button
                            key={m}
                            type="button"
                            onClick={() => setEditedMood(m)}
                            className={`px-2.5 py-1 rounded-lg border text-[11px] capitalize cursor-pointer transition ${
                              editedMood === m
                                ? "bg-[#842D40] text-white border-[#842D40]"
                                : "bg-white text-[#211D22] border-[#E6E0D4] hover:border-[#842D40]"
                            }`}
                          >
                            {m}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {garmentAnalysis?.quality?.warnings?.length ? (
                  <p className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-2.5 py-1.5">
                    {garmentAnalysis.quality.warnings[0]}
                  </p>
                ) : null}
                </>
                )}
              </div>
            )}

            {/* Privacy & Safety Note (AESTHÉRA Section 12) */}
            <div className="flex items-start gap-2 text-[11px] text-[#766E79] pt-1">
              <ShieldCheck className="w-3.5 h-3.5 text-[#588157] shrink-0 mt-0.5" />
              <span>
                Privacy-first: people in uploaded inspiration images are never identified, and original photos are not stored without consent.
              </span>
            </div>
          </CardContent>
        </Card>

        {/* RIGHT COLUMN: Step 3 (Gender, INR Budget, Preference Twist + Advanced) */}
        <Card className="lg:col-span-7 rounded-2xl border-[#E6E0D4] bg-white shadow-2xs">
          <CardContent className="p-5 space-y-5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-serif text-lg font-semibold text-[#211D22]">
                3. Gender, Total Budget (INR) &amp; Style Preference
              </h2>
              <Badge variant={userProfileCtx?.skin_tone_category ? "ready" : "lavender"} className="text-[10px]">
                {userProfileCtx?.skin_tone_category
                  ? `Profile Synced (${userProfileCtx.palette_name || userProfileCtx.skin_tone_category})`
                  : "Profile Advisory Ready"}
              </Badge>
            </div>

            {/* Gender + Total INR Budget Row */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Gender Selector */}
              <div className="space-y-1.5">
                <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                  Gender Focus
                </label>
                <div className="grid grid-cols-3 gap-1.5 p-1 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
                  {GENDER_OPTIONS.map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setGender(opt.id)}
                      className={`py-2 rounded-lg text-xs font-medium transition cursor-pointer ${
                        gender === opt.id
                          ? "bg-[#842D40] text-white shadow-xs"
                          : "text-[#766E79] hover:text-[#211D22]"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Total Budget (INR) */}
              <div className="space-y-1.5">
                <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                  Total Outfit Budget (₹ INR)
                </label>
                <div className="relative">
                  <IndianRupee className="w-3.5 h-3.5 text-[#766E79] absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="number"
                    min={300}
                    step={250}
                    placeholder="No budget cap"
                    value={totalBudgetInr}
                    onChange={(e) => setTotalBudgetInr(e.target.value)}
                    className="w-full pl-8 pr-3 py-2 text-sm rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
                  />
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {BUDGET_PRESETS_INR.map((amt) => (
                    <button
                      key={amt}
                      type="button"
                      onClick={() => setTotalBudgetInr(String(amt))}
                      className={`text-[10px] px-2 py-0.5 rounded-full border cursor-pointer transition ${
                        Number(totalBudgetInr) === amt
                          ? "bg-[#211D22] text-white border-[#211D22]"
                          : "bg-white text-[#766E79] border-[#E6E0D4] hover:border-[#842D40]"
                      }`}
                    >
                      ₹{amt.toLocaleString("en-IN")}
                    </button>
                  ))}
                  <button
                    type="button"
                    onClick={() => setTotalBudgetInr("")}
                    className={`text-[10px] px-2 py-0.5 rounded-full border cursor-pointer transition ${
                      !totalBudgetInr
                        ? "bg-[#211D22] text-white border-[#211D22]"
                        : "bg-white text-[#766E79] border-[#E6E0D4] hover:border-[#842D40]"
                    }`}
                  >
                    No Cap
                  </button>
                </div>
              </div>
            </div>

            {/* Personal Preference Twist (feeds "Your Version" route) */}
            <div className="space-y-2">
              <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                Your Twist / Preference <span className="font-normal normal-case">(powers &ldquo;Your Version&rdquo; tab)</span>
              </label>
              <input
                type="text"
                value={preferenceTwist}
                onChange={(e) => setPreferenceTwist(e.target.value)}
                placeholder='e.g. "more casual", "festive evening", "minimalist office", "no high heels"'
                className="w-full px-3.5 py-2.5 text-sm rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] text-[#211D22] placeholder-[#766E79] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
              />
              <div className="flex flex-wrap gap-1.5">
                {PREFERENCE_CHIPS.map((chip) => {
                  const active = preferenceTwist.toLowerCase() === chip.toLowerCase()
                  return (
                    <button
                      type="button"
                      key={chip}
                      onClick={() => setPreferenceTwist(active ? "" : chip)}
                      className={`text-[11px] px-2.5 py-1 rounded-full border transition cursor-pointer ${
                        active
                          ? "bg-[#842D40] text-white border-[#842D40]"
                          : "bg-[#FAF7F1] border-[#E6E0D4] text-[#766E79] hover:border-[#842D40] hover:text-[#211D22]"
                      }`}
                    >
                      {chip}
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Detailed Styling Request */}
            <div className="space-y-1.5">
              <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                What pieces should we find?
              </label>
              <textarea
                rows={2}
                value={stylingRequest}
                onChange={(e) => setStylingRequest(e.target.value)}
                placeholder='e.g. "Find matching shoes and a dupatta for a college cultural event" or "Recreate this complete outfit"'
                className="w-full p-3 text-sm rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] text-[#211D22] placeholder-[#766E79] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
              />
            </div>

            {/* Collapsible Advanced Customisation Panel */}
            <div className="rounded-xl border border-[#E6E0D4] bg-[#FAF7F1]/60 overflow-hidden">
              <button
                type="button"
                onClick={() => setShowCustomControls(!showCustomControls)}
                className="w-full px-4 py-2.5 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-[#211D22] cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <SlidersHorizontal className="w-3.5 h-3.5 text-[#842D40]" />
                  Advanced Filters: Categories, Occasion, Colours, Comfort &amp; Retailers
                </span>
                {showCustomControls ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>

              {showCustomControls && (
                <div className="px-4 pb-4 pt-2 border-t border-[#E6E0D4] space-y-4 text-xs">
                  <div>
                    <label className="block font-semibold text-[#766E79] mb-1.5">Target Categories to Match</label>
                    <div className="flex flex-wrap gap-1.5">
                      {TARGET_CATEGORY_OPTIONS.map((cat) => {
                        const active = customCategories.includes(cat.id)
                        return (
                          <button
                            type="button"
                            key={cat.id}
                            onClick={() => toggleChip(customCategories, cat.id, setCustomCategories)}
                            className={`px-2.5 py-1 rounded-lg border transition cursor-pointer ${
                              active
                                ? "bg-[#842D40] text-white border-[#842D40]"
                                : "bg-white text-[#211D22] border-[#E6E0D4] hover:border-[#842D40]"
                            }`}
                          >
                            {cat.label}
                          </button>
                        )
                      })}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div>
                      <label className="block font-semibold text-[#766E79] mb-1">Occasion</label>
                      <select
                        value={customOccasion}
                        onChange={(e) => setCustomOccasion(e.target.value)}
                        className="w-full p-2 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22]"
                      >
                        <option value="">Auto from prompt</option>
                        {OCCASION_OPTIONS.filter(Boolean).map((o) => (
                          <option key={o} value={o}>{o}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block font-semibold text-[#766E79] mb-1">Style Override</label>
                      <select
                        value={customStyle}
                        onChange={(e) => setCustomStyle(e.target.value)}
                        className="w-full p-2 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22]"
                      >
                        <option value="">Use detected mood</option>
                        {STYLE_OPTIONS.filter(Boolean).map((s) => (
                          <option key={s} value={s}>{s}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block font-semibold text-[#766E79] mb-1">Colour Harmony</label>
                      <select
                        value={customHarmony}
                        onChange={(e) => setCustomHarmony(e.target.value)}
                        className="w-full p-2 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22]"
                      >
                        {HARMONY_OPTIONS.map((h) => (
                          <option key={h.id} value={h.id}>{h.label}</option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <label className="block font-semibold text-[#766E79]">Preferred Colours</label>
                        {((userProfileCtx?.palette_core_colors && userProfileCtx.palette_core_colors.length > 0) ||
                          (userProfileCtx?.favorite_colors && userProfileCtx.favorite_colors.length > 0)) && (
                          <button
                            type="button"
                            onClick={() => {
                              const paletteNames = [
                                ...(userProfileCtx?.palette_core_colors || []).map((c) => c.name),
                                ...(userProfileCtx?.favorite_colors || []),
                              ]
                              const uniq = Array.from(new Set(paletteNames.filter(Boolean)))
                              if (uniq.length > 0) setCustomPreferredColors(uniq.slice(0, 6).join(", "))
                            }}
                            className="text-[10px] text-[#842D40] hover:underline font-semibold cursor-pointer"
                          >
                            Use My Skin-Tone Palette ({userProfileCtx?.palette_name || "Saved"})
                          </button>
                        )}
                      </div>
                      <input
                        type="text"
                        placeholder="e.g. burgundy, navy blue, ivory, gold"
                        value={customPreferredColors}
                        onChange={(e) => setCustomPreferredColors(e.target.value)}
                        className="w-full p-2 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22]"
                      />
                    </div>
                    <div>
                      <label className="block font-semibold text-[#766E79] mb-1">Excluded Colours</label>
                      <input
                        type="text"
                        placeholder="e.g. black, neon"
                        value={customExcludedColors}
                        onChange={(e) => setCustomExcludedColors(e.target.value)}
                        className="w-full p-2 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22]"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block font-semibold text-[#766E79] mb-1.5">Comfort Rules</label>
                      <div className="flex flex-wrap gap-1.5">
                        {COMFORT_CHIPS.map((c) => {
                          const active = customComfort.includes(c)
                          return (
                            <button
                              type="button"
                              key={c}
                              onClick={() => toggleChip(customComfort, c, setCustomComfort)}
                              className={`px-2.5 py-1 rounded-lg border capitalize cursor-pointer ${
                                active
                                  ? "bg-[#211D22] text-white border-[#211D22]"
                                  : "bg-white text-[#211D22] border-[#E6E0D4]"
                              }`}
                            >
                              {c}
                            </button>
                          )
                        })}
                      </div>
                    </div>
                    <div>
                      <label className="block font-semibold text-[#766E79] mb-1.5">Retailers</label>
                      <div className="flex flex-wrap gap-1.5">
                        {RETAILER_OPTIONS.map((r) => {
                          const active = customRetailers.includes(r.id)
                          return (
                            <button
                              type="button"
                              key={r.id}
                              onClick={() => toggleChip(customRetailers, r.id, setCustomRetailers)}
                              className={`px-2.5 py-1 rounded-lg border cursor-pointer ${
                                active
                                  ? "bg-[#842D40] text-white border-[#842D40]"
                                  : "bg-white text-[#211D22] border-[#E6E0D4]"
                              }`}
                            >
                              {r.name}
                            </button>
                          )
                        })}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Action Buttons */}
            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Button
                variant="burgundy"
                onClick={() => handleGenerateMatches({ isAlternatives: false })}
                disabled={isMatching || isAnalyzing}
                className="px-6"
              >
                {isMatching ? (
                  <>
                    <RefreshCw className="w-4 h-4 mr-2 animate-spin" />
                    Building 3 Outfit Routes...
                  </>
                ) : (
                  <>
                    <Wand2 className="w-4 h-4 mr-2" />
                    {matchResult ? "Rebuild 3 Outfit Routes" : "Recreate This Look"}
                  </>
                )}
              </Button>

              {matchResult && matchResult.all_recommendations.length > 0 && (
                <Button
                  variant="outline"
                  onClick={() => handleGenerateMatches({ isAlternatives: true })}
                  disabled={isMatching}
                >
                  <RefreshCw className="w-4 h-4 mr-1.5" />
                  Show Fresh Alternatives
                </Button>
              )}
            </div>
          </CardContent>
        </Card>
      </div>

      {/* STEP 4: AESTHÉRA 3-ROUTE OUTFIT STUDIO + ALL MATCHED PIECES */}
      {matchResult && (
        <div className="space-y-8">
          {/* 3 Outfit Route Tabs Card */}
          <Card className="rounded-2xl border-[#E6E0D4] bg-white overflow-hidden shadow-xs">
            {/* Route Tabs Bar */}
            <div className="p-4 sm:p-5 bg-[#FAF7F1] border-b border-[#E6E0D4] space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-[#842D40]" />
                    <h3 className="font-serif text-xl font-semibold text-[#211D22]">
                      4. Recreated Outfit Routes
                    </h3>
                  </div>
                  <p className="text-xs text-[#766E79] mt-0.5">
                    Compare <strong>Closest Match</strong>, <strong>Smart Budget</strong>, and <strong>Your Version</strong> — lock pieces you love, swap any slot, or open retailer links directly.
                  </p>
                </div>

                {matchResult.outfit_presentation?.profile_note && (
                  <p className="text-xs text-[#4F3C88] flex items-center gap-1.5 bg-[#ECE7FD]/60 px-3 py-1.5 rounded-xl border border-[#D9D0FA]">
                    <Info className="w-3.5 h-3.5 shrink-0" />
                    {matchResult.outfit_presentation.profile_note}
                  </p>
                )}
              </div>

              {/* 3 Route Switcher Tabs */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                {(
                  [
                    {
                      key: "closest" as OutfitRouteKey,
                      icon: Compass,
                      tag: "Highest Similarity",
                    },
                    {
                      key: "smart_budget" as OutfitRouteKey,
                      icon: Wallet,
                      tag: parsedBudgetInr ? `≤ ₹${Math.round(parsedBudgetInr).toLocaleString("en-IN")}` : "Best Value",
                    },
                    {
                      key: "your_version" as OutfitRouteKey,
                      icon: UserCheck,
                      tag: preferenceTwist.trim() ? "Custom Twist" : "Profile Blended",
                    },
                  ] as const
                ).map(({ key, icon: Icon, tag }) => {
                  const r = outfitRoutes[key]
                  const active = activeRouteTab === key
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setActiveRouteTab(key)}
                      className={`p-3.5 rounded-xl border text-left transition cursor-pointer ${
                        active
                          ? "bg-[#842D40] text-white border-[#842D40] shadow-sm"
                          : "bg-white text-[#211D22] border-[#E6E0D4] hover:border-[#842D40]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-serif text-base font-semibold flex items-center gap-2">
                          <Icon className="w-4 h-4" />
                          {r.title}
                        </span>
                        <span
                          className={`text-[10px] px-2 py-0.5 rounded-full font-medium ${
                            active
                              ? "bg-white/20 text-white"
                              : r.isNull
                              ? "bg-amber-50 text-amber-800 border border-amber-200"
                              : "bg-[#FAF7F1] text-[#842D40] border border-[#E6E0D4]"
                          }`}
                        >
                          {r.isNull ? "Over Budget" : tag}
                        </span>
                      </div>
                      <div className="flex items-center justify-between mt-2 text-xs">
                        <span className={active ? "text-white/80" : "text-[#766E79]"}>
                          {r.isNull ? "Adjust budget or category" : `${r.pieces.length} piece${r.pieces.length === 1 ? "" : "s"}`}
                        </span>
                        {!r.isNull && (
                          <span className="font-bold">
                            ₹{Math.round(r.totalInr).toLocaleString("en-IN")}
                          </span>
                        )}
                      </div>
                    </button>
                  )
                })}
              </div>
            </div>

            {/* Active Route Body */}
            <CardContent className="p-5 space-y-5">
              {/* Dedicated AI Stylist Explanation Panel (Gemini -> Ollama) */}
              {aiExplanation && (
                <div className="p-4 sm:p-5 rounded-2xl bg-gradient-to-br from-[#FAF7F1] to-[#FDF9F5] border border-[#E6E0D4] space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Sparkles className="w-4 h-4 text-[#842D40]" />
                      <h4 className="font-serif text-base font-semibold text-[#211D22]">
                        AI Stylist Explanation — {activeRoute.title}
                      </h4>
                    </div>
                    <Badge variant="lavender" className="text-[10px]">
                      Explained by{" "}
                      {aiExplanation.ai_provider === "gemini"
                        ? `Google Gemini (${aiExplanation.ai_model})`
                        : aiExplanation.ai_provider === "ollama"
                        ? `Local Ollama (${aiExplanation.ai_model})`
                        : "AESTHÉRA Stylist Engine"}
                    </Badge>
                  </div>

                  <p className="text-sm text-[#211D22] leading-relaxed">
                    {aiExplanation.route_explanations?.[activeRouteTab] || aiExplanation.overall_summary}
                  </p>

                  {aiExplanation.overall_summary &&
                    aiExplanation.route_explanations?.[activeRouteTab] && (
                      <p className="text-xs text-[#4F4A52] leading-relaxed border-t border-[#E6E0D4]/70 pt-2">
                        <strong className="text-[#211D22]">Overall Look Analysis:</strong>{" "}
                        {aiExplanation.overall_summary}
                      </p>
                    )}

                  {aiExplanation.styling_tips && aiExplanation.styling_tips.length > 0 && (
                    <div className="pt-1 space-y-1">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-[#842D40]">
                        AI Styling Tips
                      </span>
                      <ul className="list-disc pl-4 space-y-0.5 text-xs text-[#4F4A52]">
                        {aiExplanation.styling_tips.map((tip, idx) => (
                          <li key={idx}>{tip}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {verificationSummary && (
                    <div className="pt-2 border-t border-[#E6E0D4]/70 space-y-2 text-[11px]">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge variant="ready" className="text-[10px] gap-1">
                          <ShieldCheck className="w-3 h-3" />
                          {verificationSummary.verified_matches} Verified Match{verificationSummary.verified_matches === 1 ? "" : "es"}
                        </Badge>
                        <span className="text-[#766E79]">
                          Visually compared <strong>{verificationSummary.total_compared}</strong> live thumbnails across{" "}
                          <strong>{verificationSummary.retailers_checked.join(", ") || "connected retailers"}</strong> (colour, category &amp; pattern verified).
                        </span>
                      </div>
                      {((verificationSummary.applied_preferred_colors && verificationSummary.applied_preferred_colors.length > 0) ||
                        (verificationSummary.applied_palette_colors && verificationSummary.applied_palette_colors.length > 0) ||
                        (verificationSummary.added_companions && verificationSummary.added_companions.length > 0)) && (
                        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
                          {verificationSummary.applied_preferred_colors && verificationSummary.applied_preferred_colors.length > 0 && (
                            <Badge variant="outline" className="bg-white capitalize">
                              Preferred Colours: {verificationSummary.applied_preferred_colors.join(", ")}
                            </Badge>
                          )}
                          {verificationSummary.applied_palette_colors && verificationSummary.applied_palette_colors.length > 0 && (
                            <Badge variant="lavender" className="capitalize">
                              Skin-Tone Palette: {verificationSummary.applied_palette_colors.slice(0, 4).join(", ")}
                            </Badge>
                          )}
                          {verificationSummary.added_companions && verificationSummary.added_companions.length > 0 && (
                            <Badge variant="sage" className="capitalize">
                              Extra Pieces Included: {verificationSummary.added_companions.map((c) => c.replace(/_/g, " ")).join(", ")}
                            </Badge>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Step 4 HITL Colour-Palette & Missing-Piece Suggestions */}
                  {hitlSuggestions.length > 0 && (
                    <div className="pt-2 border-t border-[#E6E0D4]/70 flex flex-wrap items-center gap-2 text-[11px]">
                      <span className="font-semibold text-[#842D40] text-[10px] uppercase tracking-wider">
                        HITL Suggestions:
                      </span>
                      {hitlSuggestions
                        .filter((s) => s.type === "colour_palette_twist" && s.suggested_colours?.length)
                        .flatMap((s) => s.suggested_colours || [])
                        .slice(0, 4)
                        .map((col) => (
                          <button
                            key={`s4-col-${col}`}
                            type="button"
                            onClick={() => {
                              const firstPid = aestheraItems[0]?.piece_id
                              if (firstPid) {
                                setAestheraTagOverrides((prev) => ({
                                  ...prev,
                                  [firstPid]: { ...(prev[firstPid] || {}), colour: col },
                                }))
                                setNoticeMessage(`Switched primary colour to "${col}" — click Rebuild 3 Outfit Routes to fetch ${col} looks!`)
                              }
                            }}
                            className="px-2 py-0.5 rounded-full bg-white border border-[#842D40]/40 text-[#842D40] text-[10px] capitalize hover:bg-[#842D40] hover:text-white cursor-pointer"
                          >
                            Restyle in {col}
                          </button>
                        ))}
                      {hitlSuggestions
                        .filter((s) => s.type === "add_companion" && s.target_category)
                        .slice(0, 3)
                        .map((s) => (
                          <button
                            key={`s4-add-${s.id}`}
                            type="button"
                            onClick={() => {
                              const tc = s.target_category!
                              if (!customCategories.includes(tc)) {
                                setCustomCategories((prev) => [...prev, tc])
                              }
                              setShowCustomControls(true)
                              setNoticeMessage(`Queued "${tc}" — click Rebuild 3 Outfit Routes to bundle it into all 3 routes!`)
                            }}
                            className="px-2 py-0.5 rounded-full bg-white border border-[#E6E0D4] text-[#211D22] text-[10px] hover:border-[#842D40] hover:text-[#842D40] cursor-pointer"
                          >
                            {s.action_label || `+ Add ${s.target_category}`}
                          </button>
                        ))}
                    </div>
                  )}
                  {/* Self-Tuned HITL Review Memory Bar */}
                  {hitlTuningProfile && (hitlTuningProfile.blocked_count > 0 || hitlTuningProfile.liked_count > 0) && (
                    <div className="pt-2 border-t border-[#E6E0D4]/70 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Badge variant="outline" className="bg-white text-[10px] border-[#842D40]/40 text-[#842D40]">
                          Self-Tuned: {hitlTuningProfile.blocked_count} Blocked · {hitlTuningProfile.liked_count} Liked
                        </Badge>
                        {hitlTuningProfile.avoid_keywords.length > 0 && (
                          <span className="text-[10px] text-[#766E79]">
                            Avoiding: <strong className="text-[#211D22]">{hitlTuningProfile.avoid_keywords.slice(0, 4).join(", ")}</strong>
                          </span>
                        )}
                        {hitlTuningProfile.positive_cues.length > 0 && (
                          <span className="text-[10px] text-[#766E79]">
                            · Steering: <strong className="text-[#211D22]">{hitlTuningProfile.positive_cues.slice(0, 3).join(", ")}</strong>
                          </span>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={handleResetHitlReviews}
                        className="text-[10px] text-[#766E79] hover:text-[#842D40] underline cursor-pointer"
                      >
                        Reset Reviews
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* Missing Categories Notice (AESTHÉRA Section 8 'missing') */}
              {activeRoute.missingCategories.length > 0 && (
                <div className="p-3 rounded-xl bg-amber-50 border border-amber-200 text-amber-900 text-xs flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>
                    No live retailer listings found for:{" "}
                    <strong className="capitalize">{activeRoute.missingCategories.join(", ")}</strong>. Try broadening your category or budget filters.
                  </span>
                </div>
              )}

              {/* Null / Over-Budget Handling (AESTHÉRA Section 9) */}
              {activeRoute.isNull ? (
                <div className="p-8 rounded-2xl border border-dashed border-[#E6E0D4] bg-[#FAF7F1] text-center space-y-3">
                  <Wallet className="w-8 h-8 text-[#842D40] mx-auto" />
                  <h4 className="font-serif text-xl font-semibold text-[#211D22]">
                    No complete &ldquo;{activeRoute.title}&rdquo; outfit fits within{" "}
                    {parsedBudgetInr ? `₹${Math.round(parsedBudgetInr).toLocaleString("en-IN")}` : "current filters"}
                  </h4>
                  <p className="text-xs text-[#766E79] max-w-md mx-auto leading-relaxed">
                    Raise your total INR budget, unlock pinned pieces, or change a detected category to unlock a full budget-compliant look.
                  </p>
                  <div className="flex flex-wrap items-center justify-center gap-2.5 pt-2">
                    <Button variant="burgundy" size="sm" onClick={() => handleRaiseBudget(1500)}>
                      +₹1,500 Budget
                    </Button>
                    <Button variant="outline" size="sm" onClick={() => handleRaiseBudget(3000)}>
                      +₹3,000 Budget
                    </Button>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => {
                        setEditingPieceTags(true)
                        setShowCustomControls(true)
                      }}
                    >
                      Edit Categories / Tags
                    </Button>
                    <Button variant="ghost" size="sm" onClick={() => setActiveRouteTab("closest")}>
                      View Closest Match
                    </Button>
                  </div>
                </div>
              ) : (
                <>
                  {/* Active Route Summary Header */}
                  <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#E6E0D4]">
                    <div>
                      <div className="flex items-center gap-2 flex-wrap">
                        <h4 className="font-serif text-lg font-semibold text-[#211D22]">
                          {activeRoute.title}
                        </h4>
                        <Badge variant="ready" className="text-xs">
                          Total: ₹{Math.round(activeRoute.totalInr).toLocaleString("en-IN")}
                        </Badge>
                        {activeRoute.budgetCapInr && (
                          <Badge variant="sage" className="text-[11px]">
                            Within ₹{Math.round(activeRoute.budgetCapInr).toLocaleString("en-IN")} Budget
                          </Badge>
                        )}
                      </div>
                      <p className="text-xs text-[#766E79] mt-0.5">{activeRoute.subtitle}</p>
                    </div>

                    <div className="flex items-center gap-2">
                      <Button
                        variant={preferredOutfitId === `aesthera_${activeRoute.key}` ? "burgundy" : "outline"}
                        size="sm"
                        onClick={() => handleSaveRouteAsLook(activeRoute, "choose_preferred_outfit")}
                      >
                        <Star className="w-3.5 h-3.5 mr-1.5" />
                        {preferredOutfitId === `aesthera_${activeRoute.key}` ? "Preferred Look" : "Choose Look"}
                      </Button>
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => handleSaveRouteAsLook(activeRoute, "save_outfit")}
                        className={
                          savedOutfitIds[`aesthera_${activeRoute.key}`]
                            ? "bg-emerald-50 border-emerald-300 text-emerald-800"
                            : ""
                        }
                      >
                        <Bookmark className="w-3.5 h-3.5 mr-1.5" />
                        {savedOutfitIds[`aesthera_${activeRoute.key}`] ? "Look Saved" : "Save Look"}
                      </Button>
                    </div>
                  </div>

                  {/* Pieces Grid for Active Outfit Route (with Lock & Swap!) */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                    {activeRoute.pieces.map((rec) => {
                      const p = rec.product
                      const isLocked = lockedByCategory[rec.target_category] === p.id
                      const ver = verificationMap[p.id]
                      const matchBadge = getQualitativeMatchLabel(rec.compatibility_score, matchLabelMap[p.id])
                      const altCount = (matchResult.recommendations_by_category[rec.target_category] || []).length

                      return (
                        <div
                          key={`${activeRoute.key}-${rec.target_category}-${p.id}`}
                          className={`rounded-2xl border overflow-hidden flex flex-col justify-between bg-white transition ${
                            isLocked
                              ? "border-[#842D40] ring-2 ring-[#842D40]/20"
                              : "border-[#E6E0D4] hover:border-[#842D40]/60"
                          }`}
                        >
                          <div className="aspect-[4/3] bg-[#FAF7F1] relative overflow-hidden">
                            <ProductThumb src={p.image_url} alt={p.title} />
                            <div className="absolute top-2.5 left-2.5 flex items-center gap-1.5 flex-wrap pr-10">
                              <Badge className={`${matchBadge.badgeClass} text-[10px] font-semibold`}>
                                {matchBadge.label}
                              </Badge>
                              {ver && (
                                <Badge
                                  variant={ver.verdict === "verified_match" ? "ready" : "warning"}
                                  className="text-[9px] gap-0.5"
                                  title={`Site image check: ${ver.detected_colour} ${ver.detected_pattern} ${ver.detected_category.replace(/_/g, " ")} (ΔE ${ver.colour_delta_e})`}
                                >
                                  <ShieldCheck className="w-2.5 h-2.5" />
                                  {ver.verdict === "verified_match"
                                    ? "Verified"
                                    : ver.verdict === "partial_match"
                                    ? "Partial"
                                    : "Check Match"}
                                </Badge>
                              )}
                              <Badge variant="lavender" className="text-[10px] capitalize bg-white/95">
                                {rec.target_category.replace(/_/g, " ")}
                              </Badge>
                            </div>
                            <button
                              type="button"
                              onClick={() => handleToggleLockPiece(rec.target_category, p.id)}
                              className={`absolute top-2.5 right-2.5 p-1.5 rounded-full border shadow-xs transition cursor-pointer ${
                                isLocked
                                  ? "bg-[#842D40] text-white border-[#842D40]"
                                  : "bg-white/95 text-[#211D22] border-[#E6E0D4] hover:border-[#842D40]"
                              }`}
                              title={isLocked ? "Unlock piece" : "Lock piece in outfit"}
                            >
                              {isLocked ? <Lock className="w-3.5 h-3.5" /> : <Unlock className="w-3.5 h-3.5" />}
                            </button>
                            <div className="absolute bottom-2.5 right-2.5">
                              <Badge variant="outline" className="bg-white/95 text-[10px] font-semibold">
                                {p.retailer}
                              </Badge>
                            </div>
                          </div>

                          <div className="p-3.5 space-y-2.5 flex-1 flex flex-col justify-between">
                            <div className="space-y-1.5">
                              <div className="flex items-start justify-between gap-2">
                                <h5 className="font-serif text-sm font-semibold text-[#211D22] line-clamp-2">
                                  {p.title}
                                </h5>
                                <span className="text-sm font-bold text-[#842D40] shrink-0">
                                  {p.formatted_price}
                                </span>
                              </div>
                              <p className="text-[11px] text-[#4F4A52] line-clamp-2 leading-relaxed">
                                {rec.why_it_matches}
                              </p>
                            </div>

                            <div className="flex items-center gap-1.5 pt-2 border-t border-[#E6E0D4]">
                              <a
                                href={p.product_url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="flex-1"
                              >
                                <Button variant="burgundy" size="sm" className="w-full text-xs">
                                  Shop Piece
                                  <ExternalLink className="w-3 h-3 ml-1" />
                                </Button>
                              </a>
                              <Button
                                variant="outline"
                                size="sm"
                                onClick={() => handleSwapPiece(rec.target_category)}
                                disabled={altCount <= 1}
                                title={altCount > 1 ? `Swap with another ${rec.target_category} (${altCount} options)` : "No other options in this batch"}
                              >
                                <ArrowLeftRight className="w-3.5 h-3.5" />
                              </Button>
                              <Button
                                variant="outline"
                                size="sm"
                                disabled={savingActionId === p.id}
                                onClick={() => handleSaveToWardrobe(p)}
                                title="Save to Wardrobe"
                              >
                                <Heart className="w-3.5 h-3.5" />
                              </Button>
                              <Button
                                variant="outline"
                                size="sm"
                                onClick={() => setOutfitModalProduct(p)}
                                title="Add to Saved Look"
                              >
                                <FolderPlus className="w-3.5 h-3.5" />
                              </Button>
                              <Button
                                variant="outline"
                                size="sm"
                                onClick={() => {
                                  if (rejectingProductId === `route:${p.id}`) {
                                    setRejectingProductId(null)
                                    setRejectionReasonDraft("")
                                  } else {
                                    setRejectingProductId(`route:${p.id}`)
                                    setRejectionReasonDraft("")
                                  }
                                }}
                                title="Disapprove / reject this piece and teach AESTHÉRA what to fix"
                                className="hover:border-rose-400 hover:text-rose-700"
                              >
                                <ThumbsDown className="w-3.5 h-3.5" />
                              </Button>
                            </div>

                            {rejectingProductId === `route:${p.id}` && (
                              <div className="p-2 rounded-xl bg-[#FAF7F1] border border-rose-200 space-y-1.5 text-[10px]">
                                <p className="font-semibold text-[#211D22]">
                                  Tell AESTHÉRA why — it will learn &amp; replace this piece:
                                </p>
                                <div className="flex flex-wrap gap-1">
                                  {["Too flashy / embellished", "Not my style", "Wrong colour", "Wrong fit / silhouette", "Low quality / generic"].map((chip) => (
                                    <button
                                      key={chip}
                                      type="button"
                                      onClick={() => setRejectionReasonDraft(chip)}
                                      className={`px-1.5 py-0.5 rounded border cursor-pointer ${
                                        rejectionReasonDraft === chip
                                          ? "bg-[#842D40] text-white border-[#842D40]"
                                          : "bg-white text-[#4F4A52] border-[#E6E0D4]"
                                      }`}
                                    >
                                      {chip}
                                    </button>
                                  ))}
                                </div>
                                <div className="flex items-center gap-1">
                                  <input
                                    type="text"
                                    value={rejectionReasonDraft}
                                    onChange={(e) => setRejectionReasonDraft(e.target.value)}
                                    placeholder="e.g. No shrug/bow, want clean tailored blazer"
                                    className="flex-1 px-2 py-1 rounded bg-white border border-[#E6E0D4] text-[#211D22]"
                                  />
                                  <Button
                                    variant="burgundy"
                                    size="sm"
                                    className="h-6 px-2 text-[10px]"
                                    onClick={() => handleFeedback(rec, "reject_recommendation", rejectionReasonDraft, true)}
                                  >
                                    Replace
                                  </Button>
                                </div>
                              </div>
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </>
              )}

              {/* Stylist Overview & Colour Story */}
              {(matchResult.outfit_presentation?.styling_overview ||
                matchResult.outfit_presentation?.color_story) && (
                <div className="p-4 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] space-y-1.5 text-xs">
                  {matchResult.outfit_presentation?.styling_overview && (
                    <p className="text-[#4F4A52]">
                      <strong className="text-[#211D22]">Styling Direction:</strong>{" "}
                      {matchResult.outfit_presentation.styling_overview}
                    </p>
                  )}
                  {matchResult.outfit_presentation?.color_story && (
                    <p className="text-[#766E79]">
                      <strong className="text-[#211D22]">Colour Story:</strong>{" "}
                      {matchResult.outfit_presentation.color_story}
                    </p>
                  )}
                </div>
              )}
            </CardContent>
          </Card>

          {/* All Individual Matched Products Explorer (Browse, Feedback & Breakdown) */}
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-serif text-xl font-semibold text-[#211D22]">
                  Browse All Ranked Pieces by Category
                </h3>
                <p className="text-xs text-[#766E79]">
                  Inspect every live product candidate, leave structured taste feedback, or lock items into your look.
                </p>
              </div>
              {categoryTabs.length > 0 && (
                <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
                  <button
                    type="button"
                    onClick={() => setActiveResultTab("all")}
                    className={`px-3.5 py-1.5 rounded-xl text-xs font-medium cursor-pointer transition ${
                      activeResultTab === "all"
                        ? "bg-[#842D40] text-white"
                        : "bg-white border border-[#E6E0D4] text-[#766E79] hover:text-[#211D22]"
                    }`}
                  >
                    All ({matchResult.all_recommendations.length})
                  </button>
                  {categoryTabs.map((cat) => (
                    <button
                      type="button"
                      key={cat}
                      onClick={() => setActiveResultTab(cat)}
                      className={`px-3.5 py-1.5 rounded-xl text-xs font-medium capitalize cursor-pointer transition ${
                        activeResultTab === cat
                          ? "bg-[#842D40] text-white"
                          : "bg-white border border-[#E6E0D4] text-[#766E79] hover:text-[#211D22]"
                      }`}
                    >
                      {cat} ({(matchResult.recommendations_by_category[cat] || []).length})
                    </button>
                  ))}
                </div>
              )}
            </div>

            {visibleRecommendations.length === 0 ? (
              <Card className="rounded-2xl border-[#E6E0D4] bg-white">
                <CardContent className="p-8 text-center space-y-3">
                  <p className="font-serif text-lg text-[#211D22]">
                    No real retailer matches satisfied all active constraints.
                  </p>
                  <p className="text-xs text-[#766E79] max-w-md mx-auto">
                    We never fabricate products. Try raising your INR budget cap, changing a detected category, or clearing an excluded colour.
                  </p>
                </CardContent>
              </Card>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
                {visibleRecommendations.map((rec) => {
                  const p = rec.product
                  const isExpanded = expandedBreakdownId === p.id
                  const activeFb = feedbackMap[p.id]
                  const ver = verificationMap[p.id]
                  const matchBadge = getQualitativeMatchLabel(rec.compatibility_score, matchLabelMap[p.id])
                  const isLocked = lockedByCategory[rec.target_category] === p.id

                  return (
                    <Card
                      key={`${rec.target_category}-${p.id}`}
                      className="overflow-hidden rounded-2xl border-[#E6E0D4] bg-white hover:border-[#842D40] transition-all flex flex-col"
                    >
                      <div className="aspect-[4/3] bg-[#FAF7F1] relative overflow-hidden">
                        <ProductThumb src={p.image_url} alt={p.title} />
                        <div className="absolute top-2.5 left-2.5 flex items-center gap-1.5 flex-wrap pr-10">
                          <Badge className={`${matchBadge.badgeClass} text-[10px] font-semibold`}>
                            {matchBadge.label}
                          </Badge>
                          {ver && (
                            <Badge
                              variant={ver.verdict === "verified_match" ? "ready" : "warning"}
                              className="text-[9px] gap-0.5"
                              title={`Site image check: ${ver.detected_colour} ${ver.detected_pattern} ${ver.detected_category.replace(/_/g, " ")} (ΔE ${ver.colour_delta_e})`}
                            >
                              <ShieldCheck className="w-2.5 h-2.5" />
                              {ver.verdict === "verified_match"
                                ? "Verified"
                                : ver.verdict === "partial_match"
                                ? "Partial"
                                : "Check Match"}
                            </Badge>
                          )}
                          <Badge variant="lavender" className="text-[10px] capitalize bg-white/95">
                            {rec.target_category.replace(/_/g, " ")}
                          </Badge>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleToggleLockPiece(rec.target_category, p.id)}
                          className={`absolute top-2.5 right-2.5 p-1.5 rounded-full border shadow-xs transition cursor-pointer ${
                            isLocked
                              ? "bg-[#842D40] text-white border-[#842D40]"
                              : "bg-white/95 text-[#211D22] border-[#E6E0D4] hover:border-[#842D40]"
                          }`}
                          title={isLocked ? "Unlock piece from outfit routes" : "Pin this piece into outfit routes"}
                        >
                          {isLocked ? <Lock className="w-3.5 h-3.5" /> : <Unlock className="w-3.5 h-3.5" />}
                        </button>
                        <div className="absolute bottom-2.5 right-2.5">
                          <Badge variant="outline" className="bg-white/95 text-[10px] font-semibold">
                            {p.retailer}
                          </Badge>
                        </div>
                      </div>

                      <CardContent className="p-4 flex-1 flex flex-col justify-between space-y-3">
                        <div className="space-y-2">
                          <div className="flex items-start justify-between gap-2">
                            <h4 className="font-serif text-sm font-semibold text-[#211D22] line-clamp-2">
                              {p.title}
                            </h4>
                            <span className="text-sm font-bold text-[#842D40] shrink-0">
                              {p.formatted_price}
                            </span>
                          </div>

                          <p className="text-xs text-[#4F4A52] leading-relaxed">
                            <strong className="text-[#211D22]">Why it matches:</strong> {rec.why_it_matches}
                          </p>

                          {rec.styling_tip && (
                            <p className="text-[11px] text-[#766E79] italic">{rec.styling_tip}</p>
                          )}

                          <button
                            type="button"
                            onClick={() => setExpandedBreakdownId(isExpanded ? null : p.id)}
                            className="text-[11px] text-[#842D40] hover:underline font-medium flex items-center gap-1 cursor-pointer"
                          >
                            {isExpanded ? "Hide compatibility details" : "View compatibility details"}
                            {isExpanded ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                          </button>

                          {isExpanded && (
                            <div className="space-y-1.5">
                              {ver && (
                                <div className="p-2.5 rounded-xl bg-white border border-[#E6E0D4] text-[10px] space-y-1">
                                  <div className="flex items-center justify-between font-semibold text-[#211D22]">
                                    <span>Live Shopping-Site Comparison</span>
                                    <span className={ver.verdict === "verified_match" ? "text-emerald-700" : "text-amber-700"}>
                                      {ver.verdict.replace(/_/g, " ")}
                                    </span>
                                  </div>
                                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[#4F4A52]">
                                    <span className="inline-flex items-center gap-1">
                                      <span
                                        className="w-2.5 h-2.5 rounded-full border border-black/15 inline-block"
                                        style={{ backgroundColor: ver.detected_colour_hex }}
                                      />
                                      Colour: <strong className="capitalize">{ver.detected_colour}</strong> ({ver.colour_match ? "match" : "diff"}, ΔE {ver.colour_delta_e})
                                    </span>
                                    <span>
                                      Pattern: <strong className="capitalize">{ver.detected_pattern.replace(/_/g, " ")}</strong> ({ver.pattern_match ? "match" : "diff"})
                                    </span>
                                    <span>
                                      Type: <strong className="capitalize">{ver.detected_category.replace(/_/g, " ")}</strong> ({ver.category_match ? "match" : "diff"})
                                    </span>
                                  </div>
                                </div>
                              )}
                              <div className="grid grid-cols-2 gap-1.5 p-2.5 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] text-[10px]">
                                <span>Colour Harmony: <strong>{rec.breakdown.color_harmony}</strong></span>
                                <span>Style Fit: <strong>{rec.breakdown.style_compatibility}</strong></span>
                                <span>Occasion: <strong>{rec.breakdown.occasion_compatibility}</strong></span>
                                <span>Visual Balance: <strong>{rec.breakdown.visual_compatibility}</strong></span>
                                {typeof rec.breakdown.silhouette_compatibility === "number" && (
                                  <span>Silhouette Fit: <strong>{rec.breakdown.silhouette_compatibility}</strong></span>
                                )}
                                {typeof rec.breakdown.fabric_compatibility === "number" && (
                                  <span>Fabric Harmony: <strong>{rec.breakdown.fabric_compatibility}</strong></span>
                                )}
                                <span>Profile Hint: <strong>{rec.breakdown.personal_profile_fit}</strong></span>
                                <span>Budget/Avail: <strong>{rec.breakdown.budget_availability}</strong></span>
                              </div>
                              {rec.breakdown.conflict_flags && rec.breakdown.conflict_flags.length > 0 && (
                                <div className="text-[10px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-2">
                                  {rec.breakdown.conflict_flags.join(" · ")}
                                </div>
                              )}
                            </div>
                          )}
                        </div>

                        <div className="space-y-2.5 pt-2 border-t border-[#E6E0D4]">
                          <div className="flex items-center gap-1.5">
                            <a
                              href={p.product_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="flex-1"
                            >
                              <Button variant="burgundy" size="sm" className="w-full text-xs">
                                View Product
                                <ExternalLink className="w-3 h-3 ml-1.5" />
                              </Button>
                            </a>
                            <Button
                              variant="outline"
                              size="sm"
                              disabled={savingActionId === p.id}
                              onClick={() => handleSaveToWardrobe(p)}
                              title="Save to Digital Wardrobe"
                            >
                              <Heart className="w-3.5 h-3.5" />
                            </Button>
                            <Button
                              variant="outline"
                              size="sm"
                              onClick={() => setOutfitModalProduct(p)}
                              title="Add to Outfit Look"
                            >
                              <FolderPlus className="w-3.5 h-3.5" />
                            </Button>
                          </div>

                          {/* Structured Feedback Row */}
                          <div className="flex items-center justify-between gap-1 text-[10px] text-[#766E79]">
                            <div className="flex items-center gap-1">
                              <button
                                type="button"
                                onClick={() => handleFeedback(rec, "like")}
                                className={`p-1.5 rounded-lg border transition cursor-pointer ${
                                  activeFb === "like"
                                    ? "bg-emerald-50 border-emerald-400 text-emerald-700"
                                    : "border-[#E6E0D4] hover:border-[#842D40]"
                                }`}
                                title="Like recommendation"
                              >
                                <ThumbsUp className="w-3 h-3" />
                              </button>
                              <button
                                type="button"
                                onClick={() => handleFeedback(rec, "dislike")}
                                className={`p-1.5 rounded-lg border transition cursor-pointer ${
                                  activeFb === "dislike"
                                    ? "bg-rose-50 border-rose-400 text-rose-700"
                                    : "border-[#E6E0D4] hover:border-[#842D40]"
                                }`}
                                title="Dislike recommendation"
                              >
                                <ThumbsDown className="w-3 h-3" />
                              </button>
                            </div>
                            <div className="flex items-center gap-1">
                              <button
                                type="button"
                                onClick={() => handleFeedback(rec, "fit_comfort_mismatch")}
                                className={`px-2 py-1 rounded-lg border transition cursor-pointer ${
                                  activeFb === "fit_comfort_mismatch"
                                    ? "bg-amber-50 border-amber-400 text-amber-800"
                                    : "border-[#E6E0D4] hover:border-[#842D40]"
                                }`}
                              >
                                Comfort/Fit?
                              </button>
                              <button
                                type="button"
                                onClick={() => handleFeedback(rec, "color_style_unsuitable")}
                                className={`px-2 py-1 rounded-lg border transition cursor-pointer ${
                                  activeFb === "color_style_unsuitable"
                                    ? "bg-amber-50 border-amber-400 text-amber-800"
                                    : "border-[#E6E0D4] hover:border-[#842D40]"
                                }`}
                              >
                                Colour/Style?
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  if (rejectingProductId === p.id) {
                                    setRejectingProductId(null)
                                    setRejectionReasonDraft("")
                                  } else {
                                    setRejectingProductId(p.id)
                                    setRejectionReasonDraft("")
                                  }
                                }}
                                className={`px-2 py-1 rounded-lg border transition cursor-pointer inline-flex items-center gap-0.5 ${
                                  activeFb === "reject_recommendation"
                                    ? "bg-rose-50 border-rose-400 text-rose-700"
                                    : "border-[#E6E0D4] hover:border-[#842D40]"
                                }`}
                                title="Reject recommendation with optional reason"
                              >
                                <Ban className="w-2.5 h-2.5" />
                                Reject
                              </button>
                            </div>
                          </div>

                          {rejectingProductId === p.id && (
                            <div className="p-2 rounded-xl bg-[#FAF7F1] border border-rose-200 space-y-1.5 text-[10px]">
                              <div className="flex flex-wrap gap-1">
                                {["Too flashy / embellished", "Not my style", "Wrong colour", "Wrong fit / silhouette", "Low quality / generic", "Over budget"].map((chip) => (
                                  <button
                                    key={chip}
                                    type="button"
                                    onClick={() => setRejectionReasonDraft(chip)}
                                    className={`px-1.5 py-0.5 rounded border cursor-pointer ${
                                      rejectionReasonDraft === chip
                                        ? "bg-[#842D40] text-white border-[#842D40]"
                                        : "bg-white text-[#4F4A52] border-[#E6E0D4]"
                                    }`}
                                  >
                                    {chip}
                                  </button>
                                ))}
                              </div>
                              <div className="flex items-center gap-1">
                                <input
                                  type="text"
                                  value={rejectionReasonDraft}
                                  onChange={(e) => setRejectionReasonDraft(e.target.value)}
                                  placeholder="e.g. No bow/pearls, want sleek tailored blazer"
                                  className="flex-1 px-2 py-1 rounded bg-white border border-[#E6E0D4] text-[#211D22]"
                                />
                                <Button
                                  variant="burgundy"
                                  size="sm"
                                  className="h-6 px-2 text-[10px]"
                                  onClick={() => handleFeedback(rec, "reject_recommendation", rejectionReasonDraft, true)}
                                >
                                  Tune &amp; Replace
                                </Button>
                              </div>
                            </div>
                          )}
                        </div>
                      </CardContent>
                    </Card>
                  )
                })}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Add to Outfit Look Modal */}
      <Modal
        isOpen={!!outfitModalProduct}
        onClose={() => setOutfitModalProduct(null)}
        title="Add to Outfit Look"
        description={outfitModalProduct?.title || "Select an outfit look"}
      >
        {!isAuthenticated ? (
          <p className="text-sm text-[#766E79]">
            Please sign in to attach matched shopping pieces to your saved Outfit Studio looks.
          </p>
        ) : userOutfits.length === 0 ? (
          <div className="space-y-3 text-sm text-[#766E79]">
            <p>You have no saved outfit looks yet. Create one in Outfit Studio first.</p>
            <Link to="/outfits">
              <Button variant="burgundy" size="sm">Open Outfit Studio</Button>
            </Link>
          </div>
        ) : (
          <div className="space-y-2">
            {userOutfits.map((look) => (
              <button
                type="button"
                key={look.id}
                onClick={() => outfitModalProduct && handleSaveToOutfit(outfitModalProduct, look.id)}
                className="w-full p-3 rounded-xl border border-[#E6E0D4] hover:border-[#842D40] bg-[#FAF7F1] text-left flex items-center justify-between cursor-pointer"
              >
                <div>
                  <p className="font-serif text-sm font-semibold text-[#211D22]">{look.title}</p>
                  <p className="text-xs text-[#766E79]">{look.occasion}</p>
                </div>
                <FolderPlus className="w-4 h-4 text-[#842D40]" />
              </button>
            ))}
          </div>
        )}
      </Modal>
    </div>
  )
}
