import React, { useEffect, useState } from "react"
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
} from "lucide-react"

import { Card, CardContent } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { Modal } from "../components/ui/dialog"
import { AiModelStatus } from "../components/shared/AiModelStatus"
import { useAuth } from "../context/AuthContext"
import { INITIAL_WARDROBE_ITEMS } from "../data/mockData"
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
  "Elegant",
  "Minimalist",
  "Traditional Ethnic",
  "Indo-Western Fusion",
  "Classic",
  "Modern",
  "Bohemian",
  "Casual",
  "Festive",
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

const COMFORT_CHIPS = [
  "no high heels",
  "all-day comfort",
  "breathable lightweight",
]

const RETAILER_OPTIONS = [
  { id: "amazon_in", name: "Amazon India" },
  { id: "westside", name: "Westside" },
  { id: "meesho", name: "Meesho" },
  { id: "max_fashion", name: "Max Fashion" },
  { id: "savana", name: "Savana" },
]

const EXAMPLE_PROMPTS = [
  "Find matching shoes and a dupatta for a college cultural event. I prefer elegant styling and a budget under ₹1,500.",
  "Find shoes for this dress and avoid high heels, under ₹1,500.",
  "Build a complete outfit for a festive evening and keep everything under ₹2,000.",
  "Suggest a contrasting top and structured bag for a minimal work look under ₹1,800.",
]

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

  // Input source: uploaded photo or Digital Wardrobe selection
  const [inputMode, setInputMode] = useState<"upload" | "wardrobe">("upload")
  const [uploadedPreviewUrl, setUploadedPreviewUrl] = useState<string | null>(null)
  const [uploadedDataUrl, setUploadedDataUrl] = useState<string | null>(null)
  const [wardrobeItems, setWardrobeItems] = useState<WardrobeItem[]>(() => {
    try {
      const stored = localStorage.getItem("ai_fashion_wardrobe_items")
      return stored ? JSON.parse(stored) : INITIAL_WARDROBE_ITEMS
    } catch {
      return INITIAL_WARDROBE_ITEMS
    }
  })
  const [selectedWardrobeItem, setSelectedWardrobeItem] = useState<WardrobeItem | null>(null)

  // User profile & saved outfits (reusing existing services)
  const [userProfileCtx, setUserProfileCtx] = useState<UserShoppingProfileContext | null>(null)
  const [userOutfits, setUserOutfits] = useState<OutfitLook[]>([])

  // Styling prompt & customisation controls
  const [stylingRequest, setStylingRequest] = useState<string>(EXAMPLE_PROMPTS[0])
  const [showCustomControls, setShowCustomControls] = useState<boolean>(false)
  const [customCategories, setCustomCategories] = useState<string[]>([])
  const [customOccasion, setCustomOccasion] = useState<string>("")
  const [customStyle, setCustomStyle] = useState<string>("")
  const [customHarmony, setCustomHarmony] = useState<string>("balanced")
  const [customBudgetMax, setCustomBudgetMax] = useState<string>("")
  const [customPreferredColors, setCustomPreferredColors] = useState<string>("")
  const [customExcludedColors, setCustomExcludedColors] = useState<string>("")
  const [customComfort, setCustomComfort] = useState<string[]>([])
  const [customRetailers, setCustomRetailers] = useState<string[]>([])

  // Active Match session state
  const [sessionId, setSessionId] = useState<string>("")
  const [garmentAnalysis, setGarmentAnalysis] = useState<GarmentAnalysis | null>(null)
  const [matchResult, setMatchResult] = useState<MatchRecommendationResponse | null>(null)
  const [activeResultTab, setActiveResultTab] = useState<string>("all")
  const [expandedBreakdownId, setExpandedBreakdownId] = useState<string | null>(null)
  const [alternativesOffset, setAlternativesOffset] = useState<number>(0)
  const [seenProductIds, setSeenProductIds] = useState<string[]>([])
  const [rejectedProductIds, setRejectedProductIds] = useState<string[]>([])

  // Status / Feedback / Action modals
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false)
  const [isMatching, setIsMatching] = useState<boolean>(false)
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

  // Load user wardrobe, profile context, and outfits
  useEffect(() => {
    let active = true
    async function hydrateUserData() {
      if (!isAuthenticated || !user) return
      const [{ context }, { outfits }, { items }] = await Promise.all([
        fetchUserShoppingProfileContext(user.id),
        getOutfits(user.id),
        isConfigured ? getWardrobeItems(user.id) : Promise.resolve({ items: [], error: null }),
      ])
      if (!active) return
      if (context) setUserProfileCtx(context)
      if (outfits) setUserOutfits(outfits)
      if (items && items.length > 0) setWardrobeItems(items)
    }
    hydrateUserData()
    return () => {
      active = false
    }
  }, [isAuthenticated, user?.id, isConfigured])

  const buildCustomizationsPayload = (): MatchCustomizationsInput | undefined => {
    const payload: MatchCustomizationsInput = {}
    if (customCategories.length > 0) payload.required_categories = customCategories
    if (customOccasion.trim()) payload.occasion = customOccasion.trim()
    if (customStyle.trim()) payload.style = customStyle.trim()
    if (customHarmony && customHarmony !== "balanced") payload.color_harmony_preference = customHarmony
    if (customBudgetMax.trim()) {
      const parsed = Number(customBudgetMax)
      if (!Number.isNaN(parsed) && parsed > 0) payload.budget_max_inr = parsed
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

    if (customComfort.length > 0) payload.comfort_constraints = customComfort
    if (customRetailers.length > 0) payload.preferred_retailers = customRetailers

    return Object.keys(payload).length > 0 ? payload : undefined
  }

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    if (file.size > 10 * 1024 * 1024) {
      setErrorMessage("Image exceeds 10MB limit. Please choose a smaller photo.")
      return
    }
    setErrorMessage(null)
    setNoticeMessage(null)
    setSelectedWardrobeItem(null)
    setMatchResult(null)
    setSeenProductIds([])
    setRejectedProductIds([])
    setAlternativesOffset(0)

    const preview = URL.createObjectURL(file)
    setUploadedPreviewUrl(preview)
    const dataUrl = await fileToDataUrl(file)
    setUploadedDataUrl(dataUrl)

    // Immediately run Phase 1 Garment Analysis so user can inspect extracted attributes
    setIsAnalyzing(true)
    const res = await analyzeMatchGarment({ imageDataUrl: dataUrl })
    setIsAnalyzing(false)
    if (res.ok && res.garment_analysis) {
      setSessionId(res.session_id || "")
      setGarmentAnalysis(res.garment_analysis)
    } else {
      setErrorMessage(res.error || "Could not analyze uploaded garment.")
    }
  }

  const handleSelectWardrobeItem = async (item: WardrobeItem) => {
    setSelectedWardrobeItem(item)
    setUploadedDataUrl(null)
    setUploadedPreviewUrl(null)
    setErrorMessage(null)
    setNoticeMessage(null)
    setMatchResult(null)
    setSeenProductIds([])
    setRejectedProductIds([])
    setAlternativesOffset(0)

    setIsAnalyzing(true)
    const res = await analyzeMatchGarment({ wardrobeItem: item })
    setIsAnalyzing(false)
    if (res.ok && res.garment_analysis) {
      setSessionId(res.session_id || "")
      setGarmentAnalysis(res.garment_analysis)
    } else {
      setErrorMessage(res.error || "Could not inspect selected wardrobe item.")
    }
  }

  const handleGenerateMatches = async (opts?: { isAlternatives?: boolean }) => {
    const hasGarment = Boolean(uploadedDataUrl || selectedWardrobeItem || garmentAnalysis)
    if (!hasGarment) {
      setErrorMessage("Please upload a garment photo or select one from your Digital Wardrobe first.")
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
        garmentCategory: garmentAnalysis?.main_category,
        garmentColor: garmentAnalysis?.primary_color,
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
      imageDataUrl: garmentAnalysis ? null : uploadedDataUrl,
      wardrobeItem: selectedWardrobeItem,
      garmentAnalysis,
      stylingRequest,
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
    if (res.garment_analysis) setGarmentAnalysis(res.garment_analysis)
    setMatchResult(res)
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

  const handleFeedback = async (
    rec: MatchedProductRecommendation,
    feedbackType: MatchFeedbackType,
    reasonNote?: string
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

    // Immediately register negative feedback locally so rapid "Show Alternatives" or customisation
    // never races ahead of the persistent backend feedback write.
    if (isNegative) {
      setRejectedProductIds((prev) => Array.from(new Set([...prev, rec.product.id])))
      setSeenProductIds((prev) => Array.from(new Set([...prev, rec.product.id])))
    }

    const res = await submitMatchFeedback({
      sessionId,
      productId: rec.product.id,
      productTitle: rec.product.title,
      targetCategory: rec.target_category,
      retailerId: rec.product.retailer_id,
      feedbackType,
      reasonNote: reasonNote?.trim() || undefined,
      garmentCategory: garmentAnalysis?.main_category,
      garmentColor: garmentAnalysis?.primary_color,
      compatibilityScore: rec.compatibility_score,
      metadata: {
        ...(reasonNote?.trim() ? { rejection_reason: reasonNote.trim() } : {}),
        ...(matchResult?.styling_spec?.occasion ? { occasion: matchResult.styling_spec.occasion } : {}),
        ...(typeof rec.product.in_stock === "boolean" ? { in_stock: rec.product.in_stock } : {}),
      },
      authToken: session?.access_token,
    })
    setSubmittingFeedbackKey(null)

    if (res.ok) {
      if (feedbackType === "like") {
        setNoticeMessage(`Saved positive feedback for "${rec.product.title}".`)
      } else {
        if (rejectingProductId === rec.product.id) {
          setRejectingProductId(null)
          setRejectionReasonDraft("")
        }
        setNoticeMessage(
          `Feedback recorded (${feedbackType.replace(/_/g, " ")}). Click "Show Alternatives" to replace it.`
        )
      }
      setTimeout(() => setNoticeMessage(null), 4000)
    } else {
      setFeedbackMap((prev) => {
        const next = { ...prev }
        delete next[rec.product.id]
        return next
      })
      setErrorMessage(res.error || "Could not save your feedback. Please try again.")
    }
  }

  const handleOutfitLevelFeedback = async (
    outfit: WholeOutfitEvaluation,
    feedbackType: "save_outfit" | "choose_preferred_outfit"
  ) => {
    if (!sessionId) return
    const outfitId = outfit.outfit_id || "complete_outfit_1"
    const actionKey = `${outfitId}:${feedbackType}`
    if (submittingFeedbackKey === actionKey) return
    setSubmittingFeedbackKey(actionKey)
    const pieces = outfit.recommended_combination || []
    const pieceIds = pieces.map((p) => p.product_id).filter((id): id is string => Boolean(id))
    const primaryPiece = pieces[0]
    const comparedIds = (matchResult?.recommended_outfits || [])
      .map((o) => o.outfit_id)
      .filter((id): id is string => Boolean(id))

    if (feedbackType === "choose_preferred_outfit") {
      setPreferredOutfitId(outfitId)
    } else {
      setSavedOutfitIds((prev) => ({ ...prev, [outfitId]: true }))
    }

    const res = await submitMatchFeedback({
      sessionId,
      productId: primaryPiece?.product_id || outfitId,
      productTitle: outfit.label || primaryPiece?.title || "Recommended Complete Outfit",
      targetCategory: "complete_outfit",
      retailerId: primaryPiece?.retailer_id,
      feedbackType,
      garmentCategory: garmentAnalysis?.main_category,
      garmentColor: garmentAnalysis?.primary_color,
      compatibilityScore: Math.round(outfit.overall_score),
      outfitId,
      selectedProductIds: pieceIds,
      outfitSnapshot: outfit,
      metadata: {
        compared_outfit_ids: comparedIds,
        piece_count: pieces.length,
        total_estimated_price_inr: outfit.total_estimated_price_inr ?? null,
      },
      authToken: session?.access_token,
    })
    setSubmittingFeedbackKey(null)

    if (res.ok) {
      setNoticeMessage(
        feedbackType === "choose_preferred_outfit"
          ? `Marked "${outfit.label || "Outfit Option"}" as your preferred complete outfit.`
          : `Saved "${outfit.label || "Outfit Option"}" snapshot to your feedback history.`
      )
      setTimeout(() => setNoticeMessage(null), 4000)
    } else {
      if (feedbackType === "choose_preferred_outfit") {
        setPreferredOutfitId(null)
      } else {
        setSavedOutfitIds((prev) => ({ ...prev, [outfitId]: false }))
      }
      setErrorMessage(res.error || "Could not save outfit feedback. Please try again.")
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

  const categoryTabs = matchResult
    ? Object.keys(matchResult.recommendations_by_category || {})
    : []

  const visibleRecommendations: MatchedProductRecommendation[] = matchResult
    ? activeResultTab === "all"
      ? matchResult.all_recommendations || []
      : matchResult.recommendations_by_category[activeResultTab] || []
    : []

  return (
    <div className="space-y-8 animate-in fade-in duration-300">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-[#E6E0D4] pb-6">
        <SectionHeading
          eyebrow="Personalised Garment Matching"
          title="Match My <i>Outfit</i>"
          subtitle="Upload a garment photo or pick from your Digital Wardrobe, describe the look you want, and discover compatible real-retailer pieces ranked for your style."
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

      {/* Top 2-Column Workspace: Step 1 (Garment) + Step 2 (Intent & Customisation) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* LEFT: Garment Selection & Visual Analysis */}
        <Card className="lg:col-span-5 rounded-2xl border-[#E6E0D4] bg-white shadow-2xs">
          <CardContent className="p-5 space-y-5">
            <div className="flex items-center justify-between">
              <h2 className="font-serif text-lg font-semibold text-[#211D22]">
                1. Anchor Garment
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
                  Upload Photo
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
                  {uploadedPreviewUrl ? "Replace garment photograph" : "Upload a garment photograph"}
                </p>
                <p className="text-xs text-[#766E79] mt-1">
                  JPG, PNG, or WEBP (max 10 MB) — kurtas, dresses, tops, trousers, blazers
                </p>
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </label>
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

            {/* Preview + Extracted Garment Attributes */}
            {activePreviewImage && (
              <div className="flex gap-4 items-start p-3.5 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
                <img
                  src={activePreviewImage}
                  alt="Selected garment preview"
                  className="w-24 h-28 object-cover rounded-lg border border-[#E6E0D4] shrink-0 bg-white"
                />
                <div className="flex-1 min-w-0 space-y-1.5 text-xs">
                  {isAnalyzing ? (
                    <div className="flex items-center gap-2 text-[#842D40] py-4">
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      <span>Analyzing garment attributes with Vision AI...</span>
                    </div>
                  ) : garmentAnalysis ? (
                    <>
                      <div className="flex items-center justify-between gap-2">
                        <p className="font-serif text-sm font-semibold text-[#211D22] truncate">
                          {garmentAnalysis.title}
                        </p>
                        <Badge variant="sage" className="text-[10px] shrink-0">
                          {Math.round(garmentAnalysis.overall_confidence * 100)}% conf.
                        </Badge>
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <Badge variant="lavender" className="text-[10px] capitalize">
                          {garmentAnalysis.subcategory || garmentAnalysis.main_category}
                        </Badge>
                        <Badge variant="outline" className="text-[10px] flex items-center gap-1">
                          {garmentAnalysis.primary_color_hex && (
                            <span
                              className="w-2.5 h-2.5 rounded-full border border-black/20 inline-block"
                              style={{ backgroundColor: garmentAnalysis.primary_color_hex }}
                            />
                          )}
                          {garmentAnalysis.primary_color}
                        </Badge>
                        <Badge variant="outline" className="text-[10px]">
                          {garmentAnalysis.pattern}
                        </Badge>
                        <Badge variant="outline" className="text-[10px] capitalize">
                          {garmentAnalysis.formality.replace(/_/g, " ")}
                        </Badge>
                      </div>
                      {garmentAnalysis.embellishments.length > 0 && (
                        <p className="text-[11px] text-[#766E79]">
                          <strong>Details:</strong> {garmentAnalysis.embellishments.join(", ")}
                        </p>
                      )}
                      <p className="text-[11px] text-[#766E79]">
                        <strong>Fabric appearance:</strong>{" "}
                        {garmentAnalysis.fabric_appearance.value || "Uncertain from photo"}
                        {garmentAnalysis.fabric_appearance.uncertain && (
                          <span className="text-amber-700 ml-1">(visual estimate)</span>
                        )}
                      </p>
                      {garmentAnalysis.quality?.warnings?.length ? (
                        <p className="text-[11px] text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-2 py-1">
                          {garmentAnalysis.quality.warnings[0]}
                        </p>
                      ) : null}
                    </>
                  ) : (
                    <p className="text-[#766E79]">
                      Garment selected. Click <strong>Find Matching Pieces</strong> to analyze & match.
                    </p>
                  )}
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        {/* RIGHT: Natural-Language Styling Request + Customisation Controls */}
        <Card className="lg:col-span-7 rounded-2xl border-[#E6E0D4] bg-white shadow-2xs">
          <CardContent className="p-5 space-y-5">
            <div className="flex items-center justify-between">
              <h2 className="font-serif text-lg font-semibold text-[#211D22]">
                2. Describe What You Want to Match
              </h2>
              <Badge variant={userProfileCtx?.skin_tone_category ? "ready" : "lavender"} className="text-[10px]">
                {userProfileCtx?.skin_tone_category
                  ? `Profile Synced (${userProfileCtx.palette_name || userProfileCtx.skin_tone_category})`
                  : "Advisory Profile Ready"}
              </Badge>
            </div>

            <div className="space-y-2">
              <textarea
                rows={3}
                value={stylingRequest}
                onChange={(e) => setStylingRequest(e.target.value)}
                placeholder='e.g. "Find matching shoes and a dupatta for a college cultural event. I prefer elegant styling and a budget under ₹1,500."'
                className="w-full p-3.5 text-sm rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] text-[#211D22] placeholder-[#766E79] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
              />
              <div className="flex flex-wrap gap-1.5">
                {EXAMPLE_PROMPTS.map((example, idx) => (
                  <button
                    type="button"
                    key={idx}
                    onClick={() => setStylingRequest(example)}
                    className="text-[11px] px-2.5 py-1 rounded-full bg-[#FAF7F1] border border-[#E6E0D4] text-[#766E79] hover:border-[#842D40] hover:text-[#211D22] transition cursor-pointer text-left"
                  >
                    {example.length > 62 ? `${example.slice(0, 62)}...` : example}
                  </button>
                ))}
              </div>
            </div>

            {/* Collapsible Customisation Panel (no restart needed!) */}
            <div className="rounded-xl border border-[#E6E0D4] bg-[#FAF7F1]/60 overflow-hidden">
              <button
                type="button"
                onClick={() => setShowCustomControls(!showCustomControls)}
                className="w-full px-4 py-3 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-[#211D22] cursor-pointer"
              >
                <span className="flex items-center gap-2">
                  <SlidersHorizontal className="w-3.5 h-3.5 text-[#842D40]" />
                  Customise Occasion, Style, Colours, Budget & Comfort (Optional)
                </span>
                {showCustomControls ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>

              {showCustomControls && (
                <div className="px-4 pb-4 pt-2 border-t border-[#E6E0D4] space-y-4 text-xs">
                  {/* Categories */}
                  <div>
                    <label className="block font-semibold text-[#766E79] mb-1.5">Target Categories</label>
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

                  {/* Occasion, Style, Harmony, Budget */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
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
                      <label className="block font-semibold text-[#766E79] mb-1">Style</label>
                      <select
                        value={customStyle}
                        onChange={(e) => setCustomStyle(e.target.value)}
                        className="w-full p-2 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22]"
                      >
                        <option value="">Auto from prompt</option>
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
                    <div>
                      <label className="block font-semibold text-[#766E79] mb-1">Max Budget (₹)</label>
                      <input
                        type="number"
                        min={100}
                        placeholder="e.g. 1500"
                        value={customBudgetMax}
                        onChange={(e) => setCustomBudgetMax(e.target.value)}
                        className="w-full p-2 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22]"
                      />
                    </div>
                  </div>

                  {/* Colours */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block font-semibold text-[#766E79] mb-1">Preferred Colours (comma separated)</label>
                      <input
                        type="text"
                        placeholder="e.g. gold, maroon, ivory"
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

                  {/* Comfort & Retailers */}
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
                    Matching Real Products...
                  </>
                ) : (
                  <>
                    <Wand2 className="w-4 h-4 mr-2" />
                    {matchResult ? "Update & Regenerate Matches" : "Find Matching Pieces"}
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
                  Show Alternatives
                </Button>
              )}
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Results Section */}
      {matchResult && (
        <div className="space-y-6">
          {/* Stylist Presentation Summary Banner */}
          <div className="p-5 rounded-2xl bg-[#FAF7F1] border border-[#E6E0D4] space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="flex items-center gap-2 flex-wrap">
                  <Sparkles className="w-4 h-4 text-[#842D40]" />
                  <h3 className="font-serif text-xl font-semibold text-[#211D22]">
                    {matchResult.outfit_presentation?.headline || "Personalised Outfit Matches"}
                  </h3>
                </div>
                <p className="text-sm text-[#4F4A52]">
                  {matchResult.outfit_presentation?.styling_overview}
                </p>
                {matchResult.outfit_presentation?.color_story && (
                  <p className="text-xs text-[#766E79]">
                    <strong>Colour Story:</strong> {matchResult.outfit_presentation.color_story}
                  </p>
                )}
                {matchResult.outfit_presentation?.profile_note && (
                  <p className="text-xs text-[#4F3C88] flex items-center gap-1.5">
                    <Info className="w-3.5 h-3.5 shrink-0" />
                    {matchResult.outfit_presentation.profile_note}
                  </p>
                )}
              </div>

              {matchResult.styling_spec && (
                <div className="flex flex-wrap gap-1.5">
                  {matchResult.styling_spec.occasion && (
                    <Badge variant="lavender">{matchResult.styling_spec.occasion}</Badge>
                  )}
                  {matchResult.styling_spec.budget_max_inr && (
                    <Badge variant="sage">
                      Under ₹{Math.round(matchResult.styling_spec.budget_max_inr).toLocaleString("en-IN")}
                    </Badge>
                  )}
                  {matchResult.ai_metadata?.garment_fallback_used ||
                  matchResult.ai_metadata?.intent_fallback_used ? (
                    <Badge variant="outline">Backup AI Active</Badge>
                  ) : null}
                </div>
              )}
            </div>

            {matchResult.styling_spec?.conflict_notes?.length ? (
              <div className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-xl p-2.5">
                {matchResult.styling_spec.conflict_notes.join(" ")}
              </div>
            ) : null}

            {/* Whole-Outfit Coherence Summary (shown cleanly when complete-outfit evaluation is active) */}
            {matchResult.whole_outfit_evaluation && (
              <div className="mt-2 pt-3 border-t border-[#E6E0D4] space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-xs font-semibold text-[#211D22]">
                      Complete Outfit Harmony:
                    </span>
                    <Badge className="bg-[#842D40] text-white text-[11px]">
                      {Math.round(matchResult.whole_outfit_evaluation.overall_score)}% Overall
                    </Badge>
                    {matchResult.whole_outfit_evaluation.confidence_score < 0.65 && (
                      <Badge variant="outline" className="text-[10px] text-amber-800 border-amber-300 bg-amber-50">
                        Partial Listing Info ({Math.round(matchResult.whole_outfit_evaluation.confidence_score * 100)}% confidence)
                      </Badge>
                    )}
                    {typeof matchResult.whole_outfit_evaluation.accessory_impact === "number" && (
                      <Badge
                        variant="outline"
                        className={`text-[10px] ${
                          matchResult.whole_outfit_evaluation.accessory_impact >= 0
                            ? "text-emerald-800 border-emerald-300 bg-emerald-50"
                            : "text-amber-800 border-amber-300 bg-amber-50"
                        }`}
                      >
                        Accessories {matchResult.whole_outfit_evaluation.accessory_impact >= 0 ? "Elevate Look" : "Need Adjustment"}
                      </Badge>
                    )}
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                  <div className="p-2 rounded-lg bg-white border border-[#E6E0D4]">
                    <span className="text-[#766E79] block">Colour Harmony</span>
                    <strong className="text-[#211D22]">{Math.round(matchResult.whole_outfit_evaluation.color_harmony_score)}/100</strong>
                  </div>
                  <div className="p-2 rounded-lg bg-white border border-[#E6E0D4]">
                    <span className="text-[#766E79] block">Silhouette &amp; Fabric</span>
                    <strong className="text-[#211D22]">
                      {Math.round(
                        (matchResult.whole_outfit_evaluation.silhouette_coordination_score +
                          matchResult.whole_outfit_evaluation.fabric_coordination_score) /
                          2
                      )}/100
                    </strong>
                  </div>
                  <div className="p-2 rounded-lg bg-white border border-[#E6E0D4]">
                    <span className="text-[#766E79] block">Occasion Fit</span>
                    <strong className="text-[#211D22]">{Math.round(matchResult.whole_outfit_evaluation.occasion_context_score)}/100</strong>
                  </div>
                  <div className="p-2 rounded-lg bg-white border border-[#E6E0D4]">
                    <span className="text-[#766E79] block">Preference &amp; Value</span>
                    <strong className="text-[#211D22]">{Math.round(matchResult.whole_outfit_evaluation.personal_preference_score)}/100</strong>
                  </div>
                </div>

                {matchResult.whole_outfit_evaluation.conflicts?.length > 0 && (
                  <div className="text-xs text-amber-900 bg-amber-50 border border-amber-200 rounded-xl p-2.5 space-y-1">
                    <div className="font-semibold flex items-center gap-1.5">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                      Style Notes to Watch
                    </div>
                    <ul className="list-disc pl-4 space-y-0.5 text-[11px]">
                      {matchResult.whole_outfit_evaluation.conflicts.slice(0, 3).map((c, idx) => (
                        <li key={idx}>{c}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {matchResult.whole_outfit_evaluation.styling_tip && (
                  <p className="text-xs text-[#4F4A52]">
                    <strong>Stylist Tip:</strong> {matchResult.whole_outfit_evaluation.styling_tip}
                  </p>
                )}

                {/* Curated Complete Outfit Options (Compare, Choose Preferred, Save Outfit) */}
                {matchResult.recommended_outfits && matchResult.recommended_outfits.length > 0 && (
                  <div className="pt-2 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-[#211D22]">
                        Curated Complete Outfit Options ({matchResult.recommended_outfits.length})
                      </span>
                      <span className="text-[11px] text-[#766E79]">
                        Choose your preferred look or save an outfit combination
                      </span>
                    </div>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                      {matchResult.recommended_outfits.map((outfit, oIdx) => {
                        const oid = outfit.outfit_id || `complete_outfit_${oIdx + 1}`
                        const isPreferred = preferredOutfitId === oid
                        const isSaved = Boolean(savedOutfitIds[oid])
                        return (
                          <div
                            key={oid}
                            className={`p-3 rounded-xl border bg-white space-y-2 transition ${
                              isPreferred
                                ? "border-[#842D40] ring-1 ring-[#842D40]/40"
                                : "border-[#E6E0D4]"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-1.5">
                              <span className="text-xs font-semibold text-[#211D22] truncate">
                                {outfit.label || `Outfit Option ${oIdx + 1}`}
                              </span>
                              <Badge className="bg-[#211D22] text-white text-[10px] shrink-0">
                                {Math.round(outfit.overall_score)}%
                              </Badge>
                            </div>
                            <ul className="space-y-1 text-[11px] text-[#4F4A52]">
                              {(outfit.recommended_combination || []).map((piece, pIdx) => (
                                <li key={`${oid}-${pIdx}`} className="flex items-start justify-between gap-2">
                                  <span className="truncate">
                                    <strong className="capitalize text-[#211D22]">{piece.target_category}:</strong>{" "}
                                    {piece.title}
                                  </span>
                                  {piece.formatted_price && (
                                    <span className="text-[#842D40] font-medium shrink-0">
                                      {piece.formatted_price}
                                    </span>
                                  )}
                                </li>
                              ))}
                            </ul>
                            <div className="flex flex-wrap gap-1.5 text-[10px] text-[#766E79]">
                              {typeof outfit.pattern_coordination_score === "number" && (
                                <span>Pattern: <strong>{Math.round(outfit.pattern_coordination_score)}</strong></span>
                              )}
                              {typeof outfit.footwear_accessory_score === "number" && (
                                <span>Acc/Shoes: <strong>{Math.round(outfit.footwear_accessory_score)}</strong></span>
                              )}
                              {typeof outfit.total_estimated_price_inr === "number" && (
                                <span>Total: <strong>₹{Math.round(outfit.total_estimated_price_inr).toLocaleString("en-IN")}</strong></span>
                              )}
                            </div>
                            <div className="flex items-center gap-1.5 pt-1">
                              <button
                                type="button"
                                onClick={() => handleOutfitLevelFeedback(outfit, "choose_preferred_outfit")}
                                className={`flex-1 inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg border text-[11px] font-medium transition cursor-pointer ${
                                  isPreferred
                                    ? "bg-[#842D40] text-white border-[#842D40]"
                                    : "bg-[#FAF7F1] text-[#211D22] border-[#E6E0D4] hover:border-[#842D40]"
                                }`}
                              >
                                <Star className="w-3 h-3" />
                                {isPreferred ? "Preferred Look" : "Choose Look"}
                              </button>
                              <button
                                type="button"
                                onClick={() => handleOutfitLevelFeedback(outfit, "save_outfit")}
                                className={`inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-lg border text-[11px] font-medium transition cursor-pointer ${
                                  isSaved
                                    ? "bg-emerald-50 text-emerald-800 border-emerald-300"
                                    : "bg-white text-[#211D22] border-[#E6E0D4] hover:border-[#842D40]"
                                }`}
                                title="Save outfit snapshot"
                              >
                                <Bookmark className="w-3 h-3" />
                                {isSaved ? "Saved" : "Save"}
                              </button>
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Category Filter Tabs */}
          {categoryTabs.length > 0 && (
            <div className="flex items-center gap-2 overflow-x-auto pb-1">
              <button
                type="button"
                onClick={() => setActiveResultTab("all")}
                className={`px-4 py-2 rounded-xl text-xs font-medium cursor-pointer transition ${
                  activeResultTab === "all"
                    ? "bg-[#842D40] text-white"
                    : "bg-white border border-[#E6E0D4] text-[#766E79] hover:text-[#211D22]"
                }`}
              >
                All Matches ({matchResult.all_recommendations.length})
              </button>
              {categoryTabs.map((cat) => (
                <button
                  type="button"
                  key={cat}
                  onClick={() => setActiveResultTab(cat)}
                  className={`px-4 py-2 rounded-xl text-xs font-medium capitalize cursor-pointer transition ${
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

          {/* Product Recommendation Cards */}
          {visibleRecommendations.length === 0 ? (
            <Card className="rounded-2xl border-[#E6E0D4] bg-white">
              <CardContent className="p-8 text-center space-y-3">
                <p className="font-serif text-lg text-[#211D22]">
                  No real retailer matches satisfied all active constraints.
                </p>
                <p className="text-xs text-[#766E79] max-w-md mx-auto">
                  We never fabricate products. Try expanding your budget cap, removing an excluded colour,
                  or opening the customisation panel above to broaden the search.
                </p>
              </CardContent>
            </Card>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
              {visibleRecommendations.map((rec) => {
                const p = rec.product
                const isExpanded = expandedBreakdownId === p.id
                const activeFb = feedbackMap[p.id]

                return (
                  <Card
                    key={`${rec.target_category}-${p.id}`}
                    className="overflow-hidden rounded-2xl border-[#E6E0D4] bg-white hover:border-[#842D40] transition-all flex flex-col"
                  >
                    <div className="aspect-[4/3] bg-[#FAF7F1] relative overflow-hidden">
                      <ProductThumb src={p.image_url} alt={p.title} />
                      <div className="absolute top-2.5 left-2.5 flex items-center gap-1.5">
                        <Badge className="bg-[#211D22]/90 text-white text-[11px] font-semibold">
                          {rec.compatibility_score}% Match
                        </Badge>
                        <Badge variant="lavender" className="text-[10px] capitalize bg-white/95">
                          {rec.target_category}
                        </Badge>
                      </div>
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

                        {/* Score Breakdown Toggle */}
                        <button
                          type="button"
                          onClick={() => setExpandedBreakdownId(isExpanded ? null : p.id)}
                          className="text-[11px] text-[#842D40] hover:underline font-medium flex items-center gap-1 cursor-pointer"
                        >
                          {isExpanded ? "Hide compatibility breakdown" : "View compatibility breakdown"}
                          {isExpanded ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                        </button>

                        {isExpanded && (
                          <div className="space-y-1.5">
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
                                {rec.breakdown.conflict_flags[0]}
                              </div>
                            )}
                          </div>
                        )}
                      </div>

                      <div className="space-y-2.5 pt-2 border-t border-[#E6E0D4]">
                        {/* Shopping & Wardrobe Actions */}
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

                        {/* Structured Feedback Row (Phase 8) */}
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
                          <div className="p-2 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] space-y-1.5 text-[10px]">
                            <div className="flex flex-wrap gap-1">
                              {["Wrong colour", "Not my style", "Over budget", "Occasion mismatch"].map((chip) => (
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
                                placeholder="Optional reason (avoid personal info)..."
                                className="flex-1 px-2 py-1 rounded-lg bg-white border border-[#E6E0D4] text-[#211D22]"
                              />
                              <button
                                type="button"
                                onClick={() => handleFeedback(rec, "reject_recommendation", rejectionReasonDraft)}
                                className="px-2 py-1 rounded-lg bg-[#842D40] text-white font-medium cursor-pointer"
                              >
                                Submit
                              </button>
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
      )}

      {/* Add to Outfit Look Modal (reuses existing outfitService & shoppingService) */}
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
