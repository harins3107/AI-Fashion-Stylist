import React, { useState, useEffect } from "react"
import { Link } from "react-router-dom"
import {
  ShoppingBag,
  Wand2,
  Search,
  Heart,
  Sparkles,
  ExternalLink,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  FolderPlus,
  X,
  Clock,
  Check,
  ImageOff,
  Radio,
  Star,
} from "lucide-react"

import { Card, CardContent } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { Modal } from "../components/ui/dialog"
import { EmptyState } from "../components/shared/EmptyState"
import { useAuth } from "../context/AuthContext"
import {
  getShoppingConfig,
  searchShoppingProducts,
  fetchUserShoppingProfileContext,
  saveShoppingProductToWardrobe,
  saveShoppingProductToOutfit,
  type UserShoppingProfileContext,
} from "../services/shoppingService"
import { getOutfits } from "../services/outfitService"
import type {
  ShoppingProductItem,
  ShoppingProviderStatus,
  ShoppingFilterState,
  RetailerSearchStatus,
  ParsedShoppingFilters,
  ShoppingSearchMetadata,
} from "../types/shopping"
import type { OutfitLook } from "../types/stylist"

const CATEGORIES = [
  { id: "all", label: "All Categories" },
  { id: "tops", label: "Tops, Shirts & Sweaters" },
  { id: "bottoms", label: "Trousers & Bottoms" },
  { id: "dresses", label: "Dresses & Gowns" },
  { id: "footwear", label: "Footwear" },
  { id: "bags", label: "Bags & Totes" },
  { id: "jewellery", label: "Jewellery" },
  { id: "accessories", label: "Accessories" },
]

const CANONICAL_RETAILERS = [
  {
    id: "amazon_in",
    name: "Amazon India",
    badgeColor: "bg-[#FF9900]/15 text-[#995C00] border-[#FF9900]/30",
  },
  {
    id: "westside",
    name: "Westside",
    badgeColor: "bg-[#211D22]/10 text-[#211D22] border-[#211D22]/25",
  },
  {
    id: "meesho",
    name: "Meesho",
    badgeColor: "bg-[#8B3DFF]/15 text-[#631DBB] border-[#8B3DFF]/30",
  },
  {
    id: "max_fashion",
    name: "Max Fashion",
    badgeColor: "bg-[#E63946]/15 text-[#B71C1C] border-[#E63946]/30",
  },
  {
    id: "savana",
    name: "Savana",
    badgeColor: "bg-[#00B4D8]/15 text-[#0077B6] border-[#00B4D8]/30",
  },
]

const BUDGET_PRESETS = [
  { label: "Any Budget", min: undefined, max: undefined },
  { label: "Under ₹800", min: undefined, max: 800 },
  { label: "Under ₹1,000", min: undefined, max: 1000 },
  { label: "Under ₹1,200", min: undefined, max: 1200 },
  { label: "Under ₹1,500", min: undefined, max: 1500 },
  { label: "₹1,500 – ₹3,000", min: 1500, max: 3000 },
  { label: "Above ₹3,000", min: 3000, max: undefined },
]

const COLOR_FILTERS = [
  { id: "all", label: "All Colors" },
  { id: "black", label: "Black" },
  { id: "white", label: "White & Ivory" },
  { id: "beige", label: "Beige & Neutral" },
  { id: "rust", label: "Rust & Terracotta" },
  { id: "olive", label: "Olive & Green" },
  { id: "burgundy", label: "Burgundy & Wine" },
  { id: "navy", label: "Navy & Blue" },
  { id: "pink", label: "Pink & Rose" },
  { id: "brown", label: "Brown & Mocha" },
  { id: "gold", label: "Gold & Mustard" },
]

const QUICK_SEARCHES = [
  "Oversized beige sweaters under ₹1,000",
  "Black wide-leg trousers under ₹1,500",
  "Korean-style tops for college under ₹800",
  "Floral summer dresses under ₹1,200",
  "White casual shirts for women under ₹1,000",
]

const ProductImage: React.FC<{
  src?: string | null
  alt: string
  className?: string
  contain?: boolean
}> = ({ src, alt, className = "", contain = false }) => {
  const [failedSrc, setFailedSrc] = useState<string | null>(null)
  const failed = !src || failedSrc === src

  if (failed) {
    return (
      <div
        className={`w-full h-full flex flex-col items-center justify-center bg-[#FAF7F1] text-[#766E79] p-4 text-center ${className}`}
      >
        <ImageOff className="w-7 h-7 mb-2 opacity-40" />
        <span className="text-[11px] font-medium line-clamp-2 opacity-70">{alt}</span>
      </div>
    )
  }

  return (
    <img
      src={src}
      alt={alt}
      onError={() => setFailedSrc(src)}
      className={`w-full h-full ${contain ? "object-contain mx-auto" : "object-cover"} ${className}`}
      loading="lazy"
    />
  )
}

export const ShoppingPage: React.FC = () => {
  const { user, session, isAuthenticated } = useAuth()

  // Data state
  const [products, setProducts] = useState<ShoppingProductItem[]>([])
  const [providerStatus, setProviderStatus] = useState<ShoppingProviderStatus | null>(null)
  const [retailerStatuses, setRetailerStatuses] = useState<RetailerSearchStatus[]>([])
  const [parsedFilters, setParsedFilters] = useState<ParsedShoppingFilters | null>(null)
  const [searchMetadata, setSearchMetadata] = useState<ShoppingSearchMetadata | null>(null)
  const [searchDurationMs, setSearchDurationMs] = useState<number | null>(null)
  const [userProfileCtx, setUserProfileCtx] = useState<UserShoppingProfileContext | null>(null)
  const [userOutfits, setUserOutfits] = useState<OutfitLook[]>([])
  const [hasSearched, setHasSearched] = useState(false)

  // Loading & Error states
  const [initializing, setInitializing] = useState(true)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [actionSuccess, setActionSuccess] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)

  // Filters state
  const [filters, setFilters] = useState<ShoppingFilterState>({
    query: "",
    category: "all",
    retailer_id: "all",
    retailers: [], // empty = all 5 retailers
    color: "all",
    min_price: undefined,
    max_price: undefined,
  })
  const [budgetIndex, setBudgetIndex] = useState(0)

  // Modals & Action states
  const [selectedProduct, setSelectedProduct] = useState<ShoppingProductItem | null>(null)
  const [outfitModalProduct, setOutfitModalProduct] = useState<ShoppingProductItem | null>(null)
  const [savingAction, setSavingAction] = useState<string | null>(null)

  // Wishlist local toggle (persisted to Supabase in Phase 2)
  const [wishlistIds, setWishlistIds] = useState<Set<string>>(new Set())

  // 1. Initial Load: Fetch config + user profile/outfits without burning live search credits
  useEffect(() => {
    let isMounted = true

    async function initShopping() {
      setInitializing(true)
      setError(null)

      try {
        const { config, error: cfgErr } = await getShoppingConfig()
        if (isMounted) {
          if (config) setProviderStatus(config)
          if (cfgErr) setError(cfgErr.message)
        }

        let profileContext: UserShoppingProfileContext | null = null
        if (isAuthenticated && user) {
          const [{ context }, { outfits }] = await Promise.all([
            fetchUserShoppingProfileContext(user.id),
            getOutfits(user.id),
          ])
          if (isMounted) {
            setUserProfileCtx(context)
            setUserOutfits(outfits)
            profileContext = context
          }
        }

        // Only auto-populate on load if running explicit offline demo catalog
        if (config && config.is_live === false) {
          const result = await searchShoppingProducts(
            filters,
            profileContext,
            session?.access_token
          )
          if (isMounted) {
            setHasSearched(true)
            setProducts(result.products)
            setRetailerStatuses(result.retailerStatuses)
            setParsedFilters(result.parsedFilters)
            setSearchMetadata(result.searchMetadata)
            setSearchDurationMs(result.searchDurationMs)
            if (result.error) setError(result.error.message)
          }
        }
      } catch (err: any) {
        if (isMounted) setError(err.message || "Failed to initialize Shopping Studio.")
      } finally {
        if (isMounted) setInitializing(false)
      }
    }

    initShopping()
    return () => {
      isMounted = false
    }
  }, [isAuthenticated, user?.id])

  // 2. Execute multi-retailer search
  const executeSearch = async (nextFilters: ShoppingFilterState = filters) => {
    setLoading(true)
    setError(null)
    setHasSearched(true)

    try {
      const result = await searchShoppingProducts(
        nextFilters,
        userProfileCtx,
        session?.access_token
      )

      setProducts(result.products)
      setRetailerStatuses(result.retailerStatuses)
      setParsedFilters(result.parsedFilters)
      setSearchMetadata(result.searchMetadata)
      setSearchDurationMs(result.searchDurationMs)
      if (result.provider) setProviderStatus(result.provider)
      if (result.error) setError(result.error.message)
    } catch (err: any) {
      setError(err.message || "Shopping search failed.")
    } finally {
      setLoading(false)
    }
  }

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!filters.query.trim() && filters.category === "all" && filters.color === "all") {
      return
    }
    executeSearch(filters)
  }

  const handleToggleRetailer = (retId: string) => {
    let nextRetailers: string[]
    if (retId === "all") {
      nextRetailers = []
    } else {
      const exists = filters.retailers.includes(retId)
      if (exists) {
        nextRetailers = filters.retailers.filter((id) => id !== retId)
      } else {
        nextRetailers = [...filters.retailers, retId]
      }
      // If all 5 are explicitly toggled on, normalize to "all" (empty array)
      if (nextRetailers.length === CANONICAL_RETAILERS.length) {
        nextRetailers = []
      }
    }

    const updated: ShoppingFilterState = {
      ...filters,
      retailers: nextRetailers,
      retailer_id: nextRetailers.length === 1 ? nextRetailers[0] : "all",
    }
    setFilters(updated)
    if (hasSearched || updated.query.trim()) {
      executeSearch(updated)
    }
  }

  const handleCategoryChange = (catId: string) => {
    const updated = { ...filters, category: catId }
    setFilters(updated)
    if (hasSearched || updated.query.trim() || catId !== "all") {
      executeSearch(updated)
    }
  }

  const handleBudgetChange = (idx: number) => {
    setBudgetIndex(idx)
    const preset = BUDGET_PRESETS[idx]
    const updated = { ...filters, min_price: preset.min, max_price: preset.max }
    setFilters(updated)
    if (hasSearched || updated.query.trim()) {
      executeSearch(updated)
    }
  }

  const handleColorChange = (colorId: string) => {
    const updated = { ...filters, color: colorId }
    setFilters(updated)
    if (hasSearched || updated.query.trim()) {
      executeSearch(updated)
    }
  }

  const handleQuickSearch = (term: string) => {
    const updated: ShoppingFilterState = {
      ...filters,
      query: term,
      min_price: undefined,
      max_price: undefined,
    }
    setBudgetIndex(0)
    setFilters(updated)
    executeSearch(updated)
  }

  const handleResetFilters = () => {
    const reset: ShoppingFilterState = {
      query: "",
      category: "all",
      retailer_id: "all",
      retailers: [],
      color: "all",
      min_price: undefined,
      max_price: undefined,
    }
    setBudgetIndex(0)
    setFilters(reset)
    setProducts([])
    setRetailerStatuses([])
    setParsedFilters(null)
    setSearchMetadata(null)
    setSearchDurationMs(null)
    setError(null)
    setHasSearched(false)
  }

  const toggleWishlist = (id: string, e: React.MouseEvent) => {
    e.stopPropagation()
    setWishlistIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  // 3. Save to Wardrobe
  const handleSaveToWardrobe = async (product: ShoppingProductItem) => {
    if (!isAuthenticated || !user) {
      setActionError("Please sign in to save products to your personal wardrobe capsule.")
      setTimeout(() => setActionError(null), 4000)
      return
    }

    setSavingAction(product.id)
    try {
      const { success, error: saveErr } = await saveShoppingProductToWardrobe(product, user.id)
      if (saveErr) throw saveErr
      if (success) {
        setActionSuccess(`"${product.title}" saved to your Wardrobe Capsule!`)
        setTimeout(() => setActionSuccess(null), 3000)
      }
    } catch (err: any) {
      setActionError(`Could not save item to wardrobe: ${err.message}`)
      setTimeout(() => setActionError(null), 4000)
    } finally {
      setSavingAction(null)
    }
  }

  // 4. Save to Outfit
  const handleSaveToOutfit = async (product: ShoppingProductItem, outfitId: string) => {
    if (!isAuthenticated || !user) return

    setSavingAction(product.id)
    try {
      const { success, error: saveErr } = await saveShoppingProductToOutfit(product, outfitId, user.id)
      if (saveErr) throw saveErr
      if (success) {
        setActionSuccess(`Added "${product.title}" to selected outfit look!`)
        setOutfitModalProduct(null)
        setTimeout(() => setActionSuccess(null), 3000)
      }
    } catch (err: any) {
      setActionError(`Could not add to outfit: ${err.message}`)
      setTimeout(() => setActionError(null), 4000)
    } finally {
      setSavingAction(null)
    }
  }

  const getRetailerBadge = (retailerId: string, retailerName: string) => {
    const found = CANONICAL_RETAILERS.find((r) => r.id === retailerId)
    return (
      <Badge
        variant="outline"
        className={`text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 border ${
          found?.badgeColor || "bg-[#FAF7F1] text-[#211D22] border-[#E6E0D4]"
        }`}
      >
        {retailerName}
      </Badge>
    )
  }

  const isDirectProductLink = (product: ShoppingProductItem): boolean =>
    product.url_type === "direct_product_page" ||
    product.raw_attributes?.link_type === "direct"

  const getSubtleSourceLabel = (product: ShoppingProductItem): string => {
    if (product.source_provider === "verified_catalog") {
      return "Demo Catalog"
    }
    if (
      product.retailer_id === "amazon_in" &&
      (product.source_provider === "openwebninja_amazon_data" || isDirectProductLink(product))
    ) {
      return "Amazon India"
    }
    if (isDirectProductLink(product)) {
      return product.retailer
    }
    return "Google Shopping"
  }

  const isAllRetailersSelected = filters.retailers.length === 0
  const isLiveMode = providerStatus?.is_live !== false

  return (
    <div className="space-y-8 animate-in fade-in duration-300">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-[#E6E0D4] pb-6">
        <SectionHeading
          eyebrow="Universal Multi-Retailer Discovery"
          title="Indian Fashion <i>Shopping Studio</i>"
          subtitle="Search real-time fashion listings across Amazon India, Westside, Meesho, Max Fashion, and Savana — ranked for your colorimetry and style profile."
          italicAccents
        />
        <div className="flex flex-wrap items-center gap-2">
          <Link to="/match-outfit">
            <Button variant="burgundy" size="sm" className="gap-1.5">
              <Wand2 className="w-3.5 h-3.5" />
              Match My Outfit
            </Button>
          </Link>
          <Badge variant={isLiveMode && providerStatus?.is_configured ? "sage" : "warning"} className="gap-1.5 py-1 px-3">
            <Radio className="w-3.5 h-3.5" />
            {isLiveMode
              ? providerStatus?.is_configured
                ? "Live Multi-Retailer IN"
                : "API Key Required"
              : "Offline Demo Catalog"}
          </Badge>
          <Badge variant="rose" className="gap-1.5 py-1 px-3">
            <Sparkles className="w-3.5 h-3.5 text-[#842D40]" />
            Profile-Ranked
          </Badge>
        </div>
      </div>

      {/* Global Alerts */}
      {actionSuccess && (
        <div className="p-4 rounded-xl bg-[#EBF5EE] border border-[#B7E4C7] text-[#2D5A27] text-sm flex items-center justify-between shadow-xs animate-in fade-in">
          <div className="flex items-center gap-2.5">
            <CheckCircle2 className="w-5 h-5 text-[#588157] shrink-0" />
            <p className="font-medium">{actionSuccess}</p>
          </div>
          <button onClick={() => setActionSuccess(null)} className="text-[#2D5A27] hover:opacity-75">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {actionError && (
        <div className="p-4 rounded-xl bg-[#FDF2F2] border border-[#F8B4B4] text-[#842D40] text-sm flex items-center justify-between shadow-xs animate-in fade-in">
          <div className="flex items-center gap-2.5">
            <AlertTriangle className="w-5 h-5 text-[#842D40] shrink-0" />
            <p className="font-medium">{actionError}</p>
          </div>
          <button onClick={() => setActionError(null)} className="text-[#842D40] hover:opacity-75">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Profile Sync & Provider Status Banner */}
      <div className="p-4 sm:p-5 rounded-2xl bg-[#FAF7F1] border border-[#E6E0D4] flex flex-col md:flex-row items-start md:items-center justify-between gap-4 shadow-2xs">
        <div className="space-y-1">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-semibold uppercase tracking-wider text-[#842D40]">
              Personalized Ranking Profile
            </span>
            <Badge variant={userProfileCtx?.skin_tone_category ? "ready" : "lavender"} className="text-[10px]">
              {userProfileCtx?.skin_tone_category ? "Supabase Profile Connected" : "Baseline Styling Mode"}
            </Badge>
          </div>
          <p className="text-xs text-[#766E79] leading-relaxed">
            {userProfileCtx?.palette_name ? (
              <>
                Tuned to your <strong>{userProfileCtx.palette_name}</strong> palette ({userProfileCtx.skin_tone_category} skin tone, {userProfileCtx.undertone_code || "neutral"} undertone) and {userProfileCtx.preferred_styles?.join(", ") || "contemporary"} styles.
              </>
            ) : (
              <>
                Sign in or run a Skin Tone Analysis to automatically prioritize colors and styles tailored to your complexion.
              </>
            )}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="text-[11px] text-[#766E79]">
            Provider: <strong className="text-[#211D22]">{providerStatus?.active_provider_name || "Connecting..."}</strong>
          </span>
          {hasSearched && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => executeSearch()}
              disabled={loading}
              className="border-[#E6E0D4] text-xs h-8 gap-1.5"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </Button>
          )}
        </div>
      </div>

      {/* SEARCH BAR & CONTROLS */}
      <div className="space-y-4 p-5 rounded-2xl bg-white border border-[#E6E0D4] shadow-xs">
        {/* Search input */}
        <form onSubmit={handleSearchSubmit} className="flex flex-col sm:flex-row gap-2">
          <div className="relative flex-1">
            <Search className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
            <input
              type="text"
              placeholder="Try 'Oversized beige sweaters under ₹1,000' or 'Black wide-leg trousers under ₹1,500'..."
              value={filters.query}
              onChange={(e) => setFilters({ ...filters, query: e.target.value })}
              className="w-full pl-10 pr-4 py-2.5 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] placeholder-[#766E79] focus:outline-none focus:ring-2 focus:ring-[#842D40] transition-all"
            />
          </div>
          <Button
            type="submit"
            variant="burgundy"
            disabled={loading || (!filters.query.trim() && filters.category === "all" && filters.color === "all")}
            className="px-6 shrink-0 text-xs h-10"
          >
            {loading ? <RefreshCw className="w-3.5 h-3.5 animate-spin mr-1.5" /> : <Search className="w-3.5 h-3.5 mr-1.5" />}
            Search Retailers
          </Button>
        </form>

        {/* Quick Fashion Suggestions */}
        <div className="flex flex-wrap items-center gap-1.5 text-xs text-[#766E79]">
          <span className="text-[11px] font-medium mr-1 text-[#211D22]">Try searching:</span>
          {QUICK_SEARCHES.map((term) => (
            <button
              key={term}
              type="button"
              onClick={() => handleQuickSearch(term)}
              className="px-2.5 py-1 rounded-md bg-[#FAF7F1] hover:bg-[#FAF0E6] text-[#766E79] hover:text-[#842D40] text-[11px] border border-[#E6E0D4] transition-colors cursor-pointer"
            >
              {term}
            </button>
          ))}
        </div>

        {/* MULTI-RETAILER SELECTION CHIPS */}
        <div className="pt-2 border-t border-[#E6E0D4]/70 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#766E79]">
            <span className="font-semibold text-[#211D22] uppercase tracking-wider text-[11px]">
              Retailer Channels (Select one or multiple)
            </span>
            <span className="text-[11px]">
              {isAllRetailersSelected
                ? "Searching all 5 Indian retailers"
                : `Searching ${filters.retailers.length} selected retailer${filters.retailers.length > 1 ? "s" : ""}`}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => handleToggleRetailer("all")}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all shrink-0 cursor-pointer border inline-flex items-center gap-1.5 ${
                isAllRetailersSelected
                  ? "bg-[#842D40] text-white border-[#842D40] shadow-2xs"
                  : "bg-white border-[#E6E0D4] text-[#766E79] hover:text-[#211D22] hover:bg-[#FAF7F1]"
              }`}
            >
              {isAllRetailersSelected && <Check className="w-3 h-3" />}
              All 5 Retailers
            </button>

            {CANONICAL_RETAILERS.map((ret) => {
              const selected = filters.retailers.includes(ret.id)
              return (
                <button
                  key={ret.id}
                  type="button"
                  onClick={() => handleToggleRetailer(ret.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all shrink-0 cursor-pointer border inline-flex items-center gap-1.5 ${
                    selected
                      ? "bg-[#842D40] text-white border-[#842D40] shadow-2xs"
                      : "bg-white border-[#E6E0D4] text-[#766E79] hover:text-[#211D22] hover:bg-[#FAF7F1]"
                  }`}
                >
                  {selected && <Check className="w-3 h-3" />}
                  {ret.name}
                </button>
              )
            })}
          </div>
        </div>

        {/* CATEGORY & BUDGET & COLOR FILTERS */}
        <div className="pt-2 border-t border-[#E6E0D4]/70 grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="space-y-1.5">
            <label className="text-[11px] font-semibold text-[#766E79] uppercase tracking-wider">Category</label>
            <select
              value={filters.category}
              onChange={(e) => handleCategoryChange(e.target.value)}
              className="w-full px-3 py-2 text-xs bg-[#FAF7F1] border border-[#E6E0D4] rounded-lg text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
            >
              {CATEGORIES.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5">
            <label className="text-[11px] font-semibold text-[#766E79] uppercase tracking-wider">Budget Range (INR)</label>
            <select
              value={budgetIndex}
              onChange={(e) => handleBudgetChange(Number(e.target.value))}
              className="w-full px-3 py-2 text-xs bg-[#FAF7F1] border border-[#E6E0D4] rounded-lg text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
            >
              {BUDGET_PRESETS.map((b, idx) => (
                <option key={idx} value={idx}>
                  {b.label}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5">
            <label className="text-[11px] font-semibold text-[#766E79] uppercase tracking-wider">Colour Filter</label>
            <select
              value={filters.color}
              onChange={(e) => handleColorChange(e.target.value)}
              className="w-full px-3 py-2 text-xs bg-[#FAF7F1] border border-[#E6E0D4] rounded-lg text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
            >
              {COLOR_FILTERS.map((col) => (
                <option key={col.id} value={col.id}>
                  {col.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Parsed Filters & Reset Row */}
        {(parsedFilters?.extracted_max_price ||
          parsedFilters?.extracted_min_price ||
          filters.query ||
          filters.category !== "all" ||
          filters.retailers.length > 0 ||
          filters.color !== "all" ||
          budgetIndex !== 0) && (
          <div className="pt-2 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {parsedFilters?.max_price != null && (
                <Badge variant="outline" className="text-[11px] bg-[#FAF7F1] border-[#E6E0D4] text-[#211D22]">
                  Max Budget: ₹{parsedFilters.max_price.toLocaleString("en-IN")}
                </Badge>
              )}
              {parsedFilters?.min_price != null && (
                <Badge variant="outline" className="text-[11px] bg-[#FAF7F1] border-[#E6E0D4] text-[#211D22]">
                  Min Budget: ₹{parsedFilters.min_price.toLocaleString("en-IN")}
                </Badge>
              )}
              {parsedFilters?.color && (
                <Badge variant="outline" className="text-[11px] bg-[#FAF7F1] border-[#E6E0D4] text-[#211D22] capitalize">
                  Colour: {parsedFilters.color}
                </Badge>
              )}
            </div>

            <Button variant="ghost" size="sm" onClick={handleResetFilters} className="text-xs text-[#842D40] h-7 px-2">
              Reset all filters
            </Button>
          </div>
        )}
      </div>

      {/* PER-RETAILER STATUS & PARTIAL FAILURE STRIP */}
      {hasSearched && retailerStatuses.length > 0 && !loading && (
        <div className="p-4 rounded-2xl bg-white border border-[#E6E0D4] space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[#211D22] uppercase tracking-wider text-[11px]">
              Retailer Search Status
            </span>
            <div className="flex items-center gap-3 text-[11px] text-[#766E79]">
              {searchMetadata?.cache_hit && (
                <Badge variant="sage" className="text-[10px]">
                  Cached Result
                </Badge>
              )}
              {searchDurationMs !== null && (
                <span className="inline-flex items-center gap-1">
                  <Clock className="w-3 h-3" />
                  {(searchDurationMs / 1000).toFixed(2)}s
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
            {retailerStatuses.map((rs) => {
              const isOk = rs.status === "success"
              const isEmpty = rs.status === "empty"
              const isErr = rs.status === "error" || rs.status === "timeout" || rs.status === "unconfigured"

              return (
                <div
                  key={rs.retailer_id}
                  className={`p-2.5 rounded-xl border text-xs flex flex-col gap-1 ${
                    isOk
                      ? "bg-[#F4FAF6] border-[#C7E6D0] text-[#234E2E]"
                      : isErr
                      ? "bg-[#FDF2F2] border-[#F8B4B4] text-[#842D40]"
                      : "bg-[#FAF7F1] border-[#E6E0D4] text-[#766E79]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-semibold truncate">{rs.retailer_name}</span>
                    {isOk ? (
                      <span className="font-mono font-bold text-[11px] shrink-0">
                        {rs.product_count} {rs.product_count === 1 ? "item" : "items"}
                      </span>
                    ) : isEmpty ? (
                      <span className="text-[10px] shrink-0">0 matches</span>
                    ) : (
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                    )}
                  </div>
                  {isErr && rs.error && (
                    <p className="text-[10px] leading-snug opacity-90 line-clamp-2">{rs.error}</p>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* PRODUCTS DISPLAY SECTION */}
      {initializing || loading ? (
        <Card className="border-[#E6E0D4] bg-white p-16 text-center">
          <div className="flex flex-col items-center justify-center space-y-3">
            <RefreshCw className="w-8 h-8 text-[#842D40] animate-spin" />
            <p className="text-sm font-medium text-[#211D22]">
              {initializing
                ? "Connecting to Shopping Studio..."
                : "Searching Indian fashion retailers in real time..."}
            </p>
            <p className="text-xs text-[#766E79]">
              Querying verified listings across Amazon India, Westside, Meesho, Max Fashion, and Savana.
            </p>
          </div>
        </Card>
      ) : error && products.length === 0 ? (
        <div className="p-8 rounded-2xl bg-[#FDF2F2] border border-[#F8B4B4] text-center space-y-3">
          <AlertTriangle className="w-8 h-8 text-[#842D40] mx-auto" />
          <h4 className="text-base font-semibold text-[#842D40]">Live Search Unavailable</h4>
          <p className="text-xs text-[#766E79] max-w-md mx-auto">{error}</p>
          <Button variant="burgundy" size="sm" onClick={() => executeSearch()} className="text-xs">
            Try Again
          </Button>
        </div>
      ) : !hasSearched ? (
        <Card className="border-[#E6E0D4] bg-white p-12 text-center">
          <div className="max-w-lg mx-auto space-y-4">
            <div className="w-12 h-12 rounded-2xl bg-[#FAF7F1] border border-[#E6E0D4] flex items-center justify-center mx-auto text-[#842D40]">
              <ShoppingBag className="w-6 h-6" />
            </div>
            <h3 className="font-serif text-xl font-medium text-[#211D22]">
              Discover Real Fashion Across 5 Indian Retailers
            </h3>
            <p className="text-xs sm:text-sm text-[#766E79] leading-relaxed">
              Enter a product keyword or natural-language budget query above — such as{" "}
              <em>"Oversized beige sweaters under ₹1,000"</em> — to search Amazon India, Westside, Meesho, Max Fashion, and Savana simultaneously.
            </p>
            <div className="flex flex-wrap justify-center gap-2 pt-2">
              {QUICK_SEARCHES.slice(0, 3).map((q) => (
                <Button
                  key={q}
                  variant="outline"
                  size="sm"
                  onClick={() => handleQuickSearch(q)}
                  className="text-xs border-[#E6E0D4] hover:border-[#842D40] hover:text-[#842D40]"
                >
                  {q}
                </Button>
              ))}
            </div>
          </div>
        </Card>
      ) : products.length === 0 ? (
        <EmptyState
          icon={ShoppingBag}
          title="No Matching Products Found"
          description="No verified listings from the selected retailers matched your keyword, colour, and budget filters. Try widening the budget or selecting all 5 retailers."
          actionLabel="Reset Filters"
          onAction={handleResetFilters}
        />
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#766E79]">
            <span>
              Showing <strong className="text-[#211D22]">{products.length}</strong> verified listings
              {searchMetadata?.is_live ? " across live Indian retailers" : " from demo catalog"}
            </span>
            <span>All prices parsed in Indian Rupees (INR)</span>
          </div>

          {/* Grid of Product Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
            {products.map((product) => (
              <Card
                key={product.id}
                onClick={() => setSelectedProduct(product)}
                className="group overflow-hidden border-[#E6E0D4] hover:shadow-lg transition-all cursor-pointer bg-white flex flex-col justify-between"
              >
                {/* Product Image with Retailer & Match Badges */}
                <div className="aspect-[3/4] relative overflow-hidden bg-[#FAF7F1]">
                  <ProductImage
                    src={product.image_url}
                    alt={product.title}
                    className="group-hover:scale-105 transition-transform duration-300"
                  />

                  {/* Retailer badge */}
                  <div className="absolute top-3 left-3">
                    {getRetailerBadge(product.retailer_id, product.retailer)}
                  </div>

                  {/* Wishlist button */}
                  <button
                    onClick={(e) => toggleWishlist(product.id, e)}
                    className="absolute top-3 right-3 w-8 h-8 rounded-full bg-white/90 backdrop-blur-sm border border-[#E6E0D4] flex items-center justify-center text-[#211D22] hover:text-[#842D40] transition-colors shadow-xs"
                    title="Add to Wishlist"
                  >
                    <Heart
                      className={`w-4 h-4 ${
                        wishlistIds.has(product.id) ? "fill-[#842D40] text-[#842D40]" : ""
                      }`}
                    />
                  </button>

                  {/* Match score chip */}
                  {product.match_score !== undefined && (
                    <div className="absolute bottom-3 right-3">
                      <Badge variant="rose" className="text-[10px] font-bold shadow-xs">
                        {product.match_score}% Match
                      </Badge>
                    </div>
                  )}
                </div>

                <CardContent className="p-4 space-y-3 flex-1 flex flex-col justify-between">
                  <div className="space-y-1.5">
                    <h4 className="font-serif font-medium text-base text-[#211D22] line-clamp-2 leading-snug">
                      {product.title}
                    </h4>

                    <div className="flex items-baseline justify-between pt-1 gap-2">
                      <div className="flex items-baseline gap-1.5 flex-wrap">
                        <span className="font-mono font-bold text-base text-[#842D40]">
                          {product.formatted_price}
                        </span>
                        {product.formatted_original_price && (
                          <span className="font-mono text-[11px] text-[#766E79] line-through">
                            {product.formatted_original_price}
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5 text-[11px] text-[#766E79] truncate">
                        {product.rating != null && (
                          <span className="inline-flex items-center gap-0.5 text-[#211D22] font-medium">
                            <Star className="w-3 h-3 fill-[#D4AF37] text-[#D4AF37]" />
                            {product.rating.toFixed(1)}
                          </span>
                        )}
                        {product.brand && <span className="truncate">{product.brand}</span>}
                      </div>
                    </div>

                    {/* Subtle source & attribute tags */}
                    <div className="flex flex-wrap items-center gap-1 pt-0.5">
                      <span
                        className={`text-[10px] px-2 py-0.5 rounded-full border ${
                          isDirectProductLink(product)
                            ? "bg-[#FFF8EB] border-[#F2D399] text-[#8A5300]"
                            : "bg-[#FAF7F1] border-[#E6E0D4] text-[#766E79]"
                        }`}
                      >
                        {getSubtleSourceLabel(product)}
                      </span>
                      {product.color && (
                        <span className="text-[10px] px-2 py-0.5 rounded-full bg-[#FAF7F1] border border-[#E6E0D4] text-[#766E79]">
                          {product.color}
                        </span>
                      )}
                      {product.availability && (
                        <span className="text-[10px] px-2 py-0.5 rounded-full bg-[#F4FAF6] border border-[#C7E6D0] text-[#2D5A27] truncate max-w-[150px]">
                          {product.availability}
                        </span>
                      )}
                    </div>

                    {/* Grounded match reason */}
                    {product.match_reason && (
                      <div className="p-2.5 rounded-lg bg-[#FAF7F1] border border-[#E6E0D4] text-xs text-[#766E79] leading-relaxed flex items-start gap-1.5">
                        <Sparkles className="w-3.5 h-3.5 text-[#842D40] shrink-0 mt-0.5" />
                        <span className="line-clamp-2 text-[11px]">{product.match_reason}</span>
                      </div>
                    )}
                  </div>

                  {/* Quick Card Actions */}
                  <div className="pt-2 border-t border-[#E6E0D4]/70 flex items-center justify-between gap-2">
                    <button
                      onClick={(e) => {
                        e.stopPropagation()
                        handleSaveToWardrobe(product)
                      }}
                      disabled={savingAction === product.id}
                      className="text-[11px] font-medium text-[#766E79] hover:text-[#842D40] flex items-center gap-1 transition-colors cursor-pointer"
                      title="Add directly to Wardrobe"
                    >
                      <ShoppingBag className="w-3.5 h-3.5" />
                      Save to Wardrobe
                    </button>

                    <a
                      href={product.product_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      onClick={(e) => e.stopPropagation()}
                      className="text-[11px] font-medium text-[#842D40] hover:underline flex items-center gap-1"
                    >
                      {isDirectProductLink(product)
                        ? `Buy on ${product.retailer}`
                        : `View ${product.retailer} Offer`}
                      <ExternalLink className="w-3 h-3" />
                    </a>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      )}

      {/* DETAIL PRODUCT MODAL */}
      <Modal
        isOpen={!!selectedProduct}
        onClose={() => setSelectedProduct(null)}
        title={selectedProduct?.title}
        description={
          selectedProduct
            ? `${selectedProduct.brand ? `${selectedProduct.brand} • ` : ""}Available via ${selectedProduct.retailer}`
            : ""
        }
      >
        {selectedProduct && (
          <div className="space-y-6">
            <div className="aspect-[4/3] rounded-xl overflow-hidden bg-[#FAF7F1] border border-[#E6E0D4]">
              <ProductImage
                src={selectedProduct.image_url}
                alt={selectedProduct.title}
                contain
              />
            </div>

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-4 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
              <div>
                <span className="text-xs text-[#766E79] uppercase font-semibold">Retail Price</span>
                <div className="flex items-baseline gap-2">
                  <span className="text-2xl font-serif font-bold text-[#842D40]">
                    {selectedProduct.formatted_price}
                  </span>
                  {selectedProduct.formatted_original_price && (
                    <span className="text-sm font-mono text-[#766E79] line-through">
                      {selectedProduct.formatted_original_price}
                    </span>
                  )}
                </div>
              </div>
              <div className="flex items-center gap-2 flex-wrap">
                {getRetailerBadge(selectedProduct.retailer_id, selectedProduct.retailer)}
                <Badge
                  variant={
                    selectedProduct.in_stock === true
                      ? "ready"
                      : selectedProduct.in_stock === false
                      ? "warning"
                      : "outline"
                  }
                >
                  {selectedProduct.availability ||
                    (selectedProduct.in_stock === true
                      ? "In Stock"
                      : selectedProduct.in_stock === false
                      ? "Out of Stock"
                      : "Check Retailer")}
                </Badge>
              </div>
            </div>

            {selectedProduct.match_reason && (
              <div className="p-4 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] space-y-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-[#842D40] uppercase tracking-wider">
                  <Sparkles className="w-4 h-4 text-[#842D40]" />
                  <span>Why This Piece Coordinates With Your Profile</span>
                </div>
                <p className="text-xs sm:text-sm text-[#211D22] leading-relaxed">
                  {selectedProduct.match_reason}
                </p>
                {selectedProduct.match_details?.silhouette_guidance && (
                  <p className="text-[11px] text-[#766E79] italic pt-1 border-t border-[#E6E0D4]/60">
                    {selectedProduct.match_details.silhouette_guidance}
                  </p>
                )}
              </div>
            )}

            {selectedProduct.description && (
              <div className="space-y-1">
                <span className="text-xs font-semibold text-[#766E79] uppercase tracking-wider">Product Notes</span>
                <p className="text-xs text-[#766E79] leading-relaxed">{selectedProduct.description}</p>
              </div>
            )}

            <div className="text-[11px] text-[#766E79] space-y-0.5 border-t border-[#E6E0D4] pt-3">
              <p>Last retrieved: {new Date(selectedProduct.retrieval_timestamp).toLocaleString()}</p>
              <p>
                Listing source: {getSubtleSourceLabel(selectedProduct)}
                {isDirectProductLink(selectedProduct) ? " (Direct product link)" : " (Merchant offer page)"}
              </p>
            </div>

            <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3 pt-3 border-t border-[#E6E0D4]">
              <div className="flex items-center gap-2 flex-wrap">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => handleSaveToWardrobe(selectedProduct)}
                  disabled={savingAction === selectedProduct.id}
                  className="text-xs border-[#E6E0D4]"
                >
                  <ShoppingBag className="w-3.5 h-3.5 mr-1.5" />
                  Save to Wardrobe
                </Button>
                {userOutfits.length > 0 && (
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => {
                      setOutfitModalProduct(selectedProduct)
                      setSelectedProduct(null)
                    }}
                    className="text-xs border-[#E6E0D4]"
                  >
                    <FolderPlus className="w-3.5 h-3.5 mr-1.5" />
                    Add to Outfit Look
                  </Button>
                )}
              </div>

              <a
                href={selectedProduct.product_url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-block"
              >
                <Button variant="burgundy" size="sm" className="w-full text-xs gap-1.5">
                  {isDirectProductLink(selectedProduct)
                    ? `View on ${selectedProduct.retailer}`
                    : `Open ${selectedProduct.retailer} Offer`}
                  <ExternalLink className="w-3.5 h-3.5" />
                </Button>
              </a>
            </div>
          </div>
        )}
      </Modal>

      {/* ADD TO OUTFIT MODAL */}
      <Modal
        isOpen={!!outfitModalProduct}
        onClose={() => setOutfitModalProduct(null)}
        title="Add to Outfit Look"
        description={`Select an active outfit look to attach "${outfitModalProduct?.title}"`}
      >
        {outfitModalProduct && (
          <div className="space-y-4">
            <p className="text-xs text-[#766E79]">
              Attaching this piece creates a verified outfit relationship in your Supabase profile.
            </p>
            <div className="space-y-2 max-h-60 overflow-y-auto">
              {userOutfits.map((look) => (
                <div
                  key={look.id}
                  onClick={() => handleSaveToOutfit(outfitModalProduct, look.id)}
                  className="p-3.5 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] hover:border-[#842D40] cursor-pointer flex items-center justify-between transition-colors group"
                >
                  <div>
                    <h5 className="font-serif font-medium text-sm text-[#211D22] group-hover:text-[#842D40]">
                      {look.title}
                    </h5>
                    <p className="text-[11px] text-[#766E79]">
                      {look.occasion} • {look.season} • {look.items.length} items
                    </p>
                  </div>
                  <Button size="sm" variant="outline" className="text-xs h-7 border-[#E6E0D4]">
                    Attach
                  </Button>
                </div>
              ))}
            </div>
          </div>
        )}
      </Modal>
    </div>
  )
}
