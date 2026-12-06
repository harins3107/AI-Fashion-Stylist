import React, { useState, useEffect } from "react"
import {
  ShoppingBag,
  Search,
  Heart,
  Sparkles,
  ExternalLink,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  FolderPlus,
  X,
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
import type { ShoppingProductItem, ShoppingProviderStatus, ShoppingFilterState } from "../types/shopping"
import type { OutfitLook } from "../types/stylist"

const CATEGORIES = [
  { id: "all", label: "All Items" },
  { id: "tops", label: "Tops & Kurtis" },
  { id: "bottoms", label: "Bottoms & Pants" },
  { id: "dresses", label: "Dresses & Gowns" },
  { id: "footwear", label: "Footwear" },
  { id: "bags", label: "Bags & Totes" },
  { id: "jewellery", label: "Jewellery" },
  { id: "accessories", label: "Accessories" },
]

const RETAILERS = [
  { id: "all", name: "All Retailers", badgeColor: "bg-[#211D22] text-white" },
  { id: "amazon_in", name: "Amazon India", badgeColor: "bg-[#FF9900]/15 text-[#995C00] border-[#FF9900]/30" },
  { id: "myntra", name: "Myntra", badgeColor: "bg-[#FF3F6C]/15 text-[#D11242] border-[#FF3F6C]/30" },
  { id: "meesho", name: "Meesho", badgeColor: "bg-[#8B3DFF]/15 text-[#631DBB] border-[#8B3DFF]/30" },
  { id: "savana", name: "Savana", badgeColor: "bg-[#00B4D8]/15 text-[#0077B6] border-[#00B4D8]/30" },
  { id: "zudio", name: "Zudio", badgeColor: "bg-[#211D22]/10 text-[#211D22] border-[#211D22]/20" },
  { id: "reliance_trends", name: "Reliance Trends", badgeColor: "bg-[#E63946]/15 text-[#B71C1C] border-[#E63946]/30" },
]

const BUDGET_PRESETS = [
  { label: "All Budgets", min: undefined, max: undefined },
  { label: "Under ₹500", min: 0, max: 500 },
  { label: "₹500 – ₹1,000", min: 500, max: 1000 },
  { label: "₹1,000 – ₹2,500", min: 1000, max: 2500 },
  { label: "Above ₹2,500", min: 2500, max: undefined },
]

const COLOR_FILTERS = [
  { id: "all", label: "All Colors", hex: null },
  { id: "rust", label: "Rust & Terracotta", hex: "#C85A17" },
  { id: "olive", label: "Olive & Sage", hex: "#588157" },
  { id: "burgundy", label: "Burgundy & Wine", hex: "#842D40" },
  { id: "gold", label: "Gold & Mustard", hex: "#D4AF37" },
  { id: "navy", label: "Navy & Blue", hex: "#1B2A4A" },
  { id: "neutral", label: "Ivory & Beige", hex: "#D8C7B5" },
]

export const ShoppingPage: React.FC = () => {
  const { user, session, isAuthenticated } = useAuth()

  // Data state
  const [products, setProducts] = useState<ShoppingProductItem[]>([])
  const [providerStatus, setProviderStatus] = useState<ShoppingProviderStatus | null>(null)
  const [userProfileCtx, setUserProfileCtx] = useState<UserShoppingProfileContext | null>(null)
  const [userOutfits, setUserOutfits] = useState<OutfitLook[]>([])

  // Loading & Error states
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [actionSuccess, setActionSuccess] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)

  // Filters state
  const [filters, setFilters] = useState<ShoppingFilterState>({
    query: "",
    category: "all",
    retailer_id: "all",
    color: "all",
    min_price: undefined,
    max_price: undefined,
  })
  const [budgetIndex, setBudgetIndex] = useState(0)

  // Modals & Action states
  const [selectedProduct, setSelectedProduct] = useState<ShoppingProductItem | null>(null)
  const [outfitModalProduct, setOutfitModalProduct] = useState<ShoppingProductItem | null>(null)
  const [savingAction, setSavingAction] = useState<string | null>(null)

  // Wishlist local toggle
  const [wishlistIds, setWishlistIds] = useState<Set<string>>(new Set())

  // 1. Initial Load: Load config, user profile, and execute initial search
  useEffect(() => {
    let isMounted = true

    async function initShopping() {
      setLoading(true)
      setError(null)

      try {
        // Load provider configuration
        const { config } = await getShoppingConfig()
        if (isMounted && config) setProviderStatus(config)

        // If authenticated, fetch profile context and existing outfits from Supabase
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

        // Search initial products
        const { products: items, error: searchErr } = await searchShoppingProducts(
          filters,
          profileContext,
          session?.access_token
        )

        if (searchErr) {
          if (isMounted) setError(searchErr.message)
        } else if (isMounted) {
          setProducts(items)
        }
      } catch (err: any) {
        if (isMounted) setError(err.message || "Failed to initialize Shopping Studio.")
      } finally {
        if (isMounted) setLoading(false)
      }
    }

    initShopping()
    return () => {
      isMounted = false
    }
  }, [isAuthenticated, user?.id])

  // 2. Search trigger when filters change
  const executeSearch = async (newFilters = filters) => {
    setLoading(true)
    setError(null)
    try {
      const { products: items, provider, error: searchErr } = await searchShoppingProducts(
        newFilters,
        userProfileCtx,
        session?.access_token
      )
      if (searchErr) {
        setError(searchErr.message)
      } else {
        setProducts(items)
        if (provider) setProviderStatus(provider)
      }
    } catch (err: any) {
      setError(err.message || "Shopping search failed.")
    } finally {
      setLoading(false)
    }
  }

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    executeSearch()
  }

  const handleCategoryChange = (catId: string) => {
    const updated = { ...filters, category: catId }
    setFilters(updated)
    executeSearch(updated)
  }

  const handleRetailerChange = (retId: string) => {
    const updated = { ...filters, retailer_id: retId }
    setFilters(updated)
    executeSearch(updated)
  }

  const handleBudgetChange = (idx: number) => {
    setBudgetIndex(idx)
    const preset = BUDGET_PRESETS[idx]
    const updated = { ...filters, min_price: preset.min, max_price: preset.max }
    setFilters(updated)
    executeSearch(updated)
  }

  const handleColorChange = (colorId: string) => {
    const updated = { ...filters, color: colorId }
    setFilters(updated)
    executeSearch(updated)
  }

  const handleResetFilters = () => {
    const reset: ShoppingFilterState = {
      query: "",
      category: "all",
      retailer_id: "all",
      color: "all",
      min_price: undefined,
      max_price: undefined,
    }
    setBudgetIndex(0)
    setFilters(reset)
    executeSearch(reset)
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
    const found = RETAILERS.find((r) => r.id === retailerId)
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

  return (
    <div className="space-y-8 animate-in fade-in duration-300">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-[#E6E0D4] pb-6">
        <SectionHeading
          eyebrow="Profile-Harmonized Retail Atelier"
          title="Indian Fashion <i>Shopping Studio</i>"
          subtitle="Curated apparel and accessories from India's leading retailers, ranked using your verified colorimetry, seasonal palette, and wardrobe preferences."
          italicAccents
        />
        <div className="flex items-center gap-2">
          <Badge variant="rose" className="gap-1.5 py-1 px-3">
            <Sparkles className="w-3.5 h-3.5 text-[#842D40]" />
            Color-Matched
          </Badge>
          <Badge variant="sage" className="gap-1.5 py-1 px-3">
            <CheckCircle2 className="w-3.5 h-3.5 text-[#588157]" />
            Authentic Feeds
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
          <div className="flex items-center gap-2">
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
                Ranked using general styling harmony. Run a skin tone analysis or sign in to prioritize your exact phototype and color harmony.
              </>
            )}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="text-[11px] text-[#766E79]">
            Source: <strong className="text-[#211D22]">{providerStatus?.active_provider_name || "Verified Catalog"}</strong>
          </span>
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
        </div>
      </div>

      {/* SEARCH BAR & CONTROLS */}
      <div className="space-y-4 p-5 rounded-2xl bg-white border border-[#E6E0D4] shadow-xs">
        {/* Search input */}
        <form onSubmit={handleSearchSubmit} className="flex gap-2">
          <div className="relative flex-1">
            <Search className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
            <input
              type="text"
              placeholder="Search garments, ethnic kurtas, wide-leg trousers, shoes, or accessories..."
              value={filters.query}
              onChange={(e) => setFilters({ ...filters, query: e.target.value })}
              className="w-full pl-10 pr-4 py-2.5 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] placeholder-[#766E79] focus:outline-none focus:ring-2 focus:ring-[#842D40] transition-all"
            />
          </div>
          <Button type="submit" variant="burgundy" disabled={loading} className="px-5 shrink-0 text-xs">
            {loading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : "Search"}
          </Button>
        </form>

        {/* Quick Fashion Suggestions */}
        <div className="flex flex-wrap items-center gap-1.5 text-xs text-[#766E79]">
          <span className="text-[11px] font-medium mr-1 text-[#211D22]">Trending in India:</span>
          {["Rust Kurti", "Tailored Wide-Leg Trousers", "Block Heel Mules", "Kundan Earrings", "Structured Handbag"].map((term) => (
            <button
              key={term}
              type="button"
              onClick={() => {
                const updated = { ...filters, query: term }
                setFilters(updated)
                executeSearch(updated)
              }}
              className="px-2.5 py-1 rounded-md bg-[#FAF7F1] hover:bg-[#FAF0E6] text-[#766E79] hover:text-[#842D40] text-[11px] border border-[#E6E0D4] transition-colors"
            >
              {term}
            </button>
          ))}
        </div>

        {/* RETAILER FILTERS */}
        <div className="pt-2 border-t border-[#E6E0D4]/70 space-y-2">
          <div className="flex items-center justify-between text-xs text-[#766E79]">
            <span className="font-semibold text-[#211D22] uppercase tracking-wider text-[11px]">Retailer Channels</span>
            <span className="text-[11px]">Direct purchase links with verified INR pricing</span>
          </div>
          <div className="flex items-center gap-2 overflow-x-auto pb-1 scrollbar-none">
            {RETAILERS.map((ret) => (
              <button
                key={ret.id}
                onClick={() => handleRetailerChange(ret.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-all shrink-0 cursor-pointer border ${
                  filters.retailer_id === ret.id
                    ? "bg-[#842D40] text-white border-[#842D40] shadow-2xs"
                    : "bg-white border-[#E6E0D4] text-[#766E79] hover:text-[#211D22] hover:bg-[#FAF7F1]"
                }`}
              >
                {ret.name}
              </button>
            ))}
          </div>
        </div>

        {/* CATEGORY & BUDGET & COLOR FILTERS */}
        <div className="pt-2 border-t border-[#E6E0D4]/70 grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Category Dropdown/Pills */}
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

          {/* Budget Preset Filter */}
          <div className="space-y-1.5">
            <label className="text-[11px] font-semibold text-[#766E79] uppercase tracking-wider">Budget Range</label>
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

          {/* Color Palette Filter */}
          <div className="space-y-1.5">
            <label className="text-[11px] font-semibold text-[#766E79] uppercase tracking-wider">Palette Hue</label>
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

        {/* Clear filters action */}
        {(filters.query || filters.category !== "all" || filters.retailer_id !== "all" || filters.color !== "all" || budgetIndex !== 0) && (
          <div className="pt-2 flex justify-end">
            <Button variant="ghost" size="sm" onClick={handleResetFilters} className="text-xs text-[#842D40] h-7 px-2">
              Reset all filters
            </Button>
          </div>
        )}
      </div>

      {/* PRODUCTS DISPLAY SECTION */}
      {loading ? (
        <Card className="border-[#E6E0D4] bg-white p-16 text-center">
          <div className="flex flex-col items-center justify-center space-y-3">
            <RefreshCw className="w-8 h-8 text-[#842D40] animate-spin" />
            <p className="text-sm font-medium text-[#211D22]">Searching and ranking fashion items...</p>
            <p className="text-xs text-[#766E79]">Calculating color harmony and checking Indian retailer feeds.</p>
          </div>
        </Card>
      ) : error ? (
        <div className="p-8 rounded-2xl bg-[#FDF2F2] border border-[#F8B4B4] text-center space-y-3">
          <AlertTriangle className="w-8 h-8 text-[#842D40] mx-auto" />
          <h4 className="text-base font-semibold text-[#842D40]">Search Request Error</h4>
          <p className="text-xs text-[#766E79] max-w-md mx-auto">{error}</p>
          <Button variant="burgundy" size="sm" onClick={() => executeSearch()} className="text-xs">
            Try Again
          </Button>
        </div>
      ) : products.length === 0 ? (
        <EmptyState
          icon={ShoppingBag}
          title="No Products Match Your Current Criteria"
          description="Try broadening your search keywords, switching retailer filters, or resetting the budget filter."
          actionLabel="Reset Filters"
          onAction={handleResetFilters}
        />
      ) : (
        <div className="space-y-4">
          <div className="flex items-center justify-between text-xs text-[#766E79]">
            <span>
              Showing <strong className="text-[#211D22]">{products.length}</strong> verified items ranked for your style profile
            </span>
            <span>All prices in Indian Rupees (INR)</span>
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
                  <img
                    src={product.image_url}
                    alt={product.title}
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                    loading="lazy"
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
                        {product.match_score}% Harmony
                      </Badge>
                    </div>
                  )}
                </div>

                <CardContent className="p-4 space-y-3 flex-1 flex flex-col justify-between">
                  <div className="space-y-1.5">
                    <div className="flex items-start justify-between gap-2">
                      <h4 className="font-serif font-medium text-base text-[#211D22] line-clamp-2 leading-snug">
                        {product.title}
                      </h4>
                    </div>

                    <div className="flex items-baseline justify-between pt-1">
                      <span className="font-mono font-bold text-base text-[#842D40]">
                        {product.formatted_price}
                      </span>
                      <span className="text-[11px] text-[#766E79]">
                        {product.brand}
                      </span>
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
                      className="text-[11px] font-medium text-[#766E79] hover:text-[#842D40] flex items-center gap-1 transition-colors"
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
                      Buy on {product.retailer}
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
        description={`${selectedProduct?.brand} • Available on ${selectedProduct?.retailer}`}
      >
        {selectedProduct && (
          <div className="space-y-6">
            <div className="aspect-[4/3] rounded-xl overflow-hidden bg-[#FAF7F1] border border-[#E6E0D4]">
              <img
                src={selectedProduct.image_url}
                alt={selectedProduct.title}
                className="w-full h-full object-contain mx-auto"
              />
            </div>

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 p-4 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
              <div>
                <span className="text-xs text-[#766E79] uppercase font-semibold">Retail Price</span>
                <div className="text-2xl font-serif font-bold text-[#842D40]">
                  {selectedProduct.formatted_price}
                </div>
              </div>
              <div className="flex items-center gap-2">
                {getRetailerBadge(selectedProduct.retailer_id, selectedProduct.retailer)}
                <Badge variant={selectedProduct.in_stock ? "ready" : "warning"}>
                  {selectedProduct.in_stock ? "In Stock" : "Check Retailer"}
                </Badge>
              </div>
            </div>

            {/* In-depth match explanation */}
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

            {/* Product description & metadata */}
            {selectedProduct.description && (
              <div className="space-y-1">
                <span className="text-xs font-semibold text-[#766E79] uppercase tracking-wider">Product Notes</span>
                <p className="text-xs text-[#766E79] leading-relaxed">{selectedProduct.description}</p>
              </div>
            )}

            <div className="text-[11px] text-[#766E79] space-y-0.5 border-t border-[#E6E0D4] pt-3">
              <p>Retrieved from official merchant feed: {new Date(selectedProduct.retrieval_timestamp).toLocaleString()}</p>
              <p>Source Provider: {selectedProduct.source_provider}</p>
            </div>

            {/* Modal Actions */}
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3 pt-3 border-t border-[#E6E0D4]">
              <div className="flex items-center gap-2">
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
                  View on {selectedProduct.retailer}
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
