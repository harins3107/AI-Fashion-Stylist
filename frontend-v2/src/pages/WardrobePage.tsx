import React, { useState, useEffect } from "react"
import { Link, useNavigate } from "react-router-dom"
import {
  Shirt,
  Wand2,
  Plus,
  Search,
  Heart,
  X,
  Upload,
  Trash2,
  AlertCircle,
  Sparkles,
  CheckCircle2,
  RefreshCw,
  Eye,
} from "lucide-react"

import { Card, CardContent } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { EmptyState } from "../components/shared/EmptyState"
import { Modal } from "../components/ui/dialog"
import { AiModelStatus } from "../components/shared/AiModelStatus"
import { INITIAL_WARDROBE_ITEMS } from "../data/mockData"
import type { ClothingCategory, WardrobeItem } from "../types/wardrobe"
import { useAuth } from "../context/AuthContext"
import {
  getWardrobeItems,
  createWardrobeItem,
  toggleWardrobeFavorite,
  deleteWardrobeItem,
} from "../services/wardrobeService"
import { uploadPrivateMedia } from "../services/storageService"
import { analyzeGarmentImage, fileToDataUrl } from "../services/api"

const CATEGORIES: ClothingCategory[] = [
  "All",
  "Tops",
  "Bottoms",
  "Dresses",
  "Outerwear",
  "Shoes",
  "Bags",
  "Accessories",
]

const STORAGE_KEY = "ai_fashion_wardrobe_items"

export const WardrobePage: React.FC = () => {
  const navigate = useNavigate()
  const { user, session, isAuthenticated, isConfigured } = useAuth()

  const [items, setItems] = useState<WardrobeItem[]>(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEY)
      return stored ? JSON.parse(stored) : INITIAL_WARDROBE_ITEMS
    } catch {
      return INITIAL_WARDROBE_ITEMS
    }
  })

  const [isLoading, setIsLoading] = useState(false)
  const [selectedCategory, setSelectedCategory] = useState<ClothingCategory>("All")
  const [searchQuery, setSearchQuery] = useState("")
  const [onlyFavorites, setOnlyFavorites] = useState(false)
  const [selectedItem, setSelectedItem] = useState<WardrobeItem | null>(null)
  const [addItemModalOpen, setAddItemModalOpen] = useState(false)

  // New item form state
  const [newItemName, setNewItemName] = useState("")
  const [newItemCategory, setNewItemCategory] = useState<ClothingCategory>("Tops")
  const [newItemColor, setNewItemColor] = useState("")
  const [newItemBrand, setNewItemBrand] = useState("")
  const [newItemImage, setNewItemImage] = useState("")
  const [newItemFile, setNewItemFile] = useState<File | null>(null)
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<string | null>(null)

  // AI VLM Analysis states
  const [isAnalyzingImage, setIsAnalyzingImage] = useState(false)
  const [aiDetectionNotice, setAiDetectionNotice] = useState<string | null>(null)
  const [aiAnalysisError, setAiAnalysisError] = useState<string | null>(null)

  // Fetch from Supabase when user is authenticated
  const loadSupabaseWardrobe = async () => {
    if (!isAuthenticated || !user || !isConfigured) return
    setIsLoading(true)
    const { items: dbItems, error } = await getWardrobeItems(user.id)
    setIsLoading(false)
    if (!error && dbItems.length > 0) {
      setItems(dbItems)
    }
  }

  useEffect(() => {
    loadSupabaseWardrobe()
  }, [isAuthenticated, user, isConfigured])

  useEffect(() => {
    if (!isAuthenticated) {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(items))
      } catch (e) {
        console.warn("Storage quota exceeded", e)
      }
    }
  }, [items, isAuthenticated])

  const toggleFavorite = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation()
    const target = items.find((it) => it.id === id)
    if (!target) return

    const nextState = !target.isFavorite
    setItems((prev) =>
      prev.map((item) =>
        item.id === id ? { ...item, isFavorite: nextState } : item
      )
    )

    if (isAuthenticated && user && isConfigured) {
      await toggleWardrobeFavorite(id, nextState)
    }
  }

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    // Validate size (10MB limit)
    if (file.size > 10 * 1024 * 1024) {
      setSubmitError("File exceeds 10MB limit. Please select a smaller photo.")
      return
    }

    setNewItemFile(file)
    setSubmitError(null)
    setAiAnalysisError(null)
    setAiDetectionNotice(null)

    const preview = URL.createObjectURL(file)
    setImagePreviewUrl(preview)

    // Trigger AI Vision analysis if authenticated
    if (session?.access_token) {
      await runAiGarmentAnalysis(file)
    }
  }

  const runAiGarmentAnalysis = async (file: File) => {
    if (!session?.access_token) {
      setAiAnalysisError("Sign in to run local AI image understanding.")
      return
    }

    setIsAnalyzingImage(true)
    setAiAnalysisError(null)
    setAiDetectionNotice(null)

    try {
      const dataUrl = await fileToDataUrl(file)
      const res = await analyzeGarmentImage(dataUrl, file.name, session.access_token)

      if (res.ok && res.garment) {
        const g = res.garment
        if (g.name) setNewItemName(g.name)
        if (g.category && CATEGORIES.includes(g.category as ClothingCategory)) {
          setNewItemCategory(g.category as ClothingCategory)
        }
        if (g.primary_color) {
          const colorText = g.secondary_color ? `${g.primary_color} / ${g.secondary_color}` : g.primary_color
          setNewItemColor(colorText)
        }

        setAiDetectionNotice(
          `AI Identified: "${g.name}" (${g.category}) • ${g.style} style in ${g.primary_color}. You can edit all details before saving.`
        )
      } else {
        setAiAnalysisError(res.error || "Could not analyze garment image with local VLM.")
      }
    } catch (err: any) {
      setAiAnalysisError(`VLM connection failed: ${err.message || err}`)
    } finally {
      setIsAnalyzingImage(false)
    }
  }

  const handleAddItem = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newItemName.trim() || isSubmitting) return

    setIsSubmitting(true)
    setSubmitError(null)

    try {
      if (isAuthenticated && user && isConfigured) {
        let mediaAssetId: string | null = null

        // If file provided, upload to Supabase private storage
        if (newItemFile) {
          const { asset, error: uploadErr } = await uploadPrivateMedia(user.id, {
            bucket: "wardrobe-images",
            category: "wardrobe",
            file: newItemFile,
            fileName: newItemName,
          })
          if (uploadErr) throw uploadErr
          mediaAssetId = asset?.id || null
        }

        const { error: createErr } = await createWardrobeItem(user.id, {
          name: newItemName.trim(),
          category: newItemCategory,
          brand: newItemBrand.trim() || undefined,
          colors: [newItemColor.trim() || "Neutral"],
          mediaAssetId,
          seasons: ["All-Season"],
          occasions: ["Casual"],
          isFavorite: false,
        })

        if (createErr) throw createErr

        await loadSupabaseWardrobe()
      } else {
        // Fallback local addition
        const newItem: WardrobeItem = {
          id: `w-${Date.now()}`,
          name: newItemName.trim(),
          category: newItemCategory,
          color: newItemColor.trim() || "Neutral",
          brand: newItemBrand.trim() || "Bespoke",
          image:
            imagePreviewUrl ||
            newItemImage.trim() ||
            "https://images.unsplash.com/photo-1515886657613-9f3515b0c78f?w=600&auto=format&fit=crop&q=80",
          season: ["All-Season"],
          occasions: ["Casual"],
          isFavorite: false,
          dateAdded: new Date().toISOString().split("T")[0],
          tags: ["Custom Item"],
        }
        setItems((prev) => [newItem, ...prev])
      }

      // Reset modal state
      setNewItemName("")
      setNewItemCategory("Tops")
      setNewItemColor("")
      setNewItemBrand("")
      setNewItemImage("")
      setNewItemFile(null)
      setImagePreviewUrl(null)
      setAiDetectionNotice(null)
      setAiAnalysisError(null)
      setAddItemModalOpen(false)
    } catch (err: any) {
      setSubmitError(err.message || "Failed to catalog wardrobe piece.")
    } finally {
      setIsSubmitting(false)
    }
  }

  const handleDeleteItem = async (itemId: string) => {
    if (isAuthenticated && user && isConfigured) {
      const { error } = await deleteWardrobeItem(itemId)
      if (error) {
        console.error("Could not delete from Supabase:", error)
      }
    }
    setItems((prev) => prev.filter((it) => it.id !== itemId))
    setSelectedItem(null)
  }

  const filteredItems = items.filter((item) => {
    const matchesCategory =
      selectedCategory === "All" || item.category === selectedCategory
    const matchesSearch =
      item.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      item.color.toLowerCase().includes(searchQuery.toLowerCase()) ||
      (item.brand && item.brand.toLowerCase().includes(searchQuery.toLowerCase()))
    const matchesFav = !onlyFavorites || item.isFavorite
    return matchesCategory && matchesSearch && matchesFav
  })

  return (
    <div className="space-y-8 animate-in fade-in duration-300">
      <SectionHeading
        eyebrow="Curated Capsule & Archive"
        title="Digital <i>Wardrobe</i>"
        subtitle="Catalog, categorize, and organize your apparel collection. Every piece connects with your personal silhouette rules."
        italicAccents
        action={
          <div className="flex items-center gap-3">
            <AiModelStatus compact />
            <Link to="/match-outfit">
              <Button variant="outline" size="sm">
                <Wand2 className="w-4 h-4 mr-1.5 text-[#842D40]" />
                Match My Outfit
              </Button>
            </Link>
            <Button variant="burgundy" onClick={() => setAddItemModalOpen(true)}>
              <Plus className="w-4 h-4 mr-1.5" />
              Add Garment
            </Button>
          </div>
        }
      />

      {/* Filter and Search Bar */}
      <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-4 p-4 rounded-2xl bg-white border border-[#E6E0D4] shadow-sm">
        {/* Search input */}
        <div className="relative flex-1 min-w-[240px]">
          <Search className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
          <input
            type="text"
            placeholder="Search by garment, color, or brand..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full pl-10 pr-4 py-2 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] placeholder-[#766E79] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
          />
          {searchQuery && (
            <button
              onClick={() => setSearchQuery("")}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-[#766E79] hover:text-[#211D22]"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>

        {/* Favorite filter toggle */}
        <div className="flex items-center gap-2">
          <Button
            variant={onlyFavorites ? "burgundy" : "outline"}
            size="sm"
            onClick={() => setOnlyFavorites(!onlyFavorites)}
            className="h-10"
          >
            <Heart className={`w-4 h-4 mr-1.5 ${onlyFavorites ? "fill-white" : ""}`} />
            Favorites Only
          </Button>
        </div>
      </div>

      {/* Category Pills */}
      <div className="flex items-center gap-2 overflow-x-auto pb-2 scrollbar-none">
        {CATEGORIES.map((cat) => (
          <button
            key={cat}
            onClick={() => setSelectedCategory(cat)}
            className={`px-4 py-2 rounded-xl text-xs font-medium transition-all shrink-0 cursor-pointer ${
              selectedCategory === cat
                ? "bg-[#842D40] text-white shadow-sm"
                : "bg-white border border-[#E6E0D4] text-[#766E79] hover:text-[#211D22] hover:bg-[#FAF7F1]"
            }`}
          >
            {cat}
          </button>
        ))}
      </div>

      {/* Grid of Wardrobe Items */}
      {isLoading ? (
        <div className="flex flex-col items-center justify-center p-12 text-stone-400 gap-3">
          <RefreshCw className="w-6 h-6 animate-spin text-[#842D40]" />
          <span className="text-sm">Synchronizing your digital wardrobe...</span>
        </div>
      ) : filteredItems.length === 0 ? (
        <EmptyState
          icon={Shirt}
          title="No pieces found"
          description="Try selecting another category, adjusting your search query, or adding a new garment to your capsule."
          actionLabel="Catalog New Garment"
          onAction={() => setAddItemModalOpen(true)}
        />
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-4">
          {filteredItems.map((item) => (
            <Card
              key={item.id}
              onClick={() => setSelectedItem(item)}
              className="group overflow-hidden rounded-2xl border-[#E6E0D4] hover:border-[#842D40] transition-all duration-300 hover:shadow-md cursor-pointer bg-white"
            >
              <div className="aspect-[3/4] overflow-hidden bg-[#FAF7F1] relative">
                {item.image ? (
                  <img
                    src={item.image}
                    alt={item.name}
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-500"
                  />
                ) : (
                  <div className="w-full h-full flex items-center justify-center text-stone-400 bg-stone-100">
                    <Shirt className="w-8 h-8 opacity-40" />
                  </div>
                )}
                <button
                  onClick={(e) => toggleFavorite(item.id, e)}
                  className="absolute top-2.5 right-2.5 w-8 h-8 rounded-full bg-white/90 backdrop-blur-xs flex items-center justify-center text-[#211D22] hover:text-[#842D40] transition-colors shadow-sm"
                >
                  <Heart
                    className={`w-4 h-4 ${
                      item.isFavorite ? "fill-[#842D40] text-[#842D40]" : ""
                    }`}
                  />
                </button>
                <div className="absolute bottom-2.5 left-2.5">
                  <Badge variant="lavender" className="text-[10px] bg-white/90 backdrop-blur-xs">
                    {item.category}
                  </Badge>
                </div>
              </div>

              <CardContent className="p-3.5 space-y-1">
                <div className="flex items-baseline justify-between gap-1">
                  <h3 className="font-serif text-sm font-semibold text-[#211D22] truncate group-hover:text-[#842D40] transition-colors">
                    {item.name}
                  </h3>
                </div>
                <div className="flex items-center justify-between text-xs text-[#766E79]">
                  <span>{item.brand || "Bespoke"}</span>
                  <span className="font-medium text-[#211D22]">{item.color}</span>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}

      {/* DETAIL MODAL */}
      <Modal
        isOpen={!!selectedItem}
        onClose={() => setSelectedItem(null)}
        title={selectedItem?.name || "Garment Details"}
        description={selectedItem?.brand || "Wardrobe Capsule Piece"}
      >
        {selectedItem && (
          <div className="space-y-5">
            <div className="aspect-square rounded-2xl overflow-hidden bg-[#FAF7F1] border border-[#E6E0D4] max-h-72 flex items-center justify-center">
              {selectedItem.image ? (
                <img
                  src={selectedItem.image}
                  alt={selectedItem.name}
                  className="w-full h-full object-contain mx-auto"
                />
              ) : (
                <Shirt className="w-16 h-16 text-stone-300" />
              )}
            </div>

            <div className="grid grid-cols-2 gap-4 text-sm">
              <div className="p-3 rounded-xl bg-[#FAF7F1]">
                <span className="text-xs text-[#766E79] font-medium uppercase">Colorway</span>
                <p className="font-medium text-[#211D22] mt-0.5">{selectedItem.color}</p>
              </div>
              <div className="p-3 rounded-xl bg-[#FAF7F1]">
                <span className="text-xs text-[#766E79] font-medium uppercase">Category</span>
                <p className="font-medium text-[#211D22] mt-0.5">{selectedItem.category}</p>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-4 border-t border-[#E6E0D4]">
              <div className="flex items-center gap-2">
                <Button
                  variant="burgundy"
                  size="sm"
                  onClick={() => {
                    const chosen = selectedItem
                    setSelectedItem(null)
                    navigate("/match-outfit", { state: { preselectedWardrobeItem: chosen } })
                  }}
                >
                  <Wand2 className="w-3.5 h-3.5 mr-1.5" />
                  Match This Piece
                </Button>
                <Button
                  variant={selectedItem.isFavorite ? "lavender" : "outline"}
                  size="sm"
                  onClick={(e) => toggleFavorite(selectedItem.id, e)}
                >
                  <Heart className={`w-4 h-4 mr-1.5 ${selectedItem.isFavorite ? "fill-current" : ""}`} />
                  {selectedItem.isFavorite ? "In Favorites" : "Add to Favorites"}
                </Button>
              </div>
              <Button
                variant="ghost"
                size="sm"
                className="text-red-600 hover:text-red-700 hover:bg-red-50 cursor-pointer"
                onClick={() => handleDeleteItem(selectedItem.id)}
              >
                <Trash2 className="w-3.5 h-3.5 mr-1" />
                Remove Item
              </Button>
            </div>
          </div>
        )}
      </Modal>

      {/* ADD ITEM MODAL WITH AI VISION INSPECTION */}
      <Modal
        isOpen={addItemModalOpen}
        onClose={() => setAddItemModalOpen(false)}
        title="Add New Garment"
        description="Catalog a piece into your digital wardrobe. Upload an image for automatic VLM attribute detection."
      >
        <form onSubmit={handleAddItem} className="space-y-4">
          {/* PHOTO UPLOAD & PREVIEW */}
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-1.5">
              Garment Photo
            </label>
            <div className="flex items-center gap-3">
              <label className="flex-1 border-2 border-dashed border-[#E6E0D4] hover:border-[#842D40] rounded-xl p-3.5 flex items-center justify-center gap-2 text-xs text-[#766E79] hover:text-[#211D22] cursor-pointer transition-colors bg-[#FAF7F1]">
                <Upload className="w-4 h-4 text-[#842D40]" />
                <span className="truncate">
                  {newItemFile ? newItemFile.name : "Select garment image (JPG, PNG, WEBP)..."}
                </span>
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  onChange={handleFileChange}
                  className="hidden"
                />
              </label>

              {imagePreviewUrl && (
                <div className="w-12 h-12 rounded-lg overflow-hidden border border-[#E6E0D4] shrink-0 bg-white">
                  <img src={imagePreviewUrl} alt="Preview" className="w-full h-full object-cover" />
                </div>
              )}
            </div>
          </div>

          {/* AI VISION STATUS & BUTTON */}
          {newItemFile && (
            <div className="p-3 rounded-xl border border-stone-200 bg-stone-50 dark:border-stone-800 dark:bg-stone-900/40 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-stone-700 dark:text-stone-300 flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-[#842D40]" />
                  Local AI VLM Inspection
                </span>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => runAiGarmentAnalysis(newItemFile)}
                  disabled={isAnalyzingImage}
                  className="h-7 text-xs"
                >
                  {isAnalyzingImage ? (
                    <span className="flex items-center gap-1">
                      <RefreshCw className="w-3 h-3 animate-spin" />
                      Analyzing...
                    </span>
                  ) : (
                    <span className="flex items-center gap-1">
                      <Eye className="w-3 h-3 text-[#842D40]" />
                      Re-scan Image
                    </span>
                  )}
                </Button>
              </div>

              {isAnalyzingImage && (
                <div className="text-xs text-stone-500 animate-pulse flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-[#842D40]" />
                  Qwen 3.5 is analyzing garment type, silhouette, pattern, and color...
                </div>
              )}

              {aiDetectionNotice && (
                <div className="p-2.5 rounded-lg bg-emerald-50 dark:bg-emerald-950/20 border border-emerald-200 dark:border-emerald-900/40 text-emerald-800 dark:text-emerald-300 text-xs flex items-start gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
                  <div>
                    <div className="font-medium">Detected Automatically</div>
                    <div className="text-emerald-700 dark:text-emerald-400 mt-0.5">{aiDetectionNotice}</div>
                  </div>
                </div>
              )}

              {aiAnalysisError && (
                <div className="p-2.5 rounded-lg bg-rose-50 dark:bg-rose-950/20 border border-rose-200 dark:border-rose-900/40 text-rose-700 dark:text-rose-300 text-xs flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 text-rose-500 shrink-0" />
                  <span>{aiAnalysisError}</span>
                </div>
              )}
            </div>
          )}

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-1.5">
              Garment Name *
            </label>
            <input
              type="text"
              required
              placeholder="e.g. Silk Ivory Blouse"
              value={newItemName}
              onChange={(e) => setNewItemName(e.target.value)}
              className="w-full px-3.5 py-2 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
            />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-1.5">
                Category
              </label>
              <select
                value={newItemCategory}
                onChange={(e) => setNewItemCategory(e.target.value as ClothingCategory)}
                className="w-full px-3 py-2 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
              >
                {CATEGORIES.filter((c) => c !== "All").map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-1.5">
                Color
              </label>
              <input
                type="text"
                placeholder="e.g. Camel / Ivory"
                value={newItemColor}
                onChange={(e) => setNewItemColor(e.target.value)}
                className="w-full px-3.5 py-2 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-1.5">
              Brand / Label
            </label>
            <input
              type="text"
              placeholder="e.g. The Row, Zara, Vintage..."
              value={newItemBrand}
              onChange={(e) => setNewItemBrand(e.target.value)}
              className="w-full px-3.5 py-2 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
            />
          </div>

          {submitError && (
            <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-red-600 text-xs flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{submitError}</span>
            </div>
          )}

          <div className="flex justify-end gap-3 pt-3 border-t border-[#E6E0D4]">
            <Button type="button" variant="ghost" onClick={() => setAddItemModalOpen(false)}>
              Cancel
            </Button>
            <Button type="submit" variant="burgundy" disabled={isSubmitting || isAnalyzingImage}>
              {isSubmitting ? (
                <span className="flex items-center gap-1.5">
                  <span className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                  Saving...
                </span>
              ) : (
                "Save Garment"
              )}
            </Button>
          </div>
        </form>
      </Modal>
    </div>
  )
}
