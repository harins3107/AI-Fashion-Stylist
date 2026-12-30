import React, { useState, useEffect } from "react"
import { useNavigate } from "react-router-dom"
import {
  Palette,
  Bookmark,
  Trash2,
  Check,
  X,
  AlertCircle,
  Shirt,
} from "lucide-react"

import { Card, CardContent, CardHeader, CardTitle } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { EmptyState } from "../components/shared/EmptyState"
import { Modal } from "../components/ui/dialog"
import { filterOutLegacyDemoLooks, filterOutLegacyDemoWardrobe } from "../data/mockData"
import type { ClothingCategory, WardrobeItem } from "../types/wardrobe"
import type { OutfitLook } from "../types/stylist"
import { useAuth } from "../context/AuthContext"
import { getWardrobeItems } from "../services/wardrobeService"
import { getOutfits, createOutfit, deleteOutfit } from "../services/outfitService"

const STORAGE_KEY = "ai_fashion_saved_looks"

export const OutfitStudioPage: React.FC = () => {
  const navigate = useNavigate()
  const { user, isAuthenticated, isConfigured } = useAuth()

  const [wardrobe, setWardrobe] = useState<WardrobeItem[]>(() => {
    try {
      const stored = localStorage.getItem("ai_fashion_wardrobe_items")
      return stored ? filterOutLegacyDemoWardrobe(JSON.parse(stored)) : []
    } catch {
      return []
    }
  })

  const [savedLooks, setSavedLooks] = useState<OutfitLook[]>(() => {
    try {
      const stored = localStorage.getItem(STORAGE_KEY)
      return stored ? filterOutLegacyDemoLooks(JSON.parse(stored)) : []
    } catch {
      return []
    }
  })

  // Selected items on canvas
  const [selectedItems, setSelectedItems] = useState<WardrobeItem[]>([])

  const [activeCategory, setActiveCategory] = useState<ClothingCategory>("All")
  const [saveModalOpen, setSaveModalOpen] = useState(false)
  const [lookTitle, setLookTitle] = useState("")
  const [lookOccasion, setLookOccasion] = useState("Work/Office")
  const [lookSeason, setLookSeason] = useState("Fall/Winter")
  const [isSaving, setIsSaving] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)

  // Load wardrobe & outfits from Supabase when authenticated
  const loadSupabaseData = async () => {
    if (!isAuthenticated || !user || !isConfigured) return

    const [{ items: wItems, error: wErr }, { outfits: dbLooks, error: oErr }] = await Promise.all([
      getWardrobeItems(user.id),
      getOutfits(user.id),
    ])

    if (!wErr) {
      setWardrobe(wItems)
    }

    if (!oErr) {
      setSavedLooks(dbLooks)
    }
  }

  useEffect(() => {
    loadSupabaseData()
  }, [isAuthenticated, user, isConfigured])

  const toggleSelectItem = (item: WardrobeItem) => {
    setSelectedItems((prev) => {
      const exists = prev.some((i) => i.id === item.id)
      if (exists) {
        return prev.filter((i) => i.id !== item.id)
      } else {
        return [...prev, item]
      }
    })
  }

  const handleSaveLook = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!lookTitle.trim() || selectedItems.length === 0 || isSaving) return

    setIsSaving(true)
    setSaveError(null)

    try {
      if (isAuthenticated && user && isConfigured) {
        const { error } = await createOutfit(user.id, {
          name: lookTitle.trim(),
          description: `Curated ${selectedItems.length}-piece ensemble for ${lookOccasion}.`,
          occasions: [lookOccasion],
          seasons: [lookSeason],
          styleTags: ["Studio Creation"],
          isFavorite: true,
          items: selectedItems.map((item, idx) => ({
            wardrobeItemId: item.id,
            role: item.category.toLowerCase(),
            order: idx,
          })),
        })

        if (error) throw error
        await loadSupabaseData()
      } else {
        const newLook: OutfitLook = {
          id: `look-${Date.now()}`,
          title: lookTitle.trim(),
          description: `Curated ${selectedItems.length}-piece ensemble for ${lookOccasion}.`,
          occasion: lookOccasion,
          season: lookSeason,
          items: selectedItems,
          createdAt: new Date().toISOString().split("T")[0],
          isFavorite: true,
          tags: ["Studio Creation"],
        }

        const updated = [newLook, ...savedLooks]
        setSavedLooks(updated)
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(updated))
        } catch (e) {
          console.warn("Storage failed", e)
        }
      }

      setLookTitle("")
      setSaveModalOpen(false)
    } catch (err: any) {
      setSaveError(err.message || "Failed to save outfit.")
    } finally {
      setIsSaving(false)
    }
  }

  const handleDeleteLook = async (id: string) => {
    if (isAuthenticated && user && isConfigured) {
      await deleteOutfit(id)
    }
    const updated = savedLooks.filter((l) => l.id !== id)
    setSavedLooks(updated)
    localStorage.setItem(STORAGE_KEY, JSON.stringify(updated))
  }


  return (
    <div className="space-y-10 animate-in fade-in duration-300">
      <SectionHeading
        eyebrow="Creative Direction & Assembly"
        title="Outfit Studio & <i>Lookbook</i>"
        subtitle="A tactile styling canvas to mix, match, and curate multi-piece silhouettes from your digital wardrobe archive."
        italicAccents
      />

      {/* Main Studio Workspace: 2 Columns */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Composition Canvas (5 Cols) */}
        <div className="lg:col-span-5 space-y-4">
          <Card className="border-[#E6E0D4] bg-white overflow-hidden shadow-sm sticky top-6">
            <CardHeader className="pb-3 border-b border-[#E6E0D4]/70">
              <div className="flex items-center justify-between">
                <div>
                  <Badge variant="rose">Studio Canvas</Badge>
                  <CardTitle className="text-xl mt-1">Ensemble Preview</CardTitle>
                </div>
                <div className="text-right">
                  <span className="text-xs text-[#766E79] font-medium block">
                    {selectedItems.length} Pieces Staged
                  </span>
                </div>
              </div>
            </CardHeader>
            <CardContent className="p-6 space-y-6">
              {/* Canvas Board */}
              <div className="min-h-[380px] rounded-2xl bg-[#FAF7F1] border border-dashed border-[#E6E0D4] p-4 flex flex-col justify-center items-center relative">
                {selectedItems.length > 0 ? (
                  <div className="grid grid-cols-2 gap-3 w-full">
                    {selectedItems.map((item) => (
                      <div
                        key={item.id}
                        className="group relative aspect-[3/4] rounded-xl overflow-hidden bg-white border border-[#E6E0D4] shadow-xs"
                      >
                        <img
                          src={item.image}
                          alt={item.name}
                          className="w-full h-full object-cover"
                        />
                        <button
                          onClick={() => toggleSelectItem(item)}
                          className="absolute top-2 right-2 p-1 rounded-full bg-black/60 text-white hover:bg-black transition-colors"
                          title="Remove from canvas"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                        <div className="absolute inset-x-0 bottom-0 p-1.5 bg-black/60 backdrop-blur-xs text-[10px] text-white truncate">
                          {item.name}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-center p-6 text-[#766E79]">
                    <Palette className="w-10 h-10 mx-auto text-[#D9D0FA] mb-2" />
                    <p className="text-sm font-medium text-[#211D22]">The Canvas is Empty</p>
                    <p className="text-xs mt-1">Select garments from the palette on the right</p>
                  </div>
                )}
              </div>

              {/* Composition Actions */}
              <div className="flex items-center justify-between gap-3 pt-2">
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => setSelectedItems([])}
                  disabled={selectedItems.length === 0}
                >
                  Clear Canvas
                </Button>
                <Button
                  variant="burgundy"
                  size="default"
                  onClick={() => setSaveModalOpen(true)}
                  disabled={selectedItems.length === 0}
                >
                  <Bookmark className="w-4 h-4 mr-1.5" />
                  Save Look to Lookbook
                </Button>
              </div>

              <p className="text-[11px] text-[#766E79] leading-tight text-center">
                * Note: Outfit Studio is a visual composition board. Realistic 3D cloth simulation requires the upcoming Virtual Try-On neural pipeline.
              </p>
            </CardContent>
          </Card>
        </div>

        {/* Right Column: Garment Selector Palette (7 Cols) */}
        <div className="lg:col-span-7 space-y-4">
          <Card className="border-[#E6E0D4] bg-white">
            <CardHeader className="pb-3 border-b border-[#E6E0D4]/70">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <Badge variant="lavender">Wardrobe Palette</Badge>
                  <CardTitle className="text-xl mt-1">Select Pieces</CardTitle>
                </div>
                {/* Category filters */}
                <div className="flex items-center gap-1.5 overflow-x-auto scrollbar-none">
                  {(["All", "Tops", "Bottoms", "Dresses", "Outerwear", "Shoes", "Accessories"] as ClothingCategory[]).map((cat) => (
                    <button
                      key={cat}
                      onClick={() => setActiveCategory(cat)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors shrink-0 ${
                        activeCategory === cat
                          ? "bg-[#842D40] text-white"
                          : "bg-[#FAF7F1] text-[#766E79] hover:text-[#211D22]"
                      }`}
                    >
                      {cat}
                    </button>
                  ))}
                </div>
              </div>
            </CardHeader>
            <CardContent className="p-6">
              {wardrobe.length === 0 ? (
                <EmptyState
                  icon={Shirt}
                  title="Your Wardrobe is Empty"
                  description="Add your own garments in the Digital Wardrobe first to mix, match, and compose looks on this canvas."
                  actionLabel="Add Wardrobe Pieces"
                  onAction={() => navigate("/wardrobe")}
                />
              ) : (
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
                  {wardrobe
                    .filter((item) => activeCategory === "All" || item.category === activeCategory)
                    .map((item) => {
                      const isSelected = selectedItems.some((i) => i.id === item.id)
                      return (
                        <div
                          key={item.id}
                          onClick={() => toggleSelectItem(item)}
                          className={`group relative rounded-xl border p-2 cursor-pointer transition-all ${
                            isSelected
                              ? "border-[#842D40] bg-[#FAF7F1] shadow-md ring-2 ring-[#842D40]/20"
                              : "border-[#E6E0D4] bg-white hover:border-[#842D40]/50 hover:shadow-xs"
                          }`}
                        >
                          <div className="aspect-[3/4] rounded-lg overflow-hidden bg-[#FAF7F1] mb-2 relative">
                            <img
                              src={item.image}
                              alt={item.name}
                              className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                            />
                            {isSelected && (
                              <div className="absolute top-2 right-2 w-6 h-6 rounded-full bg-[#842D40] text-white flex items-center justify-center shadow-sm">
                                <Check className="w-3.5 h-3.5" />
                              </div>
                            )}
                          </div>
                          <h5 className="font-serif text-xs font-medium text-[#211D22] line-clamp-1">
                            {item.name}
                          </h5>
                          <p className="text-[11px] text-[#766E79]">{item.category}</p>
                        </div>
                      )
                    })}
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>

      {/* SAVED LOOKBOOK ARCHIVE */}
      <div className="space-y-6 pt-6 border-t border-[#E6E0D4]">
        <div className="flex items-end justify-between">
          <div>
            <span className="text-xs uppercase font-semibold text-[#842D40] tracking-wider">
              Lookbook Gallery
            </span>
            <h3 className="font-serif text-2xl sm:text-3xl text-[#211D22]">
              Archived Outfits & Formations
            </h3>
          </div>
          <Badge variant="secondary">{savedLooks.length} Saved Looks</Badge>
        </div>

        {savedLooks.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {savedLooks.map((look) => (
              <Card key={look.id} className="overflow-hidden border-[#E6E0D4] bg-white hover:shadow-md transition-shadow">
                <div className="grid grid-cols-3 gap-1 p-2 bg-[#FAF7F1]">
                  {look.items.slice(0, 3).map((item, idx) => (
                    <div key={idx} className="aspect-[3/4] rounded-lg overflow-hidden bg-white border border-[#E6E0D4]">
                      <img src={item.image} alt={item.name} className="w-full h-full object-cover" />
                    </div>
                  ))}
                </div>
                <CardContent className="p-5">
                  <div className="flex items-center justify-between mb-2">
                    <Badge variant="lavender">{look.occasion}</Badge>
                    <span className="text-xs text-[#766E79]">{look.season}</span>
                  </div>
                  <h4 className="font-serif text-lg font-medium text-[#211D22] mb-1">
                    {look.title}
                  </h4>
                  <p className="text-xs text-[#766E79] line-clamp-2 mb-4 leading-relaxed">
                    {look.description}
                  </p>
                  <div className="flex items-center justify-between pt-3 border-t border-[#E6E0D4]/60">
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => setSelectedItems(look.items)}
                    >
                      Load on Canvas
                    </Button>
                    <button
                      onClick={() => handleDeleteLook(look.id)}
                      className="text-[#766E79] hover:text-red-600 p-1 rounded-md"
                      title="Delete look"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        ) : (
          <EmptyState
            icon={Bookmark}
            title="No Saved Looks"
            description="You haven't archived any outfit ensembles yet. Stage pieces on the studio canvas and click 'Save Look'."
          />
        )}
      </div>

      {/* SAVE LOOK MODAL */}
      <Modal
        isOpen={saveModalOpen}
        onClose={() => setSaveModalOpen(false)}
        title="Archive Look to Lookbook"
        description="Name and tag this outfit combination for future occasion recommendations."
      >
        <form onSubmit={handleSaveLook} className="space-y-4">
          {saveError && (
            <div className="p-3 rounded-xl bg-red-50 border border-red-200 text-red-600 text-xs flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{saveError}</span>
            </div>
          )}

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-1.5">
              Look Title *
            </label>
            <input
              type="text"
              required
              placeholder="e.g. Autumn Gallery Vernissage"
              value={lookTitle}
              onChange={(e) => setLookTitle(e.target.value)}
              className="w-full px-3.5 py-2 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
            />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-1.5">
                Occasion
              </label>
              <select
                value={lookOccasion}
                onChange={(e) => setLookOccasion(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
              >
                <option value="Casual">Casual</option>
                <option value="Work/Office">Work/Office</option>
                <option value="Evening/Cocktail">Evening/Cocktail</option>
                <option value="Formal">Formal</option>
                <option value="Party">Party</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-1.5">
                Season
              </label>
              <select
                value={lookSeason}
                onChange={(e) => setLookSeason(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
              >
                <option value="Spring">Spring</option>
                <option value="Summer">Summer</option>
                <option value="Fall">Fall</option>
                <option value="Winter">Winter</option>
                <option value="All-Season">All-Season</option>
              </select>
            </div>
          </div>

          <div className="flex justify-end gap-3 pt-3 border-t border-[#E6E0D4]">
            <Button type="button" variant="ghost" onClick={() => setSaveModalOpen(false)}>
              Cancel
            </Button>
            <Button type="submit" variant="burgundy" disabled={isSaving}>
              {isSaving ? (
                <span className="flex items-center gap-1.5">
                  <span className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                  Archiving...
                </span>
              ) : (
                "Save Look"
              )}
            </Button>
          </div>
        </form>
      </Modal>
    </div>
  )
}
