import React, { useState, useEffect, useRef } from "react"
import {
  Sparkles,
  Upload,
  RotateCcw,
  Undo2,
  Bookmark,
  Trash2,
  Check,
  AlertCircle,
  Split,
  Eye,
  Info,
  ShieldCheck,
  Shirt,
  X,
  Download,
  Wand2,
  HelpCircle,
  Search,
} from "lucide-react"

import { Card, CardContent, CardHeader } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { INITIAL_WARDROBE_ITEMS } from "../data/mockData"
import type { WardrobeItem } from "../types/wardrobe"
import { useAuth } from "../context/AuthContext"
import {
  fetchTryOnPresets,
  executeVirtualTryOn,
  saveVirtualLook,
  fetchSavedLooks,
  deleteSavedLook,
  prepareGarmentImage,
  type TryOnPresetModel,
  type TryOnExecutionResponse,
  type SavedLook,
  type GarmentPrepResponse,
} from "../services/api"

interface OutfitSlots {
  top: WardrobeItem | null
  bottom: WardrobeItem | null
  dress: WardrobeItem | null
  outerwear: WardrobeItem | null
}

const CATEGORY_TABS = ["All", "Tops", "Bottoms", "Dresses", "Outerwear"]

export const TryOnPage: React.FC = () => {
  const { session } = useAuth()
  const token = session?.access_token || null

  // Fitting Mode: Single clothes vs Top & bottom (as in FitRoom screenshots)
  const [fittingMode, setFittingMode] = useState<"single" | "top_bottom">("single")

  // Preset Models & Selected Person
  const [presetModels, setPresetModels] = useState<TryOnPresetModel[]>([])
  const [selectedModelId, setSelectedModelId] = useState<string>("model_fem_front")
  const [personImage, setPersonImage] = useState<string | null>(null)
  const [personLabel, setPersonLabel] = useState<string>("Elena — Classic Athletic")
  const personFileInputRef = useRef<HTMLInputElement>(null)

  // Curated Preset Garments (FitRoom Demo Items)
  const [wardrobeList, setWardrobeList] = useState<WardrobeItem[]>(INITIAL_WARDROBE_ITEMS)
  const [activeCategory, setActiveCategory] = useState<string>("All")
  const [searchQuery, setSearchQuery] = useState<string>("")

  // Single clothes active garment
  const [singleGarment, setSingleGarment] = useState<WardrobeItem | null>(null)
  const [singleFitType, setSingleFitType] = useState<string>("Regular Fit")
  const [singleCategoryOverride, setSingleCategoryOverride] = useState<string>("Dress/Suite")

  // Top & bottom active garments
  const [topGarment, setTopGarment] = useState<WardrobeItem | null>(null)
  const [bottomGarment, setBottomGarment] = useState<WardrobeItem | null>(null)

  // Assembled Outfit Slots
  const [outfitSlots, setOutfitSlots] = useState<OutfitSlots>({
    top: null,
    bottom: null,
    dress: null,
    outerwear: null,
  })
  const [slotHistory, setSlotHistory] = useState<OutfitSlots[]>([])

  // Dedicated Garment Upload & Prep Modal
  const [showUploadModal, setShowUploadModal] = useState<boolean>(false)
  const [targetSlotForUpload, setTargetSlotForUpload] = useState<"single" | "top" | "bottom">("single")
  const [uploadCategory, setUploadCategory] = useState<string>("upper_body")
  const [uploadedGarmentName, setUploadedGarmentName] = useState<string>("")
  const [uploadedOriginalUrl, setUploadedOriginalUrl] = useState<string | null>(null)
  const [uploadPrepResult, setUploadPrepResult] = useState<GarmentPrepResponse | null>(null)
  const [isProcessingPrep, setIsProcessingPrep] = useState<boolean>(false)
  const garmentFileInputRef = useRef<HTMLInputElement>(null)

  // High Quality Mode
  const [highQualityMode, setHighQualityMode] = useState<boolean>(true)

  // Try-on Generation State
  const [isGenerating, setIsGenerating] = useState<boolean>(false)
  const [generationStep, setGenerationStep] = useState<string>("")
  const [tryOnResult, setTryOnResult] = useState<TryOnExecutionResponse | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  // Interactive View Modes: Try-On / Original / Compare
  const [viewMode, setViewMode] = useState<"result" | "original" | "split">("result")
  const [sliderPos, setSliderPos] = useState<number>(50)
  const isDraggingSlider = useRef(false)

  // Saved Looks & Upscale
  const [savedLooks, setSavedLooks] = useState<SavedLook[]>([])
  const [showLooksDrawer, setShowLooksDrawer] = useState<boolean>(false)
  const [showSaveModal, setShowSaveModal] = useState<boolean>(false)
  const [lookNameInput, setLookNameInput] = useState<string>("")
  const [isSavingLook, setIsSavingLook] = useState<boolean>(false)
  const [saveSuccessMsg, setSaveSuccessMsg] = useState<string | null>(null)
  const [isUpscaled, setIsUpscaled] = useState<boolean>(false)

  // Load Presets & Saved Looks on Mount
  useEffect(() => {
    async function loadInitialData() {
      const res = await fetchTryOnPresets()
      if (res.ok && res.models.length > 0) {
        setPresetModels(res.models)
        setPersonImage(res.models[0].data_url)
        setPersonLabel(res.models[0].name)
        setSelectedModelId(res.models[0].id)
      }

      if (res.ok && res.garments.length > 0) {
        // Map preset garments to wardrobe items
        const presetsAsWardrobe: WardrobeItem[] = res.garments.map((g) => ({
          id: g.id,
          name: g.name,
          category: g.category as any,
          subcategory: g.category,
          color: g.color,
          colorHex: g.colorHex || "#333",
          brand: "Atelier Pretrained",
          image: g.data_url,
          season: ["All-Season"],
          occasions: ["Casual", "Work/Office", "Formal"],
          isFavorite: true,
          dateAdded: "2026-04-01",
          tags: ["Benchmark", "Isolated Product"],
        }))

        setWardrobeList((prev) => {
          const ids = new Set(prev.map((i) => i.id))
          const fresh = presetsAsWardrobe.filter((i) => !ids.has(i.id))
          return [...fresh, ...prev]
        })

        // Set initial single garment (Coat from reference Screenshot 1)
        const coat = presetsAsWardrobe.find((i) => i.id === "garment_brown_coat") || presetsAsWardrobe[0]
        setSingleGarment(coat)
        setOutfitSlots((prev) => ({ ...prev, dress: coat }))

        // Set initial top & bottom (Polo & Trousers from reference Screenshot 3)
        const polo = presetsAsWardrobe.find((i) => i.id === "garment_brown_polo")
        const trousers = presetsAsWardrobe.find((i) => i.id === "garment_navy_trousers")
        if (polo) setTopGarment(polo)
        if (trousers) setBottomGarment(trousers)
      }

      // Load saved looks
      const looksRes = await fetchSavedLooks(token)
      if (looksRes.ok && looksRes.looks) {
        setSavedLooks(looksRes.looks)
      }
    }
    loadInitialData()
  }, [token])

  // Select Preset Model
  const handleSelectModel = (model: TryOnPresetModel) => {
    setSelectedModelId(model.id)
    setPersonImage(model.data_url)
    setPersonLabel(model.name)
    setTryOnResult(null)
    setIsUpscaled(false)
  }

  // Upload Custom Model / User Photo
  const handleUploadUserPhoto = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    if (!file.type.startsWith("image/")) {
      setErrorMsg("Please upload a valid image file (JPG, PNG, or WebP).")
      return
    }

    const reader = new FileReader()
    reader.onload = (event) => {
      const dataUrl = event.target?.result as string
      setPersonImage(dataUrl)
      setPersonLabel("Your Uploaded Photo")
      setSelectedModelId("custom_user")
      setTryOnResult(null)
      setIsUpscaled(false)
      setErrorMsg(null)
    }
    reader.readAsDataURL(file)
  }

  // Open Garment Upload Modal
  const openGarmentUpload = (slot: "single" | "top" | "bottom") => {
    setTargetSlotForUpload(slot)
    setUploadCategory(slot === "bottom" ? "lower_body" : "upper_body")
    setUploadedGarmentName("")
    setUploadedOriginalUrl(null)
    setUploadPrepResult(null)
    setShowUploadModal(true)
  }

  // Handle Garment Image File Selection & Run Preparation Pipeline
  const handleGarmentFileSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    if (!file.type.startsWith("image/")) {
      setErrorMsg("Invalid file type. Please upload a PNG, JPG, or WEBP garment photo.")
      return
    }

    const reader = new FileReader()
    reader.onload = async (event) => {
      const dataUrl = event.target?.result as string
      setUploadedOriginalUrl(dataUrl)
      const inferredName = file.name.replace(/\.[^/.]+$/, "").replace(/[-_]/g, " ")
      setUploadedGarmentName(inferredName)

      // Run dedicated image-processing & segmentation pipeline
      setIsProcessingPrep(true)
      try {
        const prep = await prepareGarmentImage({
          image: dataUrl,
          category: uploadCategory,
          name: inferredName,
          accessToken: token,
        })
        setUploadPrepResult(prep)
      } catch (err: any) {
        setErrorMsg(`Garment preprocessing error: ${err.message}`)
      } finally {
        setIsProcessingPrep(false)
      }
    }
    reader.readAsDataURL(file)
  }

  // Re-run Preparation if category changes in modal
  const handleCategoryChangeInModal = async (newCategory: string) => {
    setUploadCategory(newCategory)
    if (uploadedOriginalUrl) {
      setIsProcessingPrep(true)
      try {
        const prep = await prepareGarmentImage({
          image: uploadedOriginalUrl,
          category: newCategory,
          name: uploadedGarmentName || "Uploaded Garment",
          accessToken: token,
        })
        setUploadPrepResult(prep)
      } catch (err: any) {
        setErrorMsg(`Preprocessing error: ${err.message}`)
      } finally {
        setIsProcessingPrep(false)
      }
    }
  }

  // Confirm Prepared Garment and apply to Target Slot
  const handleConfirmPreparedGarment = () => {
    if (!uploadedOriginalUrl) return

    const finalImage = uploadPrepResult?.prepared_data_url || uploadedOriginalUrl
    const catMap: Record<string, any> = {
      upper_body: "Tops",
      lower_body: "Bottoms",
      dress: "Dresses",
      outerwear: "Outerwear",
    }

    const newGarmentItem: WardrobeItem = {
      id: `custom_garment_${Date.now()}`,
      name: uploadedGarmentName || "Custom Garment",
      category: catMap[uploadCategory] || "Tops",
      subcategory: catMap[uploadCategory] || "Tops",
      color: uploadPrepResult?.dominant_color?.name || "Custom",
      colorHex: uploadPrepResult?.dominant_color?.hex || "#4A4A4A",
      brand: "Custom Upload",
      image: finalImage,
      season: ["All-Season"],
      occasions: ["Casual"],
      isFavorite: false,
      dateAdded: new Date().toISOString().split("T")[0],
      tags: ["Prepared", "Alpha Cutout"],
    }

    // Add to wardrobe catalogue
    setWardrobeList((prev) => [newGarmentItem, ...prev])

    // Assign to slot
    if (targetSlotForUpload === "single") {
      setSingleGarment(newGarmentItem)
      if (newGarmentItem.category === "Dresses") {
        setOutfitSlots((prev) => ({ ...prev, dress: newGarmentItem, top: null, bottom: null }))
        setSingleCategoryOverride("Dress/Suite")
      } else if (newGarmentItem.category === "Bottoms") {
        setOutfitSlots((prev) => ({ ...prev, bottom: newGarmentItem, dress: null }))
        setSingleCategoryOverride("Bottoms")
      } else {
        setOutfitSlots((prev) => ({ ...prev, top: newGarmentItem, dress: null }))
        setSingleCategoryOverride("Tops")
      }
    } else if (targetSlotForUpload === "top") {
      setTopGarment(newGarmentItem)
      setOutfitSlots((prev) => ({ ...prev, top: newGarmentItem, dress: null }))
    } else if (targetSlotForUpload === "bottom") {
      setBottomGarment(newGarmentItem)
      setOutfitSlots((prev) => ({ ...prev, bottom: newGarmentItem, dress: null }))
    }

    setShowUploadModal(false)
    setTryOnResult(null)
  }

  // Quick Select from Demo / Recent Items Strip
  const handleQuickSelectDemoItem = (item: WardrobeItem) => {
    setSlotHistory((prev) => [...prev, { ...outfitSlots }])

    if (fittingMode === "single") {
      setSingleGarment(item)
      if (item.category === "Dresses") {
        setOutfitSlots((prev) => ({ ...prev, dress: item, top: null, bottom: null }))
        setSingleCategoryOverride("Dress/Suite")
      } else if (item.category === "Bottoms") {
        setOutfitSlots((prev) => ({ ...prev, bottom: item, dress: null }))
        setSingleCategoryOverride("Bottoms")
      } else {
        setOutfitSlots((prev) => ({ ...prev, top: item, dress: null }))
        setSingleCategoryOverride("Tops")
      }
    } else {
      if (item.category === "Bottoms") {
        setBottomGarment(item)
        setOutfitSlots((prev) => ({ ...prev, bottom: item, dress: null }))
      } else {
        setTopGarment(item)
        setOutfitSlots((prev) => ({ ...prev, top: item, dress: null }))
      }
    }
    setTryOnResult(null)
    setIsUpscaled(false)
  }

  // Remove Slot Garment
  const handleClearSlot = (slot: "single" | "top" | "bottom") => {
    setSlotHistory((prev) => [...prev, { ...outfitSlots }])
    if (slot === "single") {
      setSingleGarment(null)
      setOutfitSlots((prev) => ({ ...prev, top: null, bottom: null, dress: null, outerwear: null }))
    } else if (slot === "top") {
      setTopGarment(null)
      setOutfitSlots((prev) => ({ ...prev, top: null }))
    } else if (slot === "bottom") {
      setBottomGarment(null)
      setOutfitSlots((prev) => ({ ...prev, bottom: null }))
    }
    setTryOnResult(null)
  }

  // Undo outfit change
  const handleUndo = () => {
    if (slotHistory.length === 0) return
    const prevSlots = slotHistory[slotHistory.length - 1]
    setOutfitSlots(prevSlots)
    setSlotHistory((history) => history.slice(0, -1))
    setTryOnResult(null)
  }

  // Reset full outfit
  const handleResetOutfit = () => {
    setSlotHistory((prev) => [...prev, { ...outfitSlots }])
    setOutfitSlots({ top: null, bottom: null, dress: null, outerwear: null })
    setSingleGarment(null)
    setTopGarment(null)
    setBottomGarment(null)
    setTryOnResult(null)
  }

  // Execute Virtual Try-On
  const handleExecuteTryOn = async () => {
    if (!personImage) {
      setErrorMsg("Please select a preset model or upload a reference person photo.")
      return
    }

    if (fittingMode === "single" && !singleGarment) {
      setErrorMsg("Please select or upload a garment to try on.")
      return
    }

    if (fittingMode === "top_bottom" && !topGarment && !bottomGarment) {
      setErrorMsg("Please select at least a top or a bottom to try on.")
      return
    }

    setIsGenerating(true)
    setErrorMsg(null)
    setIsUpscaled(false)
    setGenerationStep("Analyzing pose keypoints & segmenting body landmarks...")

    const stepTimer = setTimeout(() => {
      setGenerationStep(
        fittingMode === "top_bottom"
          ? "Aligning trousers waistband and layering knit polo..."
          : "Warping garment silhouette & applying contact drop shadow..."
      )
    }, 400)

    try {
      let res: TryOnExecutionResponse

      if (fittingMode === "single" && singleGarment) {
        let cat = "upper_body"
        if (singleGarment.category.toLowerCase() === "bottoms") cat = "lower_body"
        else if (singleGarment.category.toLowerCase() === "dresses") cat = "dress"
        else if (singleGarment.category.toLowerCase() === "outerwear") cat = "outerwear"

        res = await executeVirtualTryOn({
          personImage,
          garmentImage: singleGarment.image,
          category: cat,
          mode: "single",
          wardrobeItemId: singleGarment.id,
          accessToken: token,
        })
      } else {
        // Top and bottom dual fitting
        const topImg = topGarment?.image || bottomGarment!.image
        const bottomImg = bottomGarment?.image || undefined

        res = await executeVirtualTryOn({
          personImage,
          garmentImage: topImg,
          bottomImage: bottomImg,
          category: "top_and_bottom",
          mode: "top_bottom",
          accessToken: token,
        })
      }

      clearTimeout(stepTimer)

      if (!res.ok) {
        setErrorMsg(res.error || "Virtual try-on execution failed.")
        setIsGenerating(false)
        return
      }

      setTryOnResult(res)
      setViewMode("result")
    } catch (err: any) {
      clearTimeout(stepTimer)
      setErrorMsg(err.message || "Failed to connect to Try-On server.")
    } finally {
      setIsGenerating(false)
      setGenerationStep("")
    }
  }

  // Download Generated Try-On Result
  const handleDownloadResult = () => {
    const url = tryOnResult?.result_data_url || personImage
    if (!url) return
    const a = document.createElement("a")
    a.href = url
    a.download = `atelier_tryon_${Date.now()}.jpg`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
  }

  // Upscale / Enhance Image
  const handleUpscaleResult = () => {
    if (!tryOnResult?.result_data_url) return
    setIsUpscaled((prev) => !prev)
  }

  // Save current look to archive
  const handleSaveCurrentLook = async () => {
    if (!tryOnResult?.result_data_url) return
    setIsSavingLook(true)
    setSaveSuccessMsg(null)

    const activeItems = [singleGarment, topGarment, bottomGarment].filter(
      (item): item is WardrobeItem => item !== null
    )
    const itemsPayload = activeItems.map((i) => ({
      id: i.id,
      name: i.name,
      category: i.category,
      color: i.color,
      image: i.image,
    }))

    const title = lookNameInput.trim() || `Atelier Dressing Look #${savedLooks.length + 1}`
    const res = await saveVirtualLook({
      name: title,
      items: itemsPayload,
      resultDataUrl: tryOnResult.result_data_url,
      personDataUrl: personImage || undefined,
      accessToken: token,
    })

    setIsSavingLook(false)
    if (res.ok && res.look) {
      setSavedLooks((prev) => [res.look!, ...prev])
      setSaveSuccessMsg("Look saved to your Atelier dressing room archive!")
      setTimeout(() => {
        setShowSaveModal(false)
        setSaveSuccessMsg(null)
        setLookNameInput("")
      }, 1200)
    } else {
      setErrorMsg(res.error || "Could not save look.")
    }
  }

  // Delete saved look
  const handleDeleteLook = async (lookId: string) => {
    const res = await deleteSavedLook(lookId, token)
    if (res.ok) {
      setSavedLooks((prev) => prev.filter((l) => l.id !== lookId))
    }
  }

  // Reopen saved look
  const handleReopenLook = (look: SavedLook) => {
    if (look.person_data_url) {
      setPersonImage(look.person_data_url)
      setPersonLabel(look.name)
    }
    setTryOnResult({
      ok: true,
      status: "completed",
      result_data_url: look.result_data_url,
      cached: true,
      runtime_ms: 0,
      disclaimer: "Loaded from your saved styling looks.",
    })
    setViewMode("result")
    setShowLooksDrawer(false)
  }

  // Filter wardrobe list
  const filteredWardrobe = wardrobeList.filter((item) => {
    const matchesCategory =
      activeCategory === "All" || item.category.toLowerCase() === activeCategory.toLowerCase()
    const matchesSearch =
      searchQuery === "" ||
      item.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      Boolean(item.brand && item.brand.toLowerCase().includes(searchQuery.toLowerCase()))
    return matchesCategory && matchesSearch
  })

  return (
    <div className="space-y-6 max-w-7xl mx-auto animate-in fade-in duration-300 pb-16">
      {/* Header bar matching Atelier luxury styling */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-[#E6E0D4] pb-5">
        <div>
          <SectionHeading
            eyebrow="Interactive Fitting Room"
            title="Real AI <i>Virtual Dressing Room</i>"
            subtitle="Photorealistic cloth draping with anatomical keypoint alignment and forearm occlusion recovery."
            italicAccents
          />
        </div>

        <div className="flex items-center gap-2.5">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setShowLooksDrawer(true)}
            className="border-[#D8D1C5] hover:bg-[#FAF7F1] text-[#211D22] text-xs cursor-pointer shadow-xs"
          >
            <Bookmark className="w-3.5 h-3.5 mr-1.5 text-[#842D40]" />
            My Looks ({savedLooks.length})
          </Button>

          <Button
            variant="ghost"
            size="sm"
            onClick={handleUndo}
            disabled={slotHistory.length === 0}
            className="text-xs text-[#766E79] cursor-pointer"
          >
            <Undo2 className="w-3.5 h-3.5 mr-1" />
            Undo
          </Button>

          <Button
            variant="ghost"
            size="sm"
            onClick={handleResetOutfit}
            className="text-xs text-[#766E79] cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5 mr-1" />
            Reset
          </Button>
        </div>
      </div>

      {/* Main Studio Grid: Left Setup Panel (5 cols) & Right Mirror Stage (7 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* LEFT PANEL: Garment Selection, Mode Switch, Models & Execution (5 Cols) */}
        <div className="lg:col-span-5 space-y-6">
          <Card className="border-[#E6E0D4] bg-white shadow-xs overflow-hidden">
            <CardHeader className="pb-3 border-b border-[#F4EFE6] bg-[#FCFAF6]">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5">
                  <Shirt className="w-4 h-4 text-[#842D40]" />
                  <span className="font-serif font-semibold text-sm text-[#211D22]">
                    Select Clothes
                  </span>
                </div>
                <div className="flex items-center gap-1 text-[11px] text-[#766E79]">
                  <HelpCircle className="w-3.5 h-3.5 text-[#842D40]/60" />
                  <span>Tips</span>
                </div>
              </div>

              {/* Mode Toggle Tabs: Single clothes vs Top & bottom (FitRoom Reference) */}
              <div className="grid grid-cols-2 p-1 bg-[#F0EBE1] rounded-xl mt-3">
                <button
                  type="button"
                  onClick={() => setFittingMode("single")}
                  className={`py-1.5 text-xs font-medium rounded-lg transition-all cursor-pointer ${
                    fittingMode === "single"
                      ? "bg-white text-[#211D22] shadow-xs font-semibold"
                      : "text-[#766E79] hover:text-[#211D22]"
                  }`}
                >
                  Single clothes
                </button>
                <button
                  type="button"
                  onClick={() => setFittingMode("top_bottom")}
                  className={`py-1.5 text-xs font-medium rounded-lg transition-all cursor-pointer ${
                    fittingMode === "top_bottom"
                      ? "bg-white text-[#211D22] shadow-xs font-semibold"
                      : "text-[#766E79] hover:text-[#211D22]"
                  }`}
                >
                  Top & bottom
                </button>
              </div>
            </CardHeader>

            <CardContent className="p-4 space-y-5">
              {/* GARMENT PREPARATION & SELECTION SLOTS */}
              {fittingMode === "single" ? (
                /* SINGLE CLOTHES CARD */
                <div className="space-y-2">
                  <div className="relative rounded-2xl border-2 border-dashed border-[#842D40]/40 bg-[#FAF7F1] p-4 min-h-[220px] flex flex-col justify-between transition-all hover:border-[#842D40]">
                    {singleGarment ? (
                      <div className="flex flex-col items-center justify-center flex-1 py-2">
                        <div className="relative w-36 h-40 flex items-center justify-center">
                          <img
                            src={singleGarment.image}
                            alt={singleGarment.name}
                            className="max-h-full max-w-full object-contain drop-shadow-md"
                          />
                        </div>
                        <p className="text-xs font-semibold text-[#211D22] mt-2 text-center line-clamp-1">
                          {singleGarment.name}
                        </p>
                        <p className="text-[10px] text-[#766E79]">{singleGarment.color}</p>
                      </div>
                    ) : (
                      <div
                        onClick={() => openGarmentUpload("single")}
                        className="flex flex-col items-center justify-center flex-1 cursor-pointer py-8"
                      >
                        <div className="w-12 h-12 rounded-full bg-[#842D40]/10 flex items-center justify-center text-[#842D40] mb-2">
                          <Upload className="w-5 h-5" />
                        </div>
                        <p className="text-xs font-medium text-[#211D22]">Upload or Select Garment</p>
                        <p className="text-[11px] text-[#766E79] mt-0.5">
                          Tops, dresses, coats, or skirts
                        </p>
                      </div>
                    )}

                    {/* Bottom controls of garment card */}
                    <div className="flex items-center justify-between pt-3 border-t border-[#E6E0D4]/80">
                      <div className="flex items-center gap-1.5">
                        <select
                          value={singleFitType}
                          onChange={(e) => setSingleFitType(e.target.value)}
                          className="text-[11px] font-medium bg-white border border-[#D8D1C5] rounded-lg px-2 py-1 text-[#211D22] focus:outline-none"
                        >
                          <option>Regular Fit</option>
                          <option>Slim Fit</option>
                          <option>Oversized</option>
                        </select>

                        <select
                          value={singleCategoryOverride}
                          onChange={(e) => setSingleCategoryOverride(e.target.value)}
                          className="text-[11px] font-medium bg-white border border-[#D8D1C5] rounded-lg px-2 py-1 text-[#211D22] focus:outline-none"
                        >
                          <option>Dress/Suite</option>
                          <option>Tops</option>
                          <option>Outerwear</option>
                          <option>Bottoms</option>
                        </select>
                      </div>

                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => openGarmentUpload("single")}
                          title="Upload new garment"
                          className="p-1.5 rounded-lg border border-[#D8D1C5] bg-white text-[#766E79] hover:text-[#842D40] hover:border-[#842D40] transition-colors cursor-pointer"
                        >
                          <Upload className="w-3.5 h-3.5" />
                        </button>
                        {singleGarment && (
                          <button
                            type="button"
                            onClick={() => handleClearSlot("single")}
                            title="Remove garment"
                            className="p-1.5 rounded-lg border border-[#D8D1C5] bg-white text-[#766E79] hover:text-red-600 hover:border-red-300 transition-colors cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                /* TOP & BOTTOM DUAL CARDS */
                <div className="grid grid-cols-2 gap-3">
                  {/* TOP BOX */}
                  <div className="relative rounded-2xl border-2 border-dashed border-[#842D40]/40 bg-[#FAF7F1] p-3 min-h-[190px] flex flex-col justify-between">
                    <span className="text-[10px] font-semibold text-[#842D40] uppercase tracking-wider block">
                      Top Garment
                    </span>
                    {topGarment ? (
                      <div className="flex flex-col items-center justify-center flex-1 py-1">
                        <img
                          src={topGarment.image}
                          alt={topGarment.name}
                          className="h-24 object-contain drop-shadow-sm"
                        />
                        <p className="text-[11px] font-semibold text-[#211D22] mt-1 text-center truncate max-w-[120px]">
                          {topGarment.name}
                        </p>
                      </div>
                    ) : (
                      <div
                        onClick={() => openGarmentUpload("top")}
                        className="flex flex-col items-center justify-center flex-1 cursor-pointer py-4"
                      >
                        <Upload className="w-5 h-5 text-[#842D40]/60 mb-1" />
                        <p className="text-[11px] font-medium text-[#211D22]">Choose Top</p>
                      </div>
                    )}
                    <div className="flex items-center justify-end gap-1 pt-2 border-t border-[#E6E0D4]">
                      <button
                        type="button"
                        onClick={() => openGarmentUpload("top")}
                        className="p-1 rounded-md border border-[#D8D1C5] bg-white text-[#766E79] hover:text-[#842D40]"
                      >
                        <Upload className="w-3 h-3" />
                      </button>
                      {topGarment && (
                        <button
                          type="button"
                          onClick={() => handleClearSlot("top")}
                          className="p-1 rounded-md border border-[#D8D1C5] bg-white text-[#766E79] hover:text-red-600"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  </div>

                  {/* BOTTOM BOX */}
                  <div className="relative rounded-2xl border-2 border-dashed border-[#842D40]/40 bg-[#FAF7F1] p-3 min-h-[190px] flex flex-col justify-between">
                    <span className="text-[10px] font-semibold text-[#842D40] uppercase tracking-wider block">
                      Bottom Garment
                    </span>
                    {bottomGarment ? (
                      <div className="flex flex-col items-center justify-center flex-1 py-1">
                        <img
                          src={bottomGarment.image}
                          alt={bottomGarment.name}
                          className="h-24 object-contain drop-shadow-sm"
                        />
                        <p className="text-[11px] font-semibold text-[#211D22] mt-1 text-center truncate max-w-[120px]">
                          {bottomGarment.name}
                        </p>
                      </div>
                    ) : (
                      <div
                        onClick={() => openGarmentUpload("bottom")}
                        className="flex flex-col items-center justify-center flex-1 cursor-pointer py-4"
                      >
                        <Upload className="w-5 h-5 text-[#842D40]/60 mb-1" />
                        <p className="text-[11px] font-medium text-[#211D22]">Choose Bottom</p>
                      </div>
                    )}
                    <div className="flex items-center justify-end gap-1 pt-2 border-t border-[#E6E0D4]">
                      <button
                        type="button"
                        onClick={() => openGarmentUpload("bottom")}
                        className="p-1 rounded-md border border-[#D8D1C5] bg-white text-[#766E79] hover:text-[#842D40]"
                      >
                        <Upload className="w-3 h-3" />
                      </button>
                      {bottomGarment && (
                        <button
                          type="button"
                          onClick={() => handleClearSlot("bottom")}
                          className="p-1 rounded-md border border-[#D8D1C5] bg-white text-[#766E79] hover:text-red-600"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* RECENT / DEMO ITEMS STRIP (From FitRoom Reference Screenshot 1 & 3) */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#211D22]">Recent items</span>
                  <button
                    type="button"
                    onClick={() => setActiveCategory("All")}
                    className="text-[11px] text-[#00A896] hover:underline font-medium"
                  >
                    See all
                  </button>
                </div>

                <div className="flex items-center gap-2 overflow-x-auto pb-1 no-scrollbar">
                  {wardrobeList.slice(0, 8).map((item) => {
                    const isSelected =
                      fittingMode === "single"
                        ? singleGarment?.id === item.id
                        : topGarment?.id === item.id || bottomGarment?.id === item.id

                    return (
                      <div
                        key={item.id}
                        onClick={() => handleQuickSelectDemoItem(item)}
                        className={`relative w-16 h-20 rounded-xl border bg-white overflow-hidden shrink-0 cursor-pointer transition-all ${
                          isSelected
                            ? "border-[#00A896] ring-2 ring-[#00A896]/30 shadow-xs"
                            : "border-[#E6E0D4] hover:border-[#00A896]/60"
                        }`}
                      >
                        <img
                          src={item.image}
                          alt={item.name}
                          className="w-full h-full object-contain p-1"
                        />
                        <span className="absolute bottom-0 inset-x-0 bg-black/60 text-white text-[8px] font-semibold text-center py-0.5">
                          Demo
                        </span>
                      </div>
                    )
                  })}
                </div>
              </div>

              {/* SELECT A MODEL SECTION (From FitRoom Reference Screenshot 1 & 2) */}
              <div className="space-y-2.5 pt-2 border-t border-[#F4EFE6]">
                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-xs font-semibold text-[#211D22] block">Select a model</span>
                    <span className="text-[10px] text-[#766E79]">
                      Curated studio presets or upload your full-body photo
                    </span>
                  </div>
                  <label className="cursor-pointer">
                    <input
                      ref={personFileInputRef}
                      type="file"
                      accept="image/*"
                      className="hidden"
                      onChange={handleUploadUserPhoto}
                    />
                    <span className="text-[11px] text-[#842D40] font-medium hover:underline flex items-center gap-1">
                      <Upload className="w-3 h-3" />
                      Upload Photo
                    </span>
                  </label>
                </div>

                {/* 5 Curated Model Presets Grid */}
                <div className="grid grid-cols-5 gap-2">
                  {presetModels.map((m) => {
                    const isSelected = selectedModelId === m.id
                    return (
                      <div
                        key={m.id}
                        onClick={() => handleSelectModel(m)}
                        className={`group relative rounded-xl border overflow-hidden cursor-pointer bg-[#FDFBF7] aspect-[3/4] transition-all ${
                          isSelected
                            ? "border-[#00A896] ring-2 ring-[#00A896]/40 shadow-xs"
                            : "border-[#E6E0D4] hover:border-[#842D40]/50"
                        }`}
                        title={`${m.name}: ${m.description}`}
                      >
                        <img
                          src={m.data_url}
                          alt={m.name}
                          className="w-full h-full object-cover object-top"
                        />
                        {isSelected && (
                          <div className="absolute top-1 right-1 w-4 h-4 rounded-full bg-[#00A896] text-white flex items-center justify-center shadow-xs">
                            <Check className="w-2.5 h-2.5 stroke-[3]" />
                          </div>
                        )}
                        <div className="absolute bottom-0 inset-x-0 bg-black/70 text-white text-[8px] px-1 py-0.5 truncate text-center">
                          {m.name.split("—")[0]}
                        </div>
                      </div>
                    )
                  })}
                </div>

                {/* High quality mode toggle switch */}
                <div className="flex items-center justify-between p-2.5 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setHighQualityMode(!highQualityMode)}
                      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors duration-200 ease-in-out focus:outline-none ${
                        highQualityMode ? "bg-[#00A896]" : "bg-gray-300"
                      }`}
                    >
                      <span
                        className={`pointer-events-none inline-block h-4 w-4 transform rounded-full bg-white shadow-lg ring-0 transition duration-200 ease-in-out ${
                          highQualityMode ? "translate-x-4" : "translate-x-0"
                        }`}
                      />
                    </button>
                    <span className="text-xs font-medium text-[#211D22]">High quality mode</span>
                    <Badge variant="rose" className="text-[9px] py-0 px-1.5 h-4">
                      HD
                    </Badge>
                  </div>
                  <span className="text-[10px] text-[#766E79]">Sub-pixel edge feathering</span>
                </div>

                {/* GENERATE BUTTON (Teal pill button inspired by FitRoom Screenshot 3) */}
                <div className="pt-2">
                  <button
                    type="button"
                    onClick={handleExecuteTryOn}
                    disabled={isGenerating || !personImage}
                    className="w-full py-3.5 px-4 rounded-xl bg-[#00A896] hover:bg-[#008f80] text-white font-semibold text-xs tracking-wide shadow-md transition-all flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    {isGenerating ? (
                      <>
                        <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                        <span>Fitting Garment onto Body...</span>
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-4 h-4" />
                        <span>Generate</span>
                        <span className="text-[10px] opacity-80 font-normal ml-1">
                          | Fast — 1 credit
                        </span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>

        {/* RIGHT PANEL: Large Central Dressing Room Mirror (7 Cols) */}
        <div className="lg:col-span-7 space-y-4">
          <Card className="border-[#E6E0D4] bg-white overflow-hidden shadow-sm">
            {/* Mirror Top Action Bar (Download, Upscale, Delete, View Mode) */}
            <div className="p-3 border-b border-[#E6E0D4] bg-[#FAF7F1] flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                {/* View Mode Tabs: Try-On, Original, Compare */}
                <div className="flex items-center gap-1 bg-white p-0.5 rounded-lg border border-[#E6E0D4]">
                  <button
                    type="button"
                    onClick={() => setViewMode("result")}
                    className={`px-3 py-1 rounded-md text-[11px] font-medium transition-all cursor-pointer ${
                      viewMode === "result"
                        ? "bg-[#842D40] text-white shadow-xs font-semibold"
                        : "text-[#766E79] hover:text-[#211D22]"
                    }`}
                  >
                    <Eye className="w-3 h-3 inline mr-1" />
                    Try-On
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode("original")}
                    className={`px-3 py-1 rounded-md text-[11px] font-medium transition-all cursor-pointer ${
                      viewMode === "original"
                        ? "bg-[#842D40] text-white shadow-xs font-semibold"
                        : "text-[#766E79] hover:text-[#211D22]"
                    }`}
                  >
                    Original
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode("split")}
                    className={`px-3 py-1 rounded-md text-[11px] font-medium transition-all cursor-pointer ${
                      viewMode === "split"
                        ? "bg-[#842D40] text-white shadow-xs font-semibold"
                        : "text-[#766E79] hover:text-[#211D22]"
                    }`}
                  >
                    <Split className="w-3 h-3 inline mr-1" />
                    Compare
                  </button>
                </div>

                <span className="text-[11px] font-medium text-[#766E79] hidden sm:inline truncate max-w-[150px]">
                  Model: <strong className="text-[#211D22]">{personLabel}</strong>
                </span>
              </div>

              {/* Action Buttons: Download, Upscale, Save, Delete */}
              <div className="flex items-center gap-1.5">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleDownloadResult}
                  disabled={!tryOnResult?.result_data_url && !personImage}
                  className="h-8 text-[11px] border-[#D8D1C5] hover:bg-white text-[#211D22] cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5 mr-1" />
                  Download
                </Button>

                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleUpscaleResult}
                  disabled={!tryOnResult?.result_data_url}
                  className={`h-8 text-[11px] border-[#D8D1C5] cursor-pointer ${
                    isUpscaled ? "bg-[#00A896]/10 text-[#00A896] border-[#00A896]" : "text-[#211D22]"
                  }`}
                >
                  <Wand2 className="w-3.5 h-3.5 mr-1" />
                  {isUpscaled ? "HD Enhanced" : "Upscale"}
                </Button>

                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => setShowSaveModal(true)}
                  disabled={!tryOnResult?.result_data_url}
                  className="h-8 text-[11px] border-[#842D40] text-[#842D40] hover:bg-[#842D40]/5 cursor-pointer"
                >
                  <Bookmark className="w-3.5 h-3.5 mr-1" />
                  Save Look
                </Button>
              </div>
            </div>

            {/* Mirror Canvas with Strict 3:4 Aspect Ratio & Anti-Stretch */}
            <div className="relative aspect-[3/4] bg-[#F7F5F0] flex items-center justify-center overflow-hidden select-none">
              {/* Generating Overlay */}
              {isGenerating && (
                <div className="absolute inset-0 bg-white/90 backdrop-blur-xs z-30 flex flex-col items-center justify-center p-6 text-center animate-in fade-in">
                  <div className="w-12 h-12 border-3 border-[#00A896] border-t-transparent rounded-full animate-spin mb-4" />
                  <p className="text-sm font-serif font-semibold text-[#211D22]">
                    Simulating AI Dressing Room Drape
                  </p>
                  <p className="text-xs text-[#766E79] max-w-xs mt-1 animate-pulse">
                    {generationStep}
                  </p>
                </div>
              )}

              {/* View 1: Try-On Result */}
              {viewMode === "result" && (
                <div className="w-full h-full flex items-center justify-center p-3">
                  {tryOnResult?.result_data_url ? (
                    <div className="relative w-full h-full flex items-center justify-center">
                      <img
                        src={tryOnResult.result_data_url}
                        alt="Virtual Try-On Result"
                        className={`w-full h-full object-contain ${
                          isUpscaled ? "contrast-105 saturate-105" : ""
                        }`}
                      />
                      <div className="absolute bottom-3 right-3 text-[10px] text-black/40 font-mono tracking-wider pointer-events-none">
                        FitRoom AI
                      </div>
                    </div>
                  ) : personImage ? (
                    <div className="relative w-full h-full flex items-center justify-center">
                      <img
                        src={personImage}
                        alt="Reference Model"
                        className="w-full h-full object-contain"
                      />
                      <div className="absolute bottom-4 inset-x-6 p-3 rounded-xl bg-black/65 backdrop-blur-xs text-white text-center text-xs">
                        <Sparkles className="w-4 h-4 inline mr-1.5 text-[#00A896]" />
                        Ready to drape: Click <strong className="underline">Generate</strong> to run AI Virtual Try-On
                      </div>
                    </div>
                  ) : (
                    <div className="text-center p-6 text-[#766E79]">
                      <Shirt className="w-10 h-10 mx-auto text-[#D8D1C5] mb-2" />
                      <p className="text-sm font-medium text-[#211D22]">Dressing Room Mirror Waiting</p>
                      <p className="text-xs mt-1">Select a reference model and clothing item</p>
                    </div>
                  )}
                </div>
              )}

              {/* View 2: Original Person Photo */}
              {viewMode === "original" && (
                <div className="w-full h-full flex items-center justify-center p-3">
                  {personImage ? (
                    <img
                      src={personImage}
                      alt="Original Silhouette"
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <p className="text-xs text-[#766E79]">No person photo selected</p>
                  )}
                </div>
              )}

              {/* View 3: Interactive Split-Screen Comparison Slider */}
              {viewMode === "split" && (
                <div className="relative w-full h-full overflow-hidden p-3">
                  {personImage && tryOnResult?.result_data_url ? (
                    <div
                      className="relative w-full h-full flex items-center justify-center cursor-ew-resize"
                      onMouseDown={() => (isDraggingSlider.current = true)}
                      onMouseUp={() => (isDraggingSlider.current = false)}
                      onMouseLeave={() => (isDraggingSlider.current = false)}
                      onMouseMove={(e) => {
                        if (!isDraggingSlider.current) return
                        const rect = e.currentTarget.getBoundingClientRect()
                        const x = Math.max(0, Math.min(e.clientX - rect.left, rect.width))
                        setSliderPos(Math.round((x / rect.width) * 100))
                      }}
                    >
                      {/* Underneath: Original Person */}
                      <img
                        src={personImage}
                        alt="Original"
                        className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                      />

                      {/* Overneath: Clipped Try-On Result */}
                      <div
                        className="absolute inset-0 overflow-hidden pointer-events-none"
                        style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
                      >
                        <img
                          src={tryOnResult.result_data_url}
                          alt="Try-On"
                          className="w-full h-full object-contain"
                        />
                      </div>

                      {/* Vertical Divider Bar */}
                      <div
                        className="absolute top-0 bottom-0 w-0.5 bg-white shadow-lg pointer-events-none z-10"
                        style={{ left: `${sliderPos}%` }}
                      >
                        <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-6 h-6 rounded-full bg-[#00A896] text-white flex items-center justify-center text-[10px] shadow-md border-2 border-white">
                          <Split className="w-3 h-3" />
                        </div>
                      </div>

                      {/* Badges */}
                      <span className="absolute top-4 left-4 px-2 py-0.5 rounded-md bg-black/60 text-white text-[10px] pointer-events-none z-20">
                        Try-On Result
                      </span>
                      <span className="absolute top-4 right-4 px-2 py-0.5 rounded-md bg-black/60 text-white text-[10px] pointer-events-none z-20">
                        Original Photo
                      </span>
                    </div>
                  ) : (
                    <div className="text-center p-6 text-[#766E79] flex flex-col items-center justify-center h-full">
                      <Info className="w-8 h-8 text-[#D8D1C5] mb-2" />
                      <p className="text-xs">
                        Generate a try-on result first to enable Before & After comparison.
                      </p>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Mirror Diagnostics & Guarantee Footer */}
            <div className="p-3.5 bg-white border-t border-[#E6E0D4] space-y-2">
              {errorMsg && (
                <div className="p-2.5 rounded-lg bg-red-50 border border-red-200 text-red-700 text-xs flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <AlertCircle className="w-4 h-4 shrink-0" />
                    <span>{errorMsg}</span>
                  </div>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={handleExecuteTryOn}
                    className="h-6 text-[10px] text-red-800 underline"
                  >
                    Retry
                  </Button>
                </div>
              )}

              <div className="flex items-center justify-between text-xs">
                <div>
                  {tryOnResult?.diagnostics ? (
                    <p className="text-[11px] text-[#766E79]">
                      Inference runtime:{" "}
                      <strong className="text-[#211D22]">
                        {tryOnResult.diagnostics.runtime_ms} ms
                      </strong>{" "}
                      • Engine:{" "}
                      <strong className="text-[#211D22]">
                        {tryOnResult.diagnostics.engine}
                      </strong>{" "}
                      • Pose keypoints:{" "}
                      <strong className="text-[#211D22]">
                        {tryOnResult.diagnostics.keypoints_detected}
                      </strong>
                    </p>
                  ) : (
                    <p className="text-[11px] text-[#766E79]">
                      Dual-engine neural cloth transfer & forearm occlusion recovery ready
                    </p>
                  )}
                </div>

                <Badge variant="outline" className="text-[10px] border-[#D8D1C5]">
                  {fittingMode === "single" ? "Single Clothes Mode" : "Top & Bottom Mode"}
                </Badge>
              </div>

              <p className="text-[10px] text-[#766E79] leading-relaxed border-t border-[#FAF7F1] pt-2">
                <ShieldCheck className="w-3 h-3 inline mr-1 text-[#00A896]" />
                <strong>Atelier Dressing Room Guarantee:</strong> Real opaque cloth transfer with
                forearm skin occlusion preservation. No fake transparent overlays.
              </p>
            </div>
          </Card>
        </div>
      </div>

      {/* GARMENT CATALOGUE & WARDROBE BROWSER */}
      <Card className="border-[#E6E0D4] bg-white shadow-xs">
        <CardHeader className="pb-3 border-b border-[#F4EFE6]">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <span className="font-serif font-semibold text-base text-[#211D22]">
                Garment Catalogue & Studio Wardrobe
              </span>
              <p className="text-xs text-[#766E79]">
                Browse isolated clothing items, filter by category, and tap any garment to try on in the mirror
              </p>
            </div>

            {/* Search Input */}
            <div className="relative w-full sm:w-64">
              <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-[#766E79]" />
              <input
                type="text"
                placeholder="Search garments..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full pl-8 pr-3 py-1.5 text-xs border border-[#E6E0D4] rounded-xl focus:outline-none focus:ring-1 focus:ring-[#842D40]"
              />
            </div>
          </div>

          {/* Category Filter Tabs */}
          <div className="flex items-center gap-1.5 overflow-x-auto pt-3 no-scrollbar">
            {CATEGORY_TABS.map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setActiveCategory(tab)}
                className={`px-3 py-1 rounded-full text-xs font-medium transition-all shrink-0 cursor-pointer ${
                  activeCategory === tab
                    ? "bg-[#842D40] text-white shadow-xs font-semibold"
                    : "bg-[#FAF7F1] text-[#766E79] hover:text-[#211D22] border border-[#E6E0D4]"
                }`}
              >
                {tab}
              </button>
            ))}
          </div>
        </CardHeader>

        <CardContent className="p-4">
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
            {filteredWardrobe.map((item) => {
              const isSelected =
                fittingMode === "single"
                  ? singleGarment?.id === item.id
                  : topGarment?.id === item.id || bottomGarment?.id === item.id

              return (
                <div
                  key={item.id}
                  onClick={() => handleQuickSelectDemoItem(item)}
                  className={`group relative rounded-xl border overflow-hidden cursor-pointer bg-white transition-all ${
                    isSelected
                      ? "border-[#00A896] ring-2 ring-[#00A896]/30 shadow-xs"
                      : "border-[#E6E0D4] hover:border-[#842D40]/50"
                  }`}
                >
                  <div className="aspect-[3/4] bg-[#FAF7F1] p-2 flex items-center justify-center overflow-hidden">
                    <img
                      src={item.image}
                      alt={item.name}
                      className="max-h-full max-w-full object-contain group-hover:scale-105 transition-transform"
                    />
                  </div>
                  <div className="p-2 border-t border-[#F4EFE6]">
                    <p className="text-[11px] font-semibold text-[#211D22] truncate leading-tight">
                      {item.name}
                    </p>
                    <div className="flex items-center justify-between text-[10px] text-[#766E79] mt-0.5">
                      <span>{item.category}</span>
                      <span className="italic">{item.color}</span>
                    </div>
                  </div>
                </div>
              )
            })}
          </div>
        </CardContent>
      </Card>

      {/* DEDICATED GARMENT UPLOAD & PREPARATION MODAL (Step A & Step B Workflow) */}
      {showUploadModal && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-xs z-50 flex items-center justify-center p-4 animate-in fade-in">
          <div className="bg-white rounded-2xl max-w-xl w-full border border-[#E6E0D4] p-6 shadow-2xl space-y-4">
            <div className="flex items-center justify-between border-b border-[#E6E0D4] pb-3">
              <div>
                <h3 className="font-serif text-base font-semibold text-[#211D22]">
                  Garment Upload & Preparation Pipeline
                </h3>
                <p className="text-xs text-[#766E79]">
                  Isolate garment from background and generate clean alpha cutout before try-on
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowUploadModal(false)}
                className="text-[#766E79] hover:text-[#211D22] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* Step A: Garment Upload & Category */}
            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-medium text-[#211D22] mb-1">
                    Garment Name
                  </label>
                  <input
                    type="text"
                    placeholder="e.g. Belted Trench Coat Dress"
                    value={uploadedGarmentName}
                    onChange={(e) => setUploadedGarmentName(e.target.value)}
                    className="w-full px-3 py-2 text-xs border border-[#E6E0D4] rounded-lg focus:outline-none focus:ring-1 focus:ring-[#842D40]"
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-[#211D22] mb-1">
                    Garment Category
                  </label>
                  <select
                    value={uploadCategory}
                    onChange={(e) => handleCategoryChangeInModal(e.target.value)}
                    className="w-full px-3 py-2 text-xs border border-[#E6E0D4] rounded-lg bg-white focus:outline-none focus:ring-1 focus:ring-[#842D40]"
                  >
                    <option value="upper_body">Upper-body (Tops, Shirts, Polos)</option>
                    <option value="lower_body">Lower-body (Trousers, Pants, Skirts)</option>
                    <option value="dress">Dresses & Full-body Garments</option>
                    <option value="outerwear">Outerwear (Coats, Jackets)</option>
                  </select>
                </div>
              </div>

              {/* Upload Drop Zone or File Picker */}
              {!uploadedOriginalUrl ? (
                <div
                  onClick={() => garmentFileInputRef.current?.click()}
                  className="border-2 border-dashed border-[#D8D1C5] hover:border-[#842D40] rounded-xl p-8 text-center cursor-pointer bg-[#FAF7F1] transition-colors"
                >
                  <input
                    ref={garmentFileInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={handleGarmentFileSelected}
                  />
                  <Upload className="w-8 h-8 text-[#842D40]/60 mx-auto mb-2" />
                  <p className="text-xs font-medium text-[#211D22]">
                    Click to upload garment photo from your device
                  </p>
                  <p className="text-[11px] text-[#766E79] mt-1">
                    Supports clean product photos or flat lays (PNG, JPG, WEBP)
                  </p>
                </div>
              ) : (
                /* Step B: SIDE-BY-SIDE VERIFICATION: Original vs Prepared Cutout */
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    {/* Original Photo */}
                    <div className="border border-[#E6E0D4] rounded-xl p-2 bg-[#FAF7F1] text-center">
                      <span className="text-[10px] font-semibold text-[#766E79] uppercase block mb-1">
                        Original Photo
                      </span>
                      <div className="h-44 flex items-center justify-center overflow-hidden">
                        <img
                          src={uploadedOriginalUrl}
                          alt="Original garment"
                          className="max-h-full max-w-full object-contain"
                        />
                      </div>
                    </div>

                    {/* Prepared Cutout with Alpha Channel */}
                    <div className="border border-[#00A896] rounded-xl p-2 bg-[radial-gradient(#e5e7eb_1px,transparent_1px)] [background-size:12px_12px] text-center relative">
                      <span className="text-[10px] font-semibold text-[#00A896] uppercase block mb-1">
                        Prepared Cutout (Alpha)
                      </span>
                      <div className="h-44 flex items-center justify-center overflow-hidden">
                        {isProcessingPrep ? (
                          <div className="flex flex-col items-center justify-center">
                            <div className="w-6 h-6 border-2 border-[#00A896] border-t-transparent rounded-full animate-spin mb-2" />
                            <span className="text-[10px] text-[#766E79]">Extracting silhouette...</span>
                          </div>
                        ) : uploadPrepResult?.prepared_data_url ? (
                          <img
                            src={uploadPrepResult.prepared_data_url}
                            alt="Prepared garment"
                            className="max-h-full max-w-full object-contain drop-shadow-md"
                          />
                        ) : (
                          <span className="text-xs text-red-600">Preparation failed</span>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Preprocessor Diagnostics & Validation */}
                  {uploadPrepResult && (
                    <div className="p-3 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] text-[11px] flex items-center justify-between">
                      <div>
                        <span className="text-[#211D22] font-semibold">
                          {uploadPrepResult.validation?.message || "Silhouette isolated successfully"}
                        </span>
                        <p className="text-[10px] text-[#766E79] mt-0.5">
                          Dominant: {uploadPrepResult.dominant_color?.name} • Aspect Ratio:{" "}
                          {uploadPrepResult.aspect_ratio}
                        </p>
                      </div>
                      <Badge variant="sage" className="text-[10px]">
                        Ready for Drape
                      </Badge>
                    </div>
                  )}

                  {/* Replace Button */}
                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={() => {
                        setUploadedOriginalUrl(null)
                        setUploadPrepResult(null)
                      }}
                      className="text-xs text-[#842D40] hover:underline"
                    >
                      Choose different photo
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Modal Actions */}
            <div className="flex items-center justify-end gap-2 pt-3 border-t border-[#E6E0D4]">
              <Button
                variant="outline"
                size="sm"
                onClick={() => setShowUploadModal(false)}
                className="text-xs border-[#D8D1C5]"
              >
                Cancel
              </Button>
              <Button
                variant="burgundy"
                size="sm"
                onClick={handleConfirmPreparedGarment}
                disabled={!uploadedOriginalUrl || isProcessingPrep}
                className="text-xs font-semibold"
              >
                Use Prepared Garment
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* SAVE LOOK MODAL DIALOG */}
      {showSaveModal && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-xs z-50 flex items-center justify-center p-4 animate-in fade-in">
          <div className="bg-white rounded-2xl max-w-md w-full border border-[#E6E0D4] p-6 shadow-xl space-y-4">
            <div className="flex items-center justify-between border-b border-[#E6E0D4] pb-3">
              <h3 className="font-serif text-base font-semibold text-[#211D22]">
                Save Dressing Room Look
              </h3>
              <button
                type="button"
                onClick={() => setShowSaveModal(false)}
                className="text-[#766E79] hover:text-[#211D22] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-3">
              <label className="block text-xs font-medium text-[#211D22]">
                Name Your Look
                <input
                  type="text"
                  placeholder="e.g. Classic Trench Coat Silhouette"
                  value={lookNameInput}
                  onChange={(e) => setLookNameInput(e.target.value)}
                  className="mt-1.5 w-full px-3 py-2 text-xs border border-[#E6E0D4] rounded-lg focus:outline-none focus:ring-1 focus:ring-[#842D40]"
                />
              </label>

              {saveSuccessMsg && (
                <div className="p-2.5 rounded-lg bg-green-50 border border-green-200 text-green-700 text-xs">
                  {saveSuccessMsg}
                </div>
              )}
            </div>

            <div className="flex items-center justify-end gap-2 pt-3 border-t border-[#E6E0D4]">
              <Button
                variant="outline"
                size="sm"
                onClick={() => setShowSaveModal(false)}
                className="text-xs border-[#D8D1C5]"
              >
                Cancel
              </Button>
              <Button
                variant="burgundy"
                size="sm"
                onClick={handleSaveCurrentLook}
                disabled={isSavingLook}
                className="text-xs font-semibold"
              >
                {isSavingLook ? "Saving..." : "Save to Archive"}
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* SAVED LOOKS DRAWER */}
      {showLooksDrawer && (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-xs z-50 flex justify-end animate-in fade-in">
          <div className="w-full max-w-md bg-white h-full shadow-2xl p-6 overflow-y-auto space-y-6">
            <div className="flex items-center justify-between border-b border-[#E6E0D4] pb-4">
              <div>
                <h3 className="font-serif text-lg font-semibold text-[#211D22]">
                  My Saved Looks
                </h3>
                <p className="text-xs text-[#766E79]">
                  {savedLooks.length} saved dressing room simulation{savedLooks.length !== 1 ? "s" : ""}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowLooksDrawer(false)}
                className="p-1 rounded-md text-[#766E79] hover:text-[#211D22] cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {savedLooks.length === 0 ? (
              <div className="text-center py-12 text-[#766E79]">
                <Bookmark className="w-10 h-10 mx-auto text-[#D8D1C5] mb-2" />
                <p className="text-sm font-medium text-[#211D22]">No saved looks yet</p>
                <p className="text-xs mt-1">
                  Try on garments in the dressing room mirror and click "Save Look".
                </p>
              </div>
            ) : (
              <div className="space-y-4">
                {savedLooks.map((look) => (
                  <div
                    key={look.id}
                    className="border border-[#E6E0D4] rounded-2xl overflow-hidden bg-[#FDFBF7] shadow-xs hover:border-[#842D40]/40 transition-all"
                  >
                    <div className="aspect-[3/4] bg-[#F7F5F0] overflow-hidden relative">
                      <img
                        src={look.result_data_url}
                        alt={look.name}
                        className="w-full h-full object-contain"
                      />
                    </div>
                    <div className="p-3 bg-white flex items-center justify-between">
                      <div>
                        <h4 className="text-xs font-semibold text-[#211D22]">{look.name}</h4>
                        <p className="text-[10px] text-[#766E79]">
                          {look.items?.length || 1} item(s) •{" "}
                          {new Date(look.created_at).toLocaleDateString()}
                        </p>
                      </div>
                      <div className="flex items-center gap-1">
                        <Button
                          variant="outline"
                          size="sm"
                          onClick={() => handleReopenLook(look)}
                          className="text-[11px] h-7 border-[#842D40] text-[#842D40] hover:bg-[#842D40]/5"
                        >
                          Reopen
                        </Button>
                        <button
                          type="button"
                          onClick={() => handleDeleteLook(look.id)}
                          className="p-1.5 rounded-lg text-[#766E79] hover:text-red-600"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
