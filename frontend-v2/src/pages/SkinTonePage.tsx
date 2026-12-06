import React, { useState, useRef, useEffect } from "react"
import { Link } from "react-router-dom"
import {
  Sun,
  Palette,
  Sparkles,
  Upload,
  Camera,
  AlertTriangle,
  Info,
  RefreshCw,
  X,
  Laptop,
  Check,
  CheckCircle2,
  Copy,
  Sliders,
  ShieldCheck,
  Loader2,
  ArrowRight,
} from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { Modal } from "../components/ui/dialog"
import { fetchSampleImage, fileToDataUrl, runSkinToneAnalysis, triggerDesktopCapture } from "../services/api"
import { useAuth } from "../context/AuthContext"
import { saveSkinToneAnalysisResult, getLatestSkinToneAnalysis } from "../services/analysisService"
import type { SkinToneInfo, FaceShapeInfo } from "../types/profile"

// Standard 6-tier dermatological phototype scale based on Chardon et al.
const ITA_SCALE_SEGMENTS = [
  { label: "Dark", range: "≤ -30°", color: "#3B2219", text: "Deep" },
  { label: "Brown", range: "-30° to 10°", color: "#663B2A", text: "Rich" },
  { label: "Tan", range: "10° to 28°", color: "#9E694D", text: "Olive" },
  { label: "Intermediate", range: "28° to 41°", color: "#C68C68", text: "Medium" },
  { label: "Light", range: "41° to 55°", color: "#E0AA84", text: "Fair" },
  { label: "Very Light", range: "> 55°", color: "#F7CEB1", text: "Porcelain" },
]

export const SkinTonePage: React.FC = () => {
  const { user, isAuthenticated, isConfigured } = useAuth()

  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [loadingMessage, setLoadingMessage] = useState("Analyzing visible skin tone...")
  const [error, setError] = useState<string | null>(null)
  const [copiedHex, setCopiedHex] = useState(false)

  // Persistence state
  const [saveStatus, setSaveStatus] = useState<"idle" | "saving" | "saved" | "error">("idle")
  const [saveError, setSaveError] = useState<string | null>(null)
  const [savedAt, setSavedAt] = useState<string | null>(null)

  // Results state
  const [skinToneResult, setSkinToneResult] = useState<SkinToneInfo | null>(null)
  const [faceShapeResult, setFaceShapeResult] = useState<FaceShapeInfo | null>(null)
  const [qualityResult, setQualityResult] = useState<any>(null)

  // Hydrate existing saved analysis if user is authenticated and has previous record
  useEffect(() => {
    let isMounted = true
    async function loadExistingSkinTone() {
      if (isAuthenticated && user && isConfigured && !skinToneResult) {
        try {
          const { result, error: fetchErr } = await getLatestSkinToneAnalysis(user.id)
          if (fetchErr) {
            console.warn("Could not fetch existing skin tone analysis:", fetchErr)
            return
          }
          if (isMounted && result && result.raw_output) {
            const raw = result.raw_output as any
            if (raw.individual_typology_angle || raw.cielab) {
              setSkinToneResult(raw as SkinToneInfo)
              if (raw.quality) setQualityResult(raw.quality)
              if (result.measurements?.face_shape) setFaceShapeResult(result.measurements.face_shape)
              setSaveStatus("saved")
              setSavedAt(result.created_at)
            }
          }
        } catch (e) {
          console.warn("Error loading saved skin tone:", e)
        }
      }
    }
    loadExistingSkinTone()
    return () => {
      isMounted = false
    }
  }, [isAuthenticated, user, isConfigured])

  // WebCam Modal state
  const [webcamOpen, setWebcamOpen] = useState(false)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
      setError("Please upload a valid JPG, PNG, or WEBP portrait.")
      return
    }

    try {
      const dataUrl = await fileToDataUrl(file)
      setImageDataUrl(dataUrl)
      setError(null)
      setSkinToneResult(null)
    } catch {
      setError("Failed to read image file.")
    }
    e.target.value = ""
  }

  const handleLoadSample = async (sampleName: string = "portrait") => {
    setLoading(true)
    setLoadingMessage(`Loading test portrait ${sampleName}...`)
    setError(null)
    try {
      const resp = await fetchSampleImage("face", sampleName)
      if (resp.ok && resp.data_url) {
        setImageDataUrl(resp.data_url)
        setSkinToneResult(null)
      } else {
        setError(resp.error || "Could not load sample portrait.")
      }
    } catch (err: any) {
      setError(err.message || "Sample load failed.")
    } finally {
      setLoading(false)
    }
  }

  const handleStartWebcam = async () => {
    setWebcamOpen(true)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
    } catch (err: any) {
      setError(`Browser camera access error: ${err.message}. Try desktop camera or file upload.`)
      setWebcamOpen(false)
    }
  }

  const handleSnapWebcam = () => {
    if (!videoRef.current) return
    const video = videoRef.current
    const canvas = document.createElement("canvas")
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480
    const ctx = canvas.getContext("2d")
    if (ctx) {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
      const dataUrl = canvas.toDataURL("image/jpeg", 0.92)
      setImageDataUrl(dataUrl)
      setSkinToneResult(null)
      setError(null)
    }
    handleCloseWebcam()
  }

  const handleCloseWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
    setWebcamOpen(false)
  }

  const handleTriggerDesktopCamera = async () => {
    setLoading(true)
    setLoadingMessage("Opening desktop camera. Center your face and press SPACE to capture...")
    setError(null)
    try {
      const resp = await triggerDesktopCapture("face")
      if (resp.ok && resp.data_url) {
        setImageDataUrl(resp.data_url)
        setSkinToneResult(null)
      } else {
        setError(resp.message || "Desktop capture was cancelled or failed.")
      }
    } catch (err: any) {
      setError(`Desktop camera error: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  const handleRunAnalysis = async () => {
    if (!imageDataUrl) {
      setError("Please upload a photo or capture a portrait first.")
      return
    }

    setLoading(true)
    setLoadingMessage("Extracting facial skin regions & computing CIELAB / ITA° colorimetry...")
    setError(null)
    setSaveError(null)

    try {
      const resp = await runSkinToneAnalysis(imageDataUrl)
      if (resp.ok && resp.skin_tone) {
        setSkinToneResult(resp.skin_tone)
        if (resp.face_shape) setFaceShapeResult(resp.face_shape)
        if (resp.quality) setQualityResult(resp.quality)

        // Persist to Supabase if authenticated
        if (isAuthenticated && user && isConfigured) {
          setSaveStatus("saving")
          const { result, error: saveErr } = await saveSkinToneAnalysisResult({
            userId: user.id,
            skinTone: resp.skin_tone,
            faceShape: resp.face_shape,
            quality: resp.quality,
          })
          if (saveErr) {
            console.error("Failed to save skin tone analysis:", saveErr)
            setSaveStatus("error")
            setSaveError(`Analysis succeeded, but database save failed: ${saveErr.message}`)
          } else if (result) {
            setSaveStatus("saved")
            setSavedAt(result.created_at)
          }
        } else {
          setSaveStatus("idle")
        }
      } else {
        setError(resp.error || "Unable to extract skin tone. Ensure your face is clearly visible.")
      }
    } catch (err: any) {
      setError(`Analysis error: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  const handleManualSave = async () => {
    if (!skinToneResult || !isAuthenticated || !user) return
    setSaveStatus("saving")
    setSaveError(null)
    const { result, error: saveErr } = await saveSkinToneAnalysisResult({
      userId: user.id,
      skinTone: skinToneResult,
      faceShape: faceShapeResult,
      quality: qualityResult,
    })
    if (saveErr) {
      console.error("Failed to save skin tone analysis:", saveErr)
      setSaveStatus("error")
      setSaveError(`Saving to Supabase failed: ${saveErr.message}`)
    } else if (result) {
      setSaveStatus("saved")
      setSavedAt(result.created_at)
    }
  }

  const copyToClipboard = (text: string) => {
    navigator.clipboard.writeText(text)
    setCopiedHex(true)
    setTimeout(() => setCopiedHex(false), 2000)
  }

  const representativeHex = skinToneResult?.representative_rgb?.hex || "#D9A080"
  const itaDeg = skinToneResult?.individual_typology_angle?.ita_deg ?? 39.5
  const itaCategory = skinToneResult?.individual_typology_angle?.category || "Intermediate"
  const palette = skinToneResult?.palette

  return (
    <div className="space-y-10 animate-in fade-in duration-300">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-[#E6E0D4] pb-6">
        <SectionHeading
          title="Visible Skin-Tone & Colorimetry Atelier"
          subtitle="Objective CIELAB and Individual Typology Angle (ITA°) estimation for personalized fashion palette curation."
        />
        <div className="flex items-center gap-2">
          <Badge variant="rose" className="gap-1.5 py-1 px-3">
            <Sun className="w-3.5 h-3.5 text-[#842D40]" />
            Photometric Analysis
          </Badge>
          <Badge variant="sage" className="gap-1.5 py-1 px-3">
            <ShieldCheck className="w-3.5 h-3.5 text-[#588157]" />
            Ethical AI
          </Badge>
        </div>
      </div>

      {/* Error banner */}
      {error && (
        <div className="p-4 rounded-xl bg-[#FDF2F2] border border-[#F8B4B4] text-[#842D40] text-sm flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5 text-[#842D40]" />
          <div className="flex-1">
            <p className="font-medium">Analysis Note</p>
            <p className="text-xs text-[#766E79] mt-0.5">{error}</p>
          </div>
          <button onClick={() => setError(null)} className="text-[#842D40] hover:opacity-75">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Preparation Guidance & Tips */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="p-4 rounded-xl border border-[#E6E0D4] bg-white flex items-start gap-3 shadow-xs">
          <div className="w-8 h-8 rounded-lg bg-[#ECE7FD] flex items-center justify-center text-[#4F3C88] shrink-0">
            <Sun className="w-4 h-4" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-[#211D22]">Diffuse Natural Daylight</h4>
            <p className="text-xs text-[#766E79] mt-1 leading-relaxed">
              Facing an indirect window provides neutral CRI lighting, avoiding yellow lamp tints or heavy cast shadows.
            </p>
          </div>
        </div>

        <div className="p-4 rounded-xl border border-[#E6E0D4] bg-white flex items-start gap-3 shadow-xs">
          <div className="w-8 h-8 rounded-lg bg-[#FAF0E6] flex items-center justify-center text-[#842D40] shrink-0">
            <Sparkles className="w-4 h-4" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-[#211D22]">Clean, Bare Skin</h4>
            <p className="text-xs text-[#766E79] mt-1 leading-relaxed">
              Heavy foundation or bronzer alters visible surface chromaticity. Forehead and inner cheeks provide baseline reads.
            </p>
          </div>
        </div>

        <div className="p-4 rounded-xl border border-[#E6E0D4] bg-white flex items-start gap-3 shadow-xs">
          <div className="w-8 h-8 rounded-lg bg-[#EBF5EE] flex items-center justify-center text-[#588157] shrink-0">
            <Info className="w-4 h-4" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-[#211D22]">Frontal Optical Axis</h4>
            <p className="text-xs text-[#766E79] mt-1 leading-relaxed">
              Hold camera at eye level within ±15° frontal alignment to minimize specular sheen or asymmetric facial falloff.
            </p>
          </div>
        </div>
      </div>

      {/* Main Studio Workspace: 2-column on desktop */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column: Image Input & Capture (5 cols) */}
        <div className="lg:col-span-5 space-y-6">
          <Card className="border-[#E6E0D4] bg-white shadow-xs">
            <CardHeader className="pb-4">
              <div className="flex items-center justify-between">
                <Badge variant="rose">Input Portrait</Badge>
                <Badge variant={imageDataUrl ? "ready" : "outline"}>
                  {imageDataUrl ? "Portrait Ready" : "Awaiting Image"}
                </Badge>
              </div>
              <CardTitle className="mt-2 text-xl">High-Fidelity Portrait Scan</CardTitle>
              <CardDescription>
                Upload or capture a clear face photo under even lighting.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              {/* Preview Box */}
              <div className="aspect-[4/3] rounded-xl border border-dashed border-[#E6E0D4] bg-[#FAF7F1] flex items-center justify-center overflow-hidden relative group">
                {imageDataUrl ? (
                  <>
                    <img src={imageDataUrl} alt="Portrait preview" className="w-full h-full object-contain" />
                    <button
                      onClick={() => {
                        setImageDataUrl(null)
                        setSkinToneResult(null)
                      }}
                      className="absolute top-2.5 right-2.5 p-1.5 rounded-full bg-black/60 text-white hover:bg-black transition-colors"
                      title="Remove image"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </>
                ) : (
                  <div className="text-center p-6 text-[#766E79]">
                    <Palette className="w-10 h-10 mx-auto text-[#C5BAF3] mb-2" />
                    <p className="text-sm font-medium text-[#211D22]">No Portrait Loaded</p>
                    <p className="text-xs mt-1">Upload an image or use your browser webcam</p>
                  </div>
                )}
              </div>

              {/* Action Buttons */}
              <div className="grid grid-cols-2 gap-2 pt-2">
                <input
                  type="file"
                  ref={fileInputRef}
                  accept="image/jpeg,image/png,image/webp"
                  className="hidden"
                  onChange={handleFileUpload}
                />
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => fileInputRef.current?.click()}
                  className="w-full border-[#E6E0D4] hover:bg-[#FAF7F1]"
                >
                  <Upload className="w-3.5 h-3.5 mr-1.5 text-[#842D40]" />
                  Upload Photo
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleStartWebcam}
                  className="w-full border-[#E6E0D4] hover:bg-[#FAF7F1]"
                >
                  <Camera className="w-3.5 h-3.5 mr-1.5 text-[#842D40]" />
                  Browser Cam
                </Button>
              </div>

              {/* Quick actions & samples */}
              <div className="flex items-center justify-between text-xs pt-2 border-t border-[#E6E0D4]/60">
                <div className="flex items-center gap-2">
                  <span className="text-[#766E79]">Sample:</span>
                  <button
                    type="button"
                    onClick={() => handleLoadSample("portrait")}
                    className="text-[#842D40] hover:underline font-medium"
                  >
                    Portrait (Warm)
                  </button>
                  <span className="text-[#E6E0D4]">|</span>
                  <button
                    type="button"
                    onClick={() => handleLoadSample("lena")}
                    className="text-[#842D40] hover:underline font-medium"
                  >
                    Lena (Cool)
                  </button>
                </div>
                <button
                  type="button"
                  onClick={handleTriggerDesktopCamera}
                  className="text-[#766E79] hover:text-[#211D22] flex items-center gap-1 font-medium"
                >
                  <Laptop className="w-3 h-3" /> Desktop
                </button>
              </div>

              {/* Run Button */}
              <Button
                onClick={handleRunAnalysis}
                disabled={loading || !imageDataUrl}
                variant="burgundy"
                size="lg"
                className="w-full mt-2"
              >
                {loading ? (
                  <>
                    <RefreshCw className="w-4 h-4 mr-2 animate-spin" />
                    {loadingMessage}
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4 mr-2" />
                    Analyze Visible Skin Tone
                  </>
                )}
              </Button>
            </CardContent>
          </Card>
        </div>

        {/* Right Column: Colorimetric Results & Palette Curation (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          {skinToneResult && skinToneResult.success ? (
            <div className="space-y-6 animate-in fade-in duration-300">
              {/* Supabase Persistence Status Banner */}
              {saveStatus === "saved" && (
                <div className="p-4 rounded-xl bg-[#EBF5EE] border border-[#B7E4C7] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-[#2D5A27] shadow-xs">
                  <div className="flex items-center gap-2.5">
                    <CheckCircle2 className="w-5 h-5 text-[#588157] shrink-0" />
                    <div>
                      <p className="font-semibold text-sm">Persisted to Your Supabase Style Profile</p>
                      <p className="text-xs text-[#588157]/80">
                        Active dermatological colorimetry saved for your verified account
                        {savedAt ? ` (${new Date(savedAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })})` : ""}.
                      </p>
                    </div>
                  </div>
                  <Link to="/my-style">
                    <Button size="sm" variant="outline" className="bg-white border-[#B7E4C7] text-[#2D5A27] hover:bg-[#FAF7F1] text-xs h-8 gap-1.5 shadow-2xs">
                      View in My Style Studio
                      <ArrowRight className="w-3.5 h-3.5" />
                    </Button>
                  </Link>
                </div>
              )}

              {saveStatus === "saving" && (
                <div className="p-4 rounded-xl bg-[#FAF0E6] border border-[#E6E0D4] flex items-center gap-3 text-[#842D40] shadow-xs">
                  <Loader2 className="w-5 h-5 animate-spin shrink-0 text-[#842D40]" />
                  <p className="text-sm font-medium">Saving skin tone & palette recommendations to Supabase...</p>
                </div>
              )}

              {saveStatus === "error" && (
                <div className="p-4 rounded-xl bg-[#FDF2F2] border border-[#F8B4B4] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-[#842D40] shadow-xs">
                  <div className="flex items-start gap-2.5">
                    <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5 text-[#842D40]" />
                    <div>
                      <p className="font-semibold text-sm">Database Save Error</p>
                      <p className="text-xs text-[#842D40]/80 mt-0.5">{saveError || "Failed to persist to Supabase."}</p>
                    </div>
                  </div>
                  <Button size="sm" variant="burgundy" onClick={handleManualSave} className="text-xs h-8">
                    Retry Save
                  </Button>
                </div>
              )}

              {!isAuthenticated && (
                <div className="p-3.5 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] flex items-center justify-between gap-3 text-[#766E79] text-xs shadow-xs">
                  <div className="flex items-center gap-2">
                    <Info className="w-4 h-4 text-[#842D40] shrink-0" />
                    <span>Guest Session: Analysis is held in local memory. Sign in to permanently sync this skin tone with your My Style profile.</span>
                  </div>
                </div>
              )}

              {/* Primary Colorimetric Swatch & ITA Category */}
              <Card className="border-[#E6E0D4] bg-white overflow-hidden shadow-xs">
                <div className="p-6 flex flex-col sm:flex-row items-center gap-6 border-b border-[#E6E0D4]">
                  {/* Big Color Swatch */}
                  <div className="relative shrink-0">
                    <div
                      className="w-24 h-24 sm:w-28 sm:h-28 rounded-2xl shadow-md border-2 border-white ring-1 ring-[#E6E0D4] transition-transform hover:scale-105 duration-200"
                      style={{ backgroundColor: representativeHex }}
                    />
                    <button
                      onClick={() => copyToClipboard(representativeHex)}
                      className="absolute -bottom-2 -right-2 p-1.5 rounded-full bg-white border border-[#E6E0D4] shadow-xs text-[#766E79] hover:text-[#211D22] transition-colors"
                      title="Copy hex code"
                    >
                      {copiedHex ? <Check className="w-3.5 h-3.5 text-[#588157]" /> : <Copy className="w-3.5 h-3.5" />}
                    </button>
                  </div>

                  {/* Classification Summary */}
                  <div className="flex-1 text-center sm:text-left space-y-1.5">
                    <div className="flex flex-wrap items-center justify-center sm:justify-start gap-2">
                      <Badge variant="rose" className="text-xs px-2.5 py-0.5">
                        {itaCategory} Tone
                      </Badge>
                      <Badge variant="outline" className="text-xs font-mono">
                        ITA: {itaDeg > 0 ? `+${itaDeg.toFixed(1)}°` : `${itaDeg.toFixed(1)}°`}
                      </Badge>
                      <Badge variant="sage" className="text-xs">
                        {skinToneResult.undertone?.indicative_undertone || "Neutral Undertone"}
                      </Badge>
                      {faceShapeResult?.category && (
                        <Badge variant="outline" className="text-xs capitalize text-[#4F3C88] bg-[#ECE7FD] border-[#D9D0FA]">
                          {faceShapeResult.category} Face Shape
                        </Badge>
                      )}
                    </div>

                    <h3 className="font-serif text-2xl font-semibold text-[#211D22] tracking-tight">
                      Representative Color: <span className="font-mono text-[#842D40]">{representativeHex.toUpperCase()}</span>
                    </h3>
                    <p className="text-xs text-[#766E79] leading-relaxed">
                      {skinToneResult.individual_typology_angle?.description || "Dermatological typology measurement."}
                    </p>
                  </div>
                </div>

                {/* 6-Stage Dermatological ITA Scale Visualizer */}
                <div className="p-6 bg-[#FAF7F1]/60 space-y-3">
                  <div className="flex items-center justify-between text-xs font-medium text-[#766E79]">
                    <span>Dermatological ITA° Scale (Chardon et al.)</span>
                    <span className="font-mono text-[11px]">Measured: {itaDeg.toFixed(1)}°</span>
                  </div>

                  {/* Gradient / Discrete scale bar */}
                  <div className="grid grid-cols-6 gap-1.5 h-6 rounded-lg overflow-hidden p-1 bg-white border border-[#E6E0D4]">
                    {ITA_SCALE_SEGMENTS.map((seg) => {
                      const isCurrent = seg.label.toLowerCase() === itaCategory.toLowerCase()
                      return (
                        <div
                          key={seg.label}
                          className="h-full rounded flex items-center justify-center relative transition-all duration-200"
                          style={{
                            backgroundColor: seg.color,
                            opacity: isCurrent ? 1.0 : 0.45,
                            boxShadow: isCurrent ? "0 0 0 2px #842D40" : "none",
                          }}
                          title={`${seg.label} (${seg.range})`}
                        >
                          {isCurrent && (
                            <div className="w-2 h-2 rounded-full bg-white shadow-xs animate-ping" />
                          )}
                        </div>
                      )
                    })}
                  </div>

                  <div className="grid grid-cols-6 text-[10px] text-center text-[#766E79] font-medium pt-0.5">
                    {ITA_SCALE_SEGMENTS.map((seg) => (
                      <span
                        key={seg.label}
                        className={seg.label.toLowerCase() === itaCategory.toLowerCase() ? "text-[#842D40] font-bold" : ""}
                      >
                        {seg.label}
                      </span>
                    ))}
                  </div>
                </div>
              </Card>

              {/* Technical Colorimetry & Quality Breakdown (2 columns) */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {/* CIELAB Parameters */}
                <Card className="border-[#E6E0D4] bg-white shadow-xs">
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm font-semibold flex items-center gap-1.5">
                      <Sliders className="w-4 h-4 text-[#842D40]" />
                      CIELAB Color Coordinates
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-2 text-xs">
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">L* (Lightness / Reflectance)</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {skinToneResult.cielab?.L.toFixed(2) || "—"} / 100
                      </span>
                    </div>
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">a* (Red / Green Axis)</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {skinToneResult.cielab?.a.toFixed(2) || "—"}
                      </span>
                    </div>
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">b* (Yellow / Blue Axis)</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {skinToneResult.cielab?.b.toFixed(2) || "—"}
                      </span>
                    </div>
                    <div className="flex items-center justify-between py-1">
                      <span className="text-[#766E79]">Hue Angle (h°) / Chroma</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {skinToneResult.undertone?.hue_angle_deg}° / {skinToneResult.undertone?.chroma}
                      </span>
                    </div>
                  </CardContent>
                </Card>

                {/* Lighting Suitability Check */}
                <Card className="border-[#E6E0D4] bg-white shadow-xs">
                  <CardHeader className="pb-2">
                    <CardTitle className="text-sm font-semibold flex items-center gap-1.5">
                      <Sun className="w-4 h-4 text-[#842D40]" />
                      Photometric Quality Status
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-2 text-xs">
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">Lighting Suitability</span>
                      <Badge variant={skinToneResult.quality?.lighting_suitable ? "ready" : "warning"}>
                        {skinToneResult.quality?.lighting_suitable ? "Suitable (Balanced)" : "Suboptimal"}
                      </Badge>
                    </div>
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">Confidence Rating</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {((skinToneResult.quality?.confidence || 0.85) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">Sampled Facial Pixels</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {skinToneResult.quality?.sample_pixel_count?.toLocaleString() || "4,000+"} px
                      </span>
                    </div>
                    {qualityResult?.blur_variance !== undefined && (
                      <div className="flex items-center justify-between py-1">
                        <span className="text-[#766E79]">Blur Sharpness Score</span>
                        <span className="font-mono font-semibold text-[#211D22]">
                          {qualityResult.blur_variance.toFixed(1)} (Threshold 40.0)
                        </span>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </div>

              {/* Curated Fashion Palette Harmonies */}
              <Card className="border-[#E6E0D4] bg-white shadow-xs">
                <CardHeader className="pb-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Badge variant="rose">Stylist Recommendations</Badge>
                      {palette?.engine_type === "trained_ml_model" ? (
                        <Badge variant="sage" className="gap-1 text-[10px]">
                          <Sparkles className="w-3 h-3 text-[#588157]" />
                          ML Trained Model (RandomForest)
                        </Badge>
                      ) : (
                        <Badge variant="sage" className="gap-1 text-[10px]">
                          <Sliders className="w-3 h-3 text-[#588157]" />
                          Deterministic Colour-Science Engine
                        </Badge>
                      )}
                    </div>
                    <span className="text-xs text-[#766E79] font-medium font-serif">
                      {palette?.palette_name || "Tailored Harmonious Palette"}
                    </span>
                  </div>
                  <CardTitle className="text-lg mt-1 font-serif">
                    {palette?.palette_name || "Harmonious Fashion Color Palette"}
                  </CardTitle>
                  <CardDescription className="text-xs">
                    {palette?.description || "Curated color harmonies derived from objective CIELAB luminance, chroma, and hue angles."}
                  </CardDescription>

                  {/* Suboptimal Lighting Caution */}
                  {palette && !palette.lighting_suitable && (
                    <div className="mt-3 p-3 rounded-xl bg-[#FFF8E7] border border-[#F3DEAB] text-[#8C6239] text-xs flex items-start gap-2.5">
                      <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-[#B87333]" />
                      <div className="leading-relaxed">
                        <span className="font-semibold text-[#663B2A]">Lighting Notice: </span>
                        Ambient shadows or glare detected. Color harmonies have been calibrated with conservative undertone weighting. For highest color accuracy, take portrait in indirect daylight.
                      </div>
                    </div>
                  )}
                </CardHeader>

                <CardContent className="space-y-5">
                  {/* 1. Core Wardrobe Foundation */}
                  {palette?.core_colors && palette.core_colors.length > 0 && (
                    <div>
                      <div className="flex items-center justify-between mb-2.5">
                        <h5 className="text-xs uppercase font-semibold text-[#211D22] tracking-wider">
                          Core Wardrobe Anchors
                        </h5>
                        <span className="text-[11px] text-[#766E79]">Suits, coats, blazers & key layering pieces</span>
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                        {palette.core_colors.map((c) => (
                          <div
                            key={c.hex}
                            className="p-2.5 rounded-xl border border-[#E6E0D4] bg-[#FAF7F1] flex items-start gap-3 hover:border-[#842D40] transition-colors"
                          >
                            <div
                              className="w-10 h-10 rounded-lg shadow-xs border border-black/10 shrink-0"
                              style={{ backgroundColor: c.hex }}
                            />
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center justify-between gap-1">
                                <span className="text-xs font-semibold text-[#211D22] truncate">{c.name}</span>
                                <span className="font-mono text-[10px] text-[#588157] font-semibold bg-[#EBF3EB] px-1.5 py-0.5 rounded">
                                  {c.score}/100
                                </span>
                              </div>
                              <button
                                onClick={() => copyToClipboard(c.hex)}
                                className="font-mono text-[11px] text-[#766E79] hover:text-[#842D40] flex items-center gap-1 mt-0.5"
                                title="Click to copy HEX"
                              >
                                {c.hex.toUpperCase()}
                                {copiedHex ? <Check className="w-3 h-3 text-emerald-600" /> : <Copy className="w-2.5 h-2.5 opacity-60" />}
                              </button>
                              <p className="text-[11px] text-[#766E79] mt-1 leading-snug line-clamp-2">
                                {c.explanation}
                              </p>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* 2. Neutral Essentials */}
                  {palette?.neutral_colors && palette.neutral_colors.length > 0 && (
                    <div className="pt-2 border-t border-[#E6E0D4]/60">
                      <div className="flex items-center justify-between mb-2">
                        <h5 className="text-xs uppercase font-semibold text-[#211D22] tracking-wider">
                          Neutral Essentials
                        </h5>
                        <span className="text-[11px] text-[#766E79]">Shirts, knits & foundational staples</span>
                      </div>
                      <div className="flex flex-wrap gap-2.5">
                        {palette.neutral_colors.map((c) => (
                          <div
                            key={c.hex}
                            onClick={() => copyToClipboard(c.hex)}
                            className="flex items-center gap-2 p-1.5 pr-3 rounded-lg border border-[#E6E0D4] bg-[#FAF7F1] hover:border-[#842D40] cursor-pointer transition-colors"
                            title={`${c.name} • Score: ${c.score} • Click to copy`}
                          >
                            <div
                              className="w-6 h-6 rounded-md shadow-xs border border-black/10 shrink-0"
                              style={{ backgroundColor: c.hex }}
                            />
                            <div className="flex flex-col">
                              <span className="text-[11px] font-medium text-[#211D22] leading-none">{c.name}</span>
                              <span className="font-mono text-[10px] text-[#766E79]">{c.hex.toUpperCase()}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* 3. Accent Pops & Statements */}
                  {((palette?.accent_colors && palette.accent_colors.length > 0) || (palette?.bold_colors && palette.bold_colors.length > 0)) && (
                    <div className="pt-2 border-t border-[#E6E0D4]/60">
                      <div className="flex items-center justify-between mb-2">
                        <h5 className="text-xs uppercase font-semibold text-[#211D22] tracking-wider">
                          Accent Pops & Statements
                        </h5>
                        <span className="text-[11px] text-[#766E79]">Scarves, ties, blouses & statement contrast</span>
                      </div>
                      <div className="flex flex-wrap gap-2.5">
                        {[...(palette?.accent_colors || []), ...(palette?.bold_colors || [])].map((c) => (
                          <div
                            key={c.hex}
                            onClick={() => copyToClipboard(c.hex)}
                            className="flex items-center gap-2 p-1.5 pr-3 rounded-lg border border-[#E6E0D4] bg-[#FAF7F1] hover:border-[#842D40] cursor-pointer transition-colors"
                            title={`${c.name} • Score: ${c.score} • Click to copy`}
                          >
                            <div
                              className="w-6 h-6 rounded-md shadow-xs border border-black/10 shrink-0"
                              style={{ backgroundColor: c.hex }}
                            />
                            <div className="flex flex-col">
                              <span className="text-[11px] font-medium text-[#211D22] leading-none">{c.name}</span>
                              <span className="font-mono text-[10px] text-[#766E79]">{c.hex.toUpperCase()}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* 4. Cautionary / High Wash-Out Risk */}
                  {palette?.avoid_colors && palette.avoid_colors.length > 0 && (
                    <div className="pt-2 border-t border-[#E6E0D4]/60">
                      <h5 className="text-xs uppercase font-semibold text-[#B87333] tracking-wider mb-2 flex items-center gap-1.5">
                        <AlertTriangle className="w-3.5 h-3.5 text-[#B87333]" />
                        Cautionary Tones (Wash-Out / Low Contrast Risk)
                      </h5>
                      <div className="space-y-1.5">
                        {palette.avoid_colors.map((c) => (
                          <div
                            key={c.hex}
                            className="p-2 rounded-lg border border-[#E6E0D4] bg-[#FAF7F1]/60 flex items-center gap-3 text-xs"
                          >
                            <div
                              className="w-6 h-6 rounded-md shadow-xs border border-black/10 shrink-0"
                              style={{ backgroundColor: c.hex }}
                            />
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center gap-2">
                                <span className="font-semibold text-[#211D22]">{c.name}</span>
                                <span className="font-mono text-[10px] text-[#766E79]">{c.hex.toUpperCase()}</span>
                              </div>
                              <p className="text-[11px] text-[#766E79] mt-0.5">
                                {c.reason}
                              </p>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </CardContent>
              </Card>

              {/* Scientific & Ethical Disclaimer Card */}
              <div className="p-4 rounded-xl border border-[#E6E0D4] bg-[#FAF7F1]/80 text-xs text-[#766E79] space-y-1.5 leading-relaxed">
                <div className="flex items-center gap-2 text-[#211D22] font-semibold">
                  <Info className="w-4 h-4 text-[#842D40]" />
                  Ethical & Scientific Clarification
                </div>
                <p>
                  Visible skin-tone estimation represents photographic surface reflectance measured under current camera and ambient lighting conditions using CIELAB and ITA° colorimetry. It is designed solely for clothing and styling recommendations. It is not a clinical assessment, genetic determination, or racial classification.
                </p>
              </div>
            </div>
          ) : (
            /* Placeholder / Empty State */
            <Card className="border-[#E6E0D4] bg-white h-full flex items-center justify-center p-12 text-center shadow-xs">
              <div className="max-w-md space-y-3">
                <div className="w-16 h-16 rounded-2xl bg-[#FAF0E6] flex items-center justify-center mx-auto text-[#842D40] shadow-xs">
                  <Palette className="w-8 h-8" />
                </div>
                <h3 className="font-serif text-xl font-medium text-[#211D22]">Awaiting Portrait Analysis</h3>
                <p className="text-xs text-[#766E79] leading-relaxed">
                  Upload a photo or capture a live webcam portrait on the left. Our computer vision pipeline will isolate valid facial skin regions and estimate continuous CIELAB and ITA° colorimetry.
                </p>
                <div className="pt-2">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => handleLoadSample("portrait")}
                    className="border-[#E6E0D4] text-[#842D40] hover:bg-[#FAF7F1]"
                  >
                    Load Sample Portrait to Test
                  </Button>
                </div>
              </div>
            </Card>
          )}
        </div>
      </div>

      {/* WEBCAM CAPTURE MODAL */}
      <Modal
        isOpen={webcamOpen}
        onClose={handleCloseWebcam}
        title="Live Webcam Capture (Skin-Tone Studio)"
        description="Position your face centered in the frame under even, diffuse illumination."
        maxWidth="max-w-2xl"
      >
        <div className="space-y-4">
          <div className="relative aspect-video rounded-xl overflow-hidden bg-black flex items-center justify-center">
            <video ref={videoRef} autoPlay playsInline className="w-full h-full object-cover" />
            <div className="absolute inset-0 pointer-events-none border-2 border-dashed border-white/40 rounded-xl m-6" />
          </div>
          <div className="flex items-center justify-end gap-3 pt-2">
            <Button variant="ghost" onClick={handleCloseWebcam}>
              Cancel
            </Button>
            <Button variant="burgundy" onClick={handleSnapWebcam}>
              <Camera className="w-4 h-4 mr-2" />
              Capture Portrait
            </Button>
          </div>
        </div>
      </Modal>
    </div>
  )
}
