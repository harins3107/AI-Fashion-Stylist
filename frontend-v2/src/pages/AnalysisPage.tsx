import React, { useState, useRef, useEffect } from "react"
import { Link } from "react-router-dom"
import {
  Camera,
  Upload,
  RefreshCw,
  Sparkles,
  Layers,
  AlertCircle,
  AlertTriangle,
  Image as ImageIcon,
  X,
  Laptop,
  Palette,
  ArrowRight,
  Sun,
  Info,
  Check,
  CheckCircle2,
  Copy,
  Sliders,
  ShieldCheck,
  Loader2,
} from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { Modal } from "../components/ui/dialog"
import {
  fetchSampleImage,
  fileToDataUrl,
  runPersonalAnalysis,
  triggerDesktopCapture,
} from "../services/api"
import type { AnalysisApiResponse, SkinToneInfo } from "../types/profile"

import { useAuth } from "../context/AuthContext"
import {
  saveAnalysisResult,
  getAnalysisHistory,
  saveSkinToneAnalysisResult,
  getLatestSkinToneAnalysis,
} from "../services/analysisService"

// Standard 6-tier dermatological phototype scale based on Chardon et al.
const ITA_SCALE_SEGMENTS = [
  { label: "Dark", range: "≤ -30°", color: "#3B2219", text: "Deep" },
  { label: "Brown", range: "-30° to 10°", color: "#663B2A", text: "Rich" },
  { label: "Tan", range: "10° to 28°", color: "#9E694D", text: "Olive" },
  { label: "Intermediate", range: "28° to 41°", color: "#C68C68", text: "Medium" },
  { label: "Light", range: "41° to 55°", color: "#E0AA84", text: "Fair" },
  { label: "Very Light", range: "> 55°", color: "#F7CEB1", text: "Porcelain" },
]

export const AnalysisPage: React.FC = () => {
  const { user, isAuthenticated, isConfigured } = useAuth()

  // Input image state
  const [faceDataUrl, setFaceDataUrl] = useState<string | null>(null)
  const [bodyDataUrl, setBodyDataUrl] = useState<string | null>(null)

  // Loading & error state
  const [loading, setLoading] = useState(false)
  const [loadingMessage, setLoadingMessage] = useState("Running analysis...")
  const [error, setError] = useState<string | null>(null)
  const [persistedNotice, setPersistedNotice] = useState(false)

  // Skin-tone persistence & copy state
  const [copiedHex, setCopiedHex] = useState<string | null>(null)
  const [skinSaveStatus, setSkinSaveStatus] = useState<"idle" | "saving" | "saved" | "error">("idle")
  const [skinSaveError, setSkinSaveError] = useState<string | null>(null)
  const [skinSavedAt, setSkinSavedAt] = useState<string | null>(null)

  // Results state
  const [result, setResult] = useState<AnalysisApiResponse | null>(null)
  const [persistedSkinTone, setPersistedSkinTone] = useState<SkinToneInfo | null>(null)

  // WebCam Modal state
  const [webcamModalOpen, setWebcamModalOpen] = useState(false)
  const [webcamTarget, setWebcamTarget] = useState<"face" | "body">("face")
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)

  // File input refs
  const faceInputRef = useRef<HTMLInputElement | null>(null)
  const bodyInputRef = useRef<HTMLInputElement | null>(null)

  // Load previous analysis history & skin tone from Supabase if authenticated
  useEffect(() => {
    let isMounted = true

    async function loadPastAnalysis() {
      if (!isAuthenticated || !user || !isConfigured) return

      try {
        const [{ results }, { result: latestSkin }] = await Promise.all([
          getAnalysisHistory(user.id),
          getLatestSkinToneAnalysis(user.id),
        ])

        if (!isMounted) return

        if (results && results.length > 0 && !result) {
          const latest = results.find(
            (r) => r.raw_output && r.raw_output.person_detected !== undefined
          )
          if (latest) {
            setResult({
              ok: true,
              profile: latest.raw_output as any,
              formatted_text: `Persisted analysis from ${new Date(latest.created_at).toLocaleDateString()}`,
            })
          }
        }

        if (latestSkin && latestSkin.raw_output) {
          const raw = latestSkin.raw_output as any
          if (raw.individual_typology_angle || raw.cielab) {
            setPersistedSkinTone(raw as SkinToneInfo)
            setSkinSaveStatus("saved")
            setSkinSavedAt(latestSkin.created_at)
          }
        }
      } catch (err) {
        console.warn("Could not load past analysis:", err)
      }
    }

    loadPastAnalysis()
    return () => {
      isMounted = false
    }
  }, [isAuthenticated, user, isConfigured])

  const handleFileUpload = async (kind: "face" | "body", e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
      setError("Please upload a valid JPG, PNG, or WEBP image file.")
      return
    }

    try {
      const dataUrl = await fileToDataUrl(file)
      if (kind === "face") setFaceDataUrl(dataUrl)
      else setBodyDataUrl(dataUrl)
      setError(null)
    } catch {
      setError("Failed to read image file.")
    }
    e.target.value = ""
  }

  const handleLoadSample = async (kind: "face" | "body", sampleName: string) => {
    setLoading(true)
    setLoadingMessage(`Loading test sample ${sampleName}...`)
    setError(null)
    try {
      const resp = await fetchSampleImage(kind, sampleName)
      if (resp.ok && resp.data_url) {
        if (kind === "face") setFaceDataUrl(resp.data_url)
        else setBodyDataUrl(resp.data_url)
      } else {
        setError(resp.error || "Could not load test sample.")
      }
    } catch (err: any) {
      setError(err.message || "Sample load failed.")
    } finally {
      setLoading(false)
    }
  }

  const handleStartWebcam = async (kind: "face" | "body") => {
    setWebcamTarget(kind)
    setWebcamModalOpen(true)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          ...(kind === "face" ? { facingMode: "user" } : {}),
        },
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
    } catch (err: any) {
      setError(`Browser camera access error: ${err.message}. Try desktop camera or upload.`)
      setWebcamModalOpen(false)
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
      if (webcamTarget === "face") setFaceDataUrl(dataUrl)
      else setBodyDataUrl(dataUrl)
    }
    handleCloseWebcam()
  }

  const handleCloseWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
    setWebcamModalOpen(false)
  }

  const handleTriggerDesktopCamera = async (kind: "face" | "body") => {
    setLoading(true)
    setLoadingMessage(`Opening desktop OpenCV camera for ${kind} scan (press SPACE in camera window to capture)...`)
    setError(null)
    try {
      const resp = await triggerDesktopCapture(kind)
      if (resp.ok && resp.data_url) {
        if (kind === "face") setFaceDataUrl(resp.data_url)
        else setBodyDataUrl(resp.data_url)
      } else {
        setError(resp.message || "Desktop capture was cancelled or failed.")
      }
    } catch (err: any) {
      setError(err.message || "Desktop camera failed.")
    } finally {
      setLoading(false)
    }
  }

  const handleRunAnalysis = async () => {
    if (!faceDataUrl && !bodyDataUrl) {
      setError("Please provide at least a face image or body image.")
      return
    }

    setLoading(true)
    setLoadingMessage("Running Face Morphology, Skin-Tone Colorimetry & Body Pose Analysis...")
    setError(null)
    setPersistedNotice(false)
    setSkinSaveError(null)

    try {
      const resp = await runPersonalAnalysis(faceDataUrl, bodyDataUrl)
      if (resp.ok && resp.profile) {
        setResult(resp)
        const extractedSkin = resp.profile.face_analysis?.skin_tone
        if (extractedSkin && extractedSkin.success) {
          setPersistedSkinTone(extractedSkin)
        }

        // Persist to Supabase if authenticated
        if (isAuthenticated && user && isConfigured) {
          const analysisType = faceDataUrl && bodyDataUrl ? "full" : faceDataUrl ? "face" : "body"
          const classification =
            resp.profile.face_analysis?.face_shape?.category ||
            resp.profile.body_analysis?.proportion_analysis?.category ||
            "Proportion Scan"

          await saveAnalysisResult({
            userId: user.id,
            analysisType,
            classification,
            measurements: {
              face: resp.profile.face_analysis?.measurements || {},
              body: resp.profile.body_analysis?.measurements || {},
            },
            recommendations: {
              notes: resp.profile.notes || [],
            },
            rawProfile: resp.profile,
          })

          // Also persist dedicated skin-tone colorimetry record from the same face scan
          if (extractedSkin && extractedSkin.success) {
            setSkinSaveStatus("saving")
            const { result: skinSaved, error: saveErr } = await saveSkinToneAnalysisResult({
              userId: user.id,
              skinTone: extractedSkin,
              faceShape: resp.profile.face_analysis?.face_shape,
              quality: (resp.profile.face_analysis as any)?.quality || extractedSkin.quality,
            })
            if (saveErr) {
              console.error("Failed to save skin tone analysis:", saveErr)
              setSkinSaveStatus("error")
              setSkinSaveError(`Skin-tone colorimetry succeeded, but database save failed: ${saveErr.message}`)
            } else if (skinSaved) {
              setSkinSaveStatus("saved")
              setSkinSavedAt(skinSaved.created_at)
            }
          }

          setPersistedNotice(true)
          setTimeout(() => setPersistedNotice(false), 5000)
        } else {
          setSkinSaveStatus("idle")
        }
      } else {
        setError(resp.error || "Analysis pipeline returned an error.")
      }
    } catch (err: any) {
      setError(err.message || "Failed to communicate with analysis server.")
    } finally {
      setLoading(false)
    }
  }

  const handleManualSaveSkinTone = async () => {
    if (!activeSkinTone || !isAuthenticated || !user) return
    setSkinSaveStatus("saving")
    setSkinSaveError(null)
    const { result: skinSaved, error: saveErr } = await saveSkinToneAnalysisResult({
      userId: user.id,
      skinTone: activeSkinTone,
      faceShape: face?.face_shape,
      quality: (face as any)?.quality || activeSkinTone.quality,
    })
    if (saveErr) {
      console.error("Failed to save skin tone analysis:", saveErr)
      setSkinSaveStatus("error")
      setSkinSaveError(`Saving to Supabase failed: ${saveErr.message}`)
    } else if (skinSaved) {
      setSkinSaveStatus("saved")
      setSkinSavedAt(skinSaved.created_at)
    }
  }

  const copyToClipboard = (hex: string) => {
    navigator.clipboard.writeText(hex)
    setCopiedHex(hex)
    setTimeout(() => setCopiedHex(null), 1800)
  }

  const profile = result?.profile
  const face = profile?.face_analysis
  const body = profile?.body_analysis
  const activeSkinTone: SkinToneInfo | null =
    (face?.skin_tone && face.skin_tone.success ? face.skin_tone : null) || persistedSkinTone
  const skinQuality = (face as any)?.quality || activeSkinTone?.quality
  const representativeHex = activeSkinTone?.representative_rgb?.hex || "#D9A080"
  const itaDeg = activeSkinTone?.individual_typology_angle?.ita_deg ?? 39.5
  const itaCategory = activeSkinTone?.individual_typology_angle?.category || "Intermediate"
  const palette = activeSkinTone?.palette

  return (
    <div className="space-y-10 animate-in fade-in duration-300">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4">
        <SectionHeading
          eyebrow="Computer Vision & Colorimetry Studio"
          title="Analysis <i>Studio</i>"
          subtitle="Upload or capture a face portrait and optional full-body photo to extract facial morphology, visible skin-tone colorimetry (CIELAB & ITA°), your curated fashion palette, and body proportions in one unified scan."
          italicAccents
        />
        <div className="flex items-center gap-2 shrink-0">
          <Badge variant="rose" className="gap-1.5 py-1 px-3">
            <Sun className="w-3.5 h-3.5 text-[#842D40]" />
            Unified Scan
          </Badge>
          <Badge variant="sage" className="gap-1.5 py-1 px-3">
            <ShieldCheck className="w-3.5 h-3.5 text-[#588157]" />
            Ethical AI
          </Badge>
        </div>
      </div>

      {/* Preparation Guidance Tips */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="p-4 rounded-xl border border-[#E6E0D4] bg-white flex items-start gap-3 shadow-xs">
          <div className="w-8 h-8 rounded-lg bg-[#ECE7FD] flex items-center justify-center text-[#4F3C88] shrink-0">
            <Sun className="w-4 h-4" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-[#211D22]">Diffuse Natural Daylight</h4>
            <p className="text-xs text-[#766E79] mt-1 leading-relaxed">
              Facing an indirect window provides neutral lighting for accurate CIELAB skin-tone readings and clear facial landmarks.
            </p>
          </div>
        </div>

        <div className="p-4 rounded-xl border border-[#E6E0D4] bg-white flex items-start gap-3 shadow-xs">
          <div className="w-8 h-8 rounded-lg bg-[#FAF0E6] flex items-center justify-center text-[#842D40] shrink-0">
            <Sparkles className="w-4 h-4" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-[#211D22]">One Face Photo, Dual Analysis</h4>
            <p className="text-xs text-[#766E79] mt-1 leading-relaxed">
              Your single face portrait automatically calculates both face shape geometry and dermatological skin-tone colorimetry.
            </p>
          </div>
        </div>

        <div className="p-4 rounded-xl border border-[#E6E0D4] bg-white flex items-start gap-3 shadow-xs">
          <div className="w-8 h-8 rounded-lg bg-[#EBF5EE] flex items-center justify-center text-[#588157] shrink-0">
            <Info className="w-4 h-4" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-[#211D22]">Frontal Alignment</h4>
            <p className="text-xs text-[#766E79] mt-1 leading-relaxed">
              Keep camera at eye level for portraits and show shoulders through ankles for upright full-body proportion scans.
            </p>
          </div>
        </div>
      </div>

      {/* Error alert */}
      {error && (
        <div className="p-4 rounded-xl bg-red-50 border border-red-200 text-red-800 flex items-start gap-3">
          <AlertCircle className="w-5 h-5 shrink-0 mt-0.5 text-red-600" />
          <div className="text-sm">
            <p className="font-semibold">Analysis Notice</p>
            <p className="mt-0.5">{error}</p>
          </div>
          <button onClick={() => setError(null)} className="ml-auto text-red-400 hover:text-red-700">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Supabase Saved Notice */}
      {persistedNotice && (
        <div className="p-4 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-800 flex items-start gap-3 animate-in fade-in">
          <Sparkles className="w-5 h-5 shrink-0 mt-0.5 text-emerald-600" />
          <div className="text-sm">
            <p className="font-semibold text-emerald-900">Analysis Saved to Supabase</p>
            <p className="mt-0.5 text-emerald-800">
              Face geometry, visible skin-tone colorimetry, curated color palette, and body proportion metrics have been saved to your account.
            </p>
          </div>
        </div>
      )}

      {/* DUAL INPUT SECTION: Face (+ Skin Tone) and Body */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
        {/* INPUT 1: FACE & SKIN-TONE SCAN */}
        <Card className="border-[#E6E0D4] bg-white flex flex-col justify-between">
          <CardHeader>
            <div className="flex items-center justify-between">
              <Badge variant="lavender">Input 1 • Face & Skin Tone</Badge>
              <Badge variant={faceDataUrl ? "ready" : "outline"}>
                {faceDataUrl ? "Image Ready" : "Awaiting Image"}
              </Badge>
            </div>
            <CardTitle className="mt-2 text-xl">Face Portrait & Skin-Tone Scan</CardTitle>
            <CardDescription>
              Single front-facing portrait in even lighting — analyzes both face shape geometry and CIELAB / ITA° skin tone & color palette.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {/* Preview Box */}
            <div className="aspect-[4/3] rounded-xl border border-dashed border-[#E6E0D4] bg-[#FAF7F1] flex items-center justify-center overflow-hidden relative group">
              {faceDataUrl ? (
                <>
                  <img src={faceDataUrl} alt="Face preview" className="w-full h-full object-contain" />
                  <button
                    onClick={() => setFaceDataUrl(null)}
                    className="absolute top-2 right-2 p-1.5 rounded-full bg-black/60 text-white hover:bg-black transition-colors"
                    title="Remove image"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </>
              ) : (
                <div className="text-center p-6 text-[#766E79]">
                  <ImageIcon className="w-10 h-10 mx-auto text-[#C5BAF3] mb-2" />
                  <p className="text-sm font-medium text-[#211D22]">No Face Image Selected</p>
                  <p className="text-xs mt-1">Upload a portrait or capture with your webcam</p>
                </div>
              )}
            </div>

            {/* Input Action Controls */}
            <div className="grid grid-cols-2 gap-2 pt-2">
              <input
                type="file"
                ref={faceInputRef}
                accept="image/jpeg,image/png,image/webp"
                className="hidden"
                onChange={(e) => handleFileUpload("face", e)}
              />
              <Button
                variant="outline"
                size="sm"
                onClick={() => faceInputRef.current?.click()}
                className="w-full"
              >
                <Upload className="w-3.5 h-3.5 mr-1.5" />
                Upload Photo
              </Button>
              <Button
                variant="outline"
                size="sm"
                onClick={() => handleStartWebcam("face")}
                className="w-full"
              >
                <Camera className="w-3.5 h-3.5 mr-1.5" />
                Browser Cam
              </Button>
            </div>

            <div className="flex items-center justify-between text-xs pt-1 border-t border-[#E6E0D4]/60">
              <div className="flex items-center gap-2">
                <span className="text-[#766E79]">Sample:</span>
                <button
                  type="button"
                  onClick={() => handleLoadSample("face", "portrait")}
                  className="text-[#842D40] hover:underline font-medium"
                >
                  Portrait
                </button>
                <span className="text-[#E6E0D4]">|</span>
                <button
                  type="button"
                  onClick={() => handleLoadSample("face", "lena")}
                  className="text-[#842D40] hover:underline font-medium"
                >
                  Lena
                </button>
              </div>
              <button
                type="button"
                onClick={() => handleTriggerDesktopCamera("face")}
                className="text-[#766E79] hover:text-[#211D22] flex items-center gap-1"
              >
                <Laptop className="w-3 h-3" /> Desktop Cam
              </button>
            </div>
          </CardContent>
        </Card>

        {/* INPUT 2: BODY SCAN */}
        <Card className="border-[#E6E0D4] bg-white flex flex-col justify-between">
          <CardHeader>
            <div className="flex items-center justify-between">
              <Badge variant="sage">Input 2 • Body Proportions</Badge>
              <Badge variant={bodyDataUrl ? "ready" : "outline"}>
                {bodyDataUrl ? "Image Ready" : "Awaiting Image"}
              </Badge>
            </div>
            <CardTitle className="mt-2 text-xl">Full-Body Stance Scan</CardTitle>
            <CardDescription>
              Upright full-body standing photo with shoulders, hips, and ankles visible.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {/* Preview Box */}
            <div className="aspect-[4/3] rounded-xl border border-dashed border-[#E6E0D4] bg-[#FAF7F1] flex items-center justify-center overflow-hidden relative group">
              {bodyDataUrl ? (
                <>
                  <img src={bodyDataUrl} alt="Body preview" className="w-full h-full object-contain" />
                  <button
                    onClick={() => setBodyDataUrl(null)}
                    className="absolute top-2 right-2 p-1.5 rounded-full bg-black/60 text-white hover:bg-black transition-colors"
                    title="Remove image"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </>
              ) : (
                <div className="text-center p-6 text-[#766E79]">
                  <Layers className="w-10 h-10 mx-auto text-[#C8D9C1] mb-2" />
                  <p className="text-sm font-medium text-[#211D22]">No Body Image Selected</p>
                  <p className="text-xs mt-1">Upload a full-length photo or capture from camera</p>
                </div>
              )}
            </div>

            {/* Input Action Controls */}
            <div className="grid grid-cols-2 gap-2 pt-2">
              <input
                type="file"
                ref={bodyInputRef}
                accept="image/jpeg,image/png,image/webp"
                className="hidden"
                onChange={(e) => handleFileUpload("body", e)}
              />
              <Button
                variant="outline"
                size="sm"
                onClick={() => bodyInputRef.current?.click()}
                className="w-full"
              >
                <Upload className="w-3.5 h-3.5 mr-1.5" />
                Upload Photo
              </Button>
              <Button
                variant="outline"
                size="sm"
                onClick={() => handleStartWebcam("body")}
                className="w-full"
              >
                <Camera className="w-3.5 h-3.5 mr-1.5" />
                Browser Cam
              </Button>
            </div>

            <div className="flex items-center justify-between text-xs pt-1 border-t border-[#E6E0D4]/60">
              <button
                type="button"
                onClick={() => handleLoadSample("body", "standing_sample")}
                className="text-[#842D40] hover:underline font-medium"
              >
                Load Sample (Standing)
              </button>
              <button
                type="button"
                onClick={() => handleTriggerDesktopCamera("body")}
                className="text-[#766E79] hover:text-[#211D22] flex items-center gap-1"
              >
                <Laptop className="w-3 h-3" /> Desktop Cam
              </button>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Execute Button Bar */}
      <div className="p-6 rounded-2xl bg-white border border-[#E6E0D4] flex flex-col sm:flex-row items-center justify-between gap-4 shadow-sm">
        <div>
          <h4 className="font-serif text-lg font-medium text-[#211D22]">
            Ready for Unified Personal & Colorimetry Analysis
          </h4>
          <p className="text-xs text-[#766E79] mt-0.5">
            {faceDataUrl && bodyDataUrl
              ? "Both Face & Body images loaded. Ready for complete Face Shape, Skin-Tone Palette & Body Proportion Analysis."
              : faceDataUrl
              ? "Face portrait ready. Will extract Face Shape + CIELAB Skin Tone & Curated Palette (add a body photo for full scan)."
              : bodyDataUrl
              ? "Body image ready. Will analyze Body Proportions (add a face portrait to unlock Face Shape & Skin-Tone Palette)."
              : "Select at least one photo above to initiate AI analysis."}
          </p>
        </div>
        <div className="flex items-center gap-3 w-full sm:w-auto">
          <Button
            onClick={() => {
              setFaceDataUrl(null)
              setBodyDataUrl(null)
              setResult(null)
              setPersistedSkinTone(null)
              setSkinSaveStatus("idle")
            }}
            variant="ghost"
            disabled={loading || (!faceDataUrl && !bodyDataUrl && !result && !persistedSkinTone)}
          >
            Clear
          </Button>
          <Button
            onClick={handleRunAnalysis}
            disabled={loading || (!faceDataUrl && !bodyDataUrl)}
            variant="burgundy"
            size="lg"
            className="w-full sm:w-auto"
          >
            {loading ? (
              <>
                <RefreshCw className="w-4 h-4 mr-2 animate-spin" />
                {loadingMessage}
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4 mr-2" />
                Run Complete Analysis
              </>
            )}
          </Button>
        </div>
      </div>

      {/* RESULTS DISPLAY SECTION */}
      {((result && result.ok && profile) || activeSkinTone) && (
        <div className="space-y-8 animate-in fade-in duration-300">
          <div className="flex items-center justify-between border-b border-[#E6E0D4] pb-4">
            <div>
              <span className="text-xs uppercase font-semibold text-[#842D40] tracking-wider">
                Analysis Complete
              </span>
              <h3 className="font-serif text-2xl sm:text-3xl text-[#211D22]">
                Personal Proportion & Colorimetry Results
              </h3>
            </div>
            <Badge variant="ready" className="text-sm px-3 py-1">
              Live Output
            </Badge>
          </div>

          {result && result.ok && profile && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
              {/* Section 1 Results: Face */}
              <Card className="border-[#E6E0D4] bg-white">
                <CardHeader>
                  <div className="flex items-center justify-between">
                    <Badge variant="rose">[Section 1] Face Analysis</Badge>
                    {face?.face_detected ? (
                      <Badge variant="ready">Detected</Badge>
                    ) : (
                      <Badge variant="warning">Not Provided</Badge>
                    )}
                  </div>
                  <CardTitle className="mt-2 text-xl">
                    {face?.face_shape?.category ? (
                      <span className="capitalize">{face.face_shape.category} Face Shape</span>
                    ) : (
                      "Face Data"
                    )}
                  </CardTitle>
                  <CardDescription>
                    Confidence: {((face?.face_shape?.confidence || 0) * 100).toFixed(1)}%
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  {result.face_annotated_url ? (
                    <div className="rounded-xl overflow-hidden border border-[#E6E0D4] bg-[#FAF7F1]">
                      <img
                        src={result.face_annotated_url}
                        alt="Annotated face landmarks"
                        className="w-full max-h-72 object-contain mx-auto"
                      />
                    </div>
                  ) : null}

                  {face?.measurements && (
                    <div className="overflow-x-auto text-sm">
                      <table className="w-full text-left">
                        <thead className="text-xs uppercase text-[#766E79] border-b border-[#E6E0D4]">
                          <tr>
                            <th className="py-2 font-medium">Metric</th>
                            <th className="py-2 font-medium text-right">Normalized Value</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#E6E0D4]/60">
                          <tr>
                            <td className="py-2 text-[#766E79]">Width / Height Ratio</td>
                            <td className="py-2 text-right font-mono">{face.measurements.width_height_ratio.toFixed(4)}</td>
                          </tr>
                          <tr>
                            <td className="py-2 text-[#766E79]">Cheekbone / Jaw Ratio</td>
                            <td className="py-2 text-right font-mono">{face.measurements.cheekbone_to_jaw?.toFixed(4) || "—"}</td>
                          </tr>
                          <tr>
                            <td className="py-2 text-[#766E79]">Forehead / Cheekbone</td>
                            <td className="py-2 text-right font-mono">{face.measurements.forehead_to_cheekbone?.toFixed(4) || "—"}</td>
                          </tr>
                          <tr>
                            <td className="py-2 text-[#766E79]">Face Width</td>
                            <td className="py-2 text-right font-mono">{face.measurements.face_width.toFixed(4)}</td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  )}
                </CardContent>
              </Card>

              {/* Section 2 Results: Body */}
              <Card className="border-[#E6E0D4] bg-white">
                <CardHeader>
                  <div className="flex items-center justify-between">
                    <Badge variant="sage">[Section 2] Body Analysis</Badge>
                    {body?.person_detected ? (
                      <Badge variant="ready">Detected</Badge>
                    ) : (
                      <Badge variant="warning">Not Provided</Badge>
                    )}
                  </div>
                  <CardTitle className="mt-2 text-xl">
                    {body?.proportion_analysis?.category ? (
                      <span className="capitalize">{body.proportion_analysis.category.replace("_", " ")}</span>
                    ) : (
                      "Body Data"
                    )}
                  </CardTitle>
                  <CardDescription>
                    Pose Confidence: {((body?.pose_confidence || 0) * 100).toFixed(1)}%
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  {result.body_annotated_url ? (
                    <div className="rounded-xl overflow-hidden border border-[#E6E0D4] bg-[#FAF7F1]">
                      <img
                        src={result.body_annotated_url}
                        alt="Annotated body keypoints"
                        className="w-full max-h-72 object-contain mx-auto"
                      />
                    </div>
                  ) : null}

                  {body?.ratios && (
                    <div className="overflow-x-auto text-sm">
                      <table className="w-full text-left">
                        <thead className="text-xs uppercase text-[#766E79] border-b border-[#E6E0D4]">
                          <tr>
                            <th className="py-2 font-medium">Proportion Metric</th>
                            <th className="py-2 font-medium text-right">Ratio</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#E6E0D4]/60">
                          <tr>
                            <td className="py-2 text-[#766E79]">Shoulder-to-Hip</td>
                            <td className="py-2 text-right font-mono">{body.ratios.shoulder_to_hip.toFixed(4)}</td>
                          </tr>
                          <tr>
                            <td className="py-2 text-[#766E79]">Torso-to-Leg</td>
                            <td className="py-2 text-right font-mono">{body.ratios.torso_to_leg.toFixed(4)}</td>
                          </tr>
                          <tr>
                            <td className="py-2 text-[#766E79]">Waist-to-Hip (Est.)</td>
                            <td className="py-2 text-right font-mono">{body.ratios.waist_to_hip?.toFixed(4) || "—"}</td>
                          </tr>
                          <tr>
                            <td className="py-2 text-[#766E79]">Leg-to-Body</td>
                            <td className="py-2 text-right font-mono">{body.ratios.leg_to_body.toFixed(4)}</td>
                          </tr>
                        </tbody>
                      </table>
                    </div>
                  )}
                </CardContent>
              </Card>
            </div>
          )}

          {/* Section 3 Results: Complete Visible Skin-Tone & Colorimetry Studio */}
          {activeSkinTone && activeSkinTone.success && (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <Badge variant="rose">[Section 3] Visible Skin-Tone & Colorimetry Studio</Badge>
                  <Badge variant={activeSkinTone.quality?.lighting_suitable ? "ready" : "warning"}>
                    {activeSkinTone.quality?.lighting_suitable ? "Even Illumination" : "Variable Illumination"}
                  </Badge>
                </div>
                <Link to="/my-style">
                  <Button
                    variant="outline"
                    size="sm"
                    className="border-[#E6E0D4] text-[#842D40] hover:bg-[#FAF7F1] text-xs h-8 gap-1.5"
                  >
                    <Palette className="w-3.5 h-3.5" />
                    View in My Style Profile
                    <ArrowRight className="w-3 h-3" />
                  </Button>
                </Link>
              </div>

              {/* Supabase Persistence Status Banner */}
              {skinSaveStatus === "saved" && (
                <div className="p-4 rounded-xl bg-[#EBF5EE] border border-[#B7E4C7] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-[#2D5A27] shadow-xs">
                  <div className="flex items-center gap-2.5">
                    <CheckCircle2 className="w-5 h-5 text-[#588157] shrink-0" />
                    <div>
                      <p className="font-semibold text-sm">Skin-Tone Colorimetry Saved to Supabase</p>
                      <p className="text-xs text-[#588157]/80">
                        Active dermatological colorimetry & tailored palette synced with your style profile
                        {skinSavedAt ? ` (${new Date(skinSavedAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })})` : ""}.
                      </p>
                    </div>
                  </div>
                </div>
              )}

              {skinSaveStatus === "saving" && (
                <div className="p-4 rounded-xl bg-[#FAF0E6] border border-[#E6E0D4] flex items-center gap-3 text-[#842D40] shadow-xs">
                  <Loader2 className="w-5 h-5 animate-spin shrink-0 text-[#842D40]" />
                  <p className="text-sm font-medium">Saving skin tone & palette recommendations to Supabase...</p>
                </div>
              )}

              {skinSaveStatus === "error" && (
                <div className="p-4 rounded-xl bg-[#FDF2F2] border border-[#F8B4B4] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-[#842D40] shadow-xs">
                  <div className="flex items-start gap-2.5">
                    <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5 text-[#842D40]" />
                    <div>
                      <p className="font-semibold text-sm">Database Save Error</p>
                      <p className="text-xs text-[#842D40]/80 mt-0.5">
                        {skinSaveError || "Failed to persist skin-tone record to Supabase."}
                      </p>
                    </div>
                  </div>
                  <Button size="sm" variant="burgundy" onClick={handleManualSaveSkinTone} className="text-xs h-8">
                    Retry Save
                  </Button>
                </div>
              )}

              {!isAuthenticated && (
                <div className="p-3.5 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] flex items-center gap-2 text-[#766E79] text-xs shadow-xs">
                  <Info className="w-4 h-4 text-[#842D40] shrink-0" />
                  <span>
                    Guest Session: Colorimetry analysis is held in local memory. Sign in to permanently sync your skin tone and palette with your My Style profile.
                  </span>
                </div>
              )}

              {/* Primary Colorimetric Swatch & 6-Tier ITA Scale */}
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
                      {copiedHex === representativeHex ? (
                        <Check className="w-3.5 h-3.5 text-[#588157]" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" />
                      )}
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
                        {activeSkinTone.undertone?.indicative_undertone || "Neutral Undertone"}
                      </Badge>
                      {face?.face_shape?.category && (
                        <Badge
                          variant="outline"
                          className="text-xs capitalize text-[#4F3C88] bg-[#ECE7FD] border-[#D9D0FA]"
                        >
                          {face.face_shape.category} Face Shape
                        </Badge>
                      )}
                    </div>

                    <h3 className="font-serif text-2xl font-semibold text-[#211D22] tracking-tight">
                      Representative Color:{" "}
                      <span className="font-mono text-[#842D40]">{representativeHex.toUpperCase()}</span>
                    </h3>
                    <p className="text-xs text-[#766E79] leading-relaxed">
                      {activeSkinTone.individual_typology_angle?.description ||
                        "Dermatological typology measurement extracted from the face portrait."}
                    </p>
                  </div>
                </div>

                {/* 6-Stage Dermatological ITA Scale Visualizer */}
                <div className="p-6 bg-[#FAF7F1]/60 space-y-3">
                  <div className="flex items-center justify-between text-xs font-medium text-[#766E79]">
                    <span>Dermatological ITA° Scale (Chardon et al.)</span>
                    <span className="font-mono text-[11px]">Measured: {itaDeg.toFixed(1)}°</span>
                  </div>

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
                          {isCurrent && <div className="w-2 h-2 rounded-full bg-white shadow-xs animate-ping" />}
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

              {/* Technical Colorimetry & Quality Breakdown */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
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
                        {activeSkinTone.cielab?.L !== undefined ? `${activeSkinTone.cielab.L.toFixed(2)} / 100` : "—"}
                      </span>
                    </div>
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">a* (Red / Green Axis)</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {activeSkinTone.cielab?.a !== undefined ? activeSkinTone.cielab.a.toFixed(2) : "—"}
                      </span>
                    </div>
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">b* (Yellow / Blue Axis)</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {activeSkinTone.cielab?.b !== undefined ? activeSkinTone.cielab.b.toFixed(2) : "—"}
                      </span>
                    </div>
                    <div className="flex items-center justify-between py-1">
                      <span className="text-[#766E79]">Hue Angle (h°) / Chroma</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {activeSkinTone.undertone?.hue_angle_deg !== undefined
                          ? `${activeSkinTone.undertone.hue_angle_deg}°`
                          : "—"}{" "}
                        / {activeSkinTone.undertone?.chroma !== undefined ? activeSkinTone.undertone.chroma : "—"}
                      </span>
                    </div>
                  </CardContent>
                </Card>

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
                      <Badge variant={activeSkinTone.quality?.lighting_suitable ? "ready" : "warning"}>
                        {activeSkinTone.quality?.lighting_suitable ? "Suitable (Balanced)" : "Suboptimal"}
                      </Badge>
                    </div>
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">Confidence Rating</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {((activeSkinTone.quality?.confidence || 0.85) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="flex items-center justify-between py-1 border-b border-[#E6E0D4]/60">
                      <span className="text-[#766E79]">Sampled Facial Pixels</span>
                      <span className="font-mono font-semibold text-[#211D22]">
                        {activeSkinTone.quality?.sample_pixel_count?.toLocaleString() || "4,000+"} px
                      </span>
                    </div>
                    {skinQuality?.blur_variance !== undefined && (
                      <div className="flex items-center justify-between py-1">
                        <span className="text-[#766E79]">Blur Sharpness Score</span>
                        <span className="font-mono font-semibold text-[#211D22]">
                          {skinQuality.blur_variance.toFixed(1)} (Threshold 40.0)
                        </span>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </div>

              {/* Curated Fashion Palette Harmonies */}
              {palette && (
                <Card className="border-[#E6E0D4] bg-white shadow-xs">
                  <CardHeader className="pb-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Badge variant="rose">Stylist Recommendations</Badge>
                        {palette.engine_type === "trained_ml_model" ? (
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
                        {palette.palette_name || "Tailored Harmonious Palette"}
                      </span>
                    </div>
                    <CardTitle className="text-lg mt-1 font-serif">
                      {palette.palette_name || "Harmonious Fashion Color Palette"}
                    </CardTitle>
                    <CardDescription className="text-xs">
                      {palette.description ||
                        "Curated color harmonies derived from objective CIELAB luminance, chroma, and hue angles."}
                    </CardDescription>

                    {!palette.lighting_suitable && (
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
                    {/* 1. Core Wardrobe Anchors */}
                    {palette.core_colors && palette.core_colors.length > 0 && (
                      <div>
                        <div className="flex items-center justify-between mb-2.5">
                          <h5 className="text-xs uppercase font-semibold text-[#211D22] tracking-wider">
                            Core Wardrobe Anchors
                          </h5>
                          <span className="text-[11px] text-[#766E79]">
                            Suits, coats, blazers & key layering pieces
                          </span>
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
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
                                  {copiedHex === c.hex ? (
                                    <Check className="w-3 h-3 text-emerald-600" />
                                  ) : (
                                    <Copy className="w-2.5 h-2.5 opacity-60" />
                                  )}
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
                    {palette.neutral_colors && palette.neutral_colors.length > 0 && (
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
                    {((palette.accent_colors && palette.accent_colors.length > 0) ||
                      (palette.bold_colors && palette.bold_colors.length > 0)) && (
                      <div className="pt-2 border-t border-[#E6E0D4]/60">
                        <div className="flex items-center justify-between mb-2">
                          <h5 className="text-xs uppercase font-semibold text-[#211D22] tracking-wider">
                            Accent Pops & Statements
                          </h5>
                          <span className="text-[11px] text-[#766E79]">
                            Scarves, ties, blouses & statement contrast
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-2.5">
                          {[...(palette.accent_colors || []), ...(palette.bold_colors || [])].map((c) => (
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
                    {palette.avoid_colors && palette.avoid_colors.length > 0 && (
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
                                <p className="text-[11px] text-[#766E79] mt-0.5">{c.reason}</p>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </CardContent>
                </Card>
              )}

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
          )}
        </div>
      )}

      {/* WEBCAM CAPTURE MODAL */}
      <Modal
        isOpen={webcamModalOpen}
        onClose={handleCloseWebcam}
        title={`Live Webcam Capture (${webcamTarget.toUpperCase()})`}
        description="Position yourself centered in frame with balanced lighting."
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
              Capture Photo
            </Button>
          </div>
        </div>
      </Modal>
    </div>
  )
}
