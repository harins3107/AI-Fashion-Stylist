import React, { useState, useRef, useEffect } from "react"
import { Link } from "react-router-dom"
import {
  Camera,
  Upload,
  RefreshCw,
  Sparkles,
  Layers,
  AlertCircle,
  Image as ImageIcon,
  X,
  Laptop,
  Palette,
  ArrowRight,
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
import type { AnalysisApiResponse } from "../types/profile"


import { useAuth } from "../context/AuthContext"
import { saveAnalysisResult, getAnalysisHistory } from "../services/analysisService"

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

  // Results state
  const [result, setResult] = useState<AnalysisApiResponse | null>(null)

  // WebCam Modal state
  const [webcamModalOpen, setWebcamModalOpen] = useState(false)
  const [webcamTarget, setWebcamTarget] = useState<"face" | "body">("face")
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)

  // File input refs
  const faceInputRef = useRef<HTMLInputElement | null>(null)
  const bodyInputRef = useRef<HTMLInputElement | null>(null)

  // Load previous analysis history from Supabase if authenticated
  useEffect(() => {
    async function loadPastAnalysis() {
      if (!isAuthenticated || !user || !isConfigured) return

      try {
        const { results } = await getAnalysisHistory(user.id)
        if (results && results.length > 0 && !result) {
          const latest = results[0]
          if (latest.raw_output && latest.raw_output.person_detected !== undefined) {
            setResult({
              ok: true,
              profile: latest.raw_output as any,
              formatted_text: `Persisted analysis from ${new Date(latest.created_at).toLocaleDateString()}`,
            })
          }
        }
      } catch (err) {
        console.warn("Could not load past analysis:", err)
      }
    }

    loadPastAnalysis()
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
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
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
      const dataUrl = canvas.toDataURL("image/jpeg", 0.9)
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
    setLoadingMessage("Executing MediaPipe Face Landmarker & YOLO Pose Analysis...")
    setError(null)
    setPersistedNotice(false)

    try {
      const resp = await runPersonalAnalysis(faceDataUrl, bodyDataUrl)
      if (resp.ok && resp.profile) {
        setResult(resp)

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
          setPersistedNotice(true)
          setTimeout(() => setPersistedNotice(false), 5000)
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


  const profile = result?.profile
  const face = profile?.face_analysis
  const body = profile?.body_analysis
  const skin = face?.skin_tone

  return (
    <div className="space-y-10 animate-in fade-in duration-300">
      <SectionHeading
        eyebrow="Computer Vision Studio"
        title="Analysis <i>Dashboard</i>"
        subtitle="Capture or upload high-resolution images to extract relative facial morphology and body proportions using our local MediaPipe and YOLOv11 pose pipeline."
        italicAccents
      />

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
              Proportion and geometry metrics have been securely saved to your account in Supabase PostgreSQL.
            </p>
          </div>
        </div>
      )}


      {/* DUAL INPUT SECTION: Face and Body */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
        {/* INPUT 1: FACE SCAN */}
        <Card className="border-[#E6E0D4] bg-white flex flex-col justify-between">
          <CardHeader>
            <div className="flex items-center justify-between">
              <Badge variant="lavender">Input 1</Badge>
              <Badge variant={faceDataUrl ? "ready" : "outline"}>
                {faceDataUrl ? "Image Ready" : "Awaiting Image"}
              </Badge>
            </div>
            <CardTitle className="mt-2 text-xl">Face Portrait Scan</CardTitle>
            <CardDescription>
              Front-facing photo with even lighting for facial geometry extraction.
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
              <button
                type="button"
                onClick={() => handleLoadSample("face", "portrait")}
                className="text-[#842D40] hover:underline font-medium"
              >
                Load Sample (Portrait)
              </button>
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
              <Badge variant="sage">Input 2</Badge>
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
          <h4 className="font-serif text-lg font-medium text-[#211D22]">Ready to Analyze Proportions</h4>
          <p className="text-xs text-[#766E79] mt-0.5">
            {faceDataUrl && bodyDataUrl
              ? "Both Face & Body images loaded. Ready for comprehensive Personal Analysis."
              : faceDataUrl
              ? "Face portrait ready. You can analyze face only or add a body photo."
              : bodyDataUrl
              ? "Body image ready. You can analyze body only or add a face photo."
              : "Select at least one photo above to initiate AI analysis."}
          </p>
        </div>
        <div className="flex items-center gap-3 w-full sm:w-auto">
          <Button
            onClick={() => {
              setFaceDataUrl(null)
              setBodyDataUrl(null)
              setResult(null)
            }}
            variant="ghost"
            disabled={loading || (!faceDataUrl && !bodyDataUrl)}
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
                Run Personal Analysis
              </>
            )}
          </Button>
        </div>
      </div>

      {/* RESULTS DISPLAY SECTION */}
      {result && result.ok && profile && (
        <div className="space-y-8 animate-in fade-in duration-300">
          <div className="flex items-center justify-between border-b border-[#E6E0D4] pb-4">
            <div>
              <span className="text-xs uppercase font-semibold text-[#842D40] tracking-wider">
                Analysis Complete
              </span>
              <h3 className="font-serif text-2xl sm:text-3xl text-[#211D22]">
                Personal Proportion Results
              </h3>
            </div>
            <Badge variant="ready" className="text-sm px-3 py-1">
              Live Output
            </Badge>
          </div>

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

            {/* Section 3 Results: Visible Skin-Tone & Colorimetry */}
            {skin && skin.success && (
              <Card className="border-[#E6E0D4] bg-white lg:col-span-2 shadow-xs">
                <CardHeader className="pb-3">
                  <div className="flex items-center justify-between">
                    <Badge variant="rose">[Section 3] Visible Skin-Tone & Colorimetry</Badge>
                    <Badge variant={skin.quality?.lighting_suitable ? "ready" : "warning"}>
                      {skin.quality?.lighting_suitable ? "Even Illumination" : "Variable Illumination"}
                    </Badge>
                  </div>
                  <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mt-2">
                    <div>
                      <CardTitle className="text-xl">
                        {skin.individual_typology_angle?.category || "Medium"} Typology (
                        {skin.individual_typology_angle?.ita_deg !== undefined
                          ? `${skin.individual_typology_angle.ita_deg > 0 ? "+" : ""}${skin.individual_typology_angle.ita_deg.toFixed(1)}°`
                          : "—"}
                        )
                      </CardTitle>
                      <CardDescription>
                        {skin.undertone?.indicative_undertone || "Neutral"} Undertone • {skin.individual_typology_angle?.description}
                      </CardDescription>
                    </div>
                    <Link to="/skin-tone">
                      <Button variant="outline" size="sm" className="border-[#E6E0D4] text-[#842D40] hover:bg-[#FAF7F1]">
                        <Palette className="w-3.5 h-3.5 mr-1.5" />
                        Full Colorimetry Studio
                        <ArrowRight className="w-3 h-3 ml-1.5" />
                      </Button>
                    </Link>
                  </div>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="flex flex-col sm:flex-row items-center gap-6 p-4 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
                    <div
                      className="w-16 h-16 rounded-xl shadow-xs border-2 border-white ring-1 ring-[#E6E0D4] shrink-0"
                      style={{ backgroundColor: skin.representative_rgb?.hex || "#D9A080" }}
                    />
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 flex-1 text-center sm:text-left">
                      <div>
                        <span className="text-[11px] text-[#766E79] uppercase font-medium">Hex Color</span>
                        <p className="font-mono font-bold text-sm text-[#842D40] mt-0.5">
                          {skin.representative_rgb?.hex?.toUpperCase() || "#D9A080"}
                        </p>
                      </div>
                      <div>
                        <span className="text-[11px] text-[#766E79] uppercase font-medium">ITA° Angle</span>
                        <p className="font-mono font-bold text-sm text-[#211D22] mt-0.5">
                          {skin.individual_typology_angle?.ita_deg !== undefined
                            ? `${skin.individual_typology_angle.ita_deg.toFixed(1)}°`
                            : "—"}
                        </p>
                      </div>
                      <div>
                        <span className="text-[11px] text-[#766E79] uppercase font-medium">CIELAB L* (Reflectance)</span>
                        <p className="font-mono font-bold text-sm text-[#211D22] mt-0.5">
                          {skin.cielab?.L !== undefined ? `${skin.cielab.L.toFixed(1)} / 100` : "—"}
                        </p>
                      </div>
                      <div>
                        <span className="text-[11px] text-[#766E79] uppercase font-medium">Hue / Chroma</span>
                        <p className="font-mono font-bold text-sm text-[#211D22] mt-0.5">
                          {skin.undertone?.hue_angle_deg !== undefined ? `${skin.undertone.hue_angle_deg}°` : "—"} /{" "}
                          {skin.undertone?.chroma !== undefined ? skin.undertone.chroma : "—"}
                        </p>
                      </div>
                    </div>
                  </div>
                </CardContent>
              </Card>
            )}
          </div>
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
