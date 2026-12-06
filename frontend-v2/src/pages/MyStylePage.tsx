import React, { useEffect, useState } from "react"
import { Link } from "react-router-dom"
import {
  Camera,
  CheckCircle2,
  Info,
  Sun,
  Sparkles,
  Copy,
  Check,
  RefreshCw,
  AlertTriangle,
} from "lucide-react"

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { EmptyState } from "../components/shared/EmptyState"
import { useAuth } from "../context/AuthContext"
import { getUserStyleProfileRecords } from "../services/analysisService"
import { getStoredProfile } from "../services/api"
import type { PersonProfile, SkinToneInfo } from "../types/profile"
import type { AnalysisResultRecord } from "../types/database"

export const MyStylePage: React.FC = () => {
  const { user, isAuthenticated, isConfigured } = useAuth()

  const [loading, setLoading] = useState(true)
  const [profile, setProfile] = useState<PersonProfile | null>(null)
  const [skinTone, setSkinTone] = useState<SkinToneInfo | null>(null)
  const [biometricRecord, setBiometricRecord] = useState<AnalysisResultRecord | null>(null)
  const [skinRecord, setSkinRecord] = useState<AnalysisResultRecord | null>(null)
  const [extras, setExtras] = useState<any>(null)
  const [copiedHex, setCopiedHex] = useState(false)

  const loadStyleProfile = async () => {
    setLoading(true)
    try {
      if (isAuthenticated && user && isConfigured) {
        // 1. Fetch persistent records from Supabase
        const { biometric, skin, error } = await getUserStyleProfileRecords(user.id)
        if (error) {
          console.warn("Could not fetch style records from Supabase, checking local storage:", error)
        }

        setBiometricRecord(biometric)
        setSkinRecord(skin)

        // Parse biometric profile
        let parsedProfile: PersonProfile | null = null
        if (biometric && biometric.raw_output && Object.keys(biometric.raw_output).length > 0) {
          parsedProfile = biometric.raw_output as PersonProfile
        }

        // Parse skin tone analysis
        let parsedSkinTone: SkinToneInfo | null = null
        if (skin) {
          if (skin.raw_output && Object.keys(skin.raw_output).length > 0) {
            parsedSkinTone = skin.raw_output as SkinToneInfo
          } else if (skin.measurements && Object.keys(skin.measurements).length > 0) {
            parsedSkinTone = {
              success: true,
              cielab: skin.measurements.cielab,
              individual_typology_angle: skin.measurements.individual_typology_angle,
              undertone: skin.measurements.undertone,
              representative_rgb: skin.measurements.representative_rgb,
              palette: skin.recommendations?.palette,
              quality: skin.measurements.quality,
              model_version: skin.model_version || undefined,
            }
          }
        }

        // 2. Check local storage if missing from Supabase
        const { profile: stored, extras: storedExtras } = getStoredProfile()
        if (!parsedProfile && stored) {
          parsedProfile = stored
        }
        if (!parsedSkinTone && stored?.face_analysis?.skin_tone?.success) {
          parsedSkinTone = stored.face_analysis.skin_tone
        }

        setProfile(parsedProfile)
        setSkinTone(parsedSkinTone)
        setExtras(storedExtras)
      } else {
        // Fallback for unauthenticated / guest sessions
        const { profile: stored, extras: storedExtras } = getStoredProfile()
        setProfile(stored)
        setSkinTone(stored?.face_analysis?.skin_tone || null)
        setExtras(storedExtras)
      }
    } catch (err) {
      console.error("Error loading style profile:", err)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadStyleProfile()
  }, [isAuthenticated, user, isConfigured])

  const copyToClipboard = (text: string) => {
    navigator.clipboard.writeText(text)
    setCopiedHex(true)
    setTimeout(() => setCopiedHex(false), 2000)
  }

  const face = profile?.face_analysis
  const body = profile?.body_analysis

  const hasFace = Boolean(face?.face_detected)
  const hasBody = Boolean(body?.person_detected)
  const hasSkin = Boolean(skinTone?.success || skinTone?.cielab || skinTone?.representative_rgb)

  const scanCount = (hasFace ? 1 : 0) + (hasBody ? 1 : 0) + (hasSkin ? 1 : 0)
  const hasAnyData = hasFace || hasBody || hasSkin || Boolean(profile)

  const representativeHex = skinTone?.representative_rgb?.hex || "#D9A080"
  const itaDeg = skinTone?.individual_typology_angle?.ita_deg ?? 0
  const itaCategory = skinTone?.individual_typology_angle?.category || skinRecord?.classification || "Intermediate"
  const palette = skinTone?.palette

  return (
    <div className="space-y-10 animate-in fade-in duration-300">
      <SectionHeading
        eyebrow="Biometric Harmony & Aesthetics"
        title="Personal Style <i>Profile</i>"
        subtitle="Your personalized style identity synthesized from computer-vision facial landmarks, body ratios, and dermatological skin-tone colorimetry."
        italicAccents
        action={
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={loadStyleProfile}
              disabled={loading}
              className="border-[#E6E0D4] text-[#211D22] text-xs h-9 gap-1.5"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </Button>
            <Link to="/analysis">
              <Button variant="outline" size="sm" className="border-[#E6E0D4] text-[#211D22] text-xs h-9 gap-1.5">
                <Camera className="w-3.5 h-3.5" />
                {hasFace || hasBody ? "Update Face/Body" : "Run Proportion Scan"}
              </Button>
            </Link>
            <Link to="/skin-tone">
              <Button variant="burgundy" size="sm" className="text-xs h-9 gap-1.5">
                <Sun className="w-3.5 h-3.5" />
                {hasSkin ? "Update Skin Tone" : "Analyze Skin Tone"}
              </Button>
            </Link>
          </div>
        }
      />

      {loading ? (
        <Card className="border-[#E6E0D4] bg-white p-12 text-center">
          <div className="flex flex-col items-center justify-center space-y-3">
            <RefreshCw className="w-8 h-8 text-[#842D40] animate-spin" />
            <p className="text-sm font-medium text-[#211D22]">Loading verified style profile from Supabase...</p>
            <p className="text-xs text-[#766E79]">Retrieving morphological landmarks and dermatological colorimetry.</p>
          </div>
        </Card>
      ) : !hasAnyData ? (
        <EmptyState
          icon={Camera}
          title="No Style Profile Available"
          description="You haven't run a face, body proportion, or skin tone scan yet. Upload a photo or use the camera to calculate your facial geometry, body balance, and colorimetry."
          actionLabel="Open Analysis Studio"
          onAction={() => (window.location.href = "/analysis")}
        />
      ) : (
        <div className="space-y-8">
          {/* Top Status Banner */}
          <div className="p-4 sm:p-5 rounded-2xl bg-[#ECE7FD]/60 border border-[#D9D0FA] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-[#211D22]">
            <div className="flex items-center gap-3">
              <div className="w-9 h-9 rounded-full bg-[#842D40] text-white flex items-center justify-center shrink-0">
                <CheckCircle2 className="w-5 h-5" />
              </div>
              <div>
                <p className="font-medium text-sm">
                  Active Personal Analysis Profile
                </p>
                <div className="flex flex-wrap items-center gap-2 mt-0.5">
                  <span className="text-xs text-[#766E79]">
                    Completeness: {scanCount} of 3 Scans Complete ({scanCount === 3 ? "Full Biometric + Colorimetric Profile" : hasFace && hasBody ? "Face & Body Proportions" : hasSkin ? "Skin Tone Colorimetry" : "Partial Profile"})
                  </span>
                </div>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Badge variant={isAuthenticated && (biometricRecord || skinRecord) ? "ready" : "lavender"} className="text-xs">
                {isAuthenticated && (biometricRecord || skinRecord) ? "Supabase Cloud Verified" : "Session Data"}
              </Badge>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            {/* SECTION 1: Face Analysis */}
            <Card className="border-[#E6E0D4] bg-white">
              <CardHeader className="pb-4">
                <div className="flex items-center justify-between">
                  <Badge variant="rose">Section 1</Badge>
                  {face?.face_detected ? (
                    <Badge variant="ready">Face Detected</Badge>
                  ) : (
                    <Badge variant="warning">Not Scanned</Badge>
                  )}
                </div>
                <CardTitle className="mt-2 text-2xl">Facial Morphology</CardTitle>
                <CardDescription>
                  Landmark-derived proportions normalized against face height (MediaPipe 478 points).
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                {face && face.face_detected ? (
                  <>
                    <div className="flex items-center justify-between p-4 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
                      <div>
                        <span className="text-xs text-[#766E79] uppercase font-semibold">Estimated Shape</span>
                        <div className="text-2xl font-serif font-bold text-[#842D40] capitalize mt-0.5">
                          {face.face_shape?.category || "Analyzed"}
                        </div>
                      </div>
                      <div className="text-right">
                        <span className="text-xs text-[#766E79] uppercase font-semibold">Model Confidence</span>
                        <div className="text-base font-semibold text-[#211D22] mt-0.5">
                          {((face.face_shape?.confidence || 0) * 100).toFixed(1)}%
                        </div>
                      </div>
                    </div>

                    {/* Annotated preview if available */}
                    {extras?.faceAnnotatedUrl && (
                      <div className="rounded-xl overflow-hidden border border-[#E6E0D4] bg-[#FAF7F1]">
                        <img
                          src={extras.faceAnnotatedUrl}
                          alt="Annotated face"
                          className="w-full max-h-64 object-contain mx-auto"
                        />
                      </div>
                    )}

                    {/* Measurements Table */}
                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-3">
                        Relative Proportions (Normalized to Height = 1.0)
                      </h4>
                      <div className="space-y-2 text-sm">
                        <div className="flex justify-between py-1.5 border-b border-[#E6E0D4]/60">
                          <span className="text-[#766E79]">Width / Height Ratio</span>
                          <span className="font-mono font-medium">{face.measurements?.width_height_ratio?.toFixed(4) || "—"}</span>
                        </div>
                        <div className="flex justify-between py-1.5 border-b border-[#E6E0D4]/60">
                          <span className="text-[#766E79]">Forehead Width</span>
                          <span className="font-mono font-medium">{face.measurements?.forehead_width?.toFixed(4) || "—"}</span>
                        </div>
                        <div className="flex justify-between py-1.5 border-b border-[#E6E0D4]/60">
                          <span className="text-[#766E79]">Cheekbone Width</span>
                          <span className="font-mono font-medium">{face.measurements?.cheekbone_width?.toFixed(4) || "—"}</span>
                        </div>
                        <div className="flex justify-between py-1.5 border-b border-[#E6E0D4]/60">
                          <span className="text-[#766E79]">Jaw Width</span>
                          <span className="font-mono font-medium">{face.measurements?.jaw_width?.toFixed(4) || "—"}</span>
                        </div>
                        <div className="flex justify-between py-1.5">
                          <span className="text-[#766E79]">Cheekbone-to-Jaw Ratio</span>
                          <span className="font-mono font-medium">{face.measurements?.cheekbone_to_jaw?.toFixed(4) || "—"}</span>
                        </div>
                      </div>
                    </div>

                    <div className="p-3.5 rounded-xl bg-[#FAF7F1] text-xs text-[#766E79] leading-relaxed flex items-start gap-2">
                      <Info className="w-4 h-4 text-[#842D40] shrink-0 mt-0.5" />
                      <span>{face.disclaimer || "Relative proportions in image space. Not centimetres or medical assessments."}</span>
                    </div>
                  </>
                ) : (
                  <div className="p-6 rounded-xl bg-[#FAF7F1] border border-dashed border-[#E6E0D4] text-center space-y-3">
                    <p className="text-sm text-[#766E79]">
                      No facial morphology scan has been recorded yet.
                    </p>
                    <Link to="/analysis">
                      <Button size="sm" variant="outline" className="text-xs border-[#E6E0D4]">
                        Run Facial Scan in Studio
                      </Button>
                    </Link>
                  </div>
                )}
              </CardContent>
            </Card>

            {/* SECTION 2: Body Proportions */}
            <Card className="border-[#E6E0D4] bg-white">
              <CardHeader className="pb-4">
                <div className="flex items-center justify-between">
                  <Badge variant="rose">Section 2</Badge>
                  {body?.person_detected ? (
                    <Badge variant="ready">Body Detected</Badge>
                  ) : (
                    <Badge variant="warning">Not Scanned</Badge>
                  )}
                </div>
                <CardTitle className="mt-2 text-2xl">Body Silhouette</CardTitle>
                <CardDescription>
                  Full body keypoints extracted via Ultralytics YOLOv11 Pose.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                {body && body.person_detected ? (
                  <>
                    <div className="flex items-center justify-between p-4 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
                      <div>
                        <span className="text-xs text-[#766E79] uppercase font-semibold">Proportion Class</span>
                        <div className="text-2xl font-serif font-bold text-[#842D40] capitalize mt-0.5">
                          {body.proportion_analysis?.category?.replace("_", " ") || "Balanced"}
                        </div>
                      </div>
                      <div className="text-right">
                        <span className="text-xs text-[#766E79] uppercase font-semibold">Pose Confidence</span>
                        <div className="text-base font-semibold text-[#211D22] mt-0.5">
                          {((body.pose_confidence || 0) * 100).toFixed(1)}%
                        </div>
                      </div>
                    </div>

                    {/* Annotated preview if available */}
                    {extras?.bodyAnnotatedUrl && (
                      <div className="rounded-xl overflow-hidden border border-[#E6E0D4] bg-[#FAF7F1]">
                        <img
                          src={extras.bodyAnnotatedUrl}
                          alt="Annotated body"
                          className="w-full max-h-64 object-contain mx-auto"
                        />
                      </div>
                    )}

                    {/* Metrics Table */}
                    <div>
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-3">
                        Ratios & Spatial Relationships
                      </h4>
                      <div className="space-y-2 text-sm">
                        <div className="flex justify-between py-1.5 border-b border-[#E6E0D4]/60">
                          <span className="text-[#766E79]">Shoulder-to-Hip Ratio</span>
                          <span className="font-mono font-medium">{body.ratios?.shoulder_to_hip?.toFixed(4) || "—"}</span>
                        </div>
                        <div className="flex justify-between py-1.5 border-b border-[#E6E0D4]/60">
                          <span className="text-[#766E79]">Torso-to-Leg Ratio</span>
                          <span className="font-mono font-medium">{body.ratios?.torso_to_leg?.toFixed(4) || "—"}</span>
                        </div>
                        <div className="flex justify-between py-1.5 border-b border-[#E6E0D4]/60">
                          <span className="text-[#766E79]">Waist-to-Hip Ratio (Estimated)</span>
                          <span className="font-mono font-medium">{body.ratios?.waist_to_hip?.toFixed(4) || "—"}</span>
                        </div>
                        <div className="flex justify-between py-1.5 border-b border-[#E6E0D4]/60">
                          <span className="text-[#766E79]">Leg-to-Body Proportion</span>
                          <span className="font-mono font-medium">{body.ratios?.leg_to_body?.toFixed(4) || "—"}</span>
                        </div>
                      </div>
                    </div>

                    <div className="p-3.5 rounded-xl bg-[#FAF7F1] text-xs text-[#766E79] leading-relaxed flex items-start gap-2">
                      <Info className="w-4 h-4 text-[#842D40] shrink-0 mt-0.5" />
                      <span>Waist is estimated along torso axis (t=0.45, taper=0.92) as pose landmarks do not detect physical waistlines.</span>
                    </div>
                  </>
                ) : (
                  <div className="p-6 rounded-xl bg-[#FAF7F1] border border-dashed border-[#E6E0D4] text-center space-y-3">
                    <p className="text-sm text-[#766E79]">
                      No body proportion scan has been recorded yet.
                    </p>
                    <Link to="/analysis">
                      <Button size="sm" variant="outline" className="text-xs border-[#E6E0D4]">
                        Run Full-Body Scan in Studio
                      </Button>
                    </Link>
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          {/* SECTION 3: Visible Skin Tone & Curated Colorimetry */}
          <Card className="border-[#E6E0D4] bg-white overflow-hidden">
            <CardHeader className="pb-4">
              <div className="flex items-center justify-between">
                <Badge variant="rose">Section 3</Badge>
                {hasSkin ? (
                  <Badge variant="ready">Tone Analyzed</Badge>
                ) : (
                  <Badge variant="warning">Not Analyzed</Badge>
                )}
              </div>
              <CardTitle className="mt-2 text-2xl">Visible Skin Tone & Colorimetry</CardTitle>
              <CardDescription>
                Objective CIELAB and dermatological Individual Typology Angle (ITA°) for personalized color palettes.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              {hasSkin && skinTone ? (
                <>
                  {/* Colorimetric Summary Block */}
                  <div className="p-5 rounded-2xl bg-[#FAF7F1] border border-[#E6E0D4] flex flex-col md:flex-row items-center md:items-start gap-6">
                    {/* Big representative skin swatch */}
                    <div className="relative shrink-0 text-center">
                      <div
                        className="w-24 h-24 rounded-2xl shadow-md border-2 border-white ring-1 ring-[#E6E0D4] mx-auto transition-transform hover:scale-105 duration-200"
                        style={{ backgroundColor: representativeHex }}
                      />
                      <button
                        onClick={() => copyToClipboard(representativeHex)}
                        className="mt-2 inline-flex items-center gap-1 text-[11px] font-mono text-[#766E79] hover:text-[#211D22] transition-colors"
                        title="Copy Hex"
                      >
                        {copiedHex ? (
                          <>
                            <Check className="w-3 h-3 text-[#588157]" />
                            <span className="text-[#588157]">Copied!</span>
                          </>
                        ) : (
                          <>
                            <Copy className="w-3 h-3" />
                            <span>{representativeHex.toUpperCase()}</span>
                          </>
                        )}
                      </button>
                    </div>

                    {/* Classification details */}
                    <div className="flex-1 space-y-2 text-center md:text-left">
                      <div className="flex flex-wrap items-center justify-center md:justify-start gap-2">
                        <Badge variant="rose" className="text-xs">
                          {itaCategory} Phototype
                        </Badge>
                        <Badge variant="outline" className="text-xs font-mono">
                          ITA: {itaDeg > 0 ? `+${itaDeg.toFixed(1)}°` : `${itaDeg.toFixed(1)}°`}
                        </Badge>
                        <Badge variant="sage" className="text-xs">
                          {skinTone.undertone?.indicative_undertone || "Neutral"} Undertone
                        </Badge>
                        {palette?.palette_name && (
                          <Badge variant="lavender" className="text-xs">
                            {palette.palette_name}
                          </Badge>
                        )}
                      </div>

                      <h4 className="font-serif text-xl font-semibold text-[#211D22]">
                        {itaCategory} Skin Profile with {skinTone.undertone?.indicative_undertone || "Balanced"} Undertone
                      </h4>
                      <p className="text-xs text-[#766E79] leading-relaxed max-w-2xl">
                        {skinTone.individual_typology_angle?.description ||
                          "Photometric measurement based on individual typology angle and CIELAB colorimetry."}
                      </p>

                      {skinRecord?.created_at && (
                        <p className="text-[11px] text-[#766E79]/70 pt-1">
                          Saved in Supabase: {new Date(skinRecord.created_at).toLocaleDateString()} at{" "}
                          {new Date(skinRecord.created_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                        </p>
                      )}
                    </div>

                    <Link to="/skin-tone" className="shrink-0">
                      <Button variant="outline" size="sm" className="border-[#E6E0D4] text-xs h-8">
                        Re-run Studio Scan
                      </Button>
                    </Link>
                  </div>

                  {/* Measurements & Colorimetry Grid */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
                    <div className="p-3.5 rounded-xl bg-white border border-[#E6E0D4]">
                      <span className="text-[11px] text-[#766E79] font-medium uppercase tracking-wider">CIELAB Coordinates</span>
                      <div className="mt-1 font-mono text-sm font-semibold text-[#211D22]">
                        L* {skinTone.cielab?.L?.toFixed(1) ?? "—"}, a* {skinTone.cielab?.a?.toFixed(1) ?? "—"}, b* {skinTone.cielab?.b?.toFixed(1) ?? "—"}
                      </div>
                      <span className="text-[10px] text-[#766E79]">Surface reflectance</span>
                    </div>

                    <div className="p-3.5 rounded-xl bg-white border border-[#E6E0D4]">
                      <span className="text-[11px] text-[#766E79] font-medium uppercase tracking-wider">ITA° Angle</span>
                      <div className="mt-1 font-mono text-sm font-semibold text-[#842D40]">
                        {itaDeg > 0 ? `+${itaDeg.toFixed(1)}°` : `${itaDeg.toFixed(1)}°`}
                      </div>
                      <span className="text-[10px] text-[#766E79]">{itaCategory} phototype</span>
                    </div>

                    <div className="p-3.5 rounded-xl bg-white border border-[#E6E0D4]">
                      <span className="text-[11px] text-[#766E79] font-medium uppercase tracking-wider">Undertone Metrics</span>
                      <div className="mt-1 font-mono text-sm font-semibold text-[#211D22]">
                        Hue {skinTone.undertone?.hue_angle_deg?.toFixed(1) ?? "—"}°, Chroma {skinTone.undertone?.chroma?.toFixed(1) ?? "—"}
                      </div>
                      <span className="text-[10px] text-[#766E79]">{skinTone.undertone?.indicative_undertone || "Neutral"} category</span>
                    </div>

                    <div className="p-3.5 rounded-xl bg-white border border-[#E6E0D4]">
                      <span className="text-[11px] text-[#766E79] font-medium uppercase tracking-wider">Quality Confidence</span>
                      <div className="mt-1 font-mono text-sm font-semibold text-[#588157]">
                        {skinTone.quality?.confidence ? `${(skinTone.quality.confidence * 100).toFixed(0)}%` : "Verified"}
                      </div>
                      <span className="text-[10px] text-[#766E79]">
                        {skinTone.quality?.lighting_suitable ? "Diffuse daylight" : "Checked"}
                      </span>
                    </div>
                  </div>

                  {/* Curated Personalized Fashion Palette */}
                  {palette && (
                    <div className="space-y-4 pt-2">
                      <div className="flex items-center justify-between border-b border-[#E6E0D4] pb-2">
                        <div>
                          <h4 className="font-serif text-lg font-medium text-[#211D22]">
                            Curated Seasonal Fashion Palette
                          </h4>
                          <p className="text-xs text-[#766E79]">
                            {palette.palette_name} — Harmonized against measured CIELAB lightness and undertone chroma.
                          </p>
                        </div>
                        <Badge variant="lavender" className="text-xs">
                          {palette.engine_type === "trained_ml_model" ? "ML Curated" : "Color Science"}
                        </Badge>
                      </div>

                      {/* Primary / Core Colors */}
                      {palette.core_colors && palette.core_colors.length > 0 && (
                        <div>
                          <span className="text-xs font-semibold uppercase tracking-wider text-[#766E79] block mb-2.5">
                            Core Harmony Silhouettes
                          </span>
                          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3">
                            {palette.core_colors.map((c, i) => (
                              <div
                                key={i}
                                className="p-3 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] space-y-2 group hover:border-[#842D40] transition-colors"
                              >
                                <div
                                  className="w-full h-12 rounded-lg shadow-2xs border border-black/10 transition-transform group-hover:scale-105"
                                  style={{ backgroundColor: c.hex }}
                                />
                                <div>
                                  <p className="text-xs font-medium text-[#211D22] truncate" title={c.name}>
                                    {c.name}
                                  </p>
                                  <p className="text-[10px] font-mono text-[#766E79]">{c.hex.toUpperCase()}</p>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Accent & Neutral Colors */}
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-2">
                        {palette.accent_colors && palette.accent_colors.length > 0 && (
                          <div className="p-4 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] space-y-3">
                            <span className="text-xs font-semibold uppercase tracking-wider text-[#766E79] block">
                              Accent & Contrast Pop
                            </span>
                            <div className="flex flex-wrap gap-2.5">
                              {palette.accent_colors.map((c, i) => (
                                <div
                                  key={i}
                                  className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-white border border-[#E6E0D4] text-xs shadow-2xs"
                                >
                                  <div
                                    className="w-4 h-4 rounded-full border border-black/10 shrink-0"
                                    style={{ backgroundColor: c.hex }}
                                  />
                                  <span className="font-medium text-[#211D22]">{c.name}</span>
                                  <span className="text-[10px] font-mono text-[#766E79]">{c.hex}</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {palette.neutral_colors && palette.neutral_colors.length > 0 && (
                          <div className="p-4 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4] space-y-3">
                            <span className="text-xs font-semibold uppercase tracking-wider text-[#766E79] block">
                              Base Neutrals & Foundations
                            </span>
                            <div className="flex flex-wrap gap-2.5">
                              {palette.neutral_colors.map((c, i) => (
                                <div
                                  key={i}
                                  className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-white border border-[#E6E0D4] text-xs shadow-2xs"
                                >
                                  <div
                                    className="w-4 h-4 rounded-full border border-black/10 shrink-0"
                                    style={{ backgroundColor: c.hex }}
                                  />
                                  <span className="font-medium text-[#211D22]">{c.name}</span>
                                  <span className="text-[10px] font-mono text-[#766E79]">{c.hex}</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>

                      {/* Colors to Avoid or Tone Down */}
                      {palette.avoid_colors && palette.avoid_colors.length > 0 && (
                        <div className="p-4 rounded-xl bg-[#FFF9F9] border border-[#F8B4B4]/50 space-y-2.5">
                          <div className="flex items-center gap-2 text-xs font-semibold text-[#842D40]">
                            <AlertTriangle className="w-4 h-4 text-[#842D40]" />
                            <span>Colours to Style Mindfully (Low Contrast or Discordant Undertone)</span>
                          </div>
                          <div className="flex flex-wrap gap-2">
                            {palette.avoid_colors.map((c, i) => (
                              <div
                                key={i}
                                className="flex items-center gap-2 px-2.5 py-1 rounded-md bg-white border border-[#F8B4B4] text-xs"
                                title={c.reason}
                              >
                                <div
                                  className="w-3.5 h-3.5 rounded-full border border-black/10 shrink-0"
                                  style={{ backgroundColor: c.hex }}
                                />
                                <span className="text-[#211D22]">{c.name}</span>
                                <span className="text-[10px] text-[#766E79]">({c.reason.split(",")[0]})</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  <div className="p-3.5 rounded-xl bg-[#FAF7F1] text-xs text-[#766E79] leading-relaxed flex items-start gap-2">
                    <Info className="w-4 h-4 text-[#842D40] shrink-0 mt-0.5" />
                    <span>
                      {skinTone.disclaimer ||
                        "Visible skin-tone estimation represents photographic surface colour measured under current image lighting conditions using CIELAB and ITA°. It is not a medical analysis, genetic evaluation, or racial classification."}
                    </span>
                  </div>
                </>
              ) : (
                <div className="p-8 rounded-xl bg-[#FAF7F1] border border-dashed border-[#E6E0D4] text-center space-y-4">
                  <div className="w-12 h-12 rounded-full bg-[#FAF0E6] text-[#842D40] flex items-center justify-center mx-auto">
                    <Sun className="w-6 h-6" />
                  </div>
                  <div className="max-w-md mx-auto space-y-1.5">
                    <h4 className="font-serif text-lg font-semibold text-[#211D22]">
                      Skin Tone & Colorimetry Not Yet Analyzed
                    </h4>
                    <p className="text-xs text-[#766E79] leading-relaxed">
                      You haven't run a visible skin-tone analysis yet. Upload a portrait in the Skin Tone Studio to calculate your objective CIELAB colorimetry and unlock your tailored seasonal fashion palette.
                    </p>
                  </div>
                  <Link to="/skin-tone">
                    <Button variant="burgundy" size="sm" className="text-xs gap-1.5 shadow-xs">
                      <Sparkles className="w-3.5 h-3.5" />
                      Open Skin Tone Studio
                    </Button>
                  </Link>
                </div>
              )}
            </CardContent>
          </Card>

          {/* SECTION 4: Tailored Silhouette & Styling Guidelines */}
          <Card className="border-[#E6E0D4] bg-white">
            <CardHeader>
              <Badge variant="lavender" className="w-fit">Styling Matrix</Badge>
              <CardTitle className="text-2xl mt-1.5">Curated Silhouette & Color Guidelines</CardTitle>
              <CardDescription>
                Translating geometric measurements and colorimetry into practical sartorial rules.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div className="p-5 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
                  <h4 className="font-serif text-lg font-medium text-[#211D22] mb-2">Recommended Necklines</h4>
                  <p className="text-xs text-[#766E79] leading-relaxed mb-3">
                    {face?.face_shape?.category === "diamond" || face?.face_shape?.category === "oval"
                      ? "Gentle boatneck, scoop, or classic V-necks elongate the collarbone and harmonize with angular facial contours."
                      : "Open necklines and soft collars balance structured jawlines."}
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    <Badge variant="outline">V-Neck</Badge>
                    <Badge variant="outline">Boatneck</Badge>
                    <Badge variant="outline">Open Collar</Badge>
                  </div>
                </div>

                <div className="p-5 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
                  <h4 className="font-serif text-lg font-medium text-[#211D22] mb-2">Tailoring & Fit</h4>
                  <p className="text-xs text-[#766E79] leading-relaxed mb-3">
                    {body?.proportion_analysis?.category === "shoulder_dominant"
                      ? "Unstructured soft-shoulder blazers, wide-leg trousers, and A-line skirts balance upper body dominance."
                      : "High-rise tailored trousers and structured mid-length jackets maintain balanced vertical lines."}
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    <Badge variant="outline">Wide-Leg Pants</Badge>
                    <Badge variant="outline">Soft Shoulders</Badge>
                    <Badge variant="outline">A-Line</Badge>
                  </div>
                </div>

                <div className="p-5 rounded-xl bg-[#FAF7F1] border border-[#E6E0D4]">
                  <h4 className="font-serif text-lg font-medium text-[#211D22] mb-2">Harmonious Palette</h4>
                  <p className="text-xs text-[#766E79] leading-relaxed mb-3">
                    {palette?.palette_name
                      ? `${palette.palette_name}: Tailored to your ${itaCategory} skin tone and ${skinTone?.undertone?.indicative_undertone || "balanced"} undertone.`
                      : "Earthy neutrals, deep burgundies, and muted pastels complement balanced natural complexions."}
                  </p>
                  <div className="flex items-center gap-2 mt-2">
                    {palette?.core_colors && palette.core_colors.length > 0 ? (
                      palette.core_colors.slice(0, 5).map((c, i) => (
                        <div
                          key={i}
                          className="w-6 h-6 rounded-full border border-black/10 shadow-2xs"
                          style={{ backgroundColor: c.hex }}
                          title={c.name}
                        />
                      ))
                    ) : (
                      <>
                        <div className="w-6 h-6 rounded-full bg-[#842D40] border border-black/10" title="Deep Burgundy" />
                        <div className="w-6 h-6 rounded-full bg-[#FAF7F1] border border-[#E6E0D4]" title="Warm Ivory" />
                        <div className="w-6 h-6 rounded-full bg-[#D9D0FA] border border-black/10" title="Soft Lavender" />
                        <div className="w-6 h-6 rounded-full bg-[#C8D9C1] border border-black/10" title="Sage Green" />
                        <div className="w-6 h-6 rounded-full bg-[#211D22] border border-black/10" title="Ink Black" />
                      </>
                    )}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  )
}
