import type {
  AnalysisApiResponse,
  DesktopCaptureResponse,
  PersonProfile,
  SampleApiResponse,
  SkinToneInfo,
  FaceShapeInfo,
} from "../types/profile"

const API_BASE_URL = import.meta.env.VITE_API_URL || ""
const STORAGE_KEY_PROFILE = "ai_fashion_latest_profile"
const STORAGE_KEY_IMAGES = "ai_fashion_latest_images"

export async function fetchSampleImage(
  kind: "face" | "body",
  name: string = "portrait"
): Promise<SampleApiResponse> {
  try {
    const res = await fetch(
      `${API_BASE_URL}/api/sample?kind=${encodeURIComponent(kind)}&name=${encodeURIComponent(name)}`
    )
    if (!res.ok) {
      throw new Error(`HTTP error ${res.status}`)
    }
    return await res.json()
  } catch (err: any) {
    return { ok: false, error: err.message || "Failed to load sample image" }
  }
}

export async function triggerDesktopCapture(
  kind: "face" | "body"
): Promise<DesktopCaptureResponse> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/capture-desktop`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind }),
    })
    if (!res.ok) {
      throw new Error(`Server returned ${res.status}`)
    }
    return await res.json()
  } catch (err: any) {
    return { ok: false, error: err.message || "Desktop camera trigger failed" }
  }
}

export async function runPersonalAnalysis(
  faceDataUrl: string | null,
  bodyDataUrl: string | null
): Promise<AnalysisApiResponse> {
  if (!faceDataUrl && !bodyDataUrl) {
    return { ok: false, error: "Please provide at least a face image or body image." }
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        face_image: faceDataUrl,
        body_image: bodyDataUrl,
      }),
    })

    const contentType = res.headers.get("content-type") || ""
    if (!res.ok) {
      if (contentType.includes("application/json")) {
        const errJson = await res.json().catch(() => null)
        return { ok: false, error: errJson?.error || `Analysis failed (HTTP ${res.status})` }
      }
      return { ok: false, error: `Backend server error (HTTP ${res.status}). Ensure backend is reachable.` }
    }

    if (!contentType.includes("application/json")) {
      const textPreview = (await res.text()).slice(0, 100)
      return { ok: false, error: `Invalid response format (expected JSON, received ${contentType || "HTML"}: ${textPreview}...)` }
    }

    const data: AnalysisApiResponse = await res.json()
    if (data.ok && data.profile) {
      saveProfileToStorage(data.profile, {
        faceAnnotatedUrl: data.face_annotated_url || null,
        bodyAnnotatedUrl: data.body_annotated_url || null,
        formattedText: data.formatted_text || "",
      })
    }
    return data
  } catch (err: any) {
    return {
      ok: false,
      error: `Analysis API connection error: ${err.message}. Ensure the backend server is running on port 5000.`,
    }
  }
}

export async function runSkinToneAnalysis(
  faceDataUrl: string
): Promise<{
  ok: boolean
  skin_tone?: SkinToneInfo
  face_shape?: FaceShapeInfo
  quality?: any
  error?: string
}> {
  if (!faceDataUrl) {
    return { ok: false, error: "Please provide a valid face photo." }
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/skin-tone`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ face_image: faceDataUrl }),
    })

    const contentType = res.headers.get("content-type") || ""

    // If /api/skin-tone is OK and returned JSON
    if (res.ok && contentType.includes("application/json")) {
      const data = await res.json()
      if (data.ok && data.skin_tone) {
        saveSkinToneToStorage(data.skin_tone)
        return data
      }
      if (data.error) {
        return { ok: false, error: data.error }
      }
    }

    // Graceful fallback to /api/analyze if /api/skin-tone is not found or failed
    const analyzeRes = await runPersonalAnalysis(faceDataUrl, null)
    if (analyzeRes.ok && analyzeRes.profile?.face_analysis?.skin_tone?.success) {
      return {
        ok: true,
        skin_tone: analyzeRes.profile.face_analysis.skin_tone,
        face_shape: analyzeRes.profile.face_analysis.face_shape,
      }
    }

    // If both failed, provide informative diagnostics
    if (!res.ok) {
      if (contentType.includes("application/json")) {
        const errData = await res.json().catch(() => null)
        if (errData?.error) return { ok: false, error: errData.error }
      }
      return {
        ok: false,
        error: `Skin tone endpoint returned HTTP ${res.status} (${res.statusText || "Error"}). Please ensure the latest backend server is running on port 5000.`,
      }
    }

    return {
      ok: false,
      error: analyzeRes.error || "Unable to extract skin tone from portrait.",
    }
  } catch (err: any) {
    return {
      ok: false,
      error: `Skin tone API connection error: ${err.message}. Check backend connection.`,
    }
  }
}

export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as string)
    reader.onerror = (err) => reject(err)
    reader.readAsDataURL(file)
  })
}

export function saveProfileToStorage(
  profile: PersonProfile,
  extras?: {
    faceAnnotatedUrl?: string | null
    bodyAnnotatedUrl?: string | null
    formattedText?: string
  }
): void {
  try {
    localStorage.setItem(STORAGE_KEY_PROFILE, JSON.stringify(profile))
    if (extras) {
      localStorage.setItem(STORAGE_KEY_IMAGES, JSON.stringify(extras))
    }
  } catch (e) {
    console.warn("Could not save profile to localStorage", e)
  }
}

export function saveSkinToneToStorage(skinTone: SkinToneInfo): void {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_PROFILE)
    let profile: PersonProfile
    if (raw) {
      profile = JSON.parse(raw)
    } else {
      profile = {
        person_detected: true,
        completeness: { complete: false, has_face: false, has_body: false },
        notes: [],
        created_at: new Date().toISOString(),
      }
    }
    if (!profile.face_analysis) {
      profile.face_analysis = { face_detected: true }
    }
    profile.face_analysis.skin_tone = skinTone
    localStorage.setItem(STORAGE_KEY_PROFILE, JSON.stringify(profile))
  } catch (e) {
    console.warn("Could not save skin tone to localStorage", e)
  }
}

export function getStoredProfile(): {
  profile: PersonProfile | null
  extras: {
    faceAnnotatedUrl?: string | null
    bodyAnnotatedUrl?: string | null
    formattedText?: string
  } | null
} {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_PROFILE)
    const rawExtras = localStorage.getItem(STORAGE_KEY_IMAGES)
    return {
      profile: raw ? JSON.parse(raw) : null,
      extras: rawExtras ? JSON.parse(rawExtras) : null,
    }
  } catch {
    return { profile: null, extras: null }
  }
}

export function clearStoredProfile(): void {
  localStorage.removeItem(STORAGE_KEY_PROFILE)
  localStorage.removeItem(STORAGE_KEY_IMAGES)
}

// ==========================================
// Local Ollama AI Integration Services
// ==========================================

export interface AiStatusResponse {
  ok: boolean
  reachable: boolean
  base_url: string
  installed_models: string[]
  chat_model: string
  chat_model_available: boolean
  vision_model: string
  vision_model_available: boolean
  vision_supported: boolean
  backup_model?: string | null
  backup_model_available?: boolean
  ready: boolean
  status_code: string
  message: string
}

export async function fetchAiStatus(): Promise<AiStatusResponse> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/ai/status`)
    if (!res.ok) {
      return {
        ok: false,
        reachable: false,
        base_url: "http://localhost:11434",
        installed_models: [],
        chat_model: "qwen3.5:4b",
        chat_model_available: false,
        vision_model: "qwen3.5:4b",
        vision_model_available: false,
        vision_supported: false,
        ready: false,
        status_code: "BACKEND_ERROR",
        message: `Backend API returned HTTP ${res.status}`,
      }
    }
    return await res.json()
  } catch (err: any) {
    return {
      ok: false,
      reachable: false,
      base_url: "http://localhost:11434",
      installed_models: [],
      chat_model: "qwen3.5:4b",
      chat_model_available: false,
      vision_model: "qwen3.5:4b",
      vision_model_available: false,
      vision_supported: false,
      ready: false,
      status_code: "CONNECTION_FAILED",
      message: `Cannot reach backend on port 5000: ${err.message || err}`,
    }
  }
}

export interface StylistChatRequest {
  messages: Array<{ role: "user" | "assistant" | "stylist"; content: string }>
  user_context?: {
    name?: string
    face_shape?: string
    body_type?: string
    skin_tone?: any
    preferred_styles?: string[]
    preferred_occasions?: string[]
    wardrobe_items?: Array<{
      name: string
      category: string
      colors?: string[]
      brand?: string
    }>
  }
}

export interface StylistChatResponse {
  ok: boolean
  reply?: string
  model?: string
  error?: string
  error_code?: string
}

export async function sendStylistChat(
  payload: StylistChatRequest,
  accessToken?: string | null
): Promise<StylistChatResponse> {
  if (!accessToken) {
    return {
      ok: false,
      error_code: "UNAUTHORIZED",
      error: "Authentication required. Please sign in to consult the AI Stylist.",
    }
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/ai/stylist/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${accessToken}`,
      },
      body: JSON.stringify(payload),
    })

    const contentType = res.headers.get("content-type") || ""
    if (!res.ok) {
      if (contentType.includes("application/json")) {
        const errJson = await res.json().catch(() => null)
        return {
          ok: false,
          error_code: errJson?.error_code || `HTTP_${res.status}`,
          error: errJson?.error || `Stylist request failed (${res.statusText || res.status})`,
        }
      }
      return {
        ok: false,
        error_code: `HTTP_${res.status}`,
        error: `Stylist request failed (HTTP ${res.status}). Verify backend is running on port 5000.`,
      }
    }

    return await res.json()
  } catch (err: any) {
    return {
      ok: false,
      error_code: "NETWORK_ERROR",
      error: `Connection error: ${err.message || err}. Ensure backend and Ollama are reachable.`,
    }
  }
}

export interface GarmentAnalysisResponse {
  ok: boolean
  garment?: {
    name: string
    category: string
    primary_color: string
    secondary_color?: string | null
    pattern: string
    style: string
    details: string
  }
  model?: string
  error?: string
  error_code?: string
}

export async function analyzeGarmentImage(
  imageDataUrl: string,
  filename?: string,
  accessToken?: string | null
): Promise<GarmentAnalysisResponse> {
  if (!accessToken) {
    return {
      ok: false,
      error_code: "UNAUTHORIZED",
      error: "Authentication required. Please sign in to analyze clothing images.",
    }
  }

  if (!imageDataUrl) {
    return {
      ok: false,
      error_code: "MISSING_IMAGE",
      error: "Please select a valid clothing photo to analyze.",
    }
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/ai/wardrobe/analyze-garment`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${accessToken}`,
      },
      body: JSON.stringify({
        image: imageDataUrl,
        filename,
      }),
    })

    const contentType = res.headers.get("content-type") || ""
    if (!res.ok) {
      if (contentType.includes("application/json")) {
        const errJson = await res.json().catch(() => null)
        return {
          ok: false,
          error_code: errJson?.error_code || `HTTP_${res.status}`,
          error: errJson?.error || `Garment analysis failed (HTTP ${res.status})`,
        }
      }
      return {
        ok: false,
        error_code: `HTTP_${res.status}`,
        error: `Server error during garment analysis (HTTP ${res.status}).`,
      }
    }

    return await res.json()
  } catch (err: any) {
    return {
      ok: false,
      error_code: "NETWORK_ERROR",
      error: `Analysis connection failed: ${err.message || err}. Check local Ollama and backend status.`,
    }
  }
}

// ==========================================
// Virtual Try-On & Dress-Up Game API
// ==========================================

export interface TryOnPresetModel {
  id: string
  name: string
  description: string
  path: string
  data_url: string
  thumbnail_url?: string
  tag?: string
}

export interface TryOnPresetGarment {
  id: string
  name: string
  category: string
  tryon_category: string
  color: string
  colorHex?: string
  data_url: string
  thumbnail_url?: string
}

export interface TryOnPresetsResponse {
  ok: boolean
  models: TryOnPresetModel[]
  garments: TryOnPresetGarment[]
  error?: string
}

export interface TryOnDiagnostics {
  engine: string
  runtime_ms: number
  mode?: string
  layers?: any[]
  target_box?: { x1: number; y1: number; x2: number; y2: number }
  keypoints_detected: number
  pose_confidence: number
  category: string
  person_resolution?: string
  garment_resolution?: string
}

export interface TryOnExecutionResponse {
  ok: boolean
  status?: string
  result_data_url?: string
  person_data_url?: string
  garment_data_url?: string
  bottom_data_url?: string
  category?: string
  runtime_ms?: number
  diagnostics?: TryOnDiagnostics
  cached?: boolean
  disclaimer?: string
  error?: string
  error_code?: string
  wardrobe_item_id?: string
}

export interface GarmentPrepResponse {
  ok: boolean
  error?: string
  error_code?: string
  original_data_url?: string
  prepared_data_url?: string
  mask_data_url?: string
  dominant_color?: {
    hex: string
    name: string
  }
  category_inferred?: string
  declared_category?: string
  aspect_ratio?: number
  bounding_box?: {
    x1: number
    y1: number
    x2: number
    y2: number
    width: number
    height: number
  }
  validation?: {
    status: "compatible" | "warning" | "incompatible"
    message: string
  }
}

export interface SavedLookItem {
  id: string
  name: string
  category: string
  color?: string
  image: string
}

export interface SavedLook {
  id: string
  user_id: string
  name: string
  items: SavedLookItem[]
  result_data_url: string
  person_data_url?: string
  created_at: string
}

export async function fetchTryOnPresets(): Promise<TryOnPresetsResponse> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/try-on/presets`)
    if (!res.ok) {
      throw new Error(`HTTP error ${res.status}`)
    }
    return await res.json()
  } catch (err: any) {
    return {
      ok: false,
      models: [],
      garments: [],
      error: err.message || "Failed to load presets",
    }
  }
}

export async function prepareGarmentImage(params: {
  image: string
  category?: string
  name?: string
  accessToken?: string | null
}): Promise<GarmentPrepResponse> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  }
  if (params.accessToken) {
    headers["Authorization"] = `Bearer ${params.accessToken}`
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/try-on/prepare-garment`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        image: params.image,
        category: params.category || "upper_body",
        name: params.name || "Uploaded Garment",
      }),
    })
    return await res.json()
  } catch (err: any) {
    return {
      ok: false,
      error_code: "CONNECTION_FAILED",
      error: `Garment preparation failed: ${err.message}`,
    }
  }
}

export async function executeVirtualTryOn(params: {
  personImage: string
  garmentImage: string
  bottomImage?: string
  category: string
  mode?: "single" | "top_bottom"
  wardrobeItemId?: string
  accessToken?: string | null
}): Promise<TryOnExecutionResponse> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  }
  if (params.accessToken) {
    headers["Authorization"] = `Bearer ${params.accessToken}`
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/try-on/execute`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        person_image: params.personImage,
        garment_image: params.garmentImage,
        bottom_image: params.bottomImage,
        category: params.category,
        mode: params.mode,
        wardrobe_item_id: params.wardrobeItemId,
      }),
    })

    const contentType = res.headers.get("content-type") || ""
    if (!res.ok) {
      if (contentType.includes("application/json")) {
        const errJson = await res.json().catch(() => null)
        return {
          ok: false,
          error_code: errJson?.error_code || `HTTP_${res.status}`,
          error: errJson?.error || `Try-on failed with status ${res.status}`,
        }
      }
      return {
        ok: false,
        error_code: `HTTP_${res.status}`,
        error: `Server error during try-on (${res.status}).`,
      }
    }

    return await res.json()
  } catch (err: any) {
    return {
      ok: false,
      error_code: "CONNECTION_FAILED",
      error: `Virtual Try-On server unreachable: ${err.message}. Ensure backend is running.`,
    }
  }
}

export async function saveVirtualLook(params: {
  name: string
  items: SavedLookItem[]
  resultDataUrl: string
  personDataUrl?: string
  accessToken?: string | null
}): Promise<{ ok: boolean; look?: SavedLook; error?: string }> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  }
  if (params.accessToken) {
    headers["Authorization"] = `Bearer ${params.accessToken}`
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/try-on/save-look`, {
      method: "POST",
      headers,
      body: JSON.stringify({
        name: params.name,
        items: params.items,
        result_data_url: params.resultDataUrl,
        person_data_url: params.personDataUrl,
      }),
    })
    return await res.json()
  } catch (err: any) {
    return { ok: false, error: err.message || "Failed to save look" }
  }
}

export async function fetchSavedLooks(
  accessToken?: string | null
): Promise<{ ok: boolean; looks: SavedLook[]; error?: string }> {
  const headers: Record<string, string> = {}
  if (accessToken) {
    headers["Authorization"] = `Bearer ${accessToken}`
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/try-on/looks`, { headers })
    if (!res.ok) throw new Error(`HTTP error ${res.status}`)
    return await res.json()
  } catch (err: any) {
    return { ok: false, looks: [], error: err.message || "Failed to fetch looks" }
  }
}

export async function deleteSavedLook(
  lookId: string,
  accessToken?: string | null
): Promise<{ ok: boolean; error?: string }> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  }
  if (accessToken) {
    headers["Authorization"] = `Bearer ${accessToken}`
  }

  try {
    const res = await fetch(`${API_BASE_URL}/api/try-on/delete-look`, {
      method: "POST",
      headers,
      body: JSON.stringify({ look_id: lookId }),
    })
    return await res.json()
  } catch (err: any) {
    return { ok: false, error: err.message || "Failed to delete look" }
  }
}

