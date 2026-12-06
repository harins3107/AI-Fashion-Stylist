export interface FaceMeasurements {
  face_width: number
  face_height: number
  forehead_width: number
  cheekbone_width: number
  jaw_width: number
  chin_jaw_proportion: number
  width_height_ratio: number
  forehead_to_jaw?: number
  cheekbone_to_jaw?: number
  forehead_to_cheekbone?: number
}

export interface FaceShapeInfo {
  category: "oval" | "round" | "square" | "heart" | "diamond" | "oblong" | string
  confidence: number
  ambiguous?: boolean
  scores?: Record<string, number>
  ratios_used?: {
    width_height_ratio?: number
    forehead_to_jaw?: number
    cheekbone_to_jaw?: number
    forehead_to_cheekbone?: number
  }
  note?: string
}

export interface CuratedPaletteColor {
  name: string
  hex: string
  family?: string
  role?: string
  category?: string
  score: number
  ml_score?: number | null
  cielab?: [number, number, number]
  diagnostics?: {
    delta_L: number
    delta_e00: number
    hue_diff_deg: number
    contrast_rating: string
    explanation: string
  }
  explanation: string
}

export interface AvoidColor {
  name: string
  hex: string
  score: number
  reason: string
  delta_L: number
  delta_e00: number
}

export interface CuratedPalette {
  palette_name: string
  description: string
  engine_type: "color_science_baseline" | "trained_ml_model" | string
  lighting_suitable: boolean
  confidence: number
  skin_cielab?: { L: number; a: number; b: number }
  ita_deg?: number
  undertone_code?: string
  core_colors: CuratedPaletteColor[]
  neutral_colors: CuratedPaletteColor[]
  accent_colors: CuratedPaletteColor[]
  bold_colors: CuratedPaletteColor[]
  avoid_colors: AvoidColor[]
}

export interface SkinToneInfo {
  success: boolean
  cielab?: {
    L: number
    a: number
    b: number
  }
  individual_typology_angle?: {
    ita_deg: number
    category: "Very Light" | "Light" | "Intermediate" | "Tan" | "Brown" | "Dark" | string
    code: string
    description: string
  }
  undertone?: {
    indicative_undertone: string
    undertone_code: string
    hue_angle_deg: number
    chroma: number
  }
  representative_rgb?: {
    hex: string
    r: number
    g: number
    b: number
  }
  palette?: CuratedPalette
  quality?: {
    lighting_suitable: boolean
    confidence: number
    sample_pixel_count: number
    notes?: string[]
  }
  model_version?: string
  disclaimer?: string
}

export interface FaceAnalysis {
  face_detected: boolean
  num_faces?: number
  face_shape?: FaceShapeInfo
  measurements?: FaceMeasurements
  skin_tone?: SkinToneInfo
  warning?: string | null
  error?: string | null
  annotated_image_path?: string | null
  disclaimer?: string
}

export interface BodyMeasurements {
  shoulder_width: number
  hip_width: number
  calibrated_visual_hip_width?: number
  torso_length: number
  leg_length: number
  estimated_waist_width: number
}

export interface BodyRatios {
  shoulder_to_hip: number
  visual_shoulder_to_hip?: number
  skeletal_shoulder_to_hip?: number
  torso_to_leg: number
  waist_to_hip: number | null
  waist_to_shoulder?: number | null
  leg_to_body: number
}

export interface BodyProportionInfo {
  category: "shoulder_dominant" | "hip_dominant" | "balanced" | string
  silhouette_category?: "hourglass" | "pear" | "inverted_triangle" | "rectangle" | "apple" | string
  confidence: number
  visual_shoulder_to_hip?: number
  skeletal_shoulder_to_hip?: number
  note?: string
}

export interface BodyAnalysis {
  person_detected: boolean
  pose_confidence: number
  num_people?: number
  proportion_analysis?: BodyProportionInfo
  measurements?: BodyMeasurements
  ratios?: BodyRatios
  warning?: string | null
  error?: string | null
  annotated_image_path?: string | null
}

export interface PersonProfile {
  person_detected: boolean
  created_at?: string
  sources?: {
    face?: string | null
    body?: string | null
  }
  completeness: {
    has_face: boolean
    has_body: boolean
    complete: boolean
  }
  face_analysis?: FaceAnalysis | null
  body_analysis?: BodyAnalysis | null
  notes?: string[]
  disclaimer?: string
  profile_json_path?: string | null
}

export interface AnalysisApiResponse {
  ok: boolean
  profile?: PersonProfile
  formatted_text?: string
  face_annotated_url?: string | null
  body_annotated_url?: string | null
  error?: string
}

export interface SampleApiResponse {
  ok: boolean
  name?: string
  data_url?: string
  error?: string
}

export interface DesktopCaptureResponse {
  ok: boolean
  data_url?: string
  message?: string
  error?: string
}
