import { supabase, isSupabaseConfigured } from '../lib/supabase'
import type { AnalysisResultRecord, AnalysisType } from '../types/database'
import type { PersonProfile, SkinToneInfo, FaceShapeInfo } from '../types/profile'

export interface SaveAnalysisParams {
  userId: string
  analysisType: AnalysisType
  mediaAssetId?: string | null
  classification?: string | null
  measurements?: Record<string, any>
  recommendations?: Record<string, any>
  rawProfile?: PersonProfile | null
  modelVersion?: string | null
}

/**
 * Persist computer vision analysis output into Supabase analysis_results table.
 */
export async function saveAnalysisResult(
  params: SaveAnalysisParams
): Promise<{ result: AnalysisResultRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      result: null,
      error: new Error('Supabase is not configured.'),
    }
  }

  const {
    userId,
    analysisType,
    mediaAssetId,
    classification,
    measurements = {},
    recommendations = {},
    rawProfile = null,
    modelVersion = 'v2.0-yolo-mediapipe',
  } = params

  try {
    const { data, error } = await supabase
      .from('analysis_results')
      .insert({
        user_id: userId,
        analysis_type: analysisType,
        media_asset_id: mediaAssetId || null,
        classification: classification || null,
        measurements,
        recommendations,
        raw_output: rawProfile || {},
        model_version: modelVersion,
      })
      .select()
      .single()

    if (error) throw error
    return { result: data, error: null }
  } catch (err: any) {
    console.error('Error persisting analysis result:', err)
    return { result: null, error: err }
  }
}

/**
 * Fetch historical analysis results for the authenticated user.
 */
export async function getAnalysisHistory(
  userId: string,
  analysisType?: AnalysisType
): Promise<{ results: AnalysisResultRecord[]; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { results: [], error: null }
  }

  try {
    let query = supabase
      .from('analysis_results')
      .select('*')
      .eq('user_id', userId)
      .order('created_at', { ascending: false })

    if (analysisType) {
      query = query.eq('analysis_type', analysisType)
    }

    const { data, error } = await query

    if (error) throw error
    return { results: data || [], error: null }
  } catch (err: any) {
    console.error('Error fetching analysis history:', err)
    return { results: [], error: err }
  }
}

/**
 * Delete a specific analysis record.
 */
export async function deleteAnalysisResult(
  resultId: string
): Promise<{ success: boolean; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { success: false, error: new Error('Supabase is not configured.') }
  }

  try {
    const { error } = await supabase
      .from('analysis_results')
      .delete()
      .eq('id', resultId)

    if (error) throw error
    return { success: true, error: null }
  } catch (err: any) {
    console.error('Error deleting analysis result:', err)
    return { success: false, error: err }
  }
}

export interface SaveSkinToneParams {
  userId: string
  skinTone: SkinToneInfo
  faceShape?: FaceShapeInfo | null
  quality?: any
  mediaAssetId?: string | null
  modelVersion?: string
}

/**
 * Persist skin tone colorimetry analysis into Supabase analysis_results table.
 */
export async function saveSkinToneAnalysisResult(
  params: SaveSkinToneParams
): Promise<{ result: AnalysisResultRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      result: null,
      error: new Error('Supabase is not configured.'),
    }
  }

  const {
    userId,
    skinTone,
    faceShape = null,
    quality = null,
    mediaAssetId = null,
    modelVersion = skinTone.model_version || 'cielab-ita-v2.0',
  } = params

  const classification = skinTone.individual_typology_angle?.category || 'Intermediate'
  const measurements = {
    cielab: skinTone.cielab || {},
    individual_typology_angle: skinTone.individual_typology_angle || {},
    undertone: skinTone.undertone || {},
    representative_rgb: skinTone.representative_rgb || {},
    quality: quality || skinTone.quality || {},
    face_shape: faceShape || null,
  }
  const recommendations = {
    palette: skinTone.palette || {},
    disclaimer: skinTone.disclaimer || '',
  }

  try {
    const { data, error } = await supabase
      .from('analysis_results')
      .insert({
        user_id: userId,
        analysis_type: 'skin',
        media_asset_id: mediaAssetId,
        classification,
        measurements,
        recommendations,
        raw_output: skinTone as any,
        model_version: modelVersion,
      })
      .select()
      .single()

    if (error) throw error
    return { result: data, error: null }
  } catch (err: any) {
    console.error('Error persisting skin tone analysis result:', err)
    return { result: null, error: err }
  }
}

/**
 * Fetch latest skin tone analysis result for the authenticated user.
 */
export async function getLatestSkinToneAnalysis(
  userId: string
): Promise<{ result: AnalysisResultRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { result: null, error: null }
  }

  try {
    const { data, error } = await supabase
      .from('analysis_results')
      .select('*')
      .eq('user_id', userId)
      .in('analysis_type', ['skin', 'skin_tone'])
      .order('created_at', { ascending: false })
      .limit(1)
      .maybeSingle()

    if (error) throw error
    return { result: data, error: null }
  } catch (err: any) {
    console.error('Error fetching latest skin tone analysis:', err)
    return { result: null, error: err }
  }
}

/**
 * Fetch latest biometric profile (face/body/full) and latest skin tone for a user.
 */
export async function getUserStyleProfileRecords(
  userId: string
): Promise<{
  biometric: AnalysisResultRecord | null
  skin: AnalysisResultRecord | null
  error: Error | null
}> {
  if (!isSupabaseConfigured() || !supabase) {
    return { biometric: null, skin: null, error: null }
  }

  try {
    const [biometricRes, skinRes] = await Promise.all([
      supabase
        .from('analysis_results')
        .select('*')
        .eq('user_id', userId)
        .in('analysis_type', ['face', 'body', 'full'])
        .order('created_at', { ascending: false })
        .limit(1)
        .maybeSingle(),
      supabase
        .from('analysis_results')
        .select('*')
        .eq('user_id', userId)
        .in('analysis_type', ['skin', 'skin_tone'])
        .order('created_at', { ascending: false })
        .limit(1)
        .maybeSingle(),
    ])

    if (biometricRes.error) throw biometricRes.error
    if (skinRes.error) throw skinRes.error

    return {
      biometric: biometricRes.data,
      skin: skinRes.data,
      error: null,
    }
  } catch (err: any) {
    console.error('Error fetching user style profile records:', err)
    return { biometric: null, skin: null, error: err }
  }
}

