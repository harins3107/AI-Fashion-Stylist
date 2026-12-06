import { supabase, isSupabaseConfigured } from '../lib/supabase'
import type { MediaAssetCategory, MediaAssetRecord } from '../types/database'

export interface UploadOptions {
  bucket:
    | 'profile-images'
    | 'body-analysis-uploads'
    | 'face-analysis-uploads'
    | 'wardrobe-images'
    | 'try-on-images'
  category: MediaAssetCategory
  file: File | Blob
  fileName?: string
  width?: number
  height?: number
}

const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/png', 'image/webp']
const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024 // 15MB

/**
 * Upload an image file to a private Supabase Storage bucket and create a media_assets metadata record.
 */
export async function uploadPrivateMedia(
  userId: string,
  options: UploadOptions
): Promise<{ asset: MediaAssetRecord | null; signedUrl: string | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      asset: null,
      signedUrl: null,
      error: new Error('Supabase is not configured.'),
    }
  }

  const { bucket, category, file, fileName, width, height } = options

  // Validate MIME type
  const mimeType = file.type || 'image/jpeg'
  if (!ALLOWED_MIME_TYPES.includes(mimeType)) {
    return {
      asset: null,
      signedUrl: null,
      error: new Error(`Invalid file format: ${mimeType}. Allowed formats: JPG, PNG, WEBP.`),
    }
  }

  // Validate Size
  if (file.size > MAX_FILE_SIZE_BYTES) {
    return {
      asset: null,
      signedUrl: null,
      error: new Error('File exceeds maximum size of 15MB.'),
    }
  }

  try {
    // Generate unique, collision-resistant path under user's UUID folder
    const ext = mimeType.split('/')[1] || 'jpg'
    const safeName = (fileName || 'image').replace(/[^a-zA-Z0-9_-]/g, '_')
    const objectPath = `${userId}/${Date.now()}_${safeName}.${ext}`

    // 1. Upload to Supabase Storage
    const { error: uploadError } = await supabase.storage
      .from(bucket)
      .upload(objectPath, file, {
        contentType: mimeType,
        upsert: false,
      })

    if (uploadError) throw uploadError

    // 2. Insert metadata into public.media_assets
    const { data: assetData, error: dbError } = await supabase
      .from('media_assets')
      .insert({
        user_id: userId,
        bucket_name: bucket,
        object_path: objectPath,
        category,
        mime_type: mimeType,
        file_size: file.size,
        width: width || null,
        height: height || null,
      })
      .select()
      .single()

    if (dbError) {
      // Rollback orphaned storage object if DB insert fails
      await supabase.storage.from(bucket).remove([objectPath])
      throw dbError
    }

    // 3. Create short-lived signed URL for authenticated viewing
    const { data: signedData, error: signError } = await supabase.storage
      .from(bucket)
      .createSignedUrl(objectPath, 3600) // 1 hour validity

    if (signError) {
      console.warn('Failed to generate signed URL, but upload succeeded:', signError)
    }

    return {
      asset: assetData,
      signedUrl: signedData?.signedUrl || null,
      error: null,
    }
  } catch (err: any) {
    console.error('Error uploading private media:', err)
    return { asset: null, signedUrl: null, error: err }
  }
}

/**
 * Generate a temporary signed download/view URL for a private media object.
 */
export async function getPrivateSignedUrl(
  bucket: string,
  objectPath: string,
  expiresInSeconds: number = 3600
): Promise<string | null> {
  if (!isSupabaseConfigured() || !supabase) return null

  try {
    const { data, error } = await supabase.storage
      .from(bucket)
      .createSignedUrl(objectPath, expiresInSeconds)

    if (error) throw error
    return data?.signedUrl || null
  } catch (err) {
    console.error('Error generating signed URL:', err)
    return null
  }
}

/**
 * Delete a media asset record and its corresponding storage object.
 */
export async function deletePrivateMedia(
  assetId: string,
  bucket: string,
  objectPath: string
): Promise<{ success: boolean; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { success: false, error: new Error('Supabase is not configured.') }
  }

  try {
    // 1. Delete storage object
    await supabase.storage.from(bucket).remove([objectPath])

    // 2. Delete metadata row in public.media_assets
    const { error: dbError } = await supabase
      .from('media_assets')
      .delete()
      .eq('id', assetId)

    if (dbError) throw dbError
    return { success: true, error: null }
  } catch (err: any) {
    console.error('Error deleting media asset:', err)
    return { success: false, error: err }
  }
}
