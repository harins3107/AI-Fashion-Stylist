import { supabase, isSupabaseConfigured } from '../lib/supabase'
import type { WardrobeItemRecord } from '../types/database'
import type { WardrobeItem, ClothingCategory } from '../types/wardrobe'
import { getPrivateSignedUrl } from './storageService'
import { GARMENT_PLACEHOLDER_IMAGE } from '../data/mockData'

/**
 * Maps a database record to the UI WardrobeItem interface.
 */
async function mapRecordToWardrobeItem(record: any): Promise<WardrobeItem> {
  let imageUrl = GARMENT_PLACEHOLDER_IMAGE

  if (record.media_assets) {
    const signed = await getPrivateSignedUrl(
      record.media_assets.bucket_name,
      record.media_assets.object_path
    )
    if (signed) imageUrl = signed
  }

  return {
    id: record.id,
    name: record.name,
    category: record.category as ClothingCategory,
    subcategory: record.subcategory || undefined,
    color: (record.colors && record.colors[0]) || 'Neutral',
    colorHex: record.purchase_info?.colorHex || undefined,
    brand: record.brand || undefined,
    image: imageUrl,
    season: (record.seasons || ['All-Season']) as any,
    occasions: (record.occasions || ['Casual']) as any,
    isFavorite: Boolean(record.is_favorite),
    dateAdded: record.created_at,
    tags: record.purchase_info?.tags || [],
  }
}

/**
 * Fetch all wardrobe items for the authenticated user.
 */
export async function getWardrobeItems(
  userId: string,
  categoryFilter?: string
): Promise<{ items: WardrobeItem[]; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { items: [], error: null }
  }

  try {
    let query = supabase
      .from('wardrobe_items')
      .select('*, media_assets(*)')
      .eq('user_id', userId)
      .order('created_at', { ascending: false })

    if (categoryFilter && categoryFilter !== 'All') {
      query = query.eq('category', categoryFilter)
    }

    const { data, error } = await query
    if (error) throw error

    const mappedItems = await Promise.all(
      (data || []).map((row) => mapRecordToWardrobeItem(row))
    )

    return { items: mappedItems, error: null }
  } catch (err: any) {
    console.error('Error fetching wardrobe items:', err)
    return { items: [], error: err }
  }
}

/**
 * Insert a new wardrobe item in Supabase.
 */
export async function createWardrobeItem(
  userId: string,
  item: {
    name: string
    category: string
    subcategory?: string
    mediaAssetId?: string | null
    colors?: string[]
    brand?: string
    description?: string
    seasons?: string[]
    occasions?: string[]
    isFavorite?: boolean
    purchaseInfo?: Record<string, any>
  }
): Promise<{ item: WardrobeItemRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { item: null, error: new Error('Supabase is not configured.') }
  }

  try {
    const { data, error } = await supabase
      .from('wardrobe_items')
      .insert({
        user_id: userId,
        name: item.name,
        category: item.category,
        subcategory: item.subcategory || null,
        media_asset_id: item.mediaAssetId || null,
        colors: item.colors || [],
        brand: item.brand || null,
        description: item.description || null,
        seasons: item.seasons || [],
        occasions: item.occasions || [],
        is_favorite: Boolean(item.isFavorite),
        purchase_info: item.purchaseInfo || {},
      })
      .select()
      .single()

    if (error) throw error
    return { item: data, error: null }
  } catch (err: any) {
    console.error('Error creating wardrobe item:', err)
    return { item: null, error: err }
  }
}

/**
 * Toggle favorite state on a wardrobe item.
 */
export async function toggleWardrobeFavorite(
  itemId: string,
  isFavorite: boolean
): Promise<{ success: boolean; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { success: false, error: new Error('Supabase is not configured.') }
  }

  try {
    const { error } = await supabase
      .from('wardrobe_items')
      .update({ is_favorite: isFavorite })
      .eq('id', itemId)

    if (error) throw error
    return { success: true, error: null }
  } catch (err: any) {
    console.error('Error toggling wardrobe item favorite:', err)
    return { success: false, error: err }
  }
}

/**
 * Delete a wardrobe item.
 */
export async function deleteWardrobeItem(
  itemId: string
): Promise<{ success: boolean; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { success: false, error: new Error('Supabase is not configured.') }
  }

  try {
    const { error } = await supabase
      .from('wardrobe_items')
      .delete()
      .eq('id', itemId)

    if (error) throw error
    return { success: true, error: null }
  } catch (err: any) {
    console.error('Error deleting wardrobe item:', err)
    return { success: false, error: err }
  }
}
