import { supabase, isSupabaseConfigured } from '../lib/supabase'
import type { OutfitRecord } from '../types/database'
import type { OutfitLook } from '../types/stylist'
import type { WardrobeItem, ClothingCategory } from '../types/wardrobe'
import { getPrivateSignedUrl } from './storageService'
import { GARMENT_PLACEHOLDER_IMAGE } from '../data/mockData'

/**
 * Maps database outfit and joined outfit_items into the OutfitLook format.
 */
async function mapRecordToOutfitLook(record: any): Promise<OutfitLook> {
  const items: WardrobeItem[] = []

  if (record.outfit_items && Array.isArray(record.outfit_items)) {
    for (const oi of record.outfit_items) {
      const w = oi.wardrobe_items
      if (w) {
        let img = GARMENT_PLACEHOLDER_IMAGE
        if (w.media_assets) {
          const signed = await getPrivateSignedUrl(
            w.media_assets.bucket_name,
            w.media_assets.object_path
          )
          if (signed) img = signed
        }

        items.push({
          id: w.id,
          name: w.name,
          category: w.category as ClothingCategory,
          subcategory: w.subcategory || undefined,
          color: (w.colors && w.colors[0]) || 'Neutral',
          colorHex: w.purchase_info?.colorHex || undefined,
          brand: w.brand || undefined,
          image: img,
          season: (w.seasons || ['All-Season']) as any,
          occasions: (w.occasions || ['Casual']) as any,
          isFavorite: Boolean(w.is_favorite),
          dateAdded: w.created_at,
          tags: w.purchase_info?.tags || [],
        })
      }
    }
  }

  return {
    id: record.id,
    title: record.name,
    description: record.description || undefined,
    occasion: (record.occasions && record.occasions[0]) || 'Casual',
    season: (record.seasons && record.seasons[0]) || 'All-Season',
    items,
    createdAt: record.created_at,
    isFavorite: Boolean(record.is_favorite),
    tags: record.style_tags || [],
  }
}

/**
 * Fetch all outfits for the authenticated user.
 */
export async function getOutfits(
  userId: string
): Promise<{ outfits: OutfitLook[]; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { outfits: [], error: null }
  }

  try {
    const { data, error } = await supabase
      .from('outfits')
      .select('*, outfit_items(*, wardrobe_items(*, media_assets(*)))')
      .eq('user_id', userId)
      .order('created_at', { ascending: false })

    if (error) throw error

    const mapped = await Promise.all((data || []).map(mapRecordToOutfitLook))
    return { outfits: mapped, error: null }
  } catch (err: any) {
    console.error('Error fetching outfits:', err)
    return { outfits: [], error: err }
  }
}

/**
 * Create a new outfit with attached wardrobe items.
 */
export async function createOutfit(
  userId: string,
  params: {
    name: string
    description?: string
    occasions?: string[]
    seasons?: string[]
    styleTags?: string[]
    isFavorite?: boolean
    items: { wardrobeItemId: string; role?: string; order?: number }[]
  }
): Promise<{ outfit: OutfitRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { outfit: null, error: new Error('Supabase is not configured.') }
  }

  try {
    // 1. Insert the outfit record
    const { data: outfitData, error: outfitError } = await supabase
      .from('outfits')
      .insert({
        user_id: userId,
        name: params.name,
        description: params.description || null,
        occasions: params.occasions || [],
        seasons: params.seasons || [],
        style_tags: params.styleTags || [],
        is_favorite: Boolean(params.isFavorite),
      })
      .select()
      .single()

    if (outfitError) throw outfitError

    // 2. Insert items into public.outfit_items join table
    if (params.items.length > 0) {
      const itemsToInsert = params.items.map((it, idx) => ({
        outfit_id: outfitData.id,
        wardrobe_item_id: it.wardrobeItemId,
        role: it.role || null,
        item_order: it.order ?? idx,
      }))

      const { error: itemsError } = await supabase
        .from('outfit_items')
        .insert(itemsToInsert)

      if (itemsError) {
        console.error('Error inserting outfit items:', itemsError)
        // If outfit item insertion violates RLS (e.g. wardrobe item owned by another user), delete the orphaned outfit
        await supabase.from('outfits').delete().eq('id', outfitData.id)
        throw itemsError
      }
    }

    return { outfit: outfitData, error: null }
  } catch (err: any) {
    console.error('Error creating outfit:', err)
    return { outfit: null, error: err }
  }
}

/**
 * Delete an outfit.
 */
export async function deleteOutfit(
  outfitId: string
): Promise<{ success: boolean; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { success: false, error: new Error('Supabase is not configured.') }
  }

  try {
    const { error } = await supabase
      .from('outfits')
      .delete()
      .eq('id', outfitId)

    if (error) throw error
    return { success: true, error: null }
  } catch (err: any) {
    console.error('Error deleting outfit:', err)
    return { success: false, error: err }
  }
}
