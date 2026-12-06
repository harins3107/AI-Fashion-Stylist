import { supabase, isSupabaseConfigured } from '../lib/supabase'
import type { ProfileRecord, UserPreferencesRecord } from '../types/database'

/**
 * Fetch public.profiles record for the authenticated user.
 */
export async function getProfile(
  userId: string
): Promise<{ profile: ProfileRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { profile: null, error: null }
  }

  try {
    const { data, error } = await supabase
      .from('profiles')
      .select('*')
      .eq('id', userId)
      .maybeSingle()

    if (error) throw error
    return { profile: data, error: null }
  } catch (err: any) {
    console.error('Error fetching profile from Supabase:', err)
    return { profile: null, error: err }
  }
}

/**
 * Update user's profile display name or onboarding state.
 */
export async function updateProfile(
  userId: string,
  updates: Partial<Omit<ProfileRecord, 'id' | 'created_at' | 'updated_at'>>
): Promise<{ profile: ProfileRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      profile: null,
      error: new Error('Supabase is not configured.'),
    }
  }

  try {
    const { data, error } = await supabase
      .from('profiles')
      .update(updates)
      .eq('id', userId)
      .select()
      .single()

    if (error) throw error
    return { profile: data, error: null }
  } catch (err: any) {
    console.error('Error updating profile in Supabase:', err)
    return { profile: null, error: err }
  }
}

/**
 * Fetch public.user_preferences record for the authenticated user.
 */
export async function getUserPreferences(
  userId: string
): Promise<{ preferences: UserPreferencesRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return { preferences: null, error: null }
  }

  try {
    const { data, error } = await supabase
      .from('user_preferences')
      .select('*')
      .eq('user_id', userId)
      .maybeSingle()

    if (error) throw error
    return { preferences: data, error: null }
  } catch (err: any) {
    console.error('Error fetching preferences from Supabase:', err)
    return { preferences: null, error: err }
  }
}

/**
 * Update public.user_preferences record.
 */
export async function updateUserPreferences(
  userId: string,
  updates: Partial<Omit<UserPreferencesRecord, 'id' | 'user_id' | 'created_at' | 'updated_at'>>
): Promise<{ preferences: UserPreferencesRecord | null; error: Error | null }> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      preferences: null,
      error: new Error('Supabase is not configured.'),
    }
  }

  try {
    const { data, error } = await supabase
      .from('user_preferences')
      .update(updates)
      .eq('user_id', userId)
      .select()
      .single()

    if (error) throw error
    return { preferences: data, error: null }
  } catch (err: any) {
    console.error('Error updating preferences in Supabase:', err)
    return { preferences: null, error: err }
  }
}
