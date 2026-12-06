import { createClient, type SupabaseClient } from '@supabase/supabase-js'

// Official Vite environment variables
const supabaseUrl = (import.meta.env.VITE_SUPABASE_URL || '').trim()
const supabaseAnonKey = (
  import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY ||
  import.meta.env.VITE_SUPABASE_ANON_KEY ||
  ''
).trim()

/**
 * Checks whether Supabase has been supplied with valid project credentials
 * instead of empty strings or default placeholder text.
 */
export function isSupabaseConfigured(): boolean {
  if (!supabaseUrl || !supabaseAnonKey) return false
  if (
    supabaseUrl.includes('your-project-id') ||
    supabaseAnonKey.includes('your-supabase-publishable')
  ) {
    return false
  }
  return true
}

let supabaseInstance: SupabaseClient | null = null

if (isSupabaseConfigured()) {
  supabaseInstance = createClient(supabaseUrl, supabaseAnonKey, {
    auth: {
      persistSession: true,
      autoRefreshToken: true,
      detectSessionInUrl: true,
      storage: window.localStorage,
    },
  })
} else {
  // If credentials are not yet supplied, log a single clear diagnostic in development
  console.info(
    '[AI-Style Assistant] Supabase credentials not detected or using placeholder values. Set VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY in frontend-v2/.env to connect live Supabase Auth and Database.'
  )
}

/**
 * Access the active Supabase client instance.
 * Returns null if environment variables are not yet configured.
 */
export const supabase = supabaseInstance

/**
 * Returns the configured client or throws an explicit descriptive error
 * when an operation strictly requires an active Supabase connection.
 */
export function getRequiredSupabase(): SupabaseClient {
  if (!supabaseInstance) {
    throw new Error(
      'Supabase is not configured. Please add VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY to frontend-v2/.env and restart the dev server.'
    )
  }
  return supabaseInstance
}
