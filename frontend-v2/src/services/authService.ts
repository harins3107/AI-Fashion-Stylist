import type { User, Session, AuthError } from '@supabase/supabase-js'
import { supabase, isSupabaseConfigured } from '../lib/supabase'

export interface AuthResponse<T = any> {
  data: T | null
  error: AuthError | Error | null
  isConfigured: boolean
  isExistingUser?: boolean
  needsEmailConfirmation?: boolean
}

/**
 * Normalizes email address to lower-case and trims whitespace.
 */
export function normalizeEmail(email: string): string {
  return email.trim().toLowerCase()
}

/**
 * Register a new user with email, password, and optional full name.
 * Inspects identities array to detect if the user account already exists.
 */
export async function signUpWithEmail(
  email: string,
  password: string,
  fullName?: string
): Promise<AuthResponse<{ user: User | null; session: Session | null }>> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      data: null,
      error: new Error(
        'Supabase is not configured. Please add VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY to frontend-v2/.env.'
      ),
      isConfigured: false,
    }
  }

  const cleanEmail = normalizeEmail(email)

  const { data, error } = await supabase.auth.signUp({
    email: cleanEmail,
    password,
    options: {
      data: {
        full_name: fullName?.trim(),
        display_name: fullName?.trim(),
      },
      emailRedirectTo: `${window.location.origin}/login`,
    },
  })

  if (error) {
    return { data, error, isConfigured: true, isExistingUser: false, needsEmailConfirmation: false }
  }

  // Supabase GoTrue anti-enumeration behavior:
  // When an account is already registered, signUp returns HTTP 200 with an empty identities array
  // and no active session, without throwing an error.
  const isExistingUser = Boolean(
    data.user && Array.isArray(data.user.identities) && data.user.identities.length === 0
  )

  const needsEmailConfirmation = Boolean(!data.session && !isExistingUser && data.user)

  return {
    data,
    error: null,
    isConfigured: true,
    isExistingUser,
    needsEmailConfirmation,
  }
}

/**
 * Resend signup email confirmation link.
 */
export async function resendVerificationEmail(
  email: string
): Promise<AuthResponse<void>> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      data: null,
      error: new Error(
        'Supabase is not configured. Please check frontend-v2/.env credentials.'
      ),
      isConfigured: false,
    }
  }

  const cleanEmail = normalizeEmail(email)

  const { error } = await supabase.auth.resend({
    type: 'signup',
    email: cleanEmail,
    options: {
      emailRedirectTo: `${window.location.origin}/login`,
    },
  })

  return { data: null, error, isConfigured: true }
}

/**
 * Sign in existing user with email and password.
 */
export async function signInWithEmail(
  email: string,
  password: string
): Promise<AuthResponse<{ user: User | null; session: Session | null }>> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      data: null,
      error: new Error(
        'Supabase is not configured. Please add VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY to frontend-v2/.env.'
      ),
      isConfigured: false,
    }
  }

  const cleanEmail = normalizeEmail(email)

  const { data, error } = await supabase.auth.signInWithPassword({
    email: cleanEmail,
    password,
  })

  return { data, error, isConfigured: true }
}

/**
 * Sign out current authenticated session.
 */
export async function signOutUser(): Promise<AuthResponse<void>> {
  if (!isSupabaseConfigured() || !supabase) {
    return { data: null, error: null, isConfigured: false }
  }

  const { error } = await supabase.auth.signOut()
  return { data: null, error, isConfigured: true }
}

/**
 * Send password reset email link.
 */
export async function sendPasswordResetEmail(
  email: string
): Promise<AuthResponse<void>> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      data: null,
      error: new Error(
        'Supabase is not configured. Please add VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY to frontend-v2/.env.'
      ),
      isConfigured: false,
    }
  }

  const cleanEmail = normalizeEmail(email)

  const { error } = await supabase.auth.resetPasswordForEmail(cleanEmail, {
    redirectTo: `${window.location.origin}/login`,
  })

  return { data: null, error, isConfigured: true }
}

/**
 * Update authenticated user's password.
 */
export async function updatePassword(
  newPassword: string
): Promise<AuthResponse<{ user: User | null }>> {
  if (!isSupabaseConfigured() || !supabase) {
    return {
      data: null,
      error: new Error('Supabase is not configured.'),
      isConfigured: false,
    }
  }

  const { data, error } = await supabase.auth.updateUser({
    password: newPassword,
  })

  return { data, error, isConfigured: true }
}

/**
 * Retrieve the current cached session.
 */
export async function getCurrentSession(): Promise<Session | null> {
  if (!isSupabaseConfigured() || !supabase) return null
  const { data } = await supabase.auth.getSession()
  return data.session
}

/**
 * Retrieve current authenticated user from server/session.
 */
export async function getCurrentUser(): Promise<User | null> {
  if (!isSupabaseConfigured() || !supabase) return null
  const { data } = await supabase.auth.getUser()
  return data.user
}

