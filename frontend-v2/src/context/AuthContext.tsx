import React, { createContext, useContext, useEffect, useState, useTransition } from 'react'
import type { User, Session } from '@supabase/supabase-js'
import { supabase, isSupabaseConfigured } from '../lib/supabase'
import {
  signInWithEmail,
  signUpWithEmail,
  signOutUser,
  sendPasswordResetEmail,
  resendVerificationEmail,
} from '../services/authService'
import { getProfile, getUserPreferences } from '../services/profileService'
import type { ProfileRecord, UserPreferencesRecord } from '../types/database'

interface AuthContextType {
  user: User | null
  session: Session | null
  profile: ProfileRecord | null
  preferences: UserPreferencesRecord | null
  isLoading: boolean
  isConfigured: boolean
  isAuthenticated: boolean
  isPasswordRecovery: boolean
  clearPasswordRecovery: () => void
  signIn: (email: string, password: string) => Promise<{ error: Error | null }>
  signUp: (
    email: string,
    password: string,
    fullName?: string
  ) => Promise<{ error: Error | null; needsEmailConfirmation?: boolean; isExistingUser?: boolean }>
  resendVerification: (email: string) => Promise<{ error: Error | null }>
  signOut: () => Promise<void>
  resetPassword: (email: string) => Promise<{ error: Error | null }>
  refreshProfile: () => Promise<void>
}

const AuthContext = createContext<AuthContextType | undefined>(undefined)

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null)
  const [session, setSession] = useState<Session | null>(null)
  const [profile, setProfile] = useState<ProfileRecord | null>(null)
  const [preferences, setPreferences] = useState<UserPreferencesRecord | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [isPasswordRecovery, setIsPasswordRecovery] = useState(false)
  const configured = isSupabaseConfigured()
  const [, startTransition] = useTransition()

  const loadUserData = async (userId: string) => {
    try {
      const [{ profile: p }, { preferences: prefs }] = await Promise.all([
        getProfile(userId),
        getUserPreferences(userId),
      ])

      let finalProfile = p
      let finalPrefs = prefs

      // If user was created before schema migration and has no profile/preferences yet,
      // safely initialize them via upsert
      if (!finalProfile && supabase) {
        const defaultName =
          user?.user_metadata?.display_name ||
          user?.user_metadata?.full_name ||
          user?.email?.split('@')[0] ||
          'Atelier Client'
        const { data: createdProfile } = await supabase
          .from('profiles')
          .upsert({ id: userId, display_name: defaultName, onboarding_completed: false })
          .select()
          .maybeSingle()
        if (createdProfile) finalProfile = createdProfile
      }

      if (!finalPrefs && supabase) {
        const { data: createdPrefs } = await supabase
          .from('user_preferences')
          .upsert({ user_id: userId, preferred_styles: [], preferred_occasions: [] })
          .select()
          .maybeSingle()
        if (createdPrefs) finalPrefs = createdPrefs
      }

      startTransition(() => {
        setProfile(finalProfile)
        setPreferences(finalPrefs)
      })
    } catch (err) {
      console.error('Failed to load user profile/preferences:', err)
    }
  }

  useEffect(() => {
    if (!configured || !supabase) {
      setIsLoading(false)
      return
    }

    // 1. Check for URL recovery hash
    if (window.location.hash.includes('type=recovery')) {
      setIsPasswordRecovery(true)
    }

    // 2. Initial Session Check
    supabase.auth.getSession().then(({ data: { session: initSession }, error }) => {
      if (error) {
        console.warn('Session restoration notice:', error.message)
      }
      setSession(initSession)
      setUser(initSession?.user ?? null)
      if (initSession?.user) {
        loadUserData(initSession.user.id).finally(() => setIsLoading(false))
      } else {
        setIsLoading(false)
      }
    })

    // 3. Auth State Change Listener
    const {
      data: { subscription },
    } = supabase.auth.onAuthStateChange(async (event, currentSession) => {
      setSession(currentSession)
      setUser(currentSession?.user ?? null)

      if (event === 'PASSWORD_RECOVERY') {
        setIsPasswordRecovery(true)
      } else if (event === 'SIGNED_IN' || event === 'TOKEN_REFRESHED') {
        if (currentSession?.user) {
          await loadUserData(currentSession.user.id)
        }
      } else if (event === 'SIGNED_OUT') {
        setProfile(null)
        setPreferences(null)
        setIsPasswordRecovery(false)
      }
    })

    return () => {
      subscription.unsubscribe()
    }
  }, [configured])

  const refreshProfile = async () => {
    if (user) {
      await loadUserData(user.id)
    }
  }

  const clearPasswordRecovery = () => {
    setIsPasswordRecovery(false)
  }

  const signIn = async (email: string, password: string) => {
    const res = await signInWithEmail(email, password)
    if (res.error) {
      return { error: res.error as Error }
    }
    if (res.data?.user) {
      setUser(res.data.user)
      setSession(res.data.session)
      await loadUserData(res.data.user.id)
    }
    return { error: null }
  }

  const signUp = async (email: string, password: string, fullName?: string) => {
    const res = await signUpWithEmail(email, password, fullName)
    if (res.error) {
      return { error: res.error as Error }
    }

    if (res.isExistingUser) {
      return { error: null, isExistingUser: true, needsEmailConfirmation: false }
    }

    if (res.data?.user && res.data.session) {
      setUser(res.data.user)
      setSession(res.data.session)
      await loadUserData(res.data.user.id)
    }

    return {
      error: null,
      needsEmailConfirmation: res.needsEmailConfirmation,
      isExistingUser: false,
    }
  }

  const resendVerification = async (email: string) => {
    const res = await resendVerificationEmail(email)
    return { error: res.error as Error | null }
  }

  const signOut = async () => {
    await signOutUser()
    setUser(null)
    setSession(null)
    setProfile(null)
    setPreferences(null)
  }

  const resetPassword = async (email: string) => {
    const res = await sendPasswordResetEmail(email)
    return { error: res.error as Error | null }
  }

  return (
    <AuthContext.Provider
      value={{
        user,
        session,
        profile,
        preferences,
        isLoading,
        isConfigured: configured,
        isAuthenticated: Boolean(user),
        isPasswordRecovery,
        clearPasswordRecovery,
        signIn,
        signUp,
        resendVerification,
        signOut,
        resetPassword,
        refreshProfile,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth(): AuthContextType {
  const context = useContext(AuthContext)
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider')
  }
  return context
}

