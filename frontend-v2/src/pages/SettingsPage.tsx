import React, { useState, useEffect } from "react"
import {
  User,
  Sliders,
  Check,
  Trash2,
  Shield,
  Palette,
  AlertCircle,
  KeyRound,
} from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { SectionHeading } from "../components/shared/SectionHeading"
import { clearStoredProfile } from "../services/api"
import { useAuth } from "../context/AuthContext"
import { updateProfile, updateUserPreferences } from "../services/profileService"
import { updatePassword } from "../services/authService"

const STYLE_AESTHETICS = [
  "Minimalist & Quiet Luxury",
  "Classic Tailoring",
  "Avant-Garde Architectural",
  "Bohemian & Fluid",
  "Elevated Streetwear",
  "Romantic & Soft Textures",
]

const OCCASIONS = [
  "Daily Work & Executive",
  "Casual Weekend",
  "Formal & Gala",
  "Cocktail & Gallery Evenings",
  "Travel & Resort",
]

export const SettingsPage: React.FC = () => {
  const { user, profile, preferences, isAuthenticated, refreshProfile, isConfigured } = useAuth()

  const [name, setName] = useState("Atelier Client")
  const [selectedAesthetics, setSelectedAesthetics] = useState<string[]>([
    "Minimalist & Quiet Luxury",
    "Classic Tailoring",
  ])
  const [selectedOccasions, setSelectedOccasions] = useState<string[]>([
    "Daily Work & Executive",
    "Cocktail & Gallery Evenings",
  ])
  const [newPassword, setNewPassword] = useState("")
  const [passwordStatus, setPasswordStatus] = useState<{ loading: boolean; success?: boolean; error?: string }>({ loading: false })
  const [savedSuccess, setSavedSuccess] = useState(false)
  const [isSaving, setIsSaving] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)

  // Populate from Supabase profile and preferences on load
  useEffect(() => {
    if (profile?.display_name) {
      setName(profile.display_name)
    } else if (user?.email) {
      setName(user.email.split("@")[0])
    }

    if (preferences?.preferred_styles && preferences.preferred_styles.length > 0) {
      setSelectedAesthetics(preferences.preferred_styles)
    }

    if (preferences?.preferred_occasions && preferences.preferred_occasions.length > 0) {
      setSelectedOccasions(preferences.preferred_occasions)
    }
  }, [profile, preferences, user])

  const toggleAesthetic = (item: string) => {
    setSelectedAesthetics((prev) =>
      prev.includes(item) ? prev.filter((i) => i !== item) : [...prev, item]
    )
  }

  const toggleOccasion = (item: string) => {
    setSelectedOccasions((prev) =>
      prev.includes(item) ? prev.filter((i) => i !== item) : [...prev, item]
    )
  }

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault()
    setIsSaving(true)
    setSaveError(null)

    if (isAuthenticated && user && isConfigured) {
      try {
        const [{ error: profileError }, { error: prefsError }] = await Promise.all([
          updateProfile(user.id, { display_name: name.trim() }),
          updateUserPreferences(user.id, {
            preferred_styles: selectedAesthetics,
            preferred_occasions: selectedOccasions,
          }),
        ])

        if (profileError || prefsError) {
          throw profileError || prefsError
        }

        await refreshProfile()
        setSavedSuccess(true)
        setTimeout(() => setSavedSuccess(false), 2500)
      } catch (err: any) {
        setSaveError(err.message || "Failed to persist preferences to Supabase.")
      } finally {
        setIsSaving(false)
      }
    } else {
      // Local fallback
      localStorage.setItem("ai_fashion_user_name", name)
      localStorage.setItem("ai_fashion_aesthetics", JSON.stringify(selectedAesthetics))
      localStorage.setItem("ai_fashion_occasions", JSON.stringify(selectedOccasions))
      setIsSaving(false)
      setSavedSuccess(true)
      setTimeout(() => setSavedSuccess(false), 2500)
    }
  }

  const handleUpdatePassword = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newPassword || newPassword.length < 8) {
      setPasswordStatus({ loading: false, error: "Password must be at least 8 characters." })
      return
    }

    setPasswordStatus({ loading: true })
    const { error } = await updatePassword(newPassword)
    if (error) {
      setPasswordStatus({ loading: false, error: error.message })
    } else {
      setNewPassword("")
      setPasswordStatus({ loading: false, success: true })
      setTimeout(() => setPasswordStatus({ loading: false }), 4000)
    }
  }

  const handleClearCache = () => {
    if (window.confirm("Clear stored analysis and wardrobe profile from this browser?")) {
      clearStoredProfile()
      localStorage.removeItem("ai_fashion_wardrobe_items")
      localStorage.removeItem("ai_fashion_saved_looks")
      window.location.reload()
    }
  }


  return (
    <div className="space-y-8 max-w-4xl mx-auto animate-in fade-in duration-300">
      <SectionHeading
        eyebrow="Preferences & Configuration"
        title="Profile & <i>Settings</i>"
        subtitle="Manage your aesthetic preferences, style priorities, and local session data."
        italicAccents
      />

      {saveError && (
        <div className="p-4 rounded-xl bg-red-50 border border-red-200 text-red-700 text-xs flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{saveError}</span>
        </div>
      )}

      <form onSubmit={handleSave} className="space-y-8">
        {/* Profile Card */}
        <Card className="border-[#E6E0D4] bg-white">
          <CardHeader>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <User className="w-5 h-5 text-[#842D40]" />
                <CardTitle className="text-xl">Client Identity</CardTitle>
              </div>
              {isAuthenticated && (
                <span className="text-[11px] font-semibold text-emerald-700 bg-emerald-50 px-2.5 py-1 rounded-full border border-emerald-200">
                  Supabase Verified
                </span>
              )}
            </div>
            <CardDescription>
              {isAuthenticated
                ? `Signed in as ${user?.email}`
                : "Basic client identifier used in reports and greeting cards."}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79] mb-1.5">
                Display Name
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full max-w-md px-3.5 py-2.5 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
              />
            </div>
          </CardContent>
        </Card>

        {/* Security / Password Update (Authenticated only) */}
        {isAuthenticated && (
          <Card className="border-[#E6E0D4] bg-white">
            <CardHeader>
              <div className="flex items-center gap-2">
                <KeyRound className="w-5 h-5 text-[#842D40]" />
                <CardTitle className="text-xl">Security & Password</CardTitle>
              </div>
              <CardDescription>
                Update your account password for secure access to the atelier.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="max-w-md space-y-3">
                <div className="space-y-1.5">
                  <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                    New Password
                  </label>
                  <div className="flex gap-2">
                    <input
                      type="password"
                      placeholder="Minimum 8 characters"
                      value={newPassword}
                      onChange={(e) => setNewPassword(e.target.value)}
                      className="flex-1 px-3.5 py-2 text-sm bg-[#FAF7F1] border border-[#E6E0D4] rounded-xl text-[#211D22] focus:outline-none focus:ring-2 focus:ring-[#842D40]"
                    />
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={handleUpdatePassword}
                      disabled={passwordStatus.loading}
                    >
                      {passwordStatus.loading ? "Updating..." : "Update"}
                    </Button>
                  </div>
                </div>

                {passwordStatus.error && (
                  <p className="text-xs text-red-600 flex items-center gap-1">
                    <AlertCircle className="w-3.5 h-3.5" />
                    <span>{passwordStatus.error}</span>
                  </p>
                )}

                {passwordStatus.success && (
                  <p className="text-xs text-emerald-600 flex items-center gap-1">
                    <Check className="w-3.5 h-3.5" />
                    <span>Password updated securely.</span>
                  </p>
                )}
              </div>
            </CardContent>
          </Card>
        )}


        {/* Aesthetics Preferences */}
        <Card className="border-[#E6E0D4] bg-white">
          <CardHeader>
            <div className="flex items-center gap-2">
              <Palette className="w-5 h-5 text-[#842D40]" />
              <CardTitle className="text-xl">Aesthetic Direction</CardTitle>
            </div>
            <CardDescription>
              Select the design languages that align with your personal wardrobe philosophy.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {STYLE_AESTHETICS.map((item) => {
                const active = selectedAesthetics.includes(item)
                return (
                  <button
                    type="button"
                    key={item}
                    onClick={() => toggleAesthetic(item)}
                    className={`p-3.5 rounded-xl border text-left text-xs font-medium transition-all flex items-center justify-between cursor-pointer ${
                      active
                        ? "border-[#842D40] bg-[#FAF7F1] text-[#842D40] ring-1 ring-[#842D40]"
                        : "border-[#E6E0D4] bg-white text-[#766E79] hover:bg-[#FAF7F1]"
                    }`}
                  >
                    <span>{item}</span>
                    {active && <Check className="w-4 h-4 text-[#842D40]" />}
                  </button>
                )
              })}
            </div>
          </CardContent>
        </Card>

        {/* Primary Occasions */}
        <Card className="border-[#E6E0D4] bg-white">
          <CardHeader>
            <div className="flex items-center gap-2">
              <Sliders className="w-5 h-5 text-[#842D40]" />
              <CardTitle className="text-xl">Priority Occasions</CardTitle>
            </div>
            <CardDescription>
              Tell your AI Stylist which settings you dress for most frequently.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {OCCASIONS.map((occ) => {
                const active = selectedOccasions.includes(occ)
                return (
                  <button
                    type="button"
                    key={occ}
                    onClick={() => toggleOccasion(occ)}
                    className={`p-3.5 rounded-xl border text-left text-xs font-medium transition-all flex items-center justify-between cursor-pointer ${
                      active
                        ? "border-[#842D40] bg-[#FAF7F1] text-[#842D40] ring-1 ring-[#842D40]"
                        : "border-[#E6E0D4] bg-white text-[#766E79] hover:bg-[#FAF7F1]"
                    }`}
                  >
                    <span>{occ}</span>
                    {active && <Check className="w-4 h-4 text-[#842D40]" />}
                  </button>
                )
              })}
            </div>
          </CardContent>
        </Card>

        {/* Local Storage & Session Data */}
        <Card className="border-[#E6E0D4] bg-white">
          <CardHeader>
            <div className="flex items-center gap-2">
              <Shield className="w-5 h-5 text-[#842D40]" />
              <CardTitle className="text-xl">Session & Local Storage</CardTitle>
            </div>
            <CardDescription>
              {isAuthenticated
                ? "Your active profile, proportions, wardrobe, and preferences are synchronized with Supabase PostgreSQL and private Storage."
                : "In preview mode, your changes are maintained locally in your browser session until you register or sign in."}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pt-2">
            <div>
              <p className="text-sm font-medium text-[#211D22]">Reset Local Session Cache</p>
              <p className="text-xs text-[#766E79] mt-0.5">Clears cached measurements, custom wardrobe items, and saved looks.</p>
            </div>
            <Button type="button" variant="outline" size="sm" onClick={handleClearCache} className="text-red-600 hover:text-red-700 hover:bg-red-50">
              <Trash2 className="w-4 h-4 mr-1.5" />
              Reset All Cache
            </Button>
          </CardContent>
        </Card>

        {/* Save Bar */}
        <div className="flex items-center justify-between p-4 rounded-2xl bg-white border border-[#E6E0D4]">
          <span className="text-xs text-[#766E79]">
            {savedSuccess ? "Preferences saved successfully!" : "Unsaved changes are preserved in this form."}
          </span>
          <Button type="submit" variant="burgundy" disabled={isSaving}>
            {isSaving ? (
              <span className="flex items-center gap-2">
                <span className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                Saving...
              </span>
            ) : savedSuccess ? (
              <>
                <Check className="w-4 h-4 mr-1.5" />
                Saved!
              </>
            ) : (
              "Save Preferences"
            )}
          </Button>
        </div>
      </form>
    </div>
  )
}
