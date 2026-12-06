import React, { useState, useEffect } from "react"
import { Link, useNavigate, useLocation } from "react-router-dom"
import {
  Sparkles,
  Eye,
  EyeOff,
  ArrowRight,
  Lock,
  Mail,
  AlertCircle,
  Info,
  ArrowLeft,
  CheckCircle2,
  RefreshCw,
} from "lucide-react"

import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { Modal } from "../components/ui/dialog"
import { useAuth } from "../context/AuthContext"
import { updatePassword } from "../services/authService"

export const LoginPage: React.FC = () => {
  const navigate = useNavigate()
  const location = useLocation()
  const {
    signIn,
    resetPassword,
    resendVerification,
    isConfigured,
    isAuthenticated,
    isPasswordRecovery,
    clearPasswordRecovery,
  } = useAuth()

  // Form fields
  const [email, setEmail] = useState((location.state as any)?.email || "")
  const [password, setPassword] = useState("")
  const [showPassword, setShowPassword] = useState(false)
  const [rememberMe, setRememberMe] = useState(false)

  // Validation & feedback state
  const [errors, setErrors] = useState<{ email?: string; password?: string }>({})
  const [isLoading, setIsLoading] = useState(false)
  const [authError, setAuthError] = useState<string | null>(null)
  const [urlNotice, setUrlNotice] = useState<string | null>(null)
  const [demoNotice, setDemoNotice] = useState<string | null>(null)
  const [forgotPasswordModalOpen, setForgotPasswordModalOpen] = useState(false)
  const [resetEmail, setResetEmail] = useState("")
  const [resetStatus, setResetStatus] = useState<{ loading: boolean; success?: boolean; error?: string }>({ loading: false })
  const [googleNotice, setGoogleNotice] = useState(false)

  // Resend state for unconfirmed users
  const [resendLoading, setResendLoading] = useState(false)
  const [resendCooldown, setResendCooldown] = useState(0)
  const [resendSuccess, setResendSuccess] = useState(false)
  const [resendError, setResendError] = useState<string | null>(null)

  // Password Recovery Modal state
  const [newPassword, setNewPassword] = useState("")
  const [confirmNewPassword, setConfirmNewPassword] = useState("")
  const [showNewPassword, setShowNewPassword] = useState(false)
  const [recoveryStatus, setRecoveryStatus] = useState<{ loading: boolean; success?: boolean; error?: string }>({ loading: false })

  // Countdown timer for resending
  useEffect(() => {
    if (resendCooldown <= 0) return
    const timer = setInterval(() => {
      setResendCooldown((prev) => (prev > 0 ? prev - 1 : 0))
    }, 1000)
    return () => clearInterval(timer)
  }, [resendCooldown])

  // Check URL hash / query on mount for errors or notifications
  useEffect(() => {
    const hash = window.location.hash
    const search = window.location.search

    if (hash.includes("error=") || search.includes("error=")) {
      const paramStr = hash.startsWith("#") ? hash.substring(1) : search.startsWith("?") ? search.substring(1) : ""
      const params = new URLSearchParams(paramStr)
      const errorDesc = params.get("error_description")
      const errorCode = params.get("error_code")

      if (errorCode === "otp_expired" || errorDesc?.toLowerCase().includes("expired")) {
        setUrlNotice("Your verification link has expired or has already been used. Please request a new confirmation email below.")
      } else if (errorDesc) {
        setUrlNotice(decodeURIComponent(errorDesc).replace(/\+/g, " "))
      }
    }
  }, [])

  // If already authenticated and not in password recovery, redirect to home
  useEffect(() => {
    if (isAuthenticated && !isPasswordRecovery) {
      navigate("/", { replace: true })
    }
  }, [isAuthenticated, isPasswordRecovery, navigate])

  const validate = () => {
    const errs: { email?: string; password?: string } = {}
    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/

    if (!email.trim()) {
      errs.email = "Please enter your email address."
    } else if (!emailRegex.test(email.trim())) {
      errs.email = "Please enter a valid email address (e.g. name@example.com)."
    }

    if (!password) {
      errs.password = "Please enter your password."
    } else if (password.length < 6) {
      errs.password = "Password must be at least 6 characters."
    }

    setErrors(errs)
    return Object.keys(errs).length === 0
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setAuthError(null)
    setDemoNotice(null)
    setUrlNotice(null)
    setResendError(null)
    setResendSuccess(false)

    if (!validate() || isLoading) return

    setIsLoading(true)

    if (!isConfigured) {
      setIsLoading(false)
      setDemoNotice(
        "Supabase credentials (VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY) are not yet set in frontend-v2/.env. Configure your Supabase project credentials to enable live database authentication, or continue exploring the studio in preview mode."
      )
      return
    }

    const cleanEmail = email.trim().toLowerCase()
    const { error } = await signIn(cleanEmail, password)
    setIsLoading(false)

    if (error) {
      if (
        error.message.includes("Invalid login credentials") ||
        error.message.includes("invalid_credentials")
      ) {
        setAuthError(
          "Invalid email or password. Please verify your credentials or use 'Forgot password?' if you need to reset."
        )
      } else if (
        error.message.includes("Email not confirmed") ||
        error.message.includes("email_not_confirmed")
      ) {
        setAuthError(
          "Your email address has not been confirmed yet. Please verify your inbox, or request a new confirmation link below."
        )
      } else if (error.message.includes("rate limit")) {
        setAuthError(
          "Too many attempts. Supabase has temporarily rate-limited login requests. Please wait a moment."
        )
      } else {
        setAuthError(error.message)
      }
    } else {
      navigate("/")
    }
  }

  const handleResendFromLogin = async () => {
    const cleanEmail = email.trim().toLowerCase()
    if (!cleanEmail) {
      setResendError("Please enter your email address above to resend confirmation.")
      return
    }

    setResendLoading(true)
    setResendError(null)
    setResendSuccess(false)

    const { error } = await resendVerification(cleanEmail)
    setResendLoading(false)

    if (error) {
      if (
        error.message.includes("rate limit") ||
        error.message.includes("60 seconds") ||
        error.message.includes("over_email_send_rate_limit")
      ) {
        setResendError("Rate limit reached. Please wait 60 seconds before requesting another email.")
      } else {
        setResendError(error.message)
      }
    } else {
      setResendSuccess(true)
      setResendCooldown(60)
    }
  }

  const handleResetPassword = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!resetEmail.trim()) {
      setResetStatus({ loading: false, error: "Please enter your email address." })
      return
    }

    setResetStatus({ loading: true })
    if (!isConfigured) {
      setResetStatus({
        loading: false,
        error: "Supabase authentication is not configured yet. Set VITE_SUPABASE_URL in frontend-v2/.env.",
      })
      return
    }

    const cleanResetEmail = resetEmail.trim().toLowerCase()
    const { error } = await resetPassword(cleanResetEmail)
    if (error) {
      setResetStatus({ loading: false, error: error.message })
    } else {
      setResetStatus({ loading: false, success: true })
    }
  }

  const handleSetNewPassword = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newPassword || newPassword.length < 8) {
      setRecoveryStatus({ loading: false, error: "Password must be at least 8 characters." })
      return
    }
    if (newPassword !== confirmNewPassword) {
      setRecoveryStatus({ loading: false, error: "Passwords do not match." })
      return
    }

    setRecoveryStatus({ loading: true, error: undefined })
    const { error } = await updatePassword(newPassword)
    if (error) {
      setRecoveryStatus({ loading: false, error: error.message })
    } else {
      setRecoveryStatus({ loading: false, success: true })
      setTimeout(() => {
        clearPasswordRecovery()
        navigate("/", { replace: true })
      }, 1500)
    }
  }

  const handleGoogleClick = () => {
    setGoogleNotice(true)
    setTimeout(() => setGoogleNotice(false), 4000)
  }



  return (
    <div className="min-h-screen bg-[#FAF7F1] flex flex-col justify-center">
      <div className="w-full flex-1 grid grid-cols-1 lg:grid-cols-12 min-h-screen">
        {/* LEFT COLUMN: Luxury Editorial Visuals (Desktop only) */}
        <div className="hidden lg:flex lg:col-span-5 xl:col-span-6 bg-[#211D22] relative overflow-hidden flex-col justify-between p-12 text-white">
          {/* Background Editorial Image with Overlay */}
          <img
            src="https://images.unsplash.com/photo-1490481651871-ab68de25d43d?w=1200&auto=format&fit=crop&q=80"
            alt="Luxury Fashion Editorial"
            className="absolute inset-0 w-full h-full object-cover object-center opacity-40 mix-blend-luminosity scale-105"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-[#211D22] via-[#211D22]/60 to-[#842D40]/30" />

          {/* Top Brand Tag */}
          <div className="relative z-10 flex items-center justify-between">
            <Link to="/" className="flex items-center gap-2.5 group">
              <div className="w-8 h-8 rounded-lg bg-[#842D40] flex items-center justify-center text-white shadow-sm group-hover:scale-105 transition-transform">
                <Sparkles className="w-4 h-4" />
              </div>
              <span className="font-serif text-xl font-semibold tracking-tight text-white">
                AI-Style <span className="italic font-normal text-[#D9D0FA]">Assistant</span>
              </span>
            </Link>
            <Badge variant="lavender" className="text-xs uppercase tracking-widest font-semibold">
              Atelier v2
            </Badge>
          </div>

          {/* Center Editorial Headline */}
          <div className="relative z-10 max-w-lg space-y-4 my-auto py-12">
            <span className="inline-block text-xs uppercase tracking-widest text-[#D9D0FA] font-semibold">
              Bespoke Styling Atelier
            </span>
            <h1 className="font-serif text-4xl xl:text-5xl font-normal leading-[1.15] tracking-tight">
              Your personal style, <span className="italic text-[#E9B9C1]">reimagined</span> with computational precision.
            </h1>
            <p className="text-white/80 text-sm xl:text-base leading-relaxed font-light">
              Harmonizing facial geometry, silhouette balance, and curated capsules into a singular, effortless personal wardrobe.
            </p>
          </div>

          {/* Bottom Philosophy Quote */}
          <div className="relative z-10 pt-6 border-t border-white/15 flex items-center justify-between text-xs text-white/60">
            <span>&ldquo;Simplicity is the keynote of all true elegance.&rdquo;</span>
            <span className="font-serif italic text-white/80">Paris &bull; Milan &bull; London</span>
          </div>
        </div>

        {/* RIGHT COLUMN: Authentication Form */}
        <div className="lg:col-span-7 xl:col-span-6 flex flex-col justify-between p-6 sm:p-10 lg:p-16 xl:p-24 bg-[#FAF7F1]">
          {/* Top Navigation Bar */}
          <div className="flex items-center justify-between pb-8">
            <Link
              to="/"
              className="inline-flex items-center text-xs font-medium text-[#766E79] hover:text-[#211D22] transition-colors gap-1.5"
            >
              <ArrowLeft className="w-4 h-4" />
              <span>Back to Atelier</span>
            </Link>

            <span className="text-xs text-[#766E79]">
              New to AI-Style?{" "}
              <Link to="/signup" className="text-[#842D40] font-semibold hover:underline">
                Create account
              </Link>
            </span>
          </div>

          {/* Form Container */}
          <div className="max-w-md w-full mx-auto my-auto space-y-8">
            <div>
              <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#ECE7FD] text-[#4F3C88] text-xs font-semibold mb-3">
                <Sparkles className="w-3.5 h-3.5" /> Client Sign In
              </div>
              <h2 className="font-serif text-3xl sm:text-4xl font-normal text-[#211D22] tracking-tight">
                Welcome <span className="italic font-normal text-[#842D40]">back</span>
              </h2>
              <p className="text-sm text-[#766E79] mt-2 leading-relaxed">
                Enter your credentials to access your saved facial morphology, body silhouette, and digital wardrobe.
              </p>
            </div>

            {/* Google Notice (if clicked) */}
            {googleNotice && (
              <div className="p-3.5 rounded-xl bg-[#FFF8E7] border border-[#F6D389] text-[#8C5D08] text-xs flex items-start gap-2.5 animate-in fade-in">
                <Info className="w-4 h-4 shrink-0 mt-0.5" />
                <span>
                  <strong>Notice:</strong> Google OAuth provider integration is not configured in this demonstration mode. Please test with the form below.
                </span>
              </div>
            )}

            {/* Demo Notice Banner after submit */}
            {demoNotice && (
              <div className="p-4 rounded-2xl bg-[#ECE7FD] border border-[#D9D0FA] text-[#211D22] text-xs leading-relaxed space-y-3 animate-in fade-in">
                <div className="flex items-start gap-2.5">
                  <Info className="w-4 h-4 text-[#842D40] shrink-0 mt-0.5" />
                  <div>
                    <p className="font-semibold text-[#842D40]">Session Notice</p>
                    <p className="mt-0.5 text-[#211D22]">{demoNotice}</p>
                  </div>
                </div>
                <div className="pt-2 border-t border-[#D9D0FA]/70 flex justify-end">
                  <Button
                    variant="burgundy"
                    size="sm"
                    onClick={() => navigate("/")}
                  >
                    <span>Proceed to Dashboard</span>
                    <ArrowRight className="w-3.5 h-3.5 ml-1" />
                  </Button>
                </div>
              </div>
            )}

            {/* URL Notice (Expired link, etc.) */}
            {urlNotice && (
              <div className="p-4 rounded-xl bg-[#FFF8E7] border border-[#F6D389] text-[#8C5D08] text-xs flex items-start gap-2.5 animate-in fade-in">
                <Info className="w-4 h-4 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold">Notice</p>
                  <p className="mt-0.5">{urlNotice}</p>
                </div>
              </div>
            )}

            {/* Auth Error Banner */}
            {authError && (
              <div className="p-4 rounded-xl bg-red-50 border border-red-200 text-red-700 text-xs flex items-start gap-2.5 animate-in fade-in">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-600" />
                <div className="space-y-1 w-full">
                  <p className="font-semibold text-red-800">Authentication Failed</p>
                  <p className="mt-0.5">{authError}</p>
                  {authError.includes("not been confirmed") && (
                    <div className="pt-2">
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        onClick={handleResendFromLogin}
                        disabled={resendLoading || resendCooldown > 0}
                        className="border-red-300 bg-white text-red-800 hover:bg-red-50 text-xs h-8"
                      >
                        {resendLoading ? (
                          <span className="flex items-center gap-1.5">
                            <RefreshCw className="w-3 h-3 animate-spin" />
                            Dispatching...
                          </span>
                        ) : resendCooldown > 0 ? (
                          `Resend link (${resendCooldown}s)`
                        ) : (
                          "Resend Confirmation Email"
                        )}
                      </Button>
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Resend Success / Error Feedback on Login */}
            {resendSuccess && (
              <div className="p-3.5 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs flex items-center gap-2 animate-in fade-in">
                <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-600" />
                <span>
                  Confirmation email dispatched to <strong>{email || "your address"}</strong>. Please check your inbox and spam folder.
                </span>
              </div>
            )}

            {resendError && (
              <div className="p-3.5 rounded-xl bg-red-50 border border-red-200 text-red-700 text-xs flex items-center gap-2 animate-in fade-in">
                <AlertCircle className="w-4 h-4 shrink-0 text-red-600" />
                <span>{resendError}</span>
              </div>
            )}

            {/* Login Form */}
            <form onSubmit={handleSubmit} className="space-y-5" noValidate>
              {/* Email Field */}
              <div className="space-y-1.5">
                <label
                  htmlFor="email"
                  className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]"
                >
                  Email Address
                </label>
                <div className="relative">
                  <Mail className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
                  <input
                    id="email"
                    type="email"
                    autoComplete="email"
                    placeholder="claire@atelier.com"
                    value={email}
                    onChange={(e) => {
                      setEmail(e.target.value)
                      if (errors.email) setErrors((prev) => ({ ...prev, email: undefined }))
                    }}
                    className={`w-full pl-10 pr-4 py-2.5 text-sm bg-white border rounded-xl text-[#211D22] placeholder-[#766E79]/60 focus:outline-none focus:ring-2 transition-all ${
                      errors.email
                        ? "border-red-400 focus:ring-red-400"
                        : "border-[#E6E0D4] focus:ring-[#842D40]"
                    }`}
                  />
                </div>
                {errors.email && (
                  <p className="text-xs text-red-600 flex items-center gap-1 mt-1">
                    <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                    <span>{errors.email}</span>
                  </p>
                )}
              </div>

              {/* Password Field */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="password"
                    className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]"
                  >
                    Password
                  </label>
                  <button
                    type="button"
                    onClick={() => setForgotPasswordModalOpen(true)}
                    className="text-xs text-[#842D40] hover:underline font-medium cursor-pointer"
                  >
                    Forgot password?
                  </button>
                </div>
                <div className="relative">
                  <Lock className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
                  <input
                    id="password"
                    type={showPassword ? "text" : "password"}
                    autoComplete="current-password"
                    placeholder="&bull;&bull;&bull;&bull;&bull;&bull;&bull;&bull;"
                    value={password}
                    onChange={(e) => {
                      setPassword(e.target.value)
                      if (errors.password) setErrors((prev) => ({ ...prev, password: undefined }))
                    }}
                    className={`w-full pl-10 pr-10 py-2.5 text-sm bg-white border rounded-xl text-[#211D22] placeholder-[#766E79]/60 focus:outline-none focus:ring-2 transition-all ${
                      errors.password
                        ? "border-red-400 focus:ring-red-400"
                        : "border-[#E6E0D4] focus:ring-[#842D40]"
                    }`}
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword(!showPassword)}
                    className="absolute right-3.5 top-1/2 -translate-y-1/2 text-[#766E79] hover:text-[#211D22] focus:outline-none cursor-pointer"
                    aria-label={showPassword ? "Hide password" : "Show password"}
                  >
                    {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
                {errors.password && (
                  <p className="text-xs text-red-600 flex items-center gap-1 mt-1">
                    <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                    <span>{errors.password}</span>
                  </p>
                )}
              </div>

              {/* Remember Me Checkbox */}
              <div className="flex items-center gap-2 pt-1">
                <input
                  id="remember-me"
                  type="checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className="w-4 h-4 rounded border-[#E6E0D4] text-[#842D40] focus:ring-[#842D40] cursor-pointer"
                />
                <label
                  htmlFor="remember-me"
                  className="text-xs text-[#766E79] cursor-pointer select-none"
                >
                  Remember this device for 30 days
                </label>
              </div>

              {/* Primary Submit Button */}
              <Button
                type="submit"
                variant="burgundy"
                size="lg"
                disabled={isLoading}
                className="w-full shadow-md mt-2"
              >
                {isLoading ? (
                  <span className="flex items-center gap-2">
                    <span className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                    Verifying Credentials...
                  </span>
                ) : (
                  <span className="flex items-center gap-2">
                    <span>Log in to Atelier</span>
                    <ArrowRight className="w-4 h-4" />
                  </span>
                )}
              </Button>
            </form>

            {/* Divider */}
            <div className="relative my-6">
              <div className="absolute inset-0 flex items-center">
                <div className="w-full border-t border-[#E6E0D4]" />
              </div>
              <div className="relative flex justify-center text-xs uppercase">
                <span className="bg-[#FAF7F1] px-4 text-[#766E79] font-medium tracking-wider">
                  or continue with
                </span>
              </div>
            </div>

            {/* Social Placeholder */}
            <div>
              <Button
                type="button"
                variant="outline"
                size="default"
                onClick={handleGoogleClick}
                className="w-full flex items-center justify-center gap-2.5 h-11 bg-white hover:bg-[#FAF7F1] border-[#E6E0D4]"
              >
                <svg className="w-4 h-4" viewBox="0 0 24 24">
                  <path
                    fill="#4285F4"
                    d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
                  />
                  <path
                    fill="#34A853"
                    d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
                  />
                  <path
                    fill="#FBBC05"
                    d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.06H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.94l2.85-2.22.81-.63z"
                  />
                  <path
                    fill="#EA4335"
                    d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.06l3.66 2.84c.87-2.6 3.3-4.52 6.16-4.52z"
                  />
                </svg>
                <span className="text-xs font-semibold text-[#211D22]">Continue with Google</span>
              </Button>
            </div>

            {/* Bottom Disclaimer */}
            <p className="text-center text-[11px] text-[#766E79] pt-2">
              By accessing AI-Style Assistant, you agree to our{" "}
              <span className="text-[#842D40] underline underline-offset-2">Terms of Service</span> and{" "}
              <span className="text-[#842D40] underline underline-offset-2">Privacy Policy</span>.
            </p>
          </div>

          {/* Footer Note */}
          <div className="pt-8 text-center text-xs text-[#766E79]">
            AI-Style Assistant &bull; Fashion-Tech Personal Stylist &copy; {new Date().getFullYear()}
          </div>
        </div>
      </div>

      {/* FORGOT PASSWORD MODAL */}
      <Modal
        isOpen={forgotPasswordModalOpen}
        onClose={() => {
          setForgotPasswordModalOpen(false)
          setResetStatus({ loading: false })
          setResetEmail("")
        }}
        title="Password Recovery"
        description="Enter your registered email address to receive a secure password reset link."
      >
        <div className="space-y-4">
          {resetStatus.success ? (
            <div className="p-4 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs flex items-start gap-2.5">
              <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-600 mt-0.5" />
              <div>
                <p className="font-semibold">Reset Link Dispatched</p>
                <p className="mt-1">
                  We have sent a secure password recovery link to <strong>{resetEmail}</strong>. Please check your inbox and spam folder.
                </p>
              </div>
            </div>
          ) : (
            <form onSubmit={handleResetPassword} className="space-y-4">
              <div className="space-y-1.5">
                <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                  Account Email
                </label>
                <div className="relative">
                  <Mail className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
                  <input
                    type="email"
                    required
                    placeholder="claire@atelier.com"
                    value={resetEmail}
                    onChange={(e) => setResetEmail(e.target.value)}
                    className="w-full pl-10 pr-4 py-2.5 text-sm bg-white border border-[#E6E0D4] rounded-xl text-[#211D22] placeholder-[#766E79]/60 focus:outline-none focus:ring-2 focus:ring-[#842D40]"
                  />
                </div>
              </div>

              {resetStatus.error && (
                <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-red-600 text-xs flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 shrink-0" />
                  <span>{resetStatus.error}</span>
                </div>
              )}

              <div className="flex justify-end gap-2 pt-2">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => setForgotPasswordModalOpen(false)}
                >
                  Cancel
                </Button>
                <Button
                  type="submit"
                  variant="burgundy"
                  size="sm"
                  disabled={resetStatus.loading}
                >
                  {resetStatus.loading ? (
                    <span className="flex items-center gap-1.5">
                      <span className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                      Sending...
                    </span>
                  ) : (
                    "Send Reset Link"
                  )}
                </Button>
              </div>
            </form>
          )}
        </div>
      </Modal>

      {/* SET NEW PASSWORD MODAL (Triggered when user arrives via recovery email link) */}
      <Modal
        isOpen={isPasswordRecovery}
        onClose={() => {
          clearPasswordRecovery()
        }}
        title="Set New Password"
        description="Your password recovery link was verified. Please choose a new secure password for your Atelier account."
      >
        <div className="space-y-4">
          {recoveryStatus.success ? (
            <div className="p-4 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs flex items-start gap-2.5">
              <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-600 mt-0.5" />
              <div>
                <p className="font-semibold">Password Successfully Updated</p>
                <p className="mt-1">
                  Your new password is saved. Redirecting you to the Atelier dashboard...
                </p>
              </div>
            </div>
          ) : (
            <form onSubmit={handleSetNewPassword} className="space-y-4">
              <div className="space-y-1.5">
                <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                  New Password (8+ characters)
                </label>
                <div className="relative">
                  <Lock className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
                  <input
                    type={showNewPassword ? "text" : "password"}
                    required
                    placeholder="&bull;&bull;&bull;&bull;&bull;&bull;&bull;&bull;"
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                    className="w-full pl-10 pr-10 py-2.5 text-sm bg-white border border-[#E6E0D4] rounded-xl text-[#211D22] placeholder-[#766E79]/60 focus:outline-none focus:ring-2 focus:ring-[#842D40]"
                  />
                  <button
                    type="button"
                    onClick={() => setShowNewPassword(!showNewPassword)}
                    className="absolute right-3.5 top-1/2 -translate-y-1/2 text-[#766E79] hover:text-[#211D22] focus:outline-none cursor-pointer"
                  >
                    {showNewPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                  Confirm New Password
                </label>
                <div className="relative">
                  <Lock className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
                  <input
                    type={showNewPassword ? "text" : "password"}
                    required
                    placeholder="&bull;&bull;&bull;&bull;&bull;&bull;&bull;&bull;"
                    value={confirmNewPassword}
                    onChange={(e) => setConfirmNewPassword(e.target.value)}
                    className="w-full pl-10 pr-4 py-2.5 text-sm bg-white border border-[#E6E0D4] rounded-xl text-[#211D22] placeholder-[#766E79]/60 focus:outline-none focus:ring-2 focus:ring-[#842D40]"
                  />
                </div>
              </div>

              {recoveryStatus.error && (
                <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-red-600 text-xs flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 shrink-0" />
                  <span>{recoveryStatus.error}</span>
                </div>
              )}

              <div className="flex justify-end gap-2 pt-2">
                <Button
                  type="submit"
                  variant="burgundy"
                  size="sm"
                  disabled={recoveryStatus.loading}
                  className="w-full"
                >
                  {recoveryStatus.loading ? (
                    <span className="flex items-center justify-center gap-1.5">
                      <span className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin" />
                      Updating Password...
                    </span>
                  ) : (
                    "Update Password & Sign In"
                  )}
                </Button>
              </div>
            </form>
          )}
        </div>
      </Modal>

    </div>
  )
}
