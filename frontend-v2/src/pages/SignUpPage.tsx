import React, { useState, useEffect } from "react"
import { Link, useNavigate } from "react-router-dom"
import {
  Sparkles,
  Eye,
  EyeOff,
  ArrowRight,
  Lock,
  Mail,
  User,
  AlertCircle,
  Info,
  ArrowLeft,
  CheckCircle2,
  RefreshCw,
} from "lucide-react"

import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { useAuth } from "../context/AuthContext"

export const SignUpPage: React.FC = () => {
  const navigate = useNavigate()
  const { signUp, resendVerification, isConfigured, isAuthenticated } = useAuth()

  // Form fields
  const [fullName, setFullName] = useState("")
  const [email, setEmail] = useState("")
  const [password, setPassword] = useState("")
  const [confirmPassword, setConfirmPassword] = useState("")
  const [showPassword, setShowPassword] = useState(false)
  const [showConfirmPassword, setShowConfirmPassword] = useState(false)
  const [agreedToTerms, setAgreedToTerms] = useState(false)

  // Validation & feedback state
  const [errors, setErrors] = useState<{
    fullName?: string
    email?: string
    password?: string
    confirmPassword?: string
    terms?: string
  }>({})
  const [isLoading, setIsLoading] = useState(false)
  const [authError, setAuthError] = useState<string | null>(null)
  const [demoNotice, setDemoNotice] = useState<string | null>(null)
  const [confirmationSent, setConfirmationSent] = useState(false)
  const [isExistingAccount, setIsExistingAccount] = useState(false)
  const [googleNotice, setGoogleNotice] = useState(false)

  // Resend state
  const [resendLoading, setResendLoading] = useState(false)
  const [resendCooldown, setResendCooldown] = useState(0)
  const [resendSuccess, setResendSuccess] = useState(false)
  const [resendError, setResendError] = useState<string | null>(null)

  // Countdown timer for resending
  useEffect(() => {
    if (resendCooldown <= 0) return
    const timer = setInterval(() => {
      setResendCooldown((prev) => (prev > 0 ? prev - 1 : 0))
    }, 1000)
    return () => clearInterval(timer)
  }, [resendCooldown])

  // If already authenticated, redirect to home
  useEffect(() => {
    if (isAuthenticated) {
      navigate("/", { replace: true })
    }
  }, [isAuthenticated, navigate])

  const validate = () => {
    const errs: typeof errors = {}
    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/

    if (!fullName.trim()) {
      errs.fullName = "Please enter your full name."
    } else if (fullName.trim().length < 2) {
      errs.fullName = "Name must be at least 2 characters."
    }

    if (!email.trim()) {
      errs.email = "Please enter your email address."
    } else if (!emailRegex.test(email.trim())) {
      errs.email = "Please enter a valid email address (e.g. name@example.com)."
    }

    if (!password) {
      errs.password = "Please enter a password."
    } else if (password.length < 8) {
      errs.password = "Password must be at least 8 characters for security."
    }

    if (!confirmPassword) {
      errs.confirmPassword = "Please confirm your password."
    } else if (confirmPassword !== password) {
      errs.confirmPassword = "Passwords do not match."
    }

    if (!agreedToTerms) {
      errs.terms = "You must agree to the Terms of Service and Privacy Policy to continue."
    }

    setErrors(errs)
    return Object.keys(errs).length === 0
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setAuthError(null)
    setDemoNotice(null)
    setIsExistingAccount(false)
    setResendError(null)
    setResendSuccess(false)

    if (!validate() || isLoading) return

    setIsLoading(true)

    if (!isConfigured) {
      setIsLoading(false)
      setDemoNotice(
        "Supabase credentials (VITE_SUPABASE_URL and VITE_SUPABASE_PUBLISHABLE_KEY) are not configured in frontend-v2/.env yet. Configure your project credentials to store live accounts in Supabase PostgreSQL, or continue in preview mode."
      )
      return
    }

    const cleanEmail = email.trim().toLowerCase()
    const { error, needsEmailConfirmation, isExistingUser } = await signUp(
      cleanEmail,
      password,
      fullName.trim()
    )
    setIsLoading(false)

    if (error) {
      if (error.message.includes("User already registered")) {
        setIsExistingAccount(true)
      } else if (
        error.message.includes("rate limit") ||
        error.message.includes("over_email_send_rate_limit")
      ) {
        setAuthError(
          "Supabase email rate limit reached. Please wait a few moments before trying again, or log in if you already registered."
        )
      } else {
        setAuthError(error.message)
      }
    } else if (isExistingUser) {
      setIsExistingAccount(true)
    } else if (needsEmailConfirmation) {
      setConfirmationSent(true)
      setResendCooldown(60)
    } else {
      navigate("/")
    }
  }

  const handleResend = async () => {
    if (resendLoading || resendCooldown > 0) return
    setResendLoading(true)
    setResendError(null)
    setResendSuccess(false)

    const cleanEmail = email.trim().toLowerCase()
    const { error } = await resendVerification(cleanEmail)
    setResendLoading(false)

    if (error) {
      if (
        error.message.includes("rate limit") ||
        error.message.includes("60 seconds") ||
        error.message.includes("over_email_send_rate_limit")
      ) {
        setResendError(
          "Rate limit reached. For security, Supabase limits confirmation emails. Please wait 60 seconds."
        )
      } else {
        setResendError(error.message)
      }
    } else {
      setResendSuccess(true)
      setResendCooldown(60)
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
            src="https://images.unsplash.com/photo-1515886657613-9f3515b0c78f?w=1200&auto=format&fit=crop&q=80"
            alt="Haute Couture Fashion"
            className="absolute inset-0 w-full h-full object-cover object-center opacity-35 mix-blend-luminosity scale-105"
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
              New Membership
            </Badge>
          </div>

          {/* Center Editorial Headline */}
          <div className="relative z-10 max-w-lg space-y-4 my-auto py-12">
            <span className="inline-block text-xs uppercase tracking-widest text-[#D9D0FA] font-semibold">
              Join the Atelier
            </span>
            <h1 className="font-serif text-4xl xl:text-5xl font-normal leading-[1.15] tracking-tight">
              Curate your <span className="italic text-[#E9B9C1]">wardrobe</span> around your true proportions.
            </h1>
            <p className="text-white/80 text-sm xl:text-base leading-relaxed font-light">
              Create an account to preserve custom facial landmarks, full-body silhouette metrics, and personal lookbook archives across sessions.
            </p>
          </div>

          {/* Bottom Philosophy Quote */}
          <div className="relative z-10 pt-6 border-t border-white/15 flex items-center justify-between text-xs text-white/60">
            <span>&ldquo;Fashion is the armor to survive the reality of everyday life.&rdquo;</span>
            <span className="font-serif italic text-white/80">Couture &bull; Design &bull; AI</span>
          </div>
        </div>

        {/* RIGHT COLUMN: Sign Up Form */}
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
              Already have an account?{" "}
              <Link to="/login" className="text-[#842D40] font-semibold hover:underline">
                Log in
              </Link>
            </span>
          </div>

          {/* Form Container */}
          <div className="max-w-md w-full mx-auto my-auto space-y-7">
            <div>
              <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#ECE7FD] text-[#4F3C88] text-xs font-semibold mb-3">
                <Sparkles className="w-3.5 h-3.5" /> Client Registration
              </div>
              <h2 className="font-serif text-3xl sm:text-4xl font-normal text-[#211D22] tracking-tight">
                Create your <span className="italic font-normal text-[#842D40]">style account</span>
              </h2>
              <p className="text-sm text-[#766E79] mt-2 leading-relaxed">
                Join our fashion atelier to begin your personalized computer-vision proportion analysis and outfit styling.
              </p>
            </div>

            {/* Google Notice (if clicked) */}
            {googleNotice && (
              <div className="p-3.5 rounded-xl bg-[#FFF8E7] border border-[#F6D389] text-[#8C5D08] text-xs flex items-start gap-2.5 animate-in fade-in">
                <Info className="w-4 h-4 shrink-0 mt-0.5" />
                <span>
                  <strong>Notice:</strong> Google OAuth provider integration is not configured in this demonstration mode. Please test registration with the form below.
                </span>
              </div>
            )}

            {/* Demo Notice Banner after submit */}
            {demoNotice && (
              <div className="p-4 rounded-2xl bg-[#ECE7FD] border border-[#D9D0FA] text-[#211D22] text-xs leading-relaxed space-y-3 animate-in fade-in">
                <div className="flex items-start gap-2.5">
                  <Info className="w-4 h-4 text-[#842D40] shrink-0 mt-0.5" />
                  <div>
                    <p className="font-semibold text-[#842D40]">Registration Notice</p>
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

            {/* Existing Account Notice */}
            {isExistingAccount && (
              <div className="p-6 rounded-2xl bg-[#FFF8E7] border border-[#F6D389] text-[#8C5D08] text-xs leading-relaxed space-y-4 animate-in fade-in">
                <div className="flex items-start gap-3">
                  <Info className="w-5 h-5 text-[#8C5D08] shrink-0 mt-0.5" />
                  <div className="space-y-1">
                    <p className="text-sm font-semibold text-[#8C5D08]">
                      Account Already Registered
                    </p>
                    <p className="text-[#8C5D08]/90">
                      An account with <strong>{email}</strong> already exists in Supabase. You do not need to register again.
                    </p>
                  </div>
                </div>

                <div className="space-y-2 pt-2 border-t border-[#F6D389]/60">
                  <div className="flex flex-wrap gap-2">
                    <Button
                      variant="burgundy"
                      size="sm"
                      onClick={() => navigate("/login", { state: { email } })}
                    >
                      <span>Proceed to Sign In</span>
                      <ArrowRight className="w-3.5 h-3.5 ml-1" />
                    </Button>

                    <Button
                      variant="outline"
                      size="sm"
                      onClick={handleResend}
                      disabled={resendLoading || resendCooldown > 0}
                      className="border-[#D4AF37] bg-white text-[#8C5D08] hover:bg-[#FFF4D0]"
                    >
                      {resendLoading ? (
                        <span className="flex items-center gap-1.5">
                          <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                          Sending...
                        </span>
                      ) : resendCooldown > 0 ? (
                        `Resend link in ${resendCooldown}s`
                      ) : (
                        "Resend Confirmation Email"
                      )}
                    </Button>
                  </div>

                  {resendSuccess && (
                    <p className="text-emerald-700 flex items-center gap-1.5 font-medium mt-1">
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                      If your account was unconfirmed, a fresh link has been dispatched! Check spam folder too.
                    </p>
                  )}

                  {resendError && (
                    <p className="text-red-700 flex items-center gap-1.5 font-medium mt-1">
                      <AlertCircle className="w-3.5 h-3.5 text-red-600" />
                      {resendError}
                    </p>
                  )}

                  <p className="text-[11px] text-[#766E79] pt-1">
                    Forgot your password? Use &ldquo;Forgot password?&rdquo; on the{" "}
                    <Link to="/login" className="text-[#842D40] underline font-medium">
                      sign-in screen
                    </Link>{" "}
                    to securely reset it.
                  </p>
                </div>
              </div>
            )}

            {/* Confirmation Sent Notice (New Registration) */}
            {confirmationSent && (
              <div className="p-6 rounded-2xl bg-emerald-50 border border-emerald-200 text-emerald-950 text-xs leading-relaxed space-y-4 animate-in fade-in">
                <div className="flex items-start gap-3">
                  <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0 mt-0.5" />
                  <div className="space-y-1">
                    <p className="text-sm font-semibold text-emerald-900">
                      Verification Email Dispatched
                    </p>
                    <p className="text-emerald-800">
                      We have sent an authentication confirmation link to <strong>{email}</strong>.
                      Please open the link to confirm your style membership, then proceed to sign in.
                    </p>
                    <p className="text-emerald-700 text-[11px] pt-1">
                      Tip: If the email does not arrive within a few minutes, check your Spam/Junk folder. Free Supabase projects use a shared email provider.
                    </p>
                  </div>
                </div>

                <div className="space-y-2 pt-3 border-t border-emerald-200">
                  <div className="flex flex-wrap gap-2">
                    <Button
                      variant="burgundy"
                      size="sm"
                      onClick={() => navigate("/login", { state: { email } })}
                    >
                      <span>Proceed to Login</span>
                      <ArrowRight className="w-3.5 h-3.5 ml-1" />
                    </Button>

                    <Button
                      variant="outline"
                      size="sm"
                      onClick={handleResend}
                      disabled={resendLoading || resendCooldown > 0}
                      className="border-emerald-300 bg-white text-emerald-800 hover:bg-emerald-50"
                    >
                      {resendLoading ? (
                        <span className="flex items-center gap-1.5">
                          <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                          Sending...
                        </span>
                      ) : resendCooldown > 0 ? (
                        `Resend link (${resendCooldown}s)`
                      ) : (
                        "Resend Confirmation Email"
                      )}
                    </Button>

                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => {
                        setConfirmationSent(false)
                        setEmail("")
                        setPassword("")
                        setConfirmPassword("")
                      }}
                      className="text-[#766E79] text-xs hover:text-[#211D22]"
                    >
                      Use a different email
                    </Button>
                  </div>

                  {resendSuccess && (
                    <p className="text-emerald-800 flex items-center gap-1.5 font-medium mt-1">
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                      Verification link re-sent! Check your inbox and spam folder.
                    </p>
                  )}

                  {resendError && (
                    <p className="text-red-700 flex items-center gap-1.5 font-medium mt-1">
                      <AlertCircle className="w-3.5 h-3.5 text-red-600" />
                      {resendError}
                    </p>
                  )}
                </div>
              </div>
            )}

            {/* Auth Error Banner */}
            {authError && (
              <div className="p-4 rounded-xl bg-red-50 border border-red-200 text-red-700 text-xs flex items-start gap-2.5 animate-in fade-in">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-600" />
                <div>
                  <p className="font-semibold text-red-800">Registration Error</p>
                  <p className="mt-0.5">{authError}</p>
                </div>
              </div>
            )}

            {/* Sign Up Form */}
            {!confirmationSent && !isExistingAccount && (
              <>
                <form onSubmit={handleSubmit} className="space-y-4" noValidate>
                  {/* Full Name Field */}
                  <div className="space-y-1.5">
                    <label
                      htmlFor="fullName"
                      className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]"
                    >
                      Full Name
                    </label>
                <div className="relative">
                  <User className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
                  <input
                    id="fullName"
                    type="text"
                    autoComplete="name"
                    placeholder="Claire Beauchamp"
                    value={fullName}
                    onChange={(e) => {
                      setFullName(e.target.value)
                      if (errors.fullName) setErrors((prev) => ({ ...prev, fullName: undefined }))
                    }}
                    className={`w-full pl-10 pr-4 py-2.5 text-sm bg-white border rounded-xl text-[#211D22] placeholder-[#766E79]/60 focus:outline-none focus:ring-2 transition-all ${
                      errors.fullName
                        ? "border-red-400 focus:ring-red-400"
                        : "border-[#E6E0D4] focus:ring-[#842D40]"
                    }`}
                  />
                </div>
                {errors.fullName && (
                  <p className="text-xs text-red-600 flex items-center gap-1 mt-1">
                    <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                    <span>{errors.fullName}</span>
                  </p>
                )}
              </div>

              {/* Email Field */}
              <div className="space-y-1.5">
                <label
                  htmlFor="signup-email"
                  className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]"
                >
                  Email Address
                </label>
                <div className="relative">
                  <Mail className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
                  <input
                    id="signup-email"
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
                <label
                  htmlFor="signup-password"
                  className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]"
                >
                  Password (8+ characters)
                </label>
                <div className="relative">
                  <Lock className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
                  <input
                    id="signup-password"
                    type={showPassword ? "text" : "password"}
                    autoComplete="new-password"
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

              {/* Confirm Password Field */}
              <div className="space-y-1.5">
                <label
                  htmlFor="confirm-password"
                  className="block text-xs font-semibold uppercase tracking-wider text-[#766E79]"
                >
                  Confirm Password
                </label>
                <div className="relative">
                  <Lock className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[#766E79]" />
                  <input
                    id="confirm-password"
                    type={showConfirmPassword ? "text" : "password"}
                    autoComplete="new-password"
                    placeholder="&bull;&bull;&bull;&bull;&bull;&bull;&bull;&bull;"
                    value={confirmPassword}
                    onChange={(e) => {
                      setConfirmPassword(e.target.value)
                      if (errors.confirmPassword) setErrors((prev) => ({ ...prev, confirmPassword: undefined }))
                    }}
                    className={`w-full pl-10 pr-10 py-2.5 text-sm bg-white border rounded-xl text-[#211D22] placeholder-[#766E79]/60 focus:outline-none focus:ring-2 transition-all ${
                      errors.confirmPassword
                        ? "border-red-400 focus:ring-red-400"
                        : "border-[#E6E0D4] focus:ring-[#842D40]"
                    }`}
                  />
                  <button
                    type="button"
                    onClick={() => setShowConfirmPassword(!showConfirmPassword)}
                    className="absolute right-3.5 top-1/2 -translate-y-1/2 text-[#766E79] hover:text-[#211D22] focus:outline-none cursor-pointer"
                    aria-label={showConfirmPassword ? "Hide password" : "Show password"}
                  >
                    {showConfirmPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
                {errors.confirmPassword && (
                  <p className="text-xs text-red-600 flex items-center gap-1 mt-1">
                    <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                    <span>{errors.confirmPassword}</span>
                  </p>
                )}
              </div>

              {/* Terms Checkbox */}
              <div className="space-y-1 pt-1">
                <div className="flex items-start gap-2.5">
                  <input
                    id="agree-terms"
                    type="checkbox"
                    checked={agreedToTerms}
                    onChange={(e) => {
                      setAgreedToTerms(e.target.checked)
                      if (errors.terms) setErrors((prev) => ({ ...prev, terms: undefined }))
                    }}
                    className="w-4 h-4 mt-0.5 rounded border-[#E6E0D4] text-[#842D40] focus:ring-[#842D40] cursor-pointer shrink-0"
                  />
                  <label
                    htmlFor="agree-terms"
                    className="text-xs text-[#766E79] leading-relaxed cursor-pointer select-none"
                  >
                    I agree to the{" "}
                    <span className="text-[#842D40] underline underline-offset-2">Terms of Service</span> and{" "}
                    <span className="text-[#842D40] underline underline-offset-2">Privacy Policy</span>. I understand personal images are used solely for proportional styling.
                  </label>
                </div>
                {errors.terms && (
                  <p className="text-xs text-red-600 flex items-center gap-1 mt-1">
                    <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                    <span>{errors.terms}</span>
                  </p>
                )}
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
                    Configuring Profile...
                  </span>
                ) : (
                  <span className="flex items-center gap-2">
                    <span>Create Style Account</span>
                    <ArrowRight className="w-4 h-4" />
                  </span>
                )}
              </Button>
            </form>

            {/* Divider */}
            <div className="relative my-5">
              <div className="absolute inset-0 flex items-center">
                <div className="w-full border-t border-[#E6E0D4]" />
              </div>
              <div className="relative flex justify-center text-xs uppercase">
                <span className="bg-[#FAF7F1] px-4 text-[#766E79] font-medium tracking-wider">
                  or sign up with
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
                <span className="text-xs font-semibold text-[#211D22]">Sign up with Google</span>
              </Button>
            </div>
            </>
            )}
          </div>


          {/* Footer Note */}
          <div className="pt-8 text-center text-xs text-[#766E79]">
            AI-Style Assistant &bull; Fashion-Tech Personal Stylist &copy; {new Date().getFullYear()}
          </div>
        </div>
      </div>
    </div>
  )
}
