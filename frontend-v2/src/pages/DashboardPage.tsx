import React, { useEffect, useState } from "react"
import { Link } from "react-router-dom"
import {
  Sparkles,
  Camera,
  Shirt,
  Palette,
  MessageSquareHeart,
  ArrowRight,
  Bookmark,
  Layers,
  CheckCircle2,
} from "lucide-react"
import { Card, CardContent } from "../components/ui/card"
import { Button } from "../components/ui/button"
import { Badge } from "../components/ui/badge"
import { SectionHeading } from "../components/shared/SectionHeading"
import { getStoredProfile } from "../services/api"
import { useAuth } from "../context/AuthContext"
import { getWardrobeItems } from "../services/wardrobeService"
import { getOutfits } from "../services/outfitService"
import { filterOutLegacyDemoLooks, filterOutLegacyDemoWardrobe } from "../data/mockData"
import type { PersonProfile } from "../types/profile"
import type { OutfitLook } from "../types/stylist"

export const DashboardPage: React.FC = () => {
  const { user, isAuthenticated, isConfigured } = useAuth()
  const [profile, setProfile] = useState<PersonProfile | null>(null)
  const [wardrobeCount, setWardrobeCount] = useState<number>(() => {
    try {
      const stored = localStorage.getItem("ai_fashion_wardrobe_items")
      return stored ? filterOutLegacyDemoWardrobe(JSON.parse(stored)).length : 0
    } catch {
      return 0
    }
  })
  const [savedLooks, setSavedLooks] = useState<OutfitLook[]>(() => {
    try {
      const stored = localStorage.getItem("ai_fashion_saved_looks")
      return stored ? filterOutLegacyDemoLooks(JSON.parse(stored)) : []
    } catch {
      return []
    }
  })
  const looksCount = savedLooks.length

  useEffect(() => {
    const { profile: stored } = getStoredProfile()
    setProfile(stored)
  }, [])

  useEffect(() => {
    let active = true
    async function hydrateCounts() {
      if (!isAuthenticated || !user || !isConfigured) return
      const [{ items, error: wErr }, { outfits, error: oErr }] = await Promise.all([
        getWardrobeItems(user.id),
        getOutfits(user.id),
      ])
      if (!active) return
      if (!wErr) setWardrobeCount(items.length)
      if (!oErr) setSavedLooks(outfits)
    }
    hydrateCounts()
    return () => {
      active = false
    }
  }, [isAuthenticated, user, isConfigured])

  const faceShape = profile?.face_analysis?.face_shape?.category
  const bodyProp = profile?.body_analysis?.proportion_analysis?.category

  return (
    <div className="space-y-10 animate-in fade-in duration-300">
      {/* Editorial Header / Greeting */}
      <SectionHeading
        eyebrow="Personal Styling Atelier"
        title="Welcome to your <i>Personal Atelier</i>"
        subtitle="Where bespoke computational geometry meets haute couture sensibility. Explore your custom style profile, curated looks, and digital wardrobe."
        italicAccents
        action={
          <Link to="/analysis">
            <Button variant="burgundy" size="lg" className="shadow-md">
              <Camera className="w-4 h-4 mr-1.5" />
              {profile ? "Re-Analyze Profile" : "Start Style Scan"}
            </Button>
          </Link>
        }
      />

      {/* Hero Banner Card */}
      <div className="relative rounded-3xl overflow-hidden bg-gradient-to-r from-[#211D22] via-[#35252C] to-[#842D40] text-white p-8 sm:p-12 shadow-xl">
        <div className="relative z-10 max-w-2xl">
          <div className="flex items-center gap-2 mb-4">
            <Badge variant="lavender" className="text-xs uppercase tracking-wider font-semibold">
              Live Fashion-Tech
            </Badge>
            <span className="text-xs text-white/70">MediaPipe & YOLO Pose Engine</span>
          </div>

          <h2 className="font-serif text-3xl sm:text-4xl lg:text-5xl font-normal leading-tight mb-4">
            Elevate your wardrobe with <span className="italic font-normal text-[#D9D0FA]">precision proportions</span>.
          </h2>
          <p className="text-white/80 text-sm sm:text-base leading-relaxed mb-8">
            Experience AI-guided personal analysis that evaluates face geometry and body silhouettes without medical assertions or guesswork.
          </p>

          <div className="flex flex-wrap items-center gap-4">
            <Link to="/analysis">
              <Button variant="lavender" size="lg">
                Explore Analysis Studio
                <ArrowRight className="w-4 h-4 ml-1.5" />
              </Button>
            </Link>
            <Link to="/stylist">
              <Button variant="outline" size="lg" className="bg-white/10 border-white/30 text-white hover:bg-white/20">
                <MessageSquareHeart className="w-4 h-4 mr-1.5" />
                Ask AI Stylist
              </Button>
            </Link>
          </div>
        </div>

        {/* Decorative background shape */}
        <div className="absolute right-0 top-0 bottom-0 w-1/3 opacity-20 pointer-events-none bg-radial from-[#D9D0FA] to-transparent blur-3xl" />
      </div>

      {/* Quick Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        {/* Card 1: Style Profile */}
        <Card className="hover:shadow-md transition-shadow border-[#E6E0D4] bg-white">
          <CardContent className="p-6">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                Style Profile
              </span>
              <div className="w-8 h-8 rounded-full bg-[#FAF7F1] flex items-center justify-center text-[#842D40]">
                <Sparkles className="w-4 h-4" />
              </div>
            </div>
            <div className="text-2xl font-serif font-medium text-[#211D22]">
              {profile ? (
                <span className="capitalize">{faceShape || "Analyzed"}</span>
              ) : (
                <span className="text-[#766E79] text-base font-sans">Pending Scan</span>
              )}
            </div>
            <div className="flex items-center gap-2 mt-2">
              {profile ? (
                <Badge variant="ready" className="text-[11px]">
                  <CheckCircle2 className="w-3 h-3 mr-1" /> Profile Active
                </Badge>
              ) : (
                <Link to="/analysis" className="text-xs text-[#842D40] hover:underline font-medium">
                  Scan to unlock →
                </Link>
              )}
            </div>
          </CardContent>
        </Card>

        {/* Card 2: Wardrobe Items */}
        <Card className="hover:shadow-md transition-shadow border-[#E6E0D4] bg-white">
          <CardContent className="p-6">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                Curated Wardrobe
              </span>
              <div className="w-8 h-8 rounded-full bg-[#FAF7F1] flex items-center justify-center text-[#842D40]">
                <Shirt className="w-4 h-4" />
              </div>
            </div>
            <div className="text-2xl font-serif font-medium text-[#211D22]">
              {wardrobeCount} <span className="text-sm font-sans text-[#766E79]">Pieces</span>
            </div>
            <div className="flex items-center gap-2 mt-2">
              <Badge variant="secondary" className="text-[11px]">
                Active Capsule
              </Badge>
              <Link to="/wardrobe" className="text-xs text-[#842D40] hover:underline font-medium ml-auto">
                View all
              </Link>
            </div>
          </CardContent>
        </Card>

        {/* Card 3: Saved Looks */}
        <Card className="hover:shadow-md transition-shadow border-[#E6E0D4] bg-white">
          <CardContent className="p-6">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                Saved Outfits
              </span>
              <div className="w-8 h-8 rounded-full bg-[#FAF7F1] flex items-center justify-center text-[#842D40]">
                <Bookmark className="w-4 h-4" />
              </div>
            </div>
            <div className="text-2xl font-serif font-medium text-[#211D22]">
              {looksCount} <span className="text-sm font-sans text-[#766E79]">Looks</span>
            </div>
            <div className="flex items-center gap-2 mt-2">
              <Badge variant="rose" className="text-[11px]">
                Lookbook
              </Badge>
              <Link to="/outfits" className="text-xs text-[#842D40] hover:underline font-medium ml-auto">
                Studio
              </Link>
            </div>
          </CardContent>
        </Card>

        {/* Card 4: Body Silhouette */}
        <Card className="hover:shadow-md transition-shadow border-[#E6E0D4] bg-white">
          <CardContent className="p-6">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-[#766E79]">
                Body Geometry
              </span>
              <div className="w-8 h-8 rounded-full bg-[#FAF7F1] flex items-center justify-center text-[#842D40]">
                <Layers className="w-4 h-4" />
              </div>
            </div>
            <div className="text-2xl font-serif font-medium text-[#211D22]">
              {bodyProp ? (
                <span className="capitalize">{bodyProp.replace("_", " ")}</span>
              ) : (
                <span className="text-[#766E79] text-base font-sans">Relative Proportions</span>
              )}
            </div>
            <div className="flex items-center gap-2 mt-2">
              <Link to="/my-style" className="text-xs text-[#842D40] hover:underline font-medium">
                View proportions →
              </Link>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Curated Inspiration Section */}
      <div className="space-y-6">
        <div className="flex items-end justify-between">
          <div>
            <span className="text-xs uppercase tracking-widest text-[#842D40] font-semibold">
              Editorial Curation
            </span>
            <h3 className="font-serif text-2xl sm:text-3xl text-[#211D22]">
              Recommended Looks & Combinations
            </h3>
          </div>
          <Link to="/outfits">
            <Button variant="ghost" size="sm" className="hidden sm:flex">
              Explore Lookbook <ArrowRight className="w-4 h-4 ml-1" />
            </Button>
          </Link>
        </div>

        {savedLooks.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {savedLooks.map((look) => (
              <Card key={look.id} className="overflow-hidden border-[#E6E0D4] hover:shadow-lg transition-all group bg-white">
                <div className="grid grid-cols-3 gap-1.5 p-3 bg-[#FAF7F1]">
                  {look.items.slice(0, 3).map((item, idx) => (
                    <div key={idx} className="aspect-[3/4] rounded-xl overflow-hidden bg-white border border-[#E6E0D4]/80">
                      <img
                        src={item.image}
                        alt={item.name}
                        className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                      />
                    </div>
                  ))}
                </div>
                <CardContent className="p-6">
                  <div className="flex items-center gap-2 mb-2">
                    <Badge variant="lavender">{look.occasion}</Badge>
                    <span className="text-xs text-[#766E79]">• {look.season}</span>
                  </div>
                  <h4 className="font-serif text-xl font-medium text-[#211D22] mb-1.5">
                    {look.title}
                  </h4>
                  <p className="text-sm text-[#766E79] line-clamp-2 mb-4 leading-relaxed">
                    {look.description}
                  </p>
                  <div className="flex items-center justify-between pt-3 border-t border-[#E6E0D4]/60">
                    <span className="text-xs text-[#766E79]">{look.items.length} items styled</span>
                    <Link to="/outfits">
                      <Button variant="outline" size="sm">
                        Open in Studio
                      </Button>
                    </Link>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        ) : (
          <Card className="border-dashed border-[#E6E0D4] bg-white">
            <CardContent className="p-8 text-center space-y-3">
              <div className="w-12 h-12 rounded-2xl bg-[#FAF7F1] border border-[#E6E0D4] flex items-center justify-center mx-auto text-[#842D40]">
                <Bookmark className="w-5 h-5" />
              </div>
              <h4 className="font-serif text-xl font-medium text-[#211D22]">Your Lookbook is Ready</h4>
              <p className="text-sm text-[#766E79] max-w-md mx-auto">
                Add your own pieces in the Digital Wardrobe and compose custom outfits in the Outfit Studio to see your saved looks here.
              </p>
              <div className="flex items-center justify-center gap-3 pt-2">
                <Link to="/wardrobe">
                  <Button variant="outline" size="sm">
                    <Shirt className="w-4 h-4 mr-1.5" />
                    Add Wardrobe Pieces
                  </Button>
                </Link>
                <Link to="/outfits">
                  <Button variant="burgundy" size="sm">
                    <Palette className="w-4 h-4 mr-1.5" />
                    Open Outfit Studio
                  </Button>
                </Link>
              </div>
            </CardContent>
          </Card>
        )}
      </div>

      {/* Quick Action Dock */}
      <div className="rounded-2xl border border-[#E6E0D4] bg-[#FDFBF7] p-6 sm:p-8">
        <h4 className="font-serif text-xl font-medium text-[#211D22] mb-2">
          Atelier Quick Actions
        </h4>
        <p className="text-sm text-[#766E79] mb-6">
          Jump straight into styling workflows or update your personal parameters.
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <Link to="/wardrobe" className="block">
            <div className="p-5 rounded-xl bg-white border border-[#E6E0D4] hover:border-[#842D40] transition-colors flex items-start gap-4">
              <div className="p-2.5 rounded-lg bg-[#FAF7F1] text-[#842D40]">
                <Shirt className="w-5 h-5" />
              </div>
              <div>
                <h5 className="font-medium text-sm text-[#211D22]">Add Wardrobe Piece</h5>
                <p className="text-xs text-[#766E79] mt-0.5">Catalog personal tops, bottoms, and accessories.</p>
              </div>
            </div>
          </Link>

          <Link to="/stylist" className="block">
            <div className="p-5 rounded-xl bg-white border border-[#E6E0D4] hover:border-[#842D40] transition-colors flex items-start gap-4">
              <div className="p-2.5 rounded-lg bg-[#FAF7F1] text-[#842D40]">
                <MessageSquareHeart className="w-5 h-5" />
              </div>
              <div>
                <h5 className="font-medium text-sm text-[#211D22]">Consult AI Stylist</h5>
                <p className="text-xs text-[#766E79] mt-0.5">Ask questions on occasion dressing and silhouettes.</p>
              </div>
            </div>
          </Link>

          <Link to="/outfits" className="block">
            <div className="p-5 rounded-xl bg-white border border-[#E6E0D4] hover:border-[#842D40] transition-colors flex items-start gap-4">
              <div className="p-2.5 rounded-lg bg-[#FAF7F1] text-[#842D40]">
                <Palette className="w-5 h-5" />
              </div>
              <div>
                <h5 className="font-medium text-sm text-[#211D22]">Outfit Studio</h5>
                <p className="text-xs text-[#766E79] mt-0.5">Compose matching ensembles on the lookbook canvas.</p>
              </div>
            </div>
          </Link>
        </div>
      </div>
    </div>
  )
}
