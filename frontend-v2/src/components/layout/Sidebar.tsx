import React from "react"
import { NavLink, Link, useNavigate } from "react-router-dom"
import {
  LayoutDashboard,
  Sparkles,
  Camera,
  Shirt,
  MessageSquareHeart,
  Palette,
  Eye,
  ShoppingBag,
  Wand2,
  Settings,
  LogOut,
  Sun,
} from "lucide-react"
import { cn } from "../../lib/utils"
import { useAuth } from "../../context/AuthContext"

export const NAV_ITEMS = [
  { name: "Dashboard", path: "/", icon: LayoutDashboard },
  { name: "My Style", path: "/my-style", icon: Sparkles },
  { name: "Analysis Studio", path: "/analysis", icon: Camera },
  { name: "Skin Tone Studio", path: "/skin-tone", icon: Sun },
  { name: "Wardrobe", path: "/wardrobe", icon: Shirt },
  { name: "AI Stylist", path: "/stylist", icon: MessageSquareHeart },
  { name: "Outfit Studio", path: "/outfits", icon: Palette },
  { name: "Virtual Try-On", path: "/try-on", icon: Eye },
  { name: "Shopping", path: "/shopping", icon: ShoppingBag },
  { name: "Match My Outfit", path: "/match-outfit", icon: Wand2 },
  { name: "Settings", path: "/settings", icon: Settings },
]

export const Sidebar: React.FC = () => {
  const { user, profile, isAuthenticated, signOut } = useAuth()
  const navigate = useNavigate()

  const handleSignOut = async () => {
    await signOut()
    navigate("/login")
  }

  const initial = (profile?.display_name || user?.email || "U")
    .trim()[0]
    .toUpperCase()

  return (
    <aside className="hidden lg:flex flex-col w-64 border-r border-[#E6E0D4] bg-[#FAF7F1] min-h-screen sticky top-0 h-screen select-none">
      {/* Brand Header */}
      <div className="p-6 border-b border-[#E6E0D4]/80 flex flex-col gap-1">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-[#842D40] flex items-center justify-center text-white shadow-sm">
            <Sparkles className="w-4 h-4" />
          </div>
          <span className="font-serif text-xl font-semibold tracking-tight text-[#211D22]">
            AI-Style <span className="italic font-normal text-[#842D40]">Assistant</span>
          </span>
        </div>
        <p className="text-[11px] uppercase tracking-widest text-[#766E79] font-medium mt-1">
          Luxury Fashion-Tech
        </p>
      </div>

      {/* Navigation Links */}
      <nav className="flex-1 px-4 py-6 space-y-1.5 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          return (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === "/"}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all duration-150",
                  isActive
                    ? "bg-[#842D40] text-white shadow-sm"
                    : "text-[#766E79] hover:text-[#211D22] hover:bg-[#F3ECE1]"
                )
              }
            >
              {({ isActive }) => (
                <>
                  <Icon
                    className={cn(
                      "w-4 h-4 transition-transform duration-150",
                      isActive ? "text-white scale-110" : "text-[#766E79]"
                    )}
                  />
                  <span>{item.name}</span>
                </>
              )}
            </NavLink>
          )
        })}
      </nav>

      {/* Profile quick widget */}
      <div className="p-4 m-4 rounded-xl border border-[#E6E0D4] bg-white/70">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-full bg-[#ECE7FD] border border-[#D9D0FA] flex items-center justify-center text-[#4F3C88] font-serif font-bold text-sm shrink-0">
            {initial}
          </div>
          <div className="flex-1 min-w-0">
            {isAuthenticated ? (
              <>
                <p className="text-xs font-semibold text-[#211D22] truncate">
                  {profile?.display_name || user?.email?.split("@")[0] || "Client"}
                </p>
                <div className="flex items-center gap-2 mt-0.5">
                  <Link
                    to="/settings"
                    className="text-[11px] text-[#766E79] hover:text-[#211D22] underline"
                  >
                    Profile
                  </Link>
                  <span className="text-[10px] text-[#E6E0D4]">&bull;</span>
                  <button
                    onClick={handleSignOut}
                    className="text-[11px] text-[#842D40] hover:underline font-medium inline-flex items-center gap-1 cursor-pointer"
                  >
                    <LogOut className="w-2.5 h-2.5" />
                    <span>Log Out</span>
                  </button>
                </div>
              </>
            ) : (
              <>
                <p className="text-xs font-semibold text-[#211D22] truncate">
                  Personal Styling
                </p>
                <Link
                  to="/login"
                  className="text-[11px] text-[#842D40] hover:underline font-medium block truncate"
                >
                  Sign In / Register &rarr;
                </Link>
              </>
            )}
          </div>
        </div>
      </div>


    </aside>
  )
}
