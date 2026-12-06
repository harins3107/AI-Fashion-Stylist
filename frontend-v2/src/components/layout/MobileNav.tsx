import React, { useState } from "react"
import { NavLink } from "react-router-dom"
import {
  LayoutDashboard,
  Sparkles,
  Camera,
  Shirt,
  MessageSquareHeart,
  Menu,
  X,
} from "lucide-react"
import { NAV_ITEMS } from "./Sidebar"
import { cn } from "../../lib/utils"

export const MobileNav: React.FC = () => {
  const [drawerOpen, setDrawerOpen] = useState(false)

  // Primary 4-5 items for the sticky bottom bar
  const bottomBarItems = [
    { name: "Dashboard", path: "/", icon: LayoutDashboard },
    { name: "My Style", path: "/my-style", icon: Sparkles },
    { name: "Analysis", path: "/analysis", icon: Camera },
    { name: "Wardrobe", path: "/wardrobe", icon: Shirt },
    { name: "Stylist", path: "/stylist", icon: MessageSquareHeart },
  ]

  return (
    <>
      {/* Mobile Top Header */}
      <header className="lg:hidden sticky top-0 z-40 flex items-center justify-between px-4 py-3 bg-[#FAF7F1]/90 backdrop-blur-md border-b border-[#E6E0D4]">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-[#842D40] flex items-center justify-center text-white">
            <Sparkles className="w-3.5 h-3.5" />
          </div>
          <span className="font-serif text-lg font-semibold tracking-tight text-[#211D22]">
            AI-Style <span className="italic font-normal text-[#842D40]">Assistant</span>
          </span>
        </div>
        <button
          onClick={() => setDrawerOpen(!drawerOpen)}
          className="p-2 rounded-lg text-[#211D22] hover:bg-[#F3ECE1] transition-colors"
          aria-label="Toggle navigation menu"
        >
          {drawerOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
        </button>
      </header>

      {/* Slide-over Drawer for all pages */}
      {drawerOpen && (
        <div className="lg:hidden fixed inset-0 z-50 flex">
          <div
            className="fixed inset-0 bg-black/40 backdrop-blur-sm"
            onClick={() => setDrawerOpen(false)}
          />
          <div className="relative w-72 max-w-[80%] bg-[#FAF7F1] h-full shadow-2xl p-6 flex flex-col z-10 border-r border-[#E6E0D4]">
            <div className="flex items-center justify-between pb-4 border-b border-[#E6E0D4]">
              <span className="font-serif text-xl font-semibold text-[#211D22]">
                Menu
              </span>
              <button
                onClick={() => setDrawerOpen(false)}
                className="p-1 rounded-full text-[#766E79] hover:bg-[#F3ECE1]"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <nav className="flex-1 py-4 space-y-1.5 overflow-y-auto">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon
                return (
                  <NavLink
                    key={item.path}
                    to={item.path}
                    end={item.path === "/"}
                    onClick={() => setDrawerOpen(false)}
                    className={({ isActive }) =>
                      cn(
                        "flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all",
                        isActive
                          ? "bg-[#842D40] text-white shadow-sm"
                          : "text-[#766E79] hover:text-[#211D22] hover:bg-[#F3ECE1]"
                      )
                    }
                  >
                    <Icon className="w-4 h-4" />
                    <span>{item.name}</span>
                  </NavLink>
                )
              })}
            </nav>
          </div>
        </div>
      )}

      {/* Sticky Bottom Bar */}
      <nav className="lg:hidden fixed bottom-0 left-0 right-0 z-40 bg-white/95 backdrop-blur-md border-t border-[#E6E0D4] px-2 py-1.5 flex items-center justify-around shadow-[0_-4px_20px_rgba(0,0,0,0.03)]">
        {bottomBarItems.map((item) => {
          const Icon = item.icon
          return (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === "/"}
              className={({ isActive }) =>
                cn(
                  "flex flex-col items-center justify-center py-1 px-2 rounded-lg text-[11px] font-medium transition-colors",
                  isActive
                    ? "text-[#842D40] font-semibold"
                    : "text-[#766E79] hover:text-[#211D22]"
                )
              }
            >
              <Icon className="w-5 h-5 mb-0.5" />
              <span>{item.name}</span>
            </NavLink>
          )
        })}
      </nav>
    </>
  )
}
