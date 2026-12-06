import React from "react"
import { Outlet } from "react-router-dom"
import { Sidebar } from "./Sidebar"
import { MobileNav } from "./MobileNav"

export const AppShell: React.FC = () => {
  return (
    <div className="min-h-screen bg-[#FAF7F1] flex flex-col lg:flex-row text-[#211D22]">
      {/* Desktop Left Sidebar */}
      <Sidebar />

      {/* Mobile Navigation */}
      <MobileNav />

      {/* Main Content Area */}
      <main className="flex-1 min-w-0 px-4 py-6 sm:px-8 sm:py-8 lg:px-12 lg:py-10 pb-24 lg:pb-12 max-w-7xl mx-auto w-full">
        <Outlet />
      </main>
    </div>
  )
}
