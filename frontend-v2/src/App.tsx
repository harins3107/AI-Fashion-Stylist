import React from "react"
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom"
import { AuthProvider } from "./context/AuthContext"
import { AppShell } from "./components/layout/AppShell"
import { DashboardPage } from "./pages/DashboardPage"
import { MyStylePage } from "./pages/MyStylePage"
import { AnalysisPage } from "./pages/AnalysisPage"
import { SkinTonePage } from "./pages/SkinTonePage"
import { WardrobePage } from "./pages/WardrobePage"
import { StylistPage } from "./pages/StylistPage"
import { OutfitStudioPage } from "./pages/OutfitStudioPage"
import { TryOnPage } from "./pages/TryOnPage"
import { ShoppingPage } from "./pages/ShoppingPage"
import { MatchOutfitPage } from "./pages/MatchOutfitPage"
import { SettingsPage } from "./pages/SettingsPage"
import { LoginPage } from "./pages/LoginPage"
import { SignUpPage } from "./pages/SignUpPage"

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          {/* Dedicated Standalone Authentication Screens */}
          <Route path="/login" element={<LoginPage />} />
          <Route path="/signup" element={<SignUpPage />} />

          {/* Inner Atelier Application Shell */}
          <Route path="/" element={<AppShell />}>
            <Route index element={<DashboardPage />} />
            <Route path="my-style" element={<MyStylePage />} />
            <Route path="analysis" element={<AnalysisPage />} />
            <Route path="skin-tone" element={<SkinTonePage />} />
            <Route path="wardrobe" element={<WardrobePage />} />
            <Route path="stylist" element={<StylistPage />} />
            <Route path="outfits" element={<OutfitStudioPage />} />
            <Route path="try-on" element={<TryOnPage />} />
            <Route path="shopping" element={<ShoppingPage />} />
            <Route path="match-outfit" element={<MatchOutfitPage />} />
            <Route path="settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  )
}

export default App

