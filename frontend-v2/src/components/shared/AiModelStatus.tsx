import React, { useState, useEffect } from "react"
import { AlertCircle, CheckCircle2, RefreshCw, Eye, Cpu } from "lucide-react"
import { Badge } from "../ui/badge"
import { fetchAiStatus, type AiStatusResponse } from "../../services/api"

interface AiModelStatusProps {
  className?: string
  compact?: boolean
  onStatusChange?: (status: AiStatusResponse) => void
}

export const AiModelStatus: React.FC<AiModelStatusProps> = ({
  className = "",
  compact = false,
  onStatusChange,
}) => {
  const [status, setStatus] = useState<AiStatusResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(true)

  const checkStatus = async () => {
    setLoading(true)
    try {
      const res = await fetchAiStatus()
      setStatus(res)
      if (onStatusChange) {
        onStatusChange(res)
      }
    } catch {
      // handled inside fetchAiStatus
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    checkStatus()
    // Poll gently every 45s without wasting resources
    const timer = setInterval(checkStatus, 45000)
    return () => clearInterval(timer)
  }, [])

  if (loading && !status) {
    return (
      <div className={`flex items-center gap-2 text-xs text-stone-400 ${className}`}>
        <RefreshCw className="w-3.5 h-3.5 animate-spin" />
        <span>Detecting local AI model...</span>
      </div>
    )
  }

  if (!status || !status.reachable) {
    if (compact) {
      return (
        <Badge variant="outline" className={`border-rose-800/40 bg-rose-950/20 text-rose-400 flex items-center gap-1.5 ${className}`}>
          <AlertCircle className="w-3 h-3 text-rose-400" />
          <span>Ollama Offline</span>
        </Badge>
      )
    }

    return (
      <div className={`flex items-center justify-between p-3 rounded-lg border border-rose-900/40 bg-rose-950/20 text-rose-300 text-xs ${className}`}>
        <div className="flex items-center gap-2.5">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <div>
            <div className="font-medium text-rose-200">Local Ollama Service Offline</div>
            <div className="text-rose-400/80 mt-0.5">
              Start Ollama on your machine or run <code className="bg-rose-950/60 px-1 py-0.5 rounded font-mono">ollama serve</code> in terminal.
            </div>
          </div>
        </div>
        <button
          onClick={checkStatus}
          disabled={loading}
          className="text-stone-400 hover:text-stone-200 p-1 rounded hover:bg-stone-800 transition"
          title="Retry connection"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
        </button>
      </div>
    )
  }

  if (!status.chat_model_available) {
    return (
      <div className={`flex items-center justify-between p-3 rounded-lg border border-amber-900/40 bg-amber-950/20 text-amber-300 text-xs ${className}`}>
        <div className="flex items-center gap-2.5">
          <AlertCircle className="w-4 h-4 text-amber-400 shrink-0" />
          <div>
            <div className="font-medium text-amber-200">Model Missing: {status.chat_model}</div>
            <div className="text-amber-400/80 mt-0.5">
              Run <code className="bg-amber-950/60 px-1 py-0.5 rounded font-mono">ollama pull {status.chat_model}</code> to complete setup.
            </div>
          </div>
        </div>
        <button
          onClick={checkStatus}
          disabled={loading}
          className="text-stone-400 hover:text-stone-200 p-1 rounded hover:bg-stone-800 transition"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
        </button>
      </div>
    )
  }

  if (compact) {
    return (
      <Badge
        variant="outline"
        className={`border-emerald-800/40 bg-emerald-950/20 text-emerald-400 flex items-center gap-1.5 ${className}`}
      >
        <CheckCircle2 className="w-3 h-3 text-emerald-400" />
        <span>{status.chat_model}</span>
        {status.vision_supported && (
          <span className="flex items-center gap-0.5 text-[10px] text-emerald-300/80 ml-1">
            <Eye className="w-2.5 h-2.5" /> Vision
          </span>
        )}
      </Badge>
    )
  }

  return (
    <div className={`flex items-center justify-between px-3.5 py-2.5 rounded-lg border border-emerald-900/30 bg-emerald-950/10 text-xs ${className}`}>
      <div className="flex items-center gap-2.5">
        <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
        <div className="flex items-center gap-2 text-stone-300">
          <span className="font-medium text-stone-200 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-emerald-400" />
            Local Model:
          </span>
          <span className="font-mono text-emerald-400 font-semibold">{status.chat_model}</span>
          <span className="text-stone-500">•</span>
          <span className="flex items-center gap-1 text-stone-400">
            <Eye className={`w-3 h-3 ${status.vision_supported ? "text-emerald-400" : "text-stone-500"}`} />
            {status.vision_supported ? "Multimodal Vision Active" : "Text Only"}
          </span>
        </div>
      </div>
      <button
        onClick={checkStatus}
        disabled={loading}
        className="text-stone-500 hover:text-stone-300 p-1 rounded hover:bg-stone-800/50 transition"
        title="Check status again"
      >
        <RefreshCw className={`w-3 h-3 ${loading ? "animate-spin" : ""}`} />
      </button>
    </div>
  )
}
