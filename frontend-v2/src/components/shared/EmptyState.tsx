import React from "react"
import type { LucideIcon } from "lucide-react"
import { Button } from "../ui/button"

interface EmptyStateProps {
  icon: LucideIcon
  title: string
  description: string
  actionLabel?: string
  onAction?: () => void
  secondaryActionLabel?: string
  onSecondaryAction?: () => void
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  icon: Icon,
  title,
  description,
  actionLabel,
  onAction,
  secondaryActionLabel,
  onSecondaryAction,
}) => {
  return (
    <div className="flex flex-col items-center justify-center text-center p-8 sm:p-12 rounded-2xl border border-dashed border-[#E6E0D4] bg-[#FDFBF7]">
      <div className="w-14 h-14 rounded-full bg-[#ECE7FD] flex items-center justify-center text-[#6C5AA7] mb-4">
        <Icon className="w-7 h-7" />
      </div>
      <h3 className="font-serif text-xl font-medium text-[#211D22] mb-2">{title}</h3>
      <p className="text-sm text-[#766E79] max-w-md leading-relaxed mb-6">{description}</p>
      <div className="flex flex-wrap items-center justify-center gap-3">
        {actionLabel && onAction && (
          <Button onClick={onAction} variant="burgundy">
            {actionLabel}
          </Button>
        )}
        {secondaryActionLabel && onSecondaryAction && (
          <Button onClick={onSecondaryAction} variant="outline">
            {secondaryActionLabel}
          </Button>
        )}
      </div>
    </div>
  )
}
