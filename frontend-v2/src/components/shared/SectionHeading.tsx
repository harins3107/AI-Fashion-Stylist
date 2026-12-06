import React from "react"
import { cn } from "../../lib/utils"

interface SectionHeadingProps {
  title: string
  subtitle?: string
  eyebrow?: string
  action?: React.ReactNode
  className?: string
  italicAccents?: boolean
}

export const SectionHeading: React.FC<SectionHeadingProps> = ({
  title,
  subtitle,
  eyebrow,
  action,
  className,
  italicAccents = false,
}) => {
  return (
    <div className={cn("flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-8", className)}>
      <div>
        {eyebrow && (
          <span className="inline-block text-xs uppercase tracking-widest font-semibold text-[#842D40] mb-1.5">
            {eyebrow}
          </span>
        )}
        <h1 className="font-serif text-3xl sm:text-4xl text-[#211D22] tracking-tight">
          {italicAccents ? (
            <span dangerouslySetInnerHTML={{ __html: title }} />
          ) : (
            title
          )}
        </h1>
        {subtitle && (
          <p className="text-sm sm:text-base text-[#766E79] mt-2 max-w-2xl leading-relaxed">
            {subtitle}
          </p>
        )}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  )
}
