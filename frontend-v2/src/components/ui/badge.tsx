import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "../../lib/utils"

const badgeVariants = cva(
  "inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors",
  {
    variants: {
      variant: {
        default:
          "border-transparent bg-[#842D40] text-white",
        secondary:
          "border-transparent bg-[#F3ECE1] text-[#211D22]",
        lavender:
          "border-[#C5BAF3] bg-[#ECE7FD] text-[#4F3C88] font-semibold",
        rose:
          "border-[#E9B9C1] bg-[#FDF0F3] text-[#842D40]",
        sage:
          "border-[#C8D9C1] bg-[#EDF4EB] text-[#2D5A27]",
        outline:
          "border-[#E6E0D4] text-[#766E79] bg-white",
        ready:
          "border-[#A8DBB2] bg-[#EAF8ED] text-[#1E6B2C] font-semibold",
        warning:
          "border-[#F6D389] bg-[#FFF8E7] text-[#8C5D08]",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
)

export interface BadgeProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
  return <div className={cn(badgeVariants({ variant }), className)} {...props} />
}

export { Badge, badgeVariants }
