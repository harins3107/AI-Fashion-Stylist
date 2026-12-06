import * as React from "react"
import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "../../lib/utils"

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg text-sm font-medium transition-all duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#842D40] disabled:pointer-events-none disabled:opacity-50 cursor-pointer active:scale-[0.98]",
  {
    variants: {
      variant: {
        default:
          "bg-[#842D40] text-white shadow-sm hover:bg-[#963449] hover:shadow-md",
        burgundy:
          "bg-[#842D40] text-white hover:bg-[#963449] shadow-sm",
        lavender:
          "bg-[#D9D0FA] text-[#211D22] hover:bg-[#c9bef7] font-semibold",
        outline:
          "border border-[#E6E0D4] bg-white text-[#211D22] hover:bg-[#FAF7F1] hover:border-[#842D40]",
        secondary:
          "bg-[#F3ECE1] text-[#211D22] hover:bg-[#EAE1D3]",
        ghost:
          "text-[#766E79] hover:text-[#211D22] hover:bg-[#FAF7F1]",
        link:
          "text-[#842D40] underline-offset-4 hover:underline p-0 h-auto font-medium",
      },
      size: {
        default: "h-10 px-4 py-2",
        sm: "h-8 rounded-md px-3 text-xs",
        lg: "h-12 rounded-xl px-6 text-base tracking-wide",
        icon: "h-10 w-10",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
)

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, ...props }, ref) => {
    return (
      <button
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      />
    )
  }
)
Button.displayName = "Button"

export { Button, buttonVariants }
