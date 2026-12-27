/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "Geist",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          "Segoe UI",
          "sans-serif",
        ],
        mono: [
          "Geist Mono",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Monaco",
          "monospace",
        ],
      },
      colors: {
        canvas: "rgb(var(--cs-canvas) / <alpha-value>)",
        surface: "rgb(var(--cs-surface) / <alpha-value>)",
        elevated: "rgb(var(--cs-elevated) / <alpha-value>)",
        sunken: "rgb(var(--cs-sunken) / <alpha-value>)",
        line: {
          DEFAULT: "rgb(var(--cs-line) / <alpha-value>)",
          strong: "rgb(var(--cs-line-strong) / <alpha-value>)",
        },
        strong: "rgb(var(--cs-text-strong) / <alpha-value>)",
        body: "rgb(var(--cs-text) / <alpha-value>)",
        muted: "rgb(var(--cs-text-muted) / <alpha-value>)",
        faint: "rgb(var(--cs-text-faint) / <alpha-value>)",
        accent: {
          DEFAULT: "rgb(var(--cs-accent) / <alpha-value>)",
          hover: "rgb(var(--cs-accent-hover) / <alpha-value>)",
          soft: "rgb(var(--cs-accent-soft) / <alpha-value>)",
          ink: "rgb(var(--cs-accent-ink) / <alpha-value>)",
        },
        success: "rgb(var(--cs-success) / <alpha-value>)",
        warning: "rgb(var(--cs-warning) / <alpha-value>)",
        danger: "rgb(var(--cs-danger) / <alpha-value>)",
        info: "rgb(var(--cs-info) / <alpha-value>)",
      },
      borderRadius: {
        card: "10px",
      },
      boxShadow: {
        overlay: "var(--cs-shadow-overlay)",
      },
    },
  },
  plugins: [],
};
