/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        mono:  ["'JetBrains Mono'", "monospace"],
        sans:  ["'DM Sans'", "sans-serif"],
      },
      colors: {
        bg:     "#060910",
        surface:"#0c1018",
        border: "#1a2130",
        muted:  "#3d4f63",
        dim:    "#8496aa",
        text:   "#d4dde8",
        bright: "#eaf0f8",
        blue:   "#4d9ef7",
        cyan:   "#38bdf8",
        red:    "#f56565",
        amber:  "#f59e0b",
        green:  "#34d399",
        purple: "#a78bfa",
      },
      boxShadow: {
        glow: "0 0 20px rgba(77,158,247,0.15)",
        card: "0 1px 3px rgba(0,0,0,0.4)",
      },
    },
  },
  plugins: [],
};
