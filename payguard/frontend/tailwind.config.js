/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#060A13",
          900: "#0A101E",
          850: "#0E1627",
          800: "#141F35",
          700: "#1E2D4A",
        },
        brand: {
          cyan: "#38BDF8",
          sky: "#0EA5E9",
          emerald: "#10B981",
          amber: "#F59E0B",
          orange: "#FB923C",
          rose: "#F43F5E",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
    },
  },
  plugins: [],
};
