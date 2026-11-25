import "./globals.css";
// Bundled locally (no CDN), so the build needs no network and the offline app has its font.
import "@fontsource/plus-jakarta-sans/400.css";
import "@fontsource/plus-jakarta-sans/500.css";
import "@fontsource/plus-jakarta-sans/600.css";
import "@fontsource/plus-jakarta-sans/700.css";
import "@fontsource/plus-jakarta-sans/800.css";

export const metadata = {
  title: "ScalpCheck — How far along is your hair loss?",
  description:
    "A private AI self-check for male-pattern hair loss. Scan your scalp and get your Norwood stage, a confidence range, and what to do next. Not a medical diagnosis.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
