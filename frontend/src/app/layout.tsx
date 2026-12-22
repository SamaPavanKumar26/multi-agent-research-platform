import type { Metadata } from "next";
import { Inter } from "next/font/google";
import SmoothCursor from "@/components/SmoothCursor";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "Multi-Agent Research Platform",
  description: "Automated statistical analysis and literature review pipeline",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={inter.className}>
      <body>
        <SmoothCursor />
        {children}
      </body>
    </html>
  );
}
