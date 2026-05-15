import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CBL — Concept Bottleneck Layer",
  description: "Interpretable AI with Concept Bottleneck Layers on Qwen3-0.6B",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">
        {children}
      </body>
    </html>
  );
}
