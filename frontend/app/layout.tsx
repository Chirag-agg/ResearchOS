import type { Metadata, Viewport } from "next";
import { Archivo, Literata } from "next/font/google";
import { Providers } from "@/components/providers";
import { Toaster } from "@/components/ui/toaster";
import "./globals.css";

// Variable width as well as weight: site names stretch with how often they mention a term
const archivo = Archivo({
  variable: "--font-archivo",
  subsets: ["latin", "latin-ext"],
  axes: ["wdth"],
});

const literata = Literata({
  variable: "--font-literata",
  subsets: ["latin", "latin-ext"],
});

export const metadata: Metadata = {
  title: "ResearchOS",
  description:
    "Ask a question and get a report with every fact traced to its source, or find the websites that mention something.",
};

export const viewport: Viewport = {
  themeColor: "#15143a",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script
          dangerouslySetInnerHTML={{
            __html: `try{if(localStorage.getItem("researchos-theme")==="paper")document.documentElement.dataset.theme="paper";}catch(e){}`,
          }}
        />
      </head>
      <body className={`${archivo.variable} ${literata.variable} min-h-screen font-sans`}>
        <Providers>
          {children}
          <Toaster />
        </Providers>
      </body>
    </html>
  );
}
