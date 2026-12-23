import Link from "next/link";
import { Plus } from "lucide-react";
import { cn } from "@/lib/utils";

export function Wordmark({ className }: { className?: string }) {
  return (
    <Link
      href="/"
      className={cn("text-lg font-extrabold tracking-tight [font-stretch:115%]", className)}
    >
      ResearchOS
    </Link>
  );
}

/** Header for every screen except home, where the search box is the way in. */
export function SiteHeader() {
  return (
    <header className="flex items-center justify-between border-b border-line px-4 py-3 sm:px-8">
      <Wordmark />
      <Link
        href="/"
        className="inline-flex items-center gap-1.5 rounded-md bg-surface px-3 py-2 text-sm font-medium hover:bg-marker hover:text-marker-ink"
      >
        <Plus className="h-4 w-4" />
        New search
      </Link>
    </header>
  );
}
