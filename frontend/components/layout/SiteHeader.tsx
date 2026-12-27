"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { RECORDED, listMentionSearches, listResearchSessions } from "@/lib/api";
import { cn } from "@/lib/utils";
import { ThemeToggle } from "./ThemeToggle";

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

/** Shows a compact jump-back link when a research run or mention search is running on another page. */
function ActiveRunBadge() {
  const path = usePathname();
  const sessions = useQuery({
    queryKey: ["sessions"],
    queryFn: listResearchSessions,
    refetchInterval: RECORDED ? false : 15000,
  });
  const mentions = useQuery({
    queryKey: ["mentions"],
    queryFn: listMentionSearches,
    refetchInterval: RECORDED ? false : 15000,
  });

  const runningSession = (sessions.data ?? []).find((s) => s.status === "running");
  const runningMention = (mentions.data ?? []).find((m) => m.state === "running");
  const active = runningSession
    ? { href: `/research/${runningSession.id}`, label: "Research running" }
    : runningMention
      ? { href: `/mentions/${runningMention.id}`, label: "Mention search running" }
      : null;

  if (!active || path.startsWith(active.href)) return null;

  return (
    <Link
      href={active.href}
      className="inline-flex items-center gap-2 rounded-md bg-surface px-2.5 py-1.5 text-xs font-semibold text-ink hover:bg-marker hover:text-marker-ink max-sm:hidden print:hidden"
    >
      <span className="working h-2 w-2 rounded-full bg-confirmed" aria-hidden="true" />
      {active.label}
    </Link>
  );
}

/** Header for every screen except home, where the search box is the way in. */
export function SiteHeader() {
  return (
    <header className="flex items-center justify-between gap-3 border-b border-line px-4 py-3 sm:px-8 print:hidden">
      <div className="flex items-center gap-4">
        <Wordmark />
        <ActiveRunBadge />
      </div>
      <div className="flex items-center gap-2">
        <ThemeToggle />
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 rounded-md bg-surface px-3 py-2 text-sm font-medium hover:bg-marker hover:text-marker-ink"
        >
          <Plus className="h-4 w-4" />
          New search
        </Link>
      </div>
    </header>
  );
}
