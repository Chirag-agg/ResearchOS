"use client";

import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { listMentionSearches, listResearchSessions } from "@/lib/api";
import { formatWhen } from "@/lib/format";
import type { ResearchSession } from "@/types/research";

const SESSION_OUTCOME: Record<ResearchSession["status"], string> = {
  pending: "Not started",
  running: "Researching now",
  completed: "Report",
  failed: "Did not finish",
};

interface Item {
  id: string;
  href: string;
  title: string;
  created: string;
  outcome: string;
  running: boolean;
}

/** Reports and mention searches together, newest first. */
export function RecentWork() {
  const sessions = useQuery({
    queryKey: ["sessions"],
    queryFn: listResearchSessions,
    refetchInterval: (q) => (q.state.data?.some((s) => s.status === "running") ? 10000 : false),
  });
  const mentions = useQuery({
    queryKey: ["mentions"],
    queryFn: listMentionSearches,
    refetchInterval: (q) => (q.state.data?.some((m) => m.state === "running") ? 10000 : false),
  });

  if (sessions.isError && mentions.isError) {
    return (
      <p className="rounded-lg bg-missing-wash px-4 py-3 text-missing">
        ResearchOS can&apos;t reach its backend. Start the API server, then reload this page.
      </p>
    );
  }

  const items: Item[] = [
    ...(sessions.data ?? []).map((session) => ({
      id: session.id,
      href: `/research/${session.id}`,
      title: session.question,
      created: session.created_at,
      outcome: SESSION_OUTCOME[session.status],
      running: session.status === "running",
    })),
    ...(mentions.data ?? []).map((search) => ({
      id: search.id,
      href: `/mentions/${search.id}`,
      title: search.term,
      created: search.created_at,
      outcome:
        search.state === "running"
          ? "Searching now"
          : `${(search.sites_confirmed + search.sites_preview).toLocaleString()} sites`,
      running: search.state === "running",
    })),
  ]
    .sort((a, b) => b.created.localeCompare(a.created))
    .slice(0, 12);

  if (!items.length) return null;

  return (
    <section aria-labelledby="recent-heading">
      <h2 id="recent-heading" className="text-xl font-bold tracking-tight">
        Your research
      </h2>
      <ul className="mt-4 border-t border-line">
        {items.map((item) => (
          <li key={item.id} className="border-b border-line">
            <Link
              href={item.href}
              className="group grid gap-x-6 gap-y-0.5 py-3.5 sm:grid-cols-[minmax(0,1fr)_9.5rem_7rem] sm:items-baseline"
            >
              <span className="line-clamp-2 text-lg font-medium leading-snug">
                <span className="group-hover:marked">{item.title}</span>
              </span>
              <span className="inline-flex items-center gap-2 text-sm text-ink-soft">
                {item.running && (
                  <span className="working h-2 w-2 shrink-0 rounded-full bg-confirmed" aria-hidden="true" />
                )}
                {item.outcome}
              </span>
              <time className="text-sm text-ink-soft max-sm:hidden sm:text-right" dateTime={item.created}>
                {formatWhen(item.created)}
              </time>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
