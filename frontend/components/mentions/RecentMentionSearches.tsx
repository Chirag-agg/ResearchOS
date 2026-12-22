"use client";

import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { listMentionSearches } from "@/lib/api";

export function RecentMentionSearches() {
  const { data } = useQuery({ queryKey: ["mentions"], queryFn: listMentionSearches });
  if (!data?.length) return null;

  return (
    <section className="space-y-3">
      <h2 className="text-sm font-medium text-muted-foreground">Recent searches</h2>
      <ul className="divide-y divide-white/10 rounded-xl border border-white/10 bg-white/5">
        {data.map((search) => (
          <li key={search.id}>
            <Link
              href={`/mentions/${search.id}`}
              className="flex items-center justify-between gap-4 px-4 py-3 text-sm hover:bg-white/5"
            >
              <span className="min-w-0 truncate font-medium">{search.term}</span>
              <span className="shrink-0 text-muted-foreground">
                {search.state === "running"
                  ? "Running"
                  : `${(search.sites_confirmed + search.sites_preview).toLocaleString()} sites`}
              </span>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
