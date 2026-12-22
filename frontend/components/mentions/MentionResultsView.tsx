"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import { useMutation, useQuery } from "@tanstack/react-query";
import { AlertTriangle, ArrowLeft, CheckCircle2, Download, Loader2, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { toast } from "@/hooks/use-toast";
import { getMentionExportUrl, getMentionResults, stopMentionSearch } from "@/lib/api";
import type { MentionSearch, MentionSite } from "@/types/mentions";

const PAGE_SIZE = 50;

const STOP_REASONS: Record<string, string> = {
  saturated: "New searches had almost stopped finding new sites.",
  search_limit: "It reached the search limit for this depth. A deeper search may find more.",
  queries_exhausted: "It ran every search it had planned.",
  engines_blocked:
    "The search engines stopped returning results, so sites are probably missing. Try again later.",
  stopped: "You stopped it early.",
};

function Stat({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/5 p-4">
      <p className="text-2xl font-semibold tabular-nums">{value.toLocaleString()}</p>
      <p className="text-xs text-muted-foreground">{label}</p>
    </div>
  );
}

function StatusLine({ search }: { search: MentionSearch }) {
  if (search.state === "running") {
    return (
      <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
        <Loader2 className="h-4 w-4 animate-spin" />
        Searching. {search.searches_run.toLocaleString()} result pages read,{" "}
        {search.urls_checked.toLocaleString()} of {search.urls_found.toLocaleString()} links checked.
      </p>
    );
  }
  if (search.state === "failed") {
    return (
      <p className="flex items-start gap-2 text-sm text-red-300" role="status">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
        {search.error ?? "The search failed."}
      </p>
    );
  }
  return (
    <p className="text-sm text-muted-foreground" role="status">
      Finished. {STOP_REASONS[search.stop_reason ?? ""] ?? ""}
    </p>
  );
}

function SiteRow({ site }: { site: MentionSite }) {
  const [showAll, setShowAll] = useState(false);
  const pages = showAll ? site.pages : site.pages.slice(0, 1);

  return (
    <li className="space-y-3 p-4">
      <div className="flex items-center justify-between gap-4">
        <h3 className="min-w-0 break-all font-medium">{site.site}</h3>
        {site.status === "confirmed" ? (
          <span className="flex shrink-0 items-center gap-1 text-xs text-emerald-300">
            <CheckCircle2 className="h-3.5 w-3.5" />
            Confirmed
          </span>
        ) : (
          <span className="shrink-0 text-xs text-amber-300">In search preview only</span>
        )}
      </div>
      {pages.map((page) => (
        <div key={page.url} className="space-y-1 text-sm">
          <a
            href={page.url}
            target="_blank"
            rel="noopener noreferrer"
            className="break-words text-violet-300 underline-offset-4 hover:underline"
          >
            {page.title || page.url}
          </a>
          {page.excerpt && <p className="break-words text-muted-foreground">{page.excerpt}</p>}
        </div>
      ))}
      {site.pages.length > 1 && (
        <button
          type="button"
          onClick={() => setShowAll((value) => !value)}
          className="text-xs text-muted-foreground underline underline-offset-4 hover:text-foreground"
        >
          {showAll ? "Show less" : `Show ${site.pages.length - 1} more from this site`}
        </button>
      )}
    </li>
  );
}

export function MentionResultsView({ searchId }: { searchId: string }) {
  const [filter, setFilter] = useState("");
  const [confirmedOnly, setConfirmedOnly] = useState(false);
  const [visible, setVisible] = useState(PAGE_SIZE);

  const { data, error, refetch } = useQuery({
    queryKey: ["mentions", searchId],
    queryFn: () => getMentionResults(searchId),
    refetchInterval: (query) =>
      query.state.data && query.state.data.search.state !== "running" ? false : 3000,
  });

  const stop = useMutation({
    mutationFn: () => stopMentionSearch(searchId),
    onSuccess: () => refetch(),
    onError: (e) =>
      toast({ variant: "destructive", title: "Could not stop the search", description: e.message }),
  });

  const sites = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    return (data?.sites ?? []).filter(
      (site) =>
        (!confirmedOnly || site.status === "confirmed") &&
        (!needle ||
          site.site.includes(needle) ||
          site.pages.some((page) => `${page.title} ${page.excerpt}`.toLowerCase().includes(needle)))
    );
  }, [data, filter, confirmedOnly]);

  if (!data) {
    return error ? (
      <p className="text-red-300">{error.message}</p>
    ) : (
      <p className="flex items-center gap-2 text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin" />
        Loading
      </p>
    );
  }

  const { search } = data;
  const running = search.state === "running";
  const problems = Object.keys(search.engine_problems);

  return (
    <div className="space-y-6">
      <header className="space-y-3">
        <Link
          href="/mentions"
          className="inline-flex items-center gap-2 text-sm text-muted-foreground hover:text-foreground"
        >
          <ArrowLeft className="h-4 w-4" />
          New search
        </Link>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <h1 className="min-w-0 break-words text-3xl font-semibold tracking-tight">{search.term}</h1>
          <div className="flex gap-2">
            {running && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => stop.mutate()}
                disabled={stop.isPending || stop.isSuccess}
              >
                <Square />
                {stop.isSuccess ? "Stopping" : "Stop"}
              </Button>
            )}
            {data.sites.length > 0 && (
              <Button variant="outline" size="sm" asChild>
                <a href={getMentionExportUrl(searchId)}>
                  <Download />
                  Download CSV
                </a>
              </Button>
            )}
          </div>
        </div>
        {search.aliases.length > 0 && (
          <p className="text-sm text-muted-foreground">Also: {search.aliases.join(", ")}</p>
        )}
        <StatusLine search={search} />
        {problems.length > 0 && (
          <p className="text-xs text-muted-foreground">
            Search engines that had problems: {problems.join(", ")}
          </p>
        )}
      </header>

      <div className="grid gap-3 sm:grid-cols-3">
        <Stat label="sites confirmed by opening a page" value={search.sites_confirmed} />
        <Stat label="more sites seen only in search previews" value={search.sites_preview} />
        <Stat label="links checked" value={search.urls_checked} />
      </div>

      <div className="flex flex-wrap items-center gap-4">
        <input
          aria-label="Filter sites"
          value={filter}
          onChange={(event) => {
            setFilter(event.target.value);
            setVisible(PAGE_SIZE);
          }}
          placeholder="Filter sites"
          className="glass-input h-10 min-w-0 flex-1 px-4 text-sm outline-none placeholder:text-muted-foreground focus-visible:ring-2 focus-visible:ring-ring"
        />
        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            checked={confirmedOnly}
            onChange={(event) => setConfirmedOnly(event.target.checked)}
            className="h-4 w-4 accent-violet-500"
          />
          Confirmed only
        </label>
      </div>

      {sites.length > 0 ? (
        <ul className="divide-y divide-white/10 rounded-xl border border-white/10 bg-white/5">
          {sites.slice(0, visible).map((site) => (
            <SiteRow key={site.site} site={site} />
          ))}
        </ul>
      ) : (
        <p className="text-sm text-muted-foreground">
          {data.sites.length > 0
            ? "No sites match this filter."
            : running
              ? "No sites yet."
              : "No sites found."}
        </p>
      )}

      {sites.length > visible && (
        <Button variant="outline" onClick={() => setVisible((count) => count + PAGE_SIZE)}>
          Show more ({(sites.length - visible).toLocaleString()} left)
        </Button>
      )}
    </div>
  );
}
