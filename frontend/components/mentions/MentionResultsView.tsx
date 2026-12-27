"use client";

import { useCallback, useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Download, Square } from "lucide-react";
import { CountUp } from "@/components/motion/CountUp";
import { SlidingMarker } from "@/components/motion/SlidingMarker";
import { toast } from "@/hooks/use-toast";
import { getMentionExportUrl, getMentionResults, stopMentionSearch } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { MentionSearch, MentionSite } from "@/types/mentions";
import { SitePanel } from "./SitePanel";

const STOP_REASONS: Record<string, string> = {
  saturated: "New searches had almost stopped finding new sites.",
  search_limit: "It reached the limit for this depth, so a deeper search may find more.",
  queries_exhausted: "It ran every search it had planned.",
  engines_blocked: "The search engines stopped answering, so sites are probably missing.",
  stopped: "You stopped it early.",
};

type View = "all" | "confirmed" | "unopened" | "different";
type SortBy = "name" | "mentions";

const actionClass =
  "inline-flex items-center gap-2 rounded-md bg-surface px-3.5 py-2 text-sm font-semibold hover:bg-marker hover:text-marker-ink disabled:opacity-50";

function mentionCountOf(site: MentionSite): number {
  return site.pages.reduce((sum, page) => sum + page.mention_count, 0);
}

/** How much a site mentions the term, from 0 to 3, on the same scale as the home screen. */
function weightOf(site: MentionSite): number {
  const count = mentionCountOf(site);
  return count >= 40 ? 3 : count >= 12 ? 2 : count >= 4 ? 1 : 0;
}

function Progress({ search }: { search: MentionSearch }) {
  if (search.state === "failed") {
    return <p className="text-missing">{search.error ?? "The search failed."}</p>;
  }
  if (search.state === "completed") {
    return (
      <p className="text-ink-soft">
        {STOP_REASONS[search.stop_reason ?? ""] ?? ""} It checked {search.urls_checked.toLocaleString()} pages,{" "}
        {search.links_followed.toLocaleString()} of them by following links.
      </p>
    );
  }
  const total = search.sites_confirmed + search.sites_preview + search.sites_different;
  return (
    <p role="status">
      <span className="working mr-2 inline-block h-2.5 w-2.5 rounded-full bg-ink" aria-hidden="true" />
      {search.phase === "checking_meaning"
        ? `Reading a passage from each site to see if it means the same thing: ${search.sites_meaning_checked.toLocaleString()} of ${total.toLocaleString()} done.`
        : `Searching. ${search.urls_checked.toLocaleString()} pages checked so far, ${search.links_followed.toLocaleString()} by following links.`}
    </p>
  );
}

export function MentionResultsView({ searchId }: { searchId: string }) {
  const [filter, setFilter] = useState("");
  const needle = useDeferredValue(filter.trim().toLowerCase());
  const [view, setView] = useState<View>("all");
  const [sortBy, setSortBy] = useState<SortBy>("name");
  const [hideNonMatches, setHideNonMatches] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);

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
      toast({ variant: "destructive", title: "The search did not stop", description: e.message }),
  });

  const sites = useMemo(
    () =>
      (data?.sites ?? [])
        .filter((site) => {
          if (view === "different") return site.meaning === "different";
          if (site.meaning === "different") return false;
          if (view === "confirmed") return site.status === "confirmed";
          if (view === "unopened") return site.status === "preview";
          return true;
        })
        .sort((a, b) =>
          sortBy === "mentions"
            ? mentionCountOf(b) - mentionCountOf(a) || a.site.localeCompare(b.site)
            : a.site.localeCompare(b.site)
        ),
    [data, view, sortBy]
  );

  const matches = useMemo(() => {
    if (!needle) return null;
    return new Set(
      sites
        .filter(
          (site) =>
            site.site.includes(needle) ||
            site.pages.some((page) => `${page.title} ${page.excerpt}`.toLowerCase().includes(needle))
        )
        .map((site) => site.site)
    );
  }, [sites, needle]);

  const visibleSites = useMemo(() => {
    if (!matches || !hideNonMatches) return sites;
    return sites.filter((site) => matches.has(site.site));
  }, [sites, matches, hideNonMatches]);

  // Sites that were not there at the last update flash as they arrive. A finished search, or the first
  // look at a running one, has nothing new to point out.
  const known = useRef<Set<string> | null>(null);
  const [arrived, setArrived] = useState<Set<string>>(new Set());
  useEffect(() => {
    if (!data) return;
    const names = data.sites.map((site) => site.site);
    const before = known.current;
    setArrived(before ? new Set(names.filter((name) => !before.has(name))) : new Set());
    known.current = new Set(names);
  }, [data]);

  const closePanel = useCallback(() => setSelected(null), []);

  if (!data) {
    return error ? (
      <p className="text-missing">{error.message}</p>
    ) : (
      <p className="working text-ink-soft">Loading results</p>
    );
  }

  const { search } = data;
  const running = search.state === "running";
  const problems = Object.keys(search.engine_problems);
  const open = data.sites.find((site) => site.site === selected) ?? null;
  const total = search.sites_confirmed + search.sites_preview;
  const views: { id: View; label: string; count: number }[] = [
    { id: "all", label: "All sites", count: total },
    { id: "confirmed", label: "Opened and checked", count: search.sites_confirmed },
    { id: "unopened", label: "Not opened", count: search.sites_preview },
    { id: "different", label: "Means something else", count: search.sites_different },
  ];

  return (
    <div>
      <header className="flex flex-wrap items-end justify-between gap-x-10 gap-y-5">
        <div className="max-w-3xl">
          <h1 className="text-4xl font-extrabold leading-[1.04] tracking-tight [font-stretch:110%] sm:text-6xl">
            <CountUp value={total} /> sites mention{" "}
            <span className="marked pen break-words [--pen-delay:350ms]">{search.term}</span>
          </h1>
          <div className="mt-4 max-w-2xl space-y-1 leading-relaxed">
            <Progress search={search} />
            {search.about && <p className="text-ink-soft">Taken to mean: {search.about}</p>}
            {search.meaning_error && (
              <p className="text-partial">
                Some sites could not be checked for other meanings: {search.meaning_error}
              </p>
            )}
          </div>
        </div>
        <div className="flex gap-2">
          {running && (
            <button
              type="button"
              onClick={() => stop.mutate()}
              disabled={stop.isPending || stop.isSuccess}
              className={actionClass}
            >
              <Square className="h-4 w-4" />
              {stop.isSuccess ? "Stopping" : "Stop search"}
            </button>
          )}
          {data.sites.length > 0 && (
            <a href={getMentionExportUrl(searchId)} className={actionClass}>
              <Download className="h-4 w-4" />
              Download CSV
            </a>
          )}
        </div>
      </header>

      <div className="mt-8 flex flex-wrap items-center gap-x-6 gap-y-3 border-y border-line py-3">
        <div role="group" aria-label="Which sites to show">
          <SlidingMarker selected={view} markerClassName="bg-ink" className="flex flex-wrap gap-1">
          {views
            .filter((item) => item.id === "all" || item.count > 0)
            .map((item) => (
              <button
                key={item.id}
                type="button"
                aria-pressed={view === item.id}
                data-selected={view === item.id}
                onClick={() => {
                  setView(item.id);
                  setSelected(null);
                }}
                className={cn(
                  "relative rounded-md px-3 py-1.5 text-sm font-medium",
                  view === item.id ? "text-paper" : "text-ink-soft hover:text-ink"
                )}
              >
                {item.label} <span className="tabular-nums opacity-75">{item.count.toLocaleString()}</span>
              </button>
            ))}
          </SlidingMarker>
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-3 max-sm:ml-0 max-sm:w-full">
          <div role="group" aria-label="Sort sites" className="flex rounded-md bg-surface p-0.5 text-xs font-semibold">
            <button
              type="button"
              aria-pressed={sortBy === "name"}
              onClick={() => setSortBy("name")}
              className={cn("rounded px-2 py-1", sortBy === "name" ? "bg-ink text-paper" : "text-ink-soft hover:text-ink")}
            >
              A–Z
            </button>
            <button
              type="button"
              aria-pressed={sortBy === "mentions"}
              onClick={() => setSortBy("mentions")}
              className={cn("rounded px-2 py-1", sortBy === "mentions" ? "bg-ink text-paper" : "text-ink-soft hover:text-ink")}
            >
              Most mentions
            </button>
          </div>
          <label className="flex items-center gap-2 max-sm:w-full">
            <span className="sr-only">Highlight sites</span>
            <input
              type="search"
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
              placeholder="Highlight sites about…"
              className="h-10 w-full rounded-md bg-surface px-3 text-sm placeholder:text-ink-soft sm:w-56"
            />
            {matches && <output className="shrink-0 text-sm tabular-nums">{matches.size.toLocaleString()}</output>}
          </label>
          {matches && (
            <button
              type="button"
              aria-pressed={hideNonMatches}
              onClick={() => setHideNonMatches((v) => !v)}
              className={cn(
                "rounded-md px-2.5 py-1.5 text-xs font-semibold",
                hideNonMatches ? "bg-marker text-marker-ink" : "bg-surface text-ink-soft hover:text-ink"
              )}
            >
              {hideNonMatches ? "Showing matches only" : "Only matches"}
            </button>
          )}
        </div>
      </div>

      <div className={cn("mt-6 grid gap-8", open && "lg:grid-cols-[minmax(0,1fr)_400px]")}>
        <div className="min-w-0">
          {visibleSites.length > 0 ? (
            <ul className="-mx-1 flex flex-wrap items-baseline gap-y-0.5 text-[17px] leading-snug">
              {visibleSites.map((site) => (
                <li key={site.site} className="max-w-full">
                  <button
                    type="button"
                    onClick={() => setSelected(site.site)}
                    aria-pressed={selected === site.site}
                    className={cn(
                      `site-${weightOf(site)} max-w-full truncate rounded-sm px-1.5 py-0.5 text-left`,
                      arrived.has(site.site) && "just-found",
                      selected === site.site
                        ? "bg-ink text-paper"
                        : matches?.has(site.site)
                          ? "bg-marker text-marker-ink"
                          : cn(
                              "hover:bg-surface",
                              site.meaning === "different"
                                ? "text-missing"
                                : site.status === "preview" && "text-ink-soft",
                              matches && "opacity-40"
                            )
                    )}
                  >
                    {site.site}
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-ink-soft">{running ? "The first sites appear within a few seconds." : "No sites here."}</p>
          )}
          {sites.length > 0 && (
            <p className="mt-8 max-w-2xl text-sm text-ink-soft">
              Wider names mention it more. Lighter names could not be opened. Choose a site to read the
              passage.
              {problems.length > 0 && ` These sources had problems during the search: ${problems.join(", ")}.`}
            </p>
          )}
        </div>
        {open && <SitePanel site={open} terms={[search.term, ...search.aliases]} onClose={closePanel} />}
      </div>
    </div>
  );
}
