"use client";

import { useDeferredValue, useEffect, useMemo, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { ExternalLink, Search, X } from "lucide-react";
import { getSourceGraph } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { GraphSource, GraphTopic, SourceGraph } from "@/types/source-graph";
import { GraphCanvas } from "./GraphCanvas";

type GraphFilter = "all" | "cited" | "agreements";

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`;

/** Marks the topic where a sentence mentions it, whatever its ending or hyphens. */
function WithTopic({ text, topic }: { text: string; topic: string }) {
  const words = topic.split(/[\s-]+/).map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/(?:ies|y|s)$/i, "") + "[\\p{L}]{0,3}");
  const parts = text.split(new RegExp(`(?<![\\p{L}])(${words.join("[\\s-]+")})(?![\\p{L}])`, "giu"));
  return (
    <>
      {parts.map((part, i) => (i % 2 ? <mark key={i} className="rounded-[2px] bg-marker text-marker-ink">{part}</mark> : part))}
    </>
  );
}

function PanelTitle({ children, onClose }: { children: ReactNode; onClose: () => void }) {
  return (
    <div className="flex items-start justify-between gap-3">
      <h2 className="min-w-0 break-words text-xl font-bold leading-tight tracking-tight">{children}</h2>
      <button type="button" onClick={onClose} aria-label="Close" className="-mr-2 -mt-1 grid h-9 w-9 shrink-0 place-items-center rounded-md hover:bg-paper">
        <X className="h-4 w-4" />
      </button>
    </div>
  );
}

interface PanelProps {
  graph: SourceGraph;
  sourceOf: (id: string) => GraphSource | undefined;
  onSelect: (id: string | null) => void;
}

function SiteButton({ source, onSelect }: { source?: GraphSource; onSelect: (id: string) => void }) {
  if (!source) return null;
  return (
    <button type="button" onClick={() => onSelect(source.id)} title={source.title} className="break-all text-left font-semibold underline decoration-line decoration-2 underline-offset-4 hover:decoration-ink">
      {source.site}
    </button>
  );
}

function Overview({ graph, sourceOf, onSelect }: PanelProps) {
  const joined = new Set([
    ...graph.topic_lines.map((l) => l.source),
    ...graph.links.flatMap((l) => [l.source, l.target]),
    ...(graph.agreements ?? []).flatMap((a) => [a.source, a.target]),
  ]);
  const alone = graph.sources.filter((s) => !joined.has(s.id));
  return (
    <>
      <h2 className="text-xl font-bold leading-tight tracking-tight">
        {plural(graph.sources.length, "source")}, {plural(graph.topics.length, "shared topic")}
      </h2>
      <p className="mt-2 text-sm text-ink-soft">Select a name to see the sentences behind its lines.</p>
      <ul className="mt-5 grid gap-2.5 text-sm">
        <li className="flex items-center gap-3"><span className="h-px w-8 shrink-0 bg-ink-soft" />The page mentions the topic</li>
        <li className="flex items-center gap-3"><span className="h-[3px] w-8 shrink-0 bg-confirmed" />Two sites state much the same fact</li>
        {graph.links.length > 0 && (
          <li className="flex items-center gap-3"><span className="w-8 shrink-0 border-t-2 border-dashed border-ink" />One page links to the other</li>
        )}
        <li className="flex items-center gap-3"><span className="w-8 shrink-0 text-center font-semibold">Aa</span>Stronger names are cited in the report</li>
      </ul>
      {alone.length > 0 && (
        <p className="mt-5 text-sm text-ink-soft">
          {plural(alone.length, "source shares", "sources share")} nothing with the others.
        </p>
      )}
      <h3 className="mt-7 font-bold">Where sources agree</h3>
      {graph.agreements === null ? (
        <p className="working mt-2 text-sm text-ink-soft">Comparing their facts…</p>
      ) : graph.agreements.length === 0 ? (
        <p className="mt-2 text-sm text-ink-soft">No two sites state the same fact.</p>
      ) : (
        <ol className="mt-3 grid gap-5">
          {graph.agreements.map((a) => (
            <li key={`${a.source}|${a.target}`} className="border-l-[3px] border-confirmed pl-3 text-[15px]">
              {[{ id: a.source, fact: a.facts[0].source_fact }, { id: a.target, fact: a.facts[0].target_fact }].map(({ id, fact }, i) => (
                <div key={id} className={i ? "mt-2.5" : undefined}>
                  <span className="text-sm"><SiteButton source={sourceOf(id)} onSelect={onSelect} /></span>
                  <p className="mt-0.5 font-reading leading-snug">{fact}</p>
                </div>
              ))}
            </li>
          ))}
        </ol>
      )}
    </>
  );
}

function TopicDetails({ topic, graph, sourceOf, onSelect }: PanelProps & { topic: GraphTopic }) {
  const lines = graph.topic_lines.filter((l) => l.topic === topic.id).sort((a, b) => b.count - a.count);
  return (
    <>
      <PanelTitle onClose={() => onSelect(null)}>{topic.name}</PanelTitle>
      <p className="mt-2 text-sm text-ink-soft">Joins {plural(lines.length, "source")}.</p>
      <ol className="mt-5 grid gap-5">
        {lines.map((line) => (
          <li key={line.source}>
            <span className="text-sm"><SiteButton source={sourceOf(line.source)} onSelect={onSelect} /></span>
            <p className="mt-1 break-words font-reading text-[15px] leading-relaxed"><WithTopic text={line.sentence} topic={topic.name} /></p>
          </li>
        ))}
      </ol>
    </>
  );
}

function SourceDetails({ source, graph, sourceOf, onSelect }: PanelProps & { source: GraphSource }) {
  const topics = graph.topic_lines.filter((l) => l.source === source.id).map((l) => graph.topics.find((t) => t.id === l.topic));
  const agrees = (graph.agreements ?? []).filter((a) => a.source === source.id || a.target === source.id);
  const linked = graph.links.filter((l) => l.source === source.id || l.target === source.id);
  return (
    <>
      <PanelTitle onClose={() => onSelect(null)}>{source.site}</PanelTitle>
      <a href={source.url} target="_blank" rel="noopener noreferrer" className="mt-2 inline-block break-words font-semibold underline decoration-line decoration-2 underline-offset-4 hover:decoration-ink">
        {source.title || source.url} <ExternalLink className="inline h-3.5 w-3.5" aria-hidden="true" />
      </a>
      <p className="mt-2 text-sm text-ink-soft">{source.citation ? `Cited in the report as number ${source.citation}.` : "Read, but not cited in the report."}</p>
      {topics.length > 0 && (
        <ul className="mt-5 flex flex-wrap gap-2">
          {topics.map((topic) => topic && (
            <li key={topic.id}>
              <button type="button" onClick={() => onSelect(topic.id)} className="rounded bg-marker px-2 py-0.5 text-sm font-semibold text-marker-ink hover:bg-ink hover:text-paper">{topic.name}</button>
            </li>
          ))}
        </ul>
      )}
      {agrees.length > 0 && (
        <>
          <h3 className="mt-7 font-bold">Much the same on other sites</h3>
          <ol className="mt-3 grid gap-4">
            {agrees.map((a) => {
              const mine = a.source === source.id;
              return (
                <li key={`${a.source}|${a.target}`} className="border-l-[3px] border-confirmed pl-3">
                  <span className="text-sm"><SiteButton source={sourceOf(mine ? a.target : a.source)} onSelect={onSelect} /></span>
                  {a.facts.map((f, i) => (
                    <p key={i} className="mt-1 font-reading text-[15px] leading-snug">{mine ? f.target_fact : f.source_fact}</p>
                  ))}
                </li>
              );
            })}
          </ol>
        </>
      )}
      {linked.length > 0 && (
        <>
          <h3 className="mt-7 font-bold">Links</h3>
          <ul className="mt-2 grid gap-1.5 text-sm">
            {linked.map((l) => (
              <li key={`${l.source}|${l.target}`}>
                {l.source === source.id ? "Links to " : "Linked from "}
                <SiteButton source={sourceOf(l.source === source.id ? l.target : l.source)} onSelect={onSelect} />
              </li>
            ))}
          </ul>
        </>
      )}
      {source.facts.length > 0 && (
        <>
          <h3 className="mt-7 font-bold">Checked facts from this page</h3>
          <ul className="mt-3 grid gap-2.5 font-reading text-[15px] leading-snug">
            {source.facts.map((fact, i) => <li key={i}>{fact}</li>)}
          </ul>
        </>
      )}
    </>
  );
}

export function SourceGraphView({ sessionId, live }: { sessionId: string; live: boolean }) {
  const [selected, setSelected] = useState<string | null>(null);
  const [filter, setFilter] = useState<GraphFilter>("all");
  const [search, setSearch] = useState("");
  // Placing the names again takes a moment, so typing does not wait for it
  const needle = useDeferredValue(search.trim().toLowerCase());
  const { data: graph, error } = useQuery({
    queryKey: ["source-graph", sessionId],
    queryFn: () => getSourceGraph(sessionId),
    refetchInterval: (query) => (query.state.data?.agreements === null ? 2500 : live ? 8000 : false),
  });

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && setSelected(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const filteredGraph = useMemo<SourceGraph | null>(() => {
    if (!graph) return null;
    let sources = graph.sources;
    if (filter === "cited") {
      sources = sources.filter((s) => s.citation !== null);
    } else if (filter === "agreements") {
      const agreeingIds = new Set((graph.agreements ?? []).flatMap((a) => [a.source, a.target]));
      sources = sources.filter((s) => agreeingIds.has(s.id));
    }
    if (needle) {
      // A topic brings along the sources it joins
      const named = new Set(graph.topics.filter((t) => t.name.toLowerCase().includes(needle)).map((t) => t.id));
      const joined = new Set(graph.topic_lines.filter((l) => named.has(l.topic)).map((l) => l.source));
      sources = sources.filter(
        (s) => joined.has(s.id) || s.site.toLowerCase().includes(needle) || s.title.toLowerCase().includes(needle)
      );
    }
    const sourceIds = new Set(sources.map((s) => s.id));
    const topic_lines = graph.topic_lines.filter((l) => sourceIds.has(l.source));
    const topicIds = new Set(topic_lines.map((l) => l.topic));
    const topics = graph.topics.filter((t) => topicIds.has(t.id));
    const links = graph.links.filter((l) => sourceIds.has(l.source) && sourceIds.has(l.target));
    const agreements =
      graph.agreements === null
        ? null
        : graph.agreements.filter((a) => sourceIds.has(a.source) && sourceIds.has(a.target));
    return { ...graph, sources, topics, topic_lines, links, agreements };
  }, [graph, filter, needle]);

  if (error && !graph) return <p className="text-missing">The graph could not be loaded. {error.message}</p>;
  if (!graph || !filteredGraph) return <p className="working text-ink-soft">Connecting the sources…</p>;
  if (graph.sources.length < 2) {
    return <p className="text-ink-soft">{live ? "The graph appears once two pages have been read." : "Fewer than two pages were read, so there is nothing to connect."}</p>;
  }

  const sourceOf = (id: string) => graph.sources.find((s) => s.id === id);
  const source = selected ? sourceOf(selected) : undefined;
  const topic = graph.topics.find((t) => t.id === selected);
  const panel = { graph, sourceOf, onSelect: setSelected };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <div role="group" aria-label="Filter graph" className="flex flex-wrap gap-1.5">
          {(
            [
              ["all", "All sources"],
              ["cited", "Cited only"],
              ["agreements", "Agreements only"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              aria-pressed={filter === id}
              onClick={() => setFilter(id)}
              className={cn(
                "rounded-md px-2.5 py-1.5 text-xs font-semibold",
                filter === id ? "bg-ink text-paper" : "bg-surface text-ink-soft hover:text-ink"
              )}
            >
              {label}
            </button>
          ))}
        </div>
        <label className="relative ml-auto flex items-center max-sm:ml-0 max-sm:w-full">
          <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-ink-soft" aria-hidden="true" />
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Find a source or topic…"
            aria-label="Find a source or topic in the graph"
            className="h-9 w-full rounded-md bg-surface pl-8 pr-3 text-sm placeholder:text-ink-soft sm:w-52"
          />
        </label>
      </div>

      <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_21rem]">
        {filteredGraph.sources.length > 0 ? (
          <GraphCanvas graph={filteredGraph} selected={selected} onSelect={setSelected} />
        ) : (
          <div className="grid min-h-[300px] place-items-center rounded-xl bg-surface p-8 text-center text-ink-soft">
            No sources match this filter.
          </div>
        )}
        <aside
          aria-label="Details"
          className={cn(
            "rounded-xl bg-surface p-5 lg:sticky lg:top-6 lg:max-h-[calc(100svh-3rem)] lg:self-start lg:overflow-y-auto",
            selected &&
              "max-lg:fixed max-lg:inset-x-0 max-lg:bottom-0 max-lg:z-30 max-lg:max-h-[65svh] max-lg:overflow-y-auto max-lg:rounded-b-none max-lg:border-t max-lg:border-line max-lg:shadow-2xl"
          )}
        >
          <div key={selected ?? "overview"} className="slide-in [--from-x:12px] max-lg:[--from-x:0] max-lg:[--from-y:32px]">
            {source ? <SourceDetails source={source} {...panel} /> : topic ? <TopicDetails topic={topic} {...panel} /> : <Overview {...panel} />}
          </div>
        </aside>
      </div>
    </div>
  );
}
