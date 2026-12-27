"use client";

import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronRight, ExternalLink, Search, X } from "lucide-react";
import { SlidingMarker } from "@/components/motion/SlidingMarker";
import { cn } from "@/lib/utils";
import { getResearchReasoning } from "@/lib/api";
import type {
  ReasoningDecisionRead,
  ReasoningEvolutionRead,
  ReasoningFollowupRead,
  ReasoningGapRead,
  ReasoningResponse,
  ReasoningRoundRead,
  ReasoningTreeNodeRead,
} from "@/types/reasoning";

interface ReasoningWorkspaceProps {
  sessionId: string;
  /** Keep checking for new steps while the run goes on */
  live: boolean;
}

type DetailView = "summary" | "sources" | "claims" | "gaps" | "all-rounds";

function ValidationBar({ supported, weak, unsupported }: { supported: number; weak: number; unsupported: number }) {
  const total = supported + weak + unsupported;
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
        <span className="rounded bg-confirmed-wash px-2 py-0.5 text-confirmed tabular-nums">
          Supported {supported}
        </span>
        <span className="rounded bg-partial-wash px-2 py-0.5 text-partial tabular-nums">
          Weak {weak}
        </span>
        <span className="rounded bg-missing-wash px-2 py-0.5 text-missing tabular-nums">
          Unsupported {unsupported}
        </span>
      </div>
      {total > 0 && (
        <div className="flex h-2 w-full overflow-hidden rounded-sm bg-paper">
          {supported > 0 && (
            <div className="bg-confirmed" style={{ width: `${(supported / total) * 100}%` }} />
          )}
          {weak > 0 && (
            <div className="bg-partial" style={{ width: `${(weak / total) * 100}%` }} />
          )}
          {unsupported > 0 && (
            <div className="bg-missing" style={{ width: `${(unsupported / total) * 100}%` }} />
          )}
        </div>
      )}
    </div>
  );
}

/** Compact collapsible list so long rounds never turn into a wall of text. */
function FilterableList({
  title,
  items,
  emptyLabel,
  filter = "",
  initialLimit = 12,
}: {
  title: string;
  items: string[];
  emptyLabel: string;
  filter?: string;
  initialLimit?: number;
}) {
  const [expanded, setExpanded] = useState(false);
  const needle = filter.trim().toLowerCase();
  const filtered = useMemo(
    () => (needle ? items.filter((item) => item.toLowerCase().includes(needle)) : items),
    [items, needle]
  );
  const shown = expanded || needle ? filtered : filtered.slice(0, initialLimit);
  const remaining = filtered.length - shown.length;

  return (
    <section className="min-w-0 rounded-xl bg-surface p-4">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-bold tracking-tight text-ink">{title}</h3>
        <span className="text-xs tabular-nums text-ink-soft">
          {needle ? `${filtered.length} / ${items.length}` : items.length}
        </span>
      </div>
      {shown.length > 0 ? (
        <ul className="mt-3 divide-y divide-line text-sm leading-relaxed">
          {shown.map((item, i) => (
            <li key={`${item}-${i}`} className="break-words py-2 first:pt-0 last:pb-0">
              {item}
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-2 text-sm text-ink-soft">{needle ? "No matches." : emptyLabel}</p>
      )}
      {remaining > 0 && (
        <button
          type="button"
          onClick={() => setExpanded(true)}
          className="mt-3 text-xs font-semibold underline decoration-marker decoration-2 underline-offset-4 hover:decoration-ink"
        >
          Show {remaining} more
        </button>
      )}
      {expanded && !needle && filtered.length > initialLimit && (
        <button
          type="button"
          onClick={() => setExpanded(false)}
          className="mt-3 text-xs font-semibold text-ink-soft underline underline-offset-4 hover:text-ink"
        >
          Show fewer
        </button>
      )}
    </section>
  );
}

function CollapsibleTreeBranch({
  node,
  childrenByParent,
  depth = 0,
}: {
  node: ReasoningTreeNodeRead;
  childrenByParent: Map<string, ReasoningTreeNodeRead[]>;
  depth?: number;
}) {
  const children = childrenByParent.get(node.id) ?? [];
  const [open, setOpen] = useState(depth < 1);
  const hasChildren = children.length > 0;

  return (
    <div className={cn(depth > 0 && "ml-4 border-l border-line pl-3")}>
      <div className="flex items-start gap-2 rounded-lg py-1.5 text-sm">
        {hasChildren ? (
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            aria-expanded={open}
            aria-label={open ? "Collapse" : "Expand"}
            className="mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded text-ink-soft hover:bg-surface hover:text-ink"
          >
            {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          </button>
        ) : (
          <span className="mt-2 ml-2 h-1.5 w-1.5 shrink-0 rounded-full bg-line" aria-hidden="true" />
        )}
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-baseline gap-2">
            <span
              className={cn(
                "rounded px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide",
                node.kind === "round"
                  ? "bg-marker text-marker-ink"
                  : node.kind === "question"
                    ? "bg-ink text-paper"
                    : "bg-surface text-ink-soft"
              )}
            >
              {node.kind.replace(/_/g, " ")}
            </span>
            <span className="break-words font-medium text-ink">{node.label}</span>
          </div>
          {node.detail && <p className="mt-0.5 break-words text-xs text-ink-soft">{node.detail}</p>}
        </div>
      </div>
      {hasChildren && open && (
        <div className="mt-1 space-y-1">
          {children.map((child) => (
            <CollapsibleTreeBranch
              key={child.id}
              node={child}
              childrenByParent={childrenByParent}
              depth={depth + 1}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function RoundSummaryView({
  round,
  decisions,
}: {
  round: ReasoningRoundRead;
  decisions: ReasoningDecisionRead[];
}) {
  return (
    <div className="space-y-6">
      <div className="grid gap-4 md:grid-cols-2">
        <div className="min-w-0 rounded-xl bg-surface p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-soft">
            What it believed before
          </h3>
          <p className="mt-2 break-words text-sm leading-relaxed text-ink">{round.belief_before}</p>
        </div>
        <div className="min-w-0 rounded-xl border-l-[3px] border-marker bg-surface p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-soft">
            How it changed
          </h3>
          <p className="mt-2 break-words text-sm leading-relaxed text-ink">{round.belief_after}</p>
        </div>
      </div>

      <div className="rounded-xl bg-surface p-4">
        <h3 className="mb-3 text-sm font-bold tracking-tight">Validation breakdown</h3>
        <ValidationBar
          supported={round.validation_results.supported}
          weak={round.validation_results.weak_support}
          unsupported={round.validation_results.unsupported}
        />
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <FilterableList
          title="New evidence"
          items={round.new_evidence}
          emptyLabel="No new evidence captured in this round."
          initialLimit={6}
        />
        <FilterableList
          title="Contradictions"
          items={round.contradictions}
          emptyLabel="No explicit contradictions in this round."
          initialLimit={6}
        />
      </div>

      {decisions.length > 0 && (
        <section className="space-y-2.5">
          <h3 className="text-sm font-bold tracking-tight">Decisions in this round</h3>
          <div className="grid gap-3 md:grid-cols-2">
            {decisions.map((decision) => (
              <div key={decision.id} className="min-w-0 rounded-xl bg-surface p-4">
                <span className="text-xs font-medium uppercase tracking-wide text-ink-soft">
                  {decision.kind.replace(/_/g, " ")}
                </span>
                <h4 className="mt-1 break-words text-sm font-semibold text-ink">{decision.title}</h4>
                <p className="mt-1.5 break-words text-sm leading-relaxed text-ink-soft">{decision.reason}</p>
                {decision.evidence.length > 0 && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {decision.evidence.map((item) => (
                      <span key={item} className="rounded bg-paper px-2 py-0.5 text-xs text-ink-soft">
                        {item}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

function RoundSourcesView({ round }: { round: ReasoningRoundRead }) {
  const [query, setQuery] = useState("");
  const needle = query.trim().toLowerCase();
  const [showAllSources, setShowAllSources] = useState(false);

  const filteredSources = useMemo(() => {
    if (!needle) return round.sources_visited;
    return round.sources_visited.filter((s) =>
      `${s.title} ${s.domain} ${s.reason}`.toLowerCase().includes(needle)
    );
  }, [round.sources_visited, needle]);

  const shownSources = showAllSources || needle ? filteredSources : filteredSources.slice(0, 12);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-ink-soft">
          {round.generated_queries.length} queries, {round.sources_visited.length} sources visited,{" "}
          {round.pages_analyzed.length} pages analyzed.
        </p>
        <label className="relative flex items-center max-sm:w-full">
          <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-ink-soft" aria-hidden="true" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter queries or sources..."
            className="h-9 w-full rounded-md bg-surface pl-8 pr-8 text-sm placeholder:text-ink-soft sm:w-64"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              aria-label="Clear filter"
              className="absolute right-1.5 grid h-6 w-6 place-items-center rounded text-ink-soft hover:text-ink"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </label>
      </div>

      <FilterableList
        title="Generated queries"
        items={round.generated_queries}
        emptyLabel="No queries recorded."
        filter={query}
        initialLimit={10}
      />

      <section className="rounded-xl bg-surface p-4">
        <div className="flex items-baseline justify-between gap-2">
          <h3 className="text-sm font-bold tracking-tight">Sources visited</h3>
          <span className="text-xs tabular-nums text-ink-soft">
            {needle ? `${filteredSources.length} / ${round.sources_visited.length}` : round.sources_visited.length}
          </span>
        </div>
        {shownSources.length > 0 ? (
          <ul className="mt-3 grid gap-2.5 md:grid-cols-2">
            {shownSources.map((source) => (
              <li key={source.source_id} className="min-w-0 rounded-lg bg-paper p-3 text-sm">
                <div className="flex items-start justify-between gap-2">
                  <span className="line-clamp-2 break-words font-semibold text-ink">{source.title}</span>
                  <span className="shrink-0 rounded bg-surface px-1.5 py-0.5 text-xs font-semibold tabular-nums text-ink-soft">
                    {Math.round(source.quality_score * 100)}%
                  </span>
                </div>
                <p className="mt-0.5 truncate text-xs text-ink-soft">{source.domain}</p>
                {source.reason && (
                  <p className="mt-1.5 line-clamp-2 break-words text-xs text-ink-soft">{source.reason}</p>
                )}
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-2 text-sm text-ink-soft">
            {needle ? "No sources match your filter." : "No sources matched to this round."}
          </p>
        )}
        {filteredSources.length > shownSources.length && (
          <button
            type="button"
            onClick={() => setShowAllSources(true)}
            className="mt-3 text-xs font-semibold underline decoration-marker decoration-2 underline-offset-4 hover:decoration-ink"
          >
            Show {filteredSources.length - shownSources.length} more sources
          </button>
        )}
      </section>

      <FilterableList
        title="Pages analyzed"
        items={round.pages_analyzed}
        emptyLabel="No analyzed pages linked to this round."
        filter={query}
        initialLimit={10}
      />
    </div>
  );
}

function RoundClaimsView({ round }: { round: ReasoningRoundRead }) {
  const [query, setQuery] = useState("");
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-ink-soft">
          {round.claims_added.length} claims and {round.knowledge_added.length} concepts added in this round.
        </p>
        <label className="relative flex items-center max-sm:w-full">
          <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-ink-soft" aria-hidden="true" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search claims or concepts..."
            className="h-9 w-full rounded-md bg-surface pl-8 pr-8 text-sm placeholder:text-ink-soft sm:w-64"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              aria-label="Clear filter"
              className="absolute right-1.5 grid h-6 w-6 place-items-center rounded text-ink-soft hover:text-ink"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </label>
      </div>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] lg:items-start">
        <FilterableList
          title="Claims added"
          items={round.claims_added}
          emptyLabel="No claims recorded for this round."
          filter={query}
          initialLimit={14}
        />
        <FilterableList
          title="Knowledge concepts added"
          items={round.knowledge_added}
          emptyLabel="No knowledge concepts recorded from this round."
          filter={query}
          initialLimit={18}
        />
      </div>
    </div>
  );
}

function GapsAndFollowupsView({
  gaps,
  followups,
}: {
  gaps: ReasoningGapRead[];
  followups: ReasoningFollowupRead[];
}) {
  const [selectedGapId, setSelectedGapId] = useState<string | null>(gaps[0]?.id ?? null);
  const activeGap = gaps.find((g) => g.id === selectedGapId) ?? gaps[0] ?? null;
  const activeFollowup = activeGap
    ? followups.find((f) => f.id === activeGap.id || f.gap_topic === activeGap.topic) ?? null
    : null;

  if (!gaps.length && !followups.length) {
    return (
      <div className="rounded-xl bg-surface p-6 text-sm text-ink-soft">
        No knowledge gaps or follow-up queries were recorded for this run.
      </div>
    );
  }

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)] lg:items-start">
      <section className="space-y-2.5">
        <h3 className="text-sm font-bold tracking-tight">Discovered gaps ({gaps.length})</h3>
        <div className="space-y-2">
          {gaps.map((gap) => {
            const active = gap.id === activeGap?.id;
            const tone =
              gap.priority === "high"
                ? "bg-missing-wash text-missing"
                : gap.priority === "medium"
                  ? "bg-partial-wash text-partial"
                  : "bg-paper text-ink-soft";
            return (
              <button
                key={gap.id}
                type="button"
                onClick={() => setSelectedGapId(gap.id)}
                className={cn(
                  "w-full rounded-xl p-4 text-left transition-colors",
                  active ? "bg-surface ring-2 ring-marker" : "bg-surface/70 hover:bg-surface"
                )}
              >
                <div className="flex items-start justify-between gap-3">
                  <span className="break-words text-sm font-semibold text-ink">{gap.topic}</span>
                  <span className={cn("shrink-0 rounded px-1.5 py-0.5 text-[11px] font-semibold uppercase", tone)}>
                    {gap.priority}
                  </span>
                </div>
                <p className="mt-1 break-words text-xs leading-relaxed text-ink-soft">{gap.reason}</p>
              </button>
            );
          })}
        </div>
      </section>

      <section className="min-w-0 rounded-xl bg-surface p-5">
        {activeFollowup ? (
          <div className="space-y-4">
            <div>
              <span className="text-xs font-semibold uppercase tracking-wider text-ink-soft">
                Follow-up plan
              </span>
              <h3 className="mt-1 break-words text-lg font-bold tracking-tight text-ink">
                {activeFollowup.gap_topic}
              </h3>
              <p className="mt-1 break-words text-sm text-ink-soft">{activeFollowup.reason}</p>
            </div>
            <div className="space-y-4">
              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-ink-soft">
                  Generated queries ({activeFollowup.generated_queries.length})
                </h4>
                {activeFollowup.generated_queries.length ? (
                  <ul className="mt-2 space-y-1.5 text-sm">
                    {activeFollowup.generated_queries.map((q) => (
                      <li key={q} className="break-words rounded-lg bg-paper px-3 py-2">{q}</li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-1 text-sm text-ink-soft">None matched.</p>
                )}
              </div>
              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-ink-soft">
                  Sources found ({activeFollowup.sources_found.length})
                </h4>
                {activeFollowup.sources_found.length ? (
                  <ul className="mt-2 flex flex-wrap gap-1.5 text-xs">
                    {activeFollowup.sources_found.map((s) => (
                      <li key={s} className="break-all rounded bg-paper px-2 py-1 text-ink">
                        {s.startsWith("http") ? (
                          <a href={s} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 hover:underline">
                            {s} <ExternalLink className="h-3 w-3 shrink-0" />
                          </a>
                        ) : (
                          s
                        )}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-1 text-sm text-ink-soft">None linked.</p>
                )}
              </div>
              <div>
                <h4 className="text-xs font-semibold uppercase tracking-wider text-ink-soft">
                  Knowledge added ({activeFollowup.knowledge_added.length})
                </h4>
                {activeFollowup.knowledge_added.length ? (
                  <ul className="mt-2 flex flex-wrap gap-1.5 text-xs">
                    {activeFollowup.knowledge_added.map((k) => (
                      <li key={k} className="rounded bg-marker px-2 py-0.5 font-medium text-marker-ink">
                        {k}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-1 text-sm text-ink-soft">None linked.</p>
                )}
              </div>
            </div>
          </div>
        ) : (
          <p className="text-sm text-ink-soft">
            Select a gap on the left to inspect its follow-up queries and findings.
          </p>
        )}
      </section>
    </div>
  );
}

function AllRoundsOverview({
  reasoning,
  childrenByParent,
}: {
  reasoning: ReasoningResponse;
  childrenByParent: Map<string, ReasoningTreeNodeRead[]>;
}) {
  return (
    <div className="space-y-6">
      {reasoning.final_conclusions.length > 0 && (
        <section className="rounded-xl border-l-[3px] border-confirmed bg-surface p-5">
          <h3 className="text-sm font-bold tracking-tight">Final conclusions</h3>
          <ul className="mt-2 space-y-2 text-sm leading-relaxed text-ink">
            {reasoning.final_conclusions.map((item) => (
              <li key={item} className="break-words">{item}</li>
            ))}
          </ul>
        </section>
      )}

      {reasoning.evolution.length > 0 && (
        <section className="space-y-3">
          <h3 className="text-sm font-bold tracking-tight">How the belief evolved</h3>
          <div className="space-y-3">
            {reasoning.evolution.map((item: ReasoningEvolutionRead) => (
              <div key={item.id} className="rounded-xl bg-surface p-4">
                <div className="text-xs font-semibold uppercase tracking-wider text-ink-soft">
                  Round {item.round_number}
                </div>
                <div className="mt-2 grid gap-3 md:grid-cols-2 text-sm">
                  <div>
                    <span className="text-xs font-semibold text-ink-soft">Believed</span>
                    <p className="mt-0.5 break-words leading-relaxed">{item.believed}</p>
                  </div>
                  <div>
                    <span className="text-xs font-semibold text-ink-soft">Changed</span>
                    <p className="mt-0.5 break-words leading-relaxed">{item.changed}</p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      <section className="rounded-xl bg-surface p-5">
        <h3 className="mb-3 text-sm font-bold tracking-tight">Decision tree</h3>
        <div className="space-y-1.5">
          {(childrenByParent.get("") ?? []).map((node) => (
            <CollapsibleTreeBranch key={node.id} node={node} childrenByParent={childrenByParent} />
          ))}
        </div>
      </section>
    </div>
  );
}

export function ReasoningWorkspace({ sessionId, live }: ReasoningWorkspaceProps) {
  const [reasoning, setReasoning] = useState<ReasoningResponse | null>(null);
  const [selectedRoundNumber, setSelectedRoundNumber] = useState<number | null>(null);
  const [view, setView] = useState<DetailView>("summary");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;

    async function loadReasoning() {
      try {
        const response = await getResearchReasoning(sessionId);
        if (!mounted) return;
        setReasoning(response);
        setError(null);
        setSelectedRoundNumber((current) => current ?? response.rounds[0]?.round_number ?? null);
      } catch (loadError) {
        console.error("Failed to load reasoning trail", loadError);
        if (mounted) setError("Failed to load reasoning trail.");
      }
    }

    loadReasoning();
    const interval = live ? setInterval(loadReasoning, 5000) : undefined;

    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, [sessionId, live]);

  const childrenByParent = useMemo(() => {
    const map = new Map<string, ReasoningTreeNodeRead[]>();
    if (!reasoning) return map;

    const nodes = [...reasoning.tree_nodes].sort((left, right) => left.order - right.order);
    for (const node of nodes) {
      const parentKey = node.parent_id ?? "";
      const list = map.get(parentKey) ?? [];
      list.push(node);
      map.set(parentKey, list);
    }
    return map;
  }, [reasoning]);

  if (error && !reasoning) {
    return <p className="text-missing">{error}</p>;
  }

  if (!reasoning) {
    return <p className="working text-ink-soft">Loading reasoning trail...</p>;
  }

  const selectedRound =
    reasoning.rounds.find((round) => round.round_number === selectedRoundNumber) ??
    reasoning.rounds[0] ??
    null;

  const roundDecisions = reasoning.decision_cards.filter(
    (d) => !selectedRound || !d.round_number || d.round_number === selectedRound.round_number
  );

  const views: { id: DetailView; label: string; count?: number }[] = [
    { id: "summary", label: "Summary" },
    { id: "sources", label: "Queries & sources", count: selectedRound?.sources_visited.length },
    { id: "claims", label: "Claims & concepts", count: selectedRound?.claims_added.length },
    { id: "gaps", label: "Gaps & follow-ups", count: reasoning.gaps.length },
    { id: "all-rounds", label: "Tree & evolution" },
  ];

  return (
    <div className="space-y-6">
      {/* Compact top header with key numbers */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="text-2xl font-extrabold tracking-tight sm:text-3xl">How the research unfolded</h2>
          <p className="mt-1 text-sm text-ink-soft">
            {reasoning.rounds.length} {reasoning.rounds.length === 1 ? "round" : "rounds"} ·{" "}
            {reasoning.gaps.length} {reasoning.gaps.length === 1 ? "gap" : "gaps"} ·{" "}
            {reasoning.followups.length} {reasoning.followups.length === 1 ? "follow-up" : "follow-ups"} ·{" "}
            {reasoning.decision_cards.length} {reasoning.decision_cards.length === 1 ? "decision" : "decisions"}
          </p>
        </div>
        {selectedRound && view !== "gaps" && view !== "all-rounds" && (
          <div className="flex flex-wrap gap-2 text-xs text-ink-soft">
            <span className="rounded bg-surface px-2.5 py-1 tabular-nums">
              {Math.max(1, Math.round(selectedRound.duration_ms / 60000))} min
            </span>
            <span className="rounded bg-surface px-2.5 py-1 tabular-nums">
              {selectedRound.token_cost.toLocaleString()} tokens
            </span>
          </div>
        )}
      </div>

      {/* Horizontal round stepper */}
      {reasoning.rounds.length > 0 && view !== "gaps" && view !== "all-rounds" && (
        <div role="group" aria-label="Select research round" className="flex flex-wrap gap-2">
          {reasoning.rounds.map((round) => {
            const active = round.round_number === selectedRound?.round_number;
            return (
              <button
                key={round.round_number}
                type="button"
                aria-pressed={active}
                onClick={() => setSelectedRoundNumber(round.round_number)}
                className={cn(
                  "rounded-lg px-3.5 py-2 text-left text-sm font-semibold transition-colors",
                  active ? "bg-marker text-marker-ink" : "bg-surface text-ink-soft hover:text-ink"
                )}
              >
                <span className="block">{round.title}</span>
                <span className={cn("text-xs font-normal tabular-nums", active ? "text-marker-ink/80" : "text-ink-soft")}>
                  {round.sources_visited.length} sources · {round.claims_added.length} claims
                </span>
              </button>
            );
          })}
        </div>
      )}

      {/* Sub-view tabs */}
      <div className="overflow-x-auto border-y border-line py-2">
        <SlidingMarker selected={`${view}-${selectedRound?.round_number ?? 0}`} markerClassName="bg-ink" className="flex w-max gap-1">
          {views.map((item) => {
            const active = view === item.id;
            return (
              <button
                key={item.id}
                type="button"
                data-selected={active}
                aria-pressed={active}
                onClick={() => setView(item.id)}
                className={cn(
                  "relative inline-flex shrink-0 items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium",
                  active ? "text-paper" : "text-ink-soft hover:text-ink"
                )}
              >
                {item.label}
                {typeof item.count === "number" && (
                  <span className="tabular-nums text-xs opacity-75">{item.count}</span>
                )}
              </button>
            );
          })}
        </SlidingMarker>
      </div>

      {/* Focused content for the selected tab */}
      <div key={`${view}-${selectedRound?.round_number ?? 0}`} className="slide-in [--from-x:0] [--from-y:8px]">
        {view === "summary" && selectedRound && (
          <RoundSummaryView round={selectedRound} decisions={roundDecisions} />
        )}
        {view === "sources" && selectedRound && <RoundSourcesView round={selectedRound} />}
        {view === "claims" && selectedRound && <RoundClaimsView round={selectedRound} />}
        {view === "gaps" && (
          <GapsAndFollowupsView gaps={reasoning.gaps} followups={reasoning.followups} />
        )}
        {view === "all-rounds" && (
          <AllRoundsOverview reasoning={reasoning} childrenByParent={childrenByParent} />
        )}
      </div>
    </div>
  );
}
