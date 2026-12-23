"use client";

import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ChevronRight, Clock3, GitBranch, Layers3, Search, Sparkles, Target, CircleDot } from "lucide-react";
import { cn } from "@/lib/utils";
import { getResearchReasoning } from "@/lib/api";
import type { ReasoningDecisionRead, ReasoningEvolutionRead, ReasoningFollowupRead, ReasoningGapRead, ReasoningResponse, ReasoningRoundRead, ReasoningTreeNodeRead } from "@/types/reasoning";

interface ReasoningWorkspaceProps {
  sessionId: string;
}

interface TreeBranchProps {
  node: ReasoningTreeNodeRead;
  childrenByParent: Map<string, ReasoningTreeNodeRead[]>;
  depth?: number;
}

function StatCard({ label, value, hint }: { label: string; value: string | number; hint?: string }) {
  return (
    <div className="rounded-lg border border-line bg-surface p-4 ">
      <div className="text-xs  text-ink-soft">{label}</div>
      <div className="mt-2 text-2xl font-semibold text-ink">{value}</div>
      {hint ? <div className="mt-1 text-xs text-ink-soft">{hint}</div> : null}
    </div>
  );
}

function SectionCard({ title, subtitle, icon, children }: { title: string; subtitle?: string; icon?: ReactNode; children: ReactNode }) {
  return (
    <div className="rounded-lg border border-line bg-paper p-5   ">
      <div className="flex items-center gap-3 border-b border-line pb-4">
        {icon ? <div className="rounded-xl border border-line bg-surface p-2 text-ink">{icon}</div> : null}
        <div>
          <div className="text-xs  text-ink-soft">{title}</div>
          {subtitle ? <div className="mt-1 text-sm text-ink-soft">{subtitle}</div> : null}
        </div>
      </div>
      <div className="pt-4">{children}</div>
    </div>
  );
}

function TreeBranch({ node, childrenByParent, depth = 0 }: TreeBranchProps) {
  const children = childrenByParent.get(node.id) ?? [];
  const isRound = node.kind === "round";
  const isRoot = node.kind === "question";

  return (
    <div className={cn(depth > 0 && "ml-4 border-l border-line pl-4") }>
      <div
        className={cn(
          "rounded-lg border p-4 transition-colors",
          isRoot ? "border-line bg-surface" : isRound ? "border-primary/30 bg-primary/10" : "border-line bg-surface"
        )}
      >
        <div className="flex items-start gap-3">
          <div className={cn("mt-0.5 rounded-full border px-2 py-1 text-xs ", isRoot ? "border-line bg-surface text-ink" : isRound ? "border-primary/30 bg-primary/15 text-primary" : "border-line bg-surface text-ink-soft")}>
            {node.kind.replace(/_/g, " ")}
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2 text-sm font-semibold text-ink">
              {depth > 0 ? <ChevronRight className="h-4 w-4 text-ink-soft" /> : null}
              <span className="truncate">{node.label}</span>
            </div>
            {node.detail ? <div className="mt-1 text-sm leading-6 text-ink-soft">{node.detail}</div> : null}
          </div>
        </div>
      </div>

      {children.length > 0 ? (
        <div className="mt-3 space-y-3">
          {children.map((child) => (
            <TreeBranch key={child.id} node={child} childrenByParent={childrenByParent} depth={depth + 1} />
          ))}
        </div>
      ) : null}
    </div>
  );
}

function ValidationPill({ label, value, tone }: { label: string; value: number; tone: string }) {
  return (
    <div className={cn("rounded-full border px-3 py-1 text-xs font-medium", tone)}>
      {label}: {value}
    </div>
  );
}

function DecisionCard({ decision, active }: { decision: ReasoningDecisionRead; active: boolean }) {
  return (
    <div
      className={cn(
        "rounded-lg border p-4 transition-colors",
        active ? "border-primary/40 bg-primary/10" : "border-line bg-surface hover:border-line hover:bg-surface"
      )}
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="text-xs  text-ink-soft">{decision.kind.replace(/_/g, " ")}</div>
          <div className="mt-1 text-sm font-semibold text-ink">{decision.title}</div>
        </div>
        {typeof decision.round_number === "number" ? (
          <span className="rounded-full border border-line bg-surface px-2 py-1 text-xs text-ink-soft">Round {decision.round_number}</span>
        ) : null}
      </div>
      <div className="mt-3 text-sm leading-6 text-ink-soft">{decision.reason}</div>
      {decision.evidence.length ? (
        <div className="mt-3 flex flex-wrap gap-2">
          {decision.evidence.map((item) => (
            <span key={item} className="rounded-full border border-line bg-surface px-2 py-1 text-xs text-ink-soft">
              {item}
            </span>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function RoundExplorer({ round, onSelect }: { round: ReasoningRoundRead; onSelect: (roundNumber: number) => void }) {
  return (
    <button
      type="button"
      onClick={() => onSelect(round.round_number)}
      className="w-full rounded-lg border border-line bg-surface p-4 text-left transition hover:border-line hover:bg-surface"
    >
      <div className="flex items-center justify-between gap-3">
        <div>
          <div className="text-xs  text-ink-soft">{round.title}</div>
          <div className="mt-1 text-sm font-semibold text-ink">{round.belief_after}</div>
        </div>
        <div className="rounded-full border border-line bg-surface px-2 py-1 text-xs text-ink-soft">{Math.max(1, Math.round(round.duration_ms / 60000))} min</div>
      </div>
      <div className="mt-3 flex flex-wrap gap-2 text-xs text-ink-soft">
        <span className="rounded-full border border-line px-2 py-1">{round.generated_queries.length} queries</span>
        <span className="rounded-full border border-line px-2 py-1">{round.sources_visited.length} sources</span>
        <span className="rounded-full border border-line px-2 py-1">{round.knowledge_added.length} knowledge</span>
        <span className="rounded-full border border-line px-2 py-1">{round.gap_ids.length} gaps</span>
      </div>
    </button>
  );
}

function HighlightList({ items, emptyLabel }: { items: string[]; emptyLabel: string }) {
  if (!items.length) {
    return <div className="text-sm text-ink-soft">{emptyLabel}</div>;
  }

  return (
    <div className="flex flex-wrap gap-2">
      {items.map((item) => (
        <span key={item} className="rounded-full border border-line bg-surface px-3 py-1 text-xs text-ink">
          {item}
        </span>
      ))}
    </div>
  );
}

function ReasoningRoundDetail({ round }: { round: ReasoningRoundRead }) {
  return (
    <div className="space-y-4 rounded-lg border border-line bg-surface p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="text-xs  text-ink-soft">Round Explorer</div>
          <div className="mt-2 text-2xl font-semibold text-ink">{round.title}</div>
          <div className="mt-1 text-sm text-ink-soft">{round.what_changed}</div>
        </div>
        <div className="grid grid-cols-2 gap-2 text-xs text-ink">
          <div className="rounded-lg border border-line bg-surface px-3 py-2">Duration {Math.max(1, Math.round(round.duration_ms / 60000))} min</div>
          <div className="rounded-lg border border-line bg-surface px-3 py-2">Tokens {round.token_cost}</div>
          <div className="rounded-lg border border-line bg-surface px-3 py-2">Coverage {round.validation_results.supported + round.validation_results.weak_support + round.validation_results.unsupported}</div>
          <div className="rounded-lg border border-line bg-surface px-3 py-2">Claims {round.claims_added.length}</div>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        <StatCard label="Queries" value={round.generated_queries.length} hint={round.generated_queries[0] ?? "No queries"} />
        <StatCard label="Sources" value={round.sources_visited.length} hint={round.sources_visited[0]?.title ?? "No sources"} />
        <StatCard label="Knowledge" value={round.knowledge_added.length} hint={round.knowledge_added[0] ?? "No concepts"} />
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="text-xs  text-ink-soft">Generated Queries</div>
          <div className="mt-3 space-y-2">
            {round.generated_queries.length ? round.generated_queries.map((query) => (
              <div key={query} className="rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink">{query}</div>
            )) : <div className="text-sm text-ink-soft">No queries recorded.</div>}
          </div>
        </div>
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="text-xs  text-ink-soft">Sources Visited</div>
          <div className="mt-3 space-y-2">
            {round.sources_visited.length ? round.sources_visited.map((source) => (
              <div key={source.source_id} className="rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink">
                <div className="font-medium text-ink">{source.title}</div>
                <div className="mt-1 text-xs text-ink-soft">{source.domain} · {Math.round(source.quality_score * 100)}% quality</div>
                <div className="mt-2 text-xs text-ink-soft">Why: {source.reason}</div>
              </div>
            )) : <div className="text-sm text-ink-soft">No sources were matched to this round.</div>}
          </div>
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="text-xs  text-ink-soft">Pages Analyzed</div>
          <div className="mt-3 space-y-2">
            {round.pages_analyzed.length ? round.pages_analyzed.map((page) => (
              <div key={page} className="rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink">{page}</div>
            )) : <div className="text-sm text-ink-soft">No analyzed pages were linked to this round.</div>}
          </div>
        </div>
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="text-xs  text-ink-soft">Knowledge Added</div>
          <div className="mt-3 space-y-2">
            {round.knowledge_added.length ? round.knowledge_added.map((item) => (
              <div key={item} className="rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink">{item}</div>
            )) : <div className="text-sm text-ink-soft">No knowledge nodes were recorded from this round.</div>}
          </div>
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="text-xs  text-ink-soft">Claims Added</div>
          <div className="mt-3 space-y-2">
            {round.claims_added.length ? round.claims_added.map((claim) => (
              <div key={claim} className="rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink">{claim}</div>
            )) : <div className="text-sm text-ink-soft">No claims were recorded for this round.</div>}
          </div>
        </div>
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="text-xs  text-ink-soft">Validation Results</div>
          <div className="mt-3 flex flex-wrap gap-2">
            <ValidationPill label="Supported" value={round.validation_results.supported} tone="border-line bg-confirmed-wash text-confirmed" />
            <ValidationPill label="Weak" value={round.validation_results.weak_support} tone="border-line bg-partial-wash text-partial" />
            <ValidationPill label="Unsupported" value={round.validation_results.unsupported} tone="border-line bg-missing-wash text-missing" />
          </div>
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="text-xs  text-ink-soft">What the agent believed</div>
          <div className="mt-2 text-sm leading-6 text-ink">{round.belief_before}</div>
        </div>
        <div className="rounded-lg border border-line bg-surface p-4">
          <div className="text-xs  text-ink-soft">How it changed</div>
          <div className="mt-2 text-sm leading-6 text-ink">{round.belief_after}</div>
        </div>
      </div>

      <div className="rounded-lg border border-line bg-surface p-4">
        <div className="text-xs  text-ink-soft">Contradictions and new evidence</div>
        <div className="mt-3 grid gap-3 lg:grid-cols-2">
          <div>
            <div className="text-sm font-semibold text-ink">New evidence</div>
            <div className="mt-2 space-y-2">{round.new_evidence.length ? round.new_evidence.map((item) => <div key={item} className="rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink">{item}</div>) : <div className="text-sm text-ink-soft">No new evidence captured.</div>}</div>
          </div>
          <div>
            <div className="text-sm font-semibold text-ink">Contradictions</div>
            <div className="mt-2 space-y-2">{round.contradictions.length ? round.contradictions.map((item) => <div key={item} className="rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink">{item}</div>) : <div className="text-sm text-ink-soft">No explicit contradictions were preserved in this round.</div>}</div>
          </div>
        </div>
      </div>
    </div>
  );
}

function GapCard({ gap, active, onSelect }: { gap: ReasoningGapRead; active: boolean; onSelect: (gapId: string) => void }) {
  const priorityTone = gap.priority === "high" ? "border-line bg-missing-wash text-missing" : gap.priority === "medium" ? "border-line bg-partial-wash text-partial" : "border-line bg-surface text-ink";

  return (
    <button
      type="button"
      onClick={() => onSelect(gap.id)}
      className={cn("w-full rounded-lg border p-4 text-left transition-colors", active ? "border-primary/40 bg-primary/10" : "border-line bg-surface hover:border-line hover:bg-surface")}
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="text-sm font-semibold text-ink">{gap.topic}</div>
          <div className="mt-1 text-sm text-ink-soft">{gap.reason}</div>
        </div>
        <span className={cn("rounded-full border px-2 py-1 text-xs ", priorityTone)}>{gap.priority}</span>
      </div>
      <div className="mt-3 text-xs text-ink-soft">Followups: {gap.followup_ids.length}</div>
    </button>
  );
}

function FollowupCard({ followup }: { followup: ReasoningFollowupRead }) {
  return (
    <div className="rounded-lg border border-line bg-surface p-4">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="text-xs  text-ink-soft">{followup.gap_topic}</div>
          <div className="mt-1 text-sm font-semibold text-ink">{followup.reason}</div>
        </div>
        <span className="rounded-full border border-line bg-surface px-2 py-1 text-xs text-ink-soft">{followup.priority}</span>
      </div>
      <div className="mt-3 space-y-3 text-sm text-ink">
        <div>
          <div className="text-xs  text-ink-soft">Generated Queries</div>
          <HighlightList items={followup.generated_queries} emptyLabel="No followup queries were matched." />
        </div>
        <div>
          <div className="text-xs  text-ink-soft">Sources Found</div>
          <HighlightList items={followup.sources_found} emptyLabel="No sources were linked to this followup." />
        </div>
        <div>
          <div className="text-xs  text-ink-soft">Knowledge Added</div>
          <HighlightList items={followup.knowledge_added} emptyLabel="No knowledge was linked to this followup." />
        </div>
      </div>
    </div>
  );
}

function EvolutionCard({ evolution }: { evolution: ReasoningEvolutionRead }) {
  return (
    <div className="rounded-lg border border-line bg-surface p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="text-xs  text-ink-soft">Round {evolution.round_number}</div>
          <div className="mt-1 text-sm font-semibold text-ink">What the agent believed</div>
        </div>
        <span className="rounded-full border border-line bg-surface px-2 py-1 text-xs text-ink-soft">Evolution</span>
      </div>
      <div className="mt-3 grid gap-3 lg:grid-cols-2">
        <div className="rounded-xl border border-line bg-surface p-3">
          <div className="text-xs  text-ink-soft">Believed</div>
          <div className="mt-1 text-sm text-ink">{evolution.believed}</div>
        </div>
        <div className="rounded-xl border border-line bg-surface p-3">
          <div className="text-xs  text-ink-soft">Changed</div>
          <div className="mt-1 text-sm text-ink">{evolution.changed}</div>
        </div>
      </div>
      <div className="mt-3 grid gap-3 lg:grid-cols-2">
        <div className="rounded-xl border border-line bg-surface p-3">
          <div className="text-xs  text-ink-soft">New Evidence</div>
          <HighlightList items={evolution.new_evidence} emptyLabel="No new evidence captured." />
        </div>
        <div className="rounded-xl border border-line bg-surface p-3">
          <div className="text-xs  text-ink-soft">Contradictions</div>
          <HighlightList items={evolution.contradictions} emptyLabel="No contradictions captured." />
        </div>
      </div>
    </div>
  );
}

export function ReasoningWorkspace({ sessionId }: ReasoningWorkspaceProps) {
  const [reasoning, setReasoning] = useState<ReasoningResponse | null>(null);
  const [selectedRoundNumber, setSelectedRoundNumber] = useState<number | null>(null);
  const [selectedGapId, setSelectedGapId] = useState<string | null>(null);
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
        setSelectedGapId((current) => current ?? response.gaps[0]?.id ?? null);
      } catch (loadError) {
        console.error("Failed to load reasoning trail", loadError);
        if (mounted) setError("Failed to load reasoning trail.");
      }
    }

    loadReasoning();
    const interval = setInterval(loadReasoning, 5000);

    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, [sessionId]);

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

  const selectedRound = reasoning?.rounds.find((round) => round.round_number === selectedRoundNumber) ?? reasoning?.rounds[0] ?? null;
  const selectedGap = reasoning?.gaps.find((gap) => gap.id === selectedGapId) ?? reasoning?.gaps[0] ?? null;
  const selectedFollowups = reasoning?.followups.find((followup) => followup.id === selectedGap?.id) ?? null;
  const selectedDecisionCards = reasoning?.decision_cards.filter((decision) => !selectedRound || !decision.round_number || decision.round_number === selectedRound.round_number) ?? [];

  if (error && !reasoning) {
    return <div className="rounded-lg border border-line bg-missing-wash p-6 text-missing">{error}</div>;
  }

  if (!reasoning) {
    return <div className="rounded-lg border border-line bg-surface p-6 text-ink-soft">Loading reasoning trail...</div>;
  }

  return (
    <div className="space-y-6 text-ink">
      <div className="flex flex-col gap-4 border-b border-line pb-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <div className="flex items-center gap-2 text-xs  text-ink-soft">
            <GitBranch className="h-4 w-4" /> Reasoning
          </div>
          <h1 className="mt-2 text-3xl font-semibold tracking-tight text-ink">How the agent thought</h1>
          <p className="mt-2 max-w-3xl text-sm text-ink-soft">
            Follow the decision trail from question to rounds, understand why each query was generated, why gaps appeared, and how the final conclusion formed.
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-xs text-ink-soft">
          <span className="rounded-full border border-line bg-surface px-3 py-1">{reasoning.rounds.length} rounds</span>
          <span className="rounded-full border border-line bg-surface px-3 py-1">{reasoning.gaps.length} gaps</span>
          <span className="rounded-full border border-line bg-surface px-3 py-1">{reasoning.followups.length} followups</span>
          <span className="rounded-full border border-line bg-surface px-3 py-1">{reasoning.decision_cards.length} decisions</span>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Rounds" value={reasoning.rounds.length} hint={reasoning.rounds[0]?.title ?? "No rounds yet"} />
        <StatCard label="Gaps" value={reasoning.gaps.length} hint={reasoning.gaps[0]?.topic ?? "No gaps yet"} />
        <StatCard label="Followups" value={reasoning.followups.length} hint={reasoning.followups[0]?.gap_topic ?? "No followups yet"} />
        <StatCard label="Final Conclusions" value={reasoning.final_conclusions.length} hint={reasoning.final_conclusions[0] ?? "No conclusion captured"} />
      </div>

      <div className="grid gap-6 xl:grid-cols-[1.2fr_0.8fr]">
        <SectionCard title="Research Tree" subtitle="Question → rounds → decisions → conclusion" icon={<Layers3 className="h-4 w-4" />}>
          <div className="max-h-[78vh] space-y-4 overflow-y-auto pr-2">
            {(childrenByParent.get("") ?? []).map((node) => (
              <TreeBranch key={node.id} node={node} childrenByParent={childrenByParent} />
            ))}
          </div>
        </SectionCard>

        <div className="space-y-6">
          <SectionCard title="Round Explorer" subtitle="Click a round to inspect decisions and evidence" icon={<Clock3 className="h-4 w-4" />}>
            <div className="max-h-[28rem] space-y-3 overflow-y-auto pr-1">
              {reasoning.rounds.map((round) => (
                <RoundExplorer key={round.round_number} round={round} onSelect={setSelectedRoundNumber} />
              ))}
            </div>
            {selectedRound ? (
              <div className="mt-4">
                <ReasoningRoundDetail round={selectedRound} />
              </div>
            ) : null}
          </SectionCard>

          <SectionCard title="Gap Explorer" subtitle="Every discovered gap and why it mattered" icon={<Target className="h-4 w-4" />}>
            <div className="max-h-[24rem] space-y-3 overflow-y-auto pr-1">
              {reasoning.gaps.length ? reasoning.gaps.map((gap) => (
                <GapCard key={gap.id} gap={gap} active={gap.id === selectedGap?.id} onSelect={setSelectedGapId} />
              )) : <div className="text-sm text-ink-soft">No gaps were discovered.</div>}
            </div>
          </SectionCard>
        </div>
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        <SectionCard title="Followup Explorer" subtitle="Gap → followup queries → sources → knowledge" icon={<Search className="h-4 w-4" />}>
          {selectedFollowups ? (
            <FollowupCard followup={selectedFollowups} />
          ) : (
            <div className="text-sm text-ink-soft">Select a gap to inspect its followup queries.</div>
          )}
          <div className="mt-4 space-y-3">
            {reasoning.followups.map((followup) => (
              <FollowupCard key={followup.id} followup={followup} />
            ))}
          </div>
        </SectionCard>

        <SectionCard title="Decision Cards" subtitle="Why the agent acted" icon={<Sparkles className="h-4 w-4" />}>
          <div className="max-h-[46rem] space-y-3 overflow-y-auto pr-1">
            {selectedDecisionCards.length ? selectedDecisionCards.map((decision) => (
              <DecisionCard key={decision.id} decision={decision} active={decision.round_number === selectedRound?.round_number} />
            )) : <div className="text-sm text-ink-soft">No decision cards available for the selected round.</div>}
          </div>
        </SectionCard>
      </div>

      <SectionCard title="Research Evolution" subtitle="Belief changes, new evidence, and contradictions over time" icon={<CircleDot className="h-4 w-4" />}>
        <div className="space-y-3">
          {reasoning.evolution.length ? reasoning.evolution.map((item: ReasoningEvolutionRead) => (
            <EvolutionCard key={item.id} evolution={item} />
          )) : <div className="text-sm text-ink-soft">No evolution data recorded yet.</div>}
        </div>
      </SectionCard>

      <SectionCard title="Final Conclusions" subtitle="Why the agent ended where it did" icon={<GitBranch className="h-4 w-4" />}>
        <div className="space-y-3">
          {reasoning.final_conclusions.length ? reasoning.final_conclusions.map((conclusion) => (
            <div key={conclusion} className="rounded-lg border border-line bg-surface p-4 text-sm leading-6 text-ink">
              {conclusion}
            </div>
          )) : <div className="text-sm text-ink-soft">No final conclusions were captured.</div>}
        </div>
      </SectionCard>
    </div>
  );
}
