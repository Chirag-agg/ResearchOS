"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Search, X } from "lucide-react";
import { LiveResearchMonitor } from "./LiveResearchMonitor";
import { SourceSearch } from "./sources/SourceSearch";
import { SourceFilters, type SourceFilterId } from "./sources/SourceFilters";
import { SourceList } from "./sources/SourceList";
import { SourceDetails } from "./sources/SourceDetails";
import { ReasoningWorkspace } from "./reasoning/ReasoningWorkspace";
import { AnswerPanel } from "./answer/AnswerPanel";
import { getResearchAnswer, getResearchKnowledge, getResearchSources, getResearchSession, getResearchTimeline } from "@/lib/api";
import { parseTime } from "@/lib/format";
import type { TelemetryEventRead } from "@/types/research";
import { SourceGraphView } from "./knowledge/SourceGraphView";
import { SlidingMarker } from "@/components/motion/SlidingMarker";
import { cn } from "@/lib/utils";

type WorkspaceTab = "answer" | "overview" | "sources" | "knowledge" | "reasoning" | "timeline";

interface ResearchWorkspaceProps {
    sessionId: string;
}

const TABS: { id: WorkspaceTab; label: string }[] = [
    { id: "answer", label: "Report" },
    { id: "overview", label: "Progress" },
    { id: "sources", label: "Sources" },
    { id: "knowledge", label: "Knowledge" },
    { id: "reasoning", label: "Reasoning" },
    { id: "timeline", label: "Log" },
];

function isErrorEvent(event: TelemetryEventRead): boolean {
    const type = event.event_type.toLowerCase();
    const msg = (event.message ?? "").toLowerCase();
    return type.includes("error") || type.includes("fail") || msg.startsWith("could not read");
}

function LogPanel({ timeline }: { timeline: TelemetryEventRead[] }) {
    const [stageFilter, setStageFilter] = useState<string>("all");
    const [query, setQuery] = useState("");

    const stages = useMemo(() => {
        const seen = new Set<string>();
        for (const event of timeline) {
            if (event.stage) seen.add(event.stage);
        }
        return [...seen];
    }, [timeline]);

    const errorCount = useMemo(() => timeline.filter(isErrorEvent).length, [timeline]);

    const filtered = useMemo(() => {
        const needle = query.trim().toLowerCase();
        return timeline.filter((event) => {
            if (stageFilter === "errors" && !isErrorEvent(event)) return false;
            if (stageFilter !== "all" && stageFilter !== "errors" && event.stage !== stageFilter) return false;
            if (!needle) return true;
            const hay = `${event.message ?? ""} ${event.event_type} ${event.stage} ${event.url ?? ""}`.toLowerCase();
            return hay.includes(needle);
        });
    }, [timeline, stageFilter, query]);

    return (
        <div className="max-w-4xl space-y-5">
            <div className="flex flex-wrap items-center gap-3">
                <div className="flex flex-wrap gap-1.5" role="group" aria-label="Filter log by stage">
                    <button
                        type="button"
                        aria-pressed={stageFilter === "all"}
                        onClick={() => setStageFilter("all")}
                        className={cn(
                            "rounded-md px-2.5 py-1 text-xs font-semibold",
                            stageFilter === "all" ? "bg-ink text-paper" : "bg-surface text-ink-soft hover:text-ink"
                        )}
                    >
                        All <span className="tabular-nums opacity-75">{timeline.length}</span>
                    </button>
                    {errorCount > 0 && (
                        <button
                            type="button"
                            aria-pressed={stageFilter === "errors"}
                            onClick={() => setStageFilter("errors")}
                            className={cn(
                                "rounded-md px-2.5 py-1 text-xs font-semibold",
                                stageFilter === "errors"
                                    ? "bg-missing text-paper"
                                    : "bg-missing-wash text-missing hover:opacity-90"
                            )}
                        >
                            Issues <span className="tabular-nums">{errorCount}</span>
                        </button>
                    )}
                    {stages.map((stage) => (
                        <button
                            key={stage}
                            type="button"
                            aria-pressed={stageFilter === stage}
                            onClick={() => setStageFilter(stage)}
                            className={cn(
                                "rounded-md px-2.5 py-1 text-xs font-semibold capitalize",
                                stageFilter === stage ? "bg-marker text-marker-ink" : "bg-surface text-ink-soft hover:text-ink"
                            )}
                        >
                            {stage.replace(/_/g, " ")}
                        </button>
                    ))}
                </div>
                <label className="relative ml-auto flex items-center max-sm:ml-0 max-sm:w-full">
                    <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-ink-soft" aria-hidden="true" />
                    <input
                        type="search"
                        value={query}
                        onChange={(e) => setQuery(e.target.value)}
                        placeholder="Filter log..."
                        aria-label="Filter log entries"
                        className="h-9 w-full rounded-md bg-surface pl-8 pr-8 text-sm placeholder:text-ink-soft sm:w-56"
                    />
                    {query && (
                        <button
                            type="button"
                            onClick={() => setQuery("")}
                            aria-label="Clear log filter"
                            className="absolute right-1.5 grid h-6 w-6 place-items-center rounded text-ink-soft hover:text-ink"
                        >
                            <X className="h-3.5 w-3.5" />
                        </button>
                    )}
                </label>
            </div>

            <ol className="grid gap-2.5 text-[15px]">
                {filtered.length ? filtered.map((event) => {
                    const failed = isErrorEvent(event);
                    return (
                        <li
                            key={event.id}
                            className={cn(
                                "grid grid-cols-[5.5rem_minmax(0,1fr)] gap-3 rounded-md px-2 py-1",
                                failed && "bg-missing-wash/40 text-missing"
                            )}
                        >
                            <time className={cn("tabular-nums", failed ? "text-missing/90" : "text-ink-soft")}>
                                {parseTime(event.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })}
                            </time>
                            <span className="break-words">{event.message || event.event_type.replace(/_/g, " ")}</span>
                        </li>
                    );
                }) : (
                    <li className="text-ink-soft">
                        {timeline.length ? "No log entries match your current filter." : "Nothing has happened yet."}
                    </li>
                )}
            </ol>
        </div>
    );
}

export function ResearchWorkspace({ sessionId }: ResearchWorkspaceProps) {
    const [activeTab, setActiveTab] = useState<WorkspaceTab>("overview");
    // Once the user picks a tab, stop switching to the answer automatically
    const userPickedTab = useRef(false);
    const selectTab = (tab: WorkspaceTab) => {
        userPickedTab.current = true;
        setActiveTab(tab);
    };

    const { data: session } = useQuery({
        queryKey: ["session", sessionId],
        queryFn: () => getResearchSession(sessionId),
        refetchInterval: (q) => (q.state.data?.status === "completed" || q.state.data?.status === "failed" ? false : 8000),
    });

    const timelineQuery = useQuery({
        queryKey: ["research-timeline", sessionId],
        queryFn: () => getResearchTimeline(sessionId),
        refetchInterval: (q) => {
            const done = (q.state.data ?? []).some(
                (event) => event.stage === "session" && (event.event_type === "completed" || event.event_type === "failed")
            );
            return done ? false : 5000;
        },
    });

    const timeline = useMemo(() => timelineQuery.data ?? [], [timelineQuery.data]);
    const sessionFinished =
        session?.status === "completed" ||
        session?.status === "failed" ||
        timeline.some((event) => event.stage === "session" && (event.event_type === "completed" || event.event_type === "failed"));

    const answerQuery = useQuery({
        queryKey: ["research-answer", sessionId],
        queryFn: () => getResearchAnswer(sessionId),
        refetchInterval: (q) => (q.state.data || sessionFinished ? false : 5000),
    });

    const sourcesQuery = useQuery({
        queryKey: ["research-sources", sessionId],
        queryFn: () => getResearchSources(sessionId),
        refetchInterval: sessionFinished ? false : 5000,
    });

    const knowledgeQuery = useQuery({
        queryKey: ["research-knowledge", sessionId],
        queryFn: () => getResearchKnowledge(sessionId),
        refetchInterval: sessionFinished ? false : 8000,
    });

    // The last results are saved just as the run ends, so what was fetched before then may lack them
    const queryClient = useQueryClient();
    useEffect(() => {
        if (!sessionFinished) return;
        for (const part of ["research-answer", "research-sources", "research-knowledge", "research-timeline", "source-graph"]) {
            queryClient.invalidateQueries({ queryKey: [part, sessionId] });
        }
    }, [sessionFinished, sessionId, queryClient]);

    const answer = answerQuery.data ?? null;
    const sources = useMemo(() => sourcesQuery.data?.sources ?? [], [sourcesQuery.data]);
    const knowledge = knowledgeQuery.data ?? null;

    useEffect(() => {
        if (answer && !userPickedTab.current) {
            setActiveTab("answer");
        }
    }, [answer]);

    const [search, setSearch] = useState("");
    const [filter, setFilter] = useState<SourceFilterId>("all");
    const [selectedSourceId, setSelectedSourceId] = useState<string | null>(null);

    const filteredSources = useMemo(() => {
        const query = search.trim().toLowerCase();

        return sources.filter((source) => {
            const matchesQuery =
                !query ||
                source.title.toLowerCase().includes(query) ||
                source.domain.toLowerCase().includes(query) ||
                source.url.toLowerCase().includes(query) ||
                source.key_claims.some((claim) => claim.toLowerCase().includes(query));

            const matchesFilter = (() => {
                if (filter === "all") return true;
                if (filter === "low") return source.quality_score < 0.5;
                if (filter === "high") return source.quality_score >= 0.75;
                return source.source_type === filter;
            })();

            return matchesQuery && matchesFilter;
        });
    }, [sources, search, filter]);

    useEffect(() => {
        if (!selectedSourceId && filteredSources.length > 0) {
            setSelectedSourceId(filteredSources[0].page_id);
        }
    }, [filteredSources, selectedSourceId]);

    const selectedSource = filteredSources.find((source) => source.page_id === selectedSourceId) ?? filteredSources[0] ?? sources[0] ?? null;

    // The agent has no rounds to explain, so that view has nothing to show for it
    const hasRounds = (knowledge?.nodes?.length ?? 0) > 0;
    const tabs = useMemo(
        () => TABS.filter((tab) => hasRounds || !sessionFinished || tab.id !== "reasoning"),
        [hasRounds, sessionFinished]
    );

    // Number keys 1-6 switch workspace tabs when not typing in an input
    useEffect(() => {
        const onKeyDown = (event: KeyboardEvent) => {
            if (event.metaKey || event.ctrlKey || event.altKey) return;
            const target = event.target as HTMLElement | null;
            if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
            if (target?.isContentEditable) return;
            const index = Number(event.key) - 1;
            if (index >= 0 && index < tabs.length) {
                userPickedTab.current = true;
                setActiveTab(tabs[index].id);
            }
        };
        window.addEventListener("keydown", onKeyDown);
        return () => window.removeEventListener("keydown", onKeyDown);
    }, [tabs]);

    const error = timelineQuery.isError && sourcesQuery.isError && answerQuery.isError
        ? "Failed to load research workspace data."
        : null;

    if (error) {
        return <p className="text-missing">{error}</p>;
    }

    return (
        <div>
            <h1 style={{ viewTransitionName: "question" }} className="w-fit max-w-4xl text-3xl font-extrabold leading-[1.08] tracking-tight [font-stretch:108%] sm:text-5xl">
                {session?.question ?? answer?.question ?? "Research"}
            </h1>
            <div role="tablist" aria-label="Views" className="mb-8 mt-6 overflow-x-auto border-y border-line py-2 print:hidden">
                <SlidingMarker selected={`${activeTab}-${tabs.length}`} markerClassName="bg-ink" className="flex w-max gap-1">
                {tabs.map((tab, index) => {
                    const isSelected = activeTab === tab.id;
                    return (
                        <button
                            key={tab.id}
                            type="button"
                            role="tab"
                            aria-selected={isSelected}
                            data-selected={isSelected}
                            title={`${tab.label} (${index + 1})`}
                            onClick={() => selectTab(tab.id)}
                            className={cn(
                                "relative inline-flex shrink-0 items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium",
                                isSelected ? "text-paper" : "text-ink-soft hover:text-ink"
                            )}
                        >
                            {tab.id === "overview" && !sessionFinished && (
                                <span className="working h-1.5 w-1.5 rounded-full bg-confirmed" aria-hidden="true" />
                            )}
                            {tab.label}
                            {tab.id === "sources" && sources.length > 0 && (
                                <span className="tabular-nums text-xs opacity-75">{sources.length}</span>
                            )}
                            {tab.id === "answer" && answer && !isSelected && (
                                <span className="h-1.5 w-1.5 rounded-full bg-marker" aria-hidden="true" />
                            )}
                        </button>
                    );
                })}
                </SlidingMarker>
            </div>

            {activeTab === "answer" && <AnswerPanel answer={answer} sessionStatus={sessionFinished ? "finished" : "running"} />}

            {activeTab === "overview" && <LiveResearchMonitor sessionId={sessionId} />}

            {activeTab === "sources" && (
                <div className="space-y-6">
                    <div className="grid gap-6 xl:grid-cols-12">
                        <div className="space-y-4 xl:col-span-5">
                            <SourceSearch value={search} onChange={setSearch} />
                            <SourceFilters value={filter} onChange={setFilter} />
                            <div className="max-h-[72vh] overflow-y-auto pr-1">
                                <SourceList
                                    sources={filteredSources}
                                    selectedSourceId={selectedSource?.page_id ?? null}
                                    onSelectSource={setSelectedSourceId}
                                />
                            </div>
                        </div>

                        <div className="xl:col-span-7">
                            {selectedSource ? (
                                <SourceDetails source={selectedSource} />
                            ) : (
                                <div className="rounded-xl bg-surface p-8 text-ink-soft">
                                    No source matches your current search and filter.
                                </div>
                            )}
                        </div>
                    </div>
                </div>
            )}

            {activeTab === "knowledge" && <SourceGraphView sessionId={sessionId} live={!sessionFinished} />}

            {activeTab === "reasoning" && <ReasoningWorkspace sessionId={sessionId} live={!sessionFinished} />}

            {activeTab === "timeline" && <LogPanel timeline={timeline} />}
        </div>
    );
}
