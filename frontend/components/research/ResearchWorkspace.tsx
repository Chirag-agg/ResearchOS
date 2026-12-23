"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { LiveResearchMonitor } from "./LiveResearchMonitor";
import { SourceSearch } from "./sources/SourceSearch";
import { SourceFilters, type SourceFilterId } from "./sources/SourceFilters";
import { SourceList } from "./sources/SourceList";
import { SourceDetails } from "./sources/SourceDetails";
import { ReasoningWorkspace } from "./reasoning/ReasoningWorkspace";
import { AnswerPanel } from "./answer/AnswerPanel";
import { getResearchAnswer, getResearchKnowledge, getResearchMetrics, getResearchSources, getResearchSession, getResearchTimeline } from "@/lib/api";
import { parseTime } from "@/lib/format";
import type { TelemetryEventRead, ResearchMetrics, ResearchAnswer } from "@/types/research";
import type { KnowledgeGraphResponse, ResearchSourceRead } from "@/types/workspace";
import dynamic from "next/dynamic";

const KnowledgeGraphWorkspace = dynamic(() => import("./knowledge/KnowledgeGraphWorkspace").then((m) => m.KnowledgeGraphWorkspace), { ssr: false });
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
    });
    const [answer, setAnswer] = useState<ResearchAnswer | null>(null);
    const [sources, setSources] = useState<ResearchSourceRead[]>([]);
    const [knowledge, setKnowledge] = useState<KnowledgeGraphResponse | null>(null);
    const [timeline, setTimeline] = useState<TelemetryEventRead[]>([]);
    const [metrics, setMetrics] = useState<ResearchMetrics | null>(null);
    const [search, setSearch] = useState("");
    const [filter, setFilter] = useState<SourceFilterId>("all");
    const [selectedSourceId, setSelectedSourceId] = useState<string | null>(null);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        let mounted = true;

        async function loadWorkspace() {
            try {
                const [sourcesRes, knowledgeRes, timelineRes, metricsRes, answerRes] = await Promise.all([
                    getResearchSources(sessionId).catch(() => ({ session_id: sessionId, sources: [] })),
                    getResearchKnowledge(sessionId).catch(() => ({ nodes: [], edges: [] })),
                    getResearchTimeline(sessionId).catch(() => []),
                    getResearchMetrics(sessionId).catch(() => null),
                    getResearchAnswer(sessionId).catch(() => null),
                ]);

                if (!mounted) return;

                const nextSources = sourcesRes?.sources ?? [];

                setSources(nextSources);
                setKnowledge(knowledgeRes);
                setTimeline(timelineRes);
                setMetrics(metricsRes);
                setAnswer(answerRes);
                if (answerRes && !userPickedTab.current) {
                    setActiveTab("answer");
                }
                setSelectedSourceId((current) => current ?? nextSources[0]?.page_id ?? null);
            } catch (loadError) {
                console.error("Failed to load research workspace", loadError);
                if (mounted) setError("Failed to load research workspace data.");
            }
        }

        loadWorkspace();
        const interval = setInterval(loadWorkspace, 5000);

        return () => {
            mounted = false;
            clearInterval(interval);
        };
    }, [sessionId]);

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
    const knowledgeNodeMap = useMemo(
        () => new Map((knowledge?.nodes ?? []).map((node) => [node.id, node])),
        [knowledge]
    );

    const sessionFinished = timeline.some(
        (event) => event.stage === "session" && (event.event_type === "completed" || event.event_type === "failed")
    );


    // The agent works from facts, not a knowledge graph, so those two views have nothing to show for it
    const hasGraph = (knowledge?.nodes?.length ?? 0) > 0;
    const tabs = TABS.filter((tab) => hasGraph || !sessionFinished || (tab.id !== "knowledge" && tab.id !== "reasoning"));

    if (error) {
        return <p className="text-missing">{error}</p>;
    }

    return (
        <div>
            <h1 style={{ viewTransitionName: "question" }} className="w-fit max-w-4xl text-3xl font-extrabold leading-[1.08] tracking-tight [font-stretch:108%] sm:text-5xl">
                {session?.question ?? answer?.question ?? "Research"}
            </h1>
            <div role="tablist" aria-label="Views" className="mb-8 mt-6 overflow-x-auto border-y border-line py-2">
                <SlidingMarker selected={`${activeTab}-${tabs.length}`} markerClassName="bg-ink" className="flex w-max gap-1">
                {tabs.map((tab) => (
                    <button
                        key={tab.id}
                        type="button"
                        role="tab"
                        aria-selected={activeTab === tab.id}
                        data-selected={activeTab === tab.id}
                        onClick={() => selectTab(tab.id)}
                        className={cn(
                            "relative shrink-0 rounded-md px-3 py-1.5 text-sm font-medium",
                            activeTab === tab.id ? "text-paper" : "text-ink-soft hover:text-ink"
                        )}
                    >
                        {tab.label}
                    </button>
                ))}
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

            {activeTab === "knowledge" && (
                <div className="space-y-6">
                    {knowledge ? (
                        <KnowledgeGraphWorkspace sessionId={sessionId} knowledge={knowledge} sources={sources} />
                    ) : (
                        <div className="rounded-xl bg-surface p-8 text-ink-soft">No knowledge graph has been built yet for this session.</div>
                    )}
                </div>
            )}

            {activeTab === "reasoning" && <ReasoningWorkspace sessionId={sessionId} />}

            {activeTab === "timeline" && (
                <ol className="grid max-w-4xl gap-2.5 text-[15px]">
                    {timeline.length ? timeline.map((event) => (
                        <li key={event.id} className="grid grid-cols-[5.5rem_minmax(0,1fr)] gap-3">
                            <time className="tabular-nums text-ink-soft">
                                {parseTime(event.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })}
                            </time>
                            <span className="break-words">{event.message || event.event_type.replace(/_/g, " ")}</span>
                        </li>
                    )) : (
                        <li className="text-ink-soft">Nothing has happened yet.</li>
                    )}
                </ol>
            )}
        </div>
    );
}
