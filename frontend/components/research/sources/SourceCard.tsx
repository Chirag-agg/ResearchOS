"use client";

import { cn } from "@/lib/utils";
import type { ResearchSourceRead } from "@/types/workspace";

interface SourceCardProps {
    source: ResearchSourceRead;
    selected?: boolean;
    onClick: () => void;
}

function getGrade(source: ResearchSourceRead): string {
    if (source.domain.includes("arxiv.org") || source.domain.includes("nature.com") || source.domain.includes("acm.org")) return "A";
    if (source.domain.includes("wikipedia.org")) return "B";
    if (source.source_type === "documentation") return "A";
    if (source.source_type === "news") return "B";
    if (source.source_type === "blogs") return "D";
    return source.credibility_score >= 0.85 ? "A" : source.credibility_score >= 0.7 ? "B" : source.credibility_score >= 0.5 ? "C" : "E";
}

/** One row in the source list. */
export function SourceCard({ source, selected = false, onClick }: SourceCardProps) {
    const grade = getGrade(source);

    return (
        <button
            type="button"
            onClick={onClick}
            aria-pressed={selected}
            className={cn(
                "flex w-full items-baseline justify-between gap-4 rounded-md px-3 py-2.5 text-left",
                selected ? "bg-marker text-marker-ink" : "hover:bg-surface"
            )}
        >
            <span className="min-w-0">
                <span className="block truncate font-semibold">{source.title}</span>
                <span className={cn("block truncate text-sm", !selected && "text-ink-soft")}>
                    {source.domain}
                    {source.key_claims.length > 0 && `, ${source.key_claims.length} facts`}
                </span>
            </span>
            <span className="shrink-0 text-sm font-semibold" title={`Trust grade ${grade}, from A (best) to E`}>
                {grade}
            </span>
        </button>
    );
}
