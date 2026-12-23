"use client";

import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Check, Copy, Download, ExternalLink } from "lucide-react";
import type { AnswerCitation, ResearchAnswer } from "@/types/research";
import { claimBefore, findEvidence } from "@/lib/evidence";
import { siteOf } from "@/lib/format";
import { cn } from "@/lib/utils";

interface AnswerPanelProps {
    answer: ResearchAnswer | null;
    sessionStatus?: "running" | "finished";
}

const CITATION_OR_BOLD = /(\[\d+\]|\*\*[^*]+\*\*)/g;

interface CitationContext {
    byNumber: Map<number, AnswerCitation>;
    active: number | null;
    onSelect: (n: number, claim: string) => void;
}

/** Render inline text, turning [n] into buttons that open the cited passage, and **text** into bold. */
function renderInline(text: string, citations: CitationContext): ReactNode[] {
    return text.split(CITATION_OR_BOLD).map((part, idx, parts) => {
        const citation = part.match(/^\[(\d+)\]$/);
        if (citation) {
            const n = Number(citation[1]);
            const source = citations.byNumber.get(n);
            return (
                <button
                    key={idx}
                    type="button"
                    onClick={() => citations.onSelect(n, claimBefore(parts.slice(0, idx).join("")))}
                    aria-label={`Show source ${n}: ${source?.title ?? source?.url ?? ""}`}
                    title={source?.title ?? source?.url}
                    className={cn(
                        "mx-0.5 inline-flex min-w-5 -translate-y-1 items-center justify-center rounded px-1 font-sans text-xs font-semibold tabular-nums",
                        citations.active === n ? "bg-ink text-paper" : "bg-marker text-marker-ink hover:bg-ink hover:text-paper"
                    )}
                >
                    {n}
                </button>
            );
        }
        if (part.startsWith("**") && part.endsWith("**")) {
            return <strong key={idx} className="font-bold">{part.slice(2, -2)}</strong>;
        }
        return <Fragment key={idx}>{part}</Fragment>;
    });
}

/** Minimal Markdown renderer for the answer: headings, bullet/numbered lists and paragraphs. */
function AnswerMarkdown({ markdown, citations }: { markdown: string; citations: CitationContext }) {
    const blocks: ReactNode[] = [];
    let list: { ordered: boolean; items: string[] } | null = null;
    let paragraph: string[] = [];

    const flushParagraph = () => {
        if (paragraph.length) {
            blocks.push(
                <p key={`p-${blocks.length}`}>
                    {renderInline(paragraph.join(" "), citations)}
                </p>
            );
            paragraph = [];
        }
    };
    const flushList = () => {
        if (list) {
            const items = list.items.map((item, i) => (
                <li key={i} className="pl-1">{renderInline(item, citations)}</li>
            ));
            blocks.push(
                list.ordered
                    ? <ol key={`l-${blocks.length}`} className="ml-6 list-decimal space-y-2.5 marker:font-sans marker:text-ink-soft">{items}</ol>
                    : <ul key={`l-${blocks.length}`} className="ml-6 list-disc space-y-2.5 marker:text-ink-soft">{items}</ul>
            );
            list = null;
        }
    };

    for (const rawLine of markdown.split("\n")) {
        const line = rawLine.trim();
        const heading = line.match(/^(#{1,4})\s+(.*)$/);
        const bullet = line.match(/^[-*]\s+(.*)$/);
        const numbered = line.match(/^\d+[.)]\s+(.*)$/);

        if (!line) {
            flushParagraph();
            flushList();
        } else if (heading) {
            flushParagraph();
            flushList();
            blocks.push(
                <h2 key={`h-${blocks.length}`} className="pt-6 font-sans text-2xl font-bold leading-tight tracking-tight">
                    {renderInline(heading[2], citations)}
                </h2>
            );
        } else if (bullet || numbered) {
            flushParagraph();
            const ordered = Boolean(numbered);
            if (!list || list.ordered !== ordered) {
                flushList();
                list = { ordered, items: [] };
            }
            list.items.push((bullet ?? numbered)![1]);
        } else {
            flushList();
            paragraph.push(line);
        }
    }
    flushParagraph();
    flushList();

    return <div className="space-y-4 font-reading text-lg leading-[1.7]">{blocks}</div>;
}

/** The report as standalone Markdown, with its numbered sources appended. */
function toMarkdown(answer: ResearchAnswer): string {
    const sources = answer.citations
        .map((c) => `${c.number}. [${(c.title || c.url).replace(/[\[\]]/g, "")}](${c.url})`)
        .join("\n");
    return `# ${answer.question}\n\n${answer.answer_markdown}\n\n## Sources\n\n${sources}\n`;
}

function ExportButtons({ answer }: { answer: ResearchAnswer }) {
    const [copied, setCopied] = useState(false);

    const copy = async () => {
        try {
            await navigator.clipboard.writeText(toMarkdown(answer));
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
        } catch {
            setCopied(false);
        }
    };

    const download = () => {
        const blob = new Blob([toMarkdown(answer)], { type: "text/markdown" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        const slug = answer.question.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60);
        link.href = url;
        link.download = `${slug || "research-report"}.md`;
        link.click();
        URL.revokeObjectURL(url);
    };

    const buttonClass =
        "inline-flex items-center gap-2 rounded-md bg-surface px-3.5 py-2 text-sm font-semibold hover:bg-marker hover:text-marker-ink";
    return (
        <div className="flex shrink-0 gap-2">
            <button type="button" onClick={copy} className={buttonClass}>
                {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "Copied" : "Copy"}
            </button>
            <button type="button" onClick={download} className={buttonClass}>
                <Download className="h-3.5 w-3.5" />
                Download
            </button>
        </div>
    );
}

const STATUS: Record<string, { label: string; className: string }> = {
    answered: { label: "Answered", className: "bg-confirmed-wash text-confirmed" },
    partial: { label: "Partly", className: "bg-partial-wash text-partial" },
    unanswered: { label: "Not found", className: "bg-missing-wash text-missing" },
};

/** The cited passage, with the sentence behind the claim highlighted when one stands out. */
function Passage({ text, claim }: { text: string; claim: string }) {
    const { sentences, best } = useMemo(() => findEvidence(text, claim), [text, claim]);
    const bestRef = useRef<HTMLElement>(null);

    useEffect(() => {
        const mark = bestRef.current;
        const box = mark?.closest<HTMLElement>("[data-passage]");
        if (mark && box) box.scrollTop = mark.offsetTop - 40;
    }, [text, best]);

    return (
        <p data-passage className="relative max-h-72 overflow-y-auto overflow-x-hidden whitespace-pre-line px-1 font-reading text-[15px] leading-relaxed">
            {sentences.map((sentence, i) =>
                i === best ? <mark key={i} ref={bestRef} className="marked pen [--pen-delay:260ms]">{sentence}</mark> : <Fragment key={i}>{sentence}</Fragment>
            )}
        </p>
    );
}

function SourceList({ answer, active, claim, onSelect }: { answer: ResearchAnswer; active: number | null; claim: string; onSelect: (n: number, claim: string) => void }) {
    // Keep the passage in place while its panel closes
    const [lastOpen, setLastOpen] = useState<number | null>(null);
    useEffect(() => {
        if (active !== null) {
            setLastOpen(active);
            return;
        }
        const timer = setTimeout(() => setLastOpen(null), 450);
        return () => clearTimeout(timer);
    }, [active]);

    return (
        <ol>
            {answer.citations.map((source) => {
                const open = active === source.number;
                return (
                    <li key={source.number} id={`source-${source.number}`} className="scroll-mt-6 border-b border-line last:border-0">
                        <button
                            type="button"
                            aria-expanded={open}
                            onClick={() => onSelect(source.number, "")}
                            className="grid w-full grid-cols-[1.75rem_minmax(0,1fr)] items-baseline py-2.5 text-left"
                        >
                            <span className={cn("w-fit rounded px-1.5 text-xs font-semibold tabular-nums", open ? "bg-ink text-paper" : "bg-marker text-marker-ink")}>
                                {source.number}
                            </span>
                            <span>
                                <span className="line-clamp-2 text-sm font-semibold leading-snug">{source.title || source.url}</span>
                                <span className="mt-0.5 block truncate text-sm text-ink-soft">{siteOf(source.url)}</span>
                            </span>
                        </button>
                        <div className="unfold" data-open={open} inert={!open}>
                            <div>
                            {(open || lastOpen === source.number) && (
                            <div className="pb-4 pl-7">
                                <Passage key={claim} text={source.passage} claim={claim} />
                                <a
                                    href={source.url}
                                    target="_blank"
                                    rel="noreferrer noopener"
                                    className="mt-3 inline-flex items-center gap-1.5 text-sm font-semibold underline decoration-line decoration-2 underline-offset-4 hover:decoration-ink"
                                >
                                    Open the page <ExternalLink className="h-3.5 w-3.5" />
                                </a>
                            </div>
                            )}
                            </div>
                        </div>
                    </li>
                );
            })}
        </ol>
    );
}

export function AnswerPanel({ answer, sessionStatus }: AnswerPanelProps) {
    const [active, setActive] = useState<number | null>(null);
    const [claim, setClaim] = useState("");
    const byNumber = useMemo(() => new Map((answer?.citations ?? []).map((c) => [c.number, c])), [answer]);

    const select = (n: number, nextClaim: string) => {
        // The same source again closes it, unless it is cited for a different claim
        setActive(active === n && nextClaim === claim ? null : n);
        setClaim(nextClaim);
        // Bring the passage into view inside the source list, without moving the report
        setTimeout(
            () => document.getElementById(`source-${n}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" }),
            220
        );
    };

    if (!answer) {
        return (
            <div className="max-w-xl py-10">
                <h2 className="text-2xl font-bold tracking-tight">
                    {sessionStatus === "finished" ? "No report was written" : "The report comes last"}
                </h2>
                <p className="mt-2 text-lg text-ink-soft">
                    {sessionStatus === "finished"
                        ? "Open Log to see which step failed, then try the question again."
                        : "It is written once the research ends, and this page updates by itself. Open Progress to watch what it is reading."}
                </p>
            </div>
        );
    }

    return (
        <div className="grid gap-x-14 gap-y-10 lg:grid-cols-[minmax(0,1fr)_380px]">
            <article className="min-w-0 max-w-[46rem]">
                <AnswerMarkdown markdown={answer.answer_markdown} citations={{ byNumber, active, onSelect: select }} />
            </article>

            <aside className="lg:sticky lg:top-6 lg:max-h-[calc(100svh-3rem)] lg:self-start lg:overflow-y-auto lg:pr-1">
                <ExportButtons answer={answer} />
                <section className="mt-6">
                    <h2 className="text-lg font-bold tracking-tight">
                        {answer.citations.length} {answer.citations.length === 1 ? "source" : "sources"} cited
                    </h2>
                    <p className="mb-2 text-sm text-ink-soft">
                        Chosen from {answer.sources_considered} pages read. Select a number in the report to see the sentence behind it.
                    </p>
                    <SourceList answer={answer} active={active} claim={claim} onSelect={select} />
                </section>
                {answer.sub_questions.length > 0 && (
                    <section className="mt-8">
                        <h2 className="text-lg font-bold tracking-tight">{Math.round(answer.coverage * 100)}% of the question covered</h2>
                        <ul className="mt-2 grid gap-3">
                            {answer.sub_questions.map((item) => {
                                const status = STATUS[item.status] ?? STATUS.unanswered;
                                return (
                                    <li key={item.sub_question} className="grid grid-cols-[5.25rem_minmax(0,1fr)] items-baseline gap-2 text-sm leading-snug">
                                        <span className={cn("w-fit rounded px-1.5 py-0.5 text-xs font-semibold", status.className)}>{status.label}</span>
                                        <span>{item.sub_question}</span>
                                    </li>
                                );
                            })}
                        </ul>
                    </section>
                )}
            </aside>
        </div>
    );
}
