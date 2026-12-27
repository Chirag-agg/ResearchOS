"use client";

import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Check, ChevronDown, Copy, Download, ExternalLink, Printer, X } from "lucide-react";
import type { AnswerCitation, ResearchAnswer } from "@/types/research";
import { claimBefore, findEvidence } from "@/lib/evidence";
import { siteOf } from "@/lib/format";
import { cn } from "@/lib/utils";

interface AnswerPanelProps {
    answer: ResearchAnswer | null;
    sessionStatus?: "running" | "finished";
}

interface TocItem {
    id: string;
    level: number;
    text: string;
}

const INLINE_PATTERN = /(\[\d+\]|`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|\[[^\]]+\]\(https?:\/\/[^)]+\))/g;

function slugify(text: string): string {
    return (
        text
            .toLowerCase()
            .replace(/\[\d+\]/g, "")
            .replace(/[^a-z0-9]+/g, "-")
            .replace(/^-|-$/g, "")
            .slice(0, 60) || "section"
    );
}

function extractHeadings(markdown: string): TocItem[] {
    const items: TocItem[] = [];
    const counts = new Map<string, number>();
    let inFence = false;
    for (const rawLine of markdown.split("\n")) {
        const line = rawLine.trim();
        if (line.startsWith("```")) {
            inFence = !inFence;
            continue;
        }
        if (inFence) continue;
        const match = line.match(/^(#{1,4})\s+(.*)$/);
        if (match) {
            const clean = match[2].replace(/\*\*|\*|`/g, "").replace(/\[\d+\]/g, "").trim();
            const base = slugify(clean);
            const count = counts.get(base) ?? 0;
            counts.set(base, count + 1);
            items.push({
                id: count ? `${base}-${count + 1}` : base,
                level: match[1].length,
                text: clean,
            });
        }
    }
    return items;
}

interface CitationContext {
    byNumber: Map<number, AnswerCitation>;
    active: number | null;
    onSelect: (n: number, claim: string) => void;
}

/** Inline citation button with quick hover preview. */
function CitationButton({
    n,
    claim,
    citations,
}: {
    n: number;
    claim: string;
    citations: CitationContext;
}) {
    const source = citations.byNumber.get(n);
    const [showTip, setShowTip] = useState(false);
    const preview = useMemo(() => {
        if (!showTip || !source) return null;
        return findEvidence(source.passage, claim);
    }, [showTip, source, claim]);

    return (
        <span className="relative inline-block">
            <button
                type="button"
                onClick={() => citations.onSelect(n, claim)}
                onMouseEnter={() => setShowTip(true)}
                onMouseLeave={() => setShowTip(false)}
                onFocus={() => setShowTip(true)}
                onBlur={() => setShowTip(false)}
                aria-label={`Show source ${n}: ${source?.title ?? source?.url ?? ""}`}
                className={cn(
                    "mx-0.5 inline-flex min-w-5 -translate-y-1 items-center justify-center rounded px-1 font-sans text-xs font-semibold tabular-nums",
                    citations.active === n ? "bg-ink text-paper" : "bg-marker text-marker-ink hover:bg-ink hover:text-paper"
                )}
            >
                {n}
            </button>
            {showTip && source && preview && (
                <span
                    role="tooltip"
                    className="pointer-events-none absolute bottom-full left-1/2 z-30 mb-2 hidden w-72 -translate-x-1/2 rounded-lg border border-line bg-surface p-3 text-left font-sans text-xs leading-relaxed text-ink shadow-xl lg:block"
                >
                    <span className="block truncate font-semibold text-ink">{source.title || siteOf(source.url)}</span>
                    <span className="block truncate text-ink-soft">{siteOf(source.url)}</span>
                    {preview.sentences[preview.best] && (
                        <span className="mt-1.5 line-clamp-3 font-reading text-[13px] text-ink">
                            {preview.sentences[preview.best]}
                        </span>
                    )}
                </span>
            )}
        </span>
    );
}

/** Render inline text: citations, inline code, bold, italic, and markdown links. */
function renderInline(text: string, citations: CitationContext): ReactNode[] {
    return text.split(INLINE_PATTERN).map((part, idx, parts) => {
        const citation = part.match(/^\[(\d+)\]$/);
        if (citation) {
            const n = Number(citation[1]);
            const claim = claimBefore(parts.slice(0, idx).join(""));
            return <CitationButton key={idx} n={n} claim={claim} citations={citations} />;
        }
        if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
            return (
                <code key={idx} className="rounded bg-surface px-1.5 py-0.5 font-mono text-[0.88em]">
                    {part.slice(1, -1)}
                </code>
            );
        }
        if (part.startsWith("**") && part.endsWith("**")) {
            return <strong key={idx} className="font-bold">{part.slice(2, -2)}</strong>;
        }
        if (part.startsWith("*") && part.endsWith("*") && part.length >= 3) {
            return <em key={idx} className="italic">{part.slice(1, -1)}</em>;
        }
        const link = part.match(/^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$/);
        if (link) {
            return (
                <a
                    key={idx}
                    href={link[2]}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="underline decoration-line decoration-2 underline-offset-4 hover:decoration-ink"
                >
                    {link[1]}
                </a>
            );
        }
        return <Fragment key={idx}>{part}</Fragment>;
    });
}

function isTableRow(line: string): boolean {
    return line.startsWith("|") && line.endsWith("|") && line.includes("|");
}

function isTableDivider(line: string): boolean {
    return /^\|[\s:|-]+\|$/.test(line);
}

function parseTableCells(line: string): string[] {
    return line
        .slice(1, -1)
        .split("|")
        .map((cell) => cell.trim());
}

/** Markdown renderer for the report: headings, lists, tables, blockquotes, code blocks, and inline formatting. */
function AnswerMarkdown({
    markdown,
    citations,
    headings,
}: {
    markdown: string;
    citations: CitationContext;
    headings: TocItem[];
}) {
    const blocks: ReactNode[] = [];
    let list: { ordered: boolean; items: string[] } | null = null;
    let paragraph: string[] = [];
    let quote: string[] = [];
    let table: string[] = [];
    let codeBlock: { lang: string; lines: string[] } | null = null;
    let headingIndex = 0;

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
    const flushQuote = () => {
        if (quote.length) {
            blocks.push(
                <blockquote
                    key={`q-${blocks.length}`}
                    className="border-l-[3px] border-marker pl-4 italic text-ink-soft"
                >
                    {renderInline(quote.join(" "), citations)}
                </blockquote>
            );
            quote = [];
        }
    };
    const flushTable = () => {
        if (!table.length) return;
        const rows = table.filter((row) => !isTableDivider(row)).map(parseTableCells);
        if (rows.length > 0) {
            const [header, ...body] = rows;
            blocks.push(
                <div key={`t-${blocks.length}`} className="overflow-x-auto rounded-lg border border-line font-sans text-sm">
                    <table className="w-full border-collapse text-left">
                        <thead className="bg-surface">
                            <tr>
                                {header.map((cell, i) => (
                                    <th key={i} className="border-b border-line px-3 py-2 font-semibold">
                                        {renderInline(cell, citations)}
                                    </th>
                                ))}
                            </tr>
                        </thead>
                        <tbody>
                            {body.map((row, r) => (
                                <tr key={r} className="border-b border-line last:border-0">
                                    {row.map((cell, c) => (
                                        <td key={c} className="px-3 py-2 align-top">
                                            {renderInline(cell, citations)}
                                        </td>
                                    ))}
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            );
        }
        table = [];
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
    const flushAll = () => {
        flushParagraph();
        flushList();
        flushQuote();
        flushTable();
    };

    for (const rawLine of markdown.split("\n")) {
        const trimmed = rawLine.trim();

        if (codeBlock) {
            if (trimmed.startsWith("```")) {
                blocks.push(
                    <pre
                        key={`c-${blocks.length}`}
                        className="overflow-x-auto rounded-lg bg-surface p-4 font-mono text-sm leading-relaxed"
                    >
                        <code>{codeBlock.lines.join("\n")}</code>
                    </pre>
                );
                codeBlock = null;
            } else {
                codeBlock.lines.push(rawLine);
            }
            continue;
        }

        if (trimmed.startsWith("```")) {
            flushAll();
            codeBlock = { lang: trimmed.slice(3).trim(), lines: [] };
            continue;
        }

        const heading = trimmed.match(/^(#{1,4})\s+(.*)$/);
        const bullet = trimmed.match(/^[-*]\s+(.*)$/);
        const numbered = trimmed.match(/^\d+[.)]\s+(.*)$/);
        const blockquote = trimmed.match(/^>\s?(.*)$/);

        if (!trimmed) {
            flushAll();
        } else if (heading) {
            flushAll();
            const level = heading[1].length;
            const toc = headings[headingIndex++];
            const id = toc?.id;
            const className =
                level <= 2
                    ? "scroll-mt-6 pt-6 font-sans text-2xl font-bold leading-tight tracking-tight"
                    : level === 3
                        ? "scroll-mt-6 pt-4 font-sans text-xl font-bold leading-snug tracking-tight"
                        : "scroll-mt-6 pt-3 font-sans text-lg font-semibold leading-snug";
            if (level <= 2) {
                blocks.push(<h2 key={`h-${blocks.length}`} id={id} className={className}>{renderInline(heading[2], citations)}</h2>);
            } else if (level === 3) {
                blocks.push(<h3 key={`h-${blocks.length}`} id={id} className={className}>{renderInline(heading[2], citations)}</h3>);
            } else {
                blocks.push(<h4 key={`h-${blocks.length}`} id={id} className={className}>{renderInline(heading[2], citations)}</h4>);
            }
        } else if (isTableRow(trimmed)) {
            flushParagraph();
            flushList();
            flushQuote();
            table.push(trimmed);
        } else if (blockquote) {
            flushParagraph();
            flushList();
            flushTable();
            quote.push(blockquote[1]);
        } else if (bullet || numbered) {
            flushParagraph();
            flushQuote();
            flushTable();
            const ordered = Boolean(numbered);
            if (!list || list.ordered !== ordered) {
                flushList();
                list = { ordered, items: [] };
            }
            list.items.push((bullet ?? numbered)![1]);
        } else {
            flushList();
            flushQuote();
            flushTable();
            paragraph.push(trimmed);
        }
    }
    flushAll();

    if (codeBlock) {
        blocks.push(
            <pre
                key={`c-${blocks.length}`}
                className="overflow-x-auto rounded-lg bg-surface p-4 font-mono text-sm leading-relaxed"
            >
                <code>{codeBlock.lines.join("\n")}</code>
            </pre>
        );
    }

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
        "inline-flex items-center gap-2 rounded-md bg-surface px-3 py-2 text-sm font-semibold hover:bg-marker hover:text-marker-ink";
    return (
        <div className="flex shrink-0 flex-wrap gap-2 print:hidden">
            <button type="button" onClick={copy} className={buttonClass}>
                {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "Copied" : "Copy"}
            </button>
            <button type="button" onClick={download} className={buttonClass}>
                <Download className="h-3.5 w-3.5" />
                Download
            </button>
            <button type="button" onClick={() => window.print()} className={buttonClass} title="Print or save as PDF">
                <Printer className="h-3.5 w-3.5" />
                Print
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

/** Find the heading whose text shares the most words with a sub-question. */
function findMatchingHeading(question: string, headings: TocItem[]): TocItem | null {
    const words = new Set(
        question
            .toLowerCase()
            .split(/[^a-z0-9]+/)
            .filter((w) => w.length > 3)
    );
    if (!words.size) return null;
    let best: { heading: TocItem; score: number } | null = null;
    for (const h of headings) {
        const score = h.text
            .toLowerCase()
            .split(/[^a-z0-9]+/)
            .filter((w) => words.has(w)).length;
        if (score > 0 && (!best || score > best.score)) {
            best = { heading: h, score };
        }
    }
    return best?.heading ?? null;
}

export function AnswerPanel({ answer, sessionStatus }: AnswerPanelProps) {
    const [active, setActive] = useState<number | null>(null);
    const [claim, setClaim] = useState("");
    const [tocOpen, setTocOpen] = useState(false);

    const byNumber = useMemo(() => new Map((answer?.citations ?? []).map((c) => [c.number, c])), [answer]);
    const headings = useMemo(() => (answer ? extractHeadings(answer.answer_markdown) : []), [answer]);

    useEffect(() => {
        const onKey = (event: KeyboardEvent) => {
            if (event.key === "Escape") setActive(null);
        };
        window.addEventListener("keydown", onKey);
        return () => window.removeEventListener("keydown", onKey);
    }, []);

    const select = (n: number, nextClaim: string) => {
        // The same source again closes it, unless it is cited for a different claim
        setActive(active === n && nextClaim === claim ? null : n);
        setClaim(nextClaim);
        // Bring the passage into view inside the source list on desktop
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

    const activeSource = active !== null ? byNumber.get(active) ?? null : null;

    return (
        <div className="grid gap-x-14 gap-y-10 lg:grid-cols-[minmax(0,1fr)_380px]">
            <article className="min-w-0 max-w-[46rem]">
                {headings.length >= 2 && (
                    <nav aria-label="In this report" className="mb-6 rounded-lg bg-surface p-3.5 print:hidden">
                        <button
                            type="button"
                            aria-expanded={tocOpen}
                            onClick={() => setTocOpen((open) => !open)}
                            className="flex w-full items-center justify-between text-sm font-semibold"
                        >
                            <span>In this report ({headings.length} sections)</span>
                            <ChevronDown className={cn("h-4 w-4 transition-transform", tocOpen && "rotate-180")} />
                        </button>
                        <div className="unfold" data-open={tocOpen} inert={!tocOpen}>
                            <ol className="space-y-1.5 pt-3 text-sm">
                                {headings.map((h) => (
                                    <li key={h.id} className={h.level >= 3 ? "pl-4" : undefined}>
                                        <a
                                            href={`#${h.id}`}
                                            onClick={() => setTocOpen(false)}
                                            className="text-ink-soft underline-offset-4 hover:text-ink hover:underline"
                                        >
                                            {h.text}
                                        </a>
                                    </li>
                                ))}
                            </ol>
                        </div>
                    </nav>
                )}

                <AnswerMarkdown
                    markdown={answer.answer_markdown}
                    headings={headings}
                    citations={{ byNumber, active, onSelect: select }}
                />
            </article>

            <aside className="lg:sticky lg:top-6 lg:max-h-[calc(100svh-3rem)] lg:self-start lg:overflow-y-auto lg:pr-1">
                <ExportButtons answer={answer} />
                <section className="mt-6">
                    <h2 className="text-lg font-bold tracking-tight">
                        {answer.citations.length} {answer.citations.length === 1 ? "source" : "sources"} cited
                    </h2>
                    <p className="mb-2 text-sm text-ink-soft print:hidden">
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
                                const target = findMatchingHeading(item.sub_question, headings);
                                return (
                                    <li key={item.sub_question} className="grid grid-cols-[5.25rem_minmax(0,1fr)] items-baseline gap-2 text-sm leading-snug">
                                        <span className={cn("w-fit rounded px-1.5 py-0.5 text-xs font-semibold", status.className)}>{status.label}</span>
                                        {target ? (
                                            <a
                                                href={`#${target.id}`}
                                                className="underline decoration-line underline-offset-4 hover:decoration-ink"
                                            >
                                                {item.sub_question}
                                            </a>
                                        ) : (
                                            <span>{item.sub_question}</span>
                                        )}
                                    </li>
                                );
                            })}
                        </ul>
                    </section>
                )}
            </aside>

            {/* Mobile bottom-sheet drawer when a citation is opened */}
            {activeSource && (
                <div
                    role="dialog"
                    aria-label={`Source ${activeSource.number}`}
                    className="slide-in fixed inset-x-0 bottom-0 z-30 max-h-[65svh] overflow-y-auto rounded-t-xl border-t border-line bg-surface p-5 shadow-2xl [--from-x:0] [--from-y:40px] lg:hidden print:hidden"
                >
                    <div className="mb-3 flex items-start justify-between gap-3">
                        <div className="min-w-0">
                            <span className="inline-block rounded bg-marker px-1.5 text-xs font-semibold tabular-nums text-marker-ink">
                                {activeSource.number}
                            </span>
                            <h3 className="mt-1 break-words text-base font-bold leading-snug">
                                {activeSource.title || activeSource.url}
                            </h3>
                            <p className="truncate text-xs text-ink-soft">{siteOf(activeSource.url)}</p>
                        </div>
                        <button
                            type="button"
                            onClick={() => setActive(null)}
                            aria-label="Close source"
                            className="grid h-9 w-9 shrink-0 place-items-center rounded-md hover:bg-paper"
                        >
                            <X className="h-4 w-4" />
                        </button>
                    </div>
                    <Passage key={claim} text={activeSource.passage} claim={claim} />
                    <a
                        href={activeSource.url}
                        target="_blank"
                        rel="noreferrer noopener"
                        className="mt-3 inline-flex items-center gap-1.5 text-sm font-semibold underline decoration-line decoration-2 underline-offset-4 hover:decoration-ink"
                    >
                        Open the page <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                </div>
            )}
        </div>
    );
}
