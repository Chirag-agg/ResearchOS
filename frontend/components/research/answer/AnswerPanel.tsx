"use client";

import { Fragment, useState, type ReactNode } from "react";
import { Check, CheckCircle2, CircleDashed, CircleHelp, Copy, Download, ExternalLink, FileText } from "lucide-react";
import type { AnswerCitation, ResearchAnswer } from "@/types/research";
import { cn } from "@/lib/utils";

interface AnswerPanelProps {
    answer: ResearchAnswer | null;
    sessionStatus?: "running" | "finished";
}

const CITATION_OR_BOLD = /(\[\d+\]|\*\*[^*]+\*\*)/g;

/** Render inline text, turning [n] into citation links and **text** into bold. */
function renderInline(text: string, citations: Map<number, AnswerCitation>): ReactNode[] {
    return text.split(CITATION_OR_BOLD).map((part, idx) => {
        const citation = part.match(/^\[(\d+)\]$/);
        if (citation) {
            const n = Number(citation[1]);
            const source = citations.get(n);
            return (
                <a
                    key={idx}
                    href={`#source-${n}`}
                    title={source?.title ?? source?.url}
                    className="mx-0.5 inline-flex -translate-y-1 items-center rounded bg-sky-400/20 px-1 text-[0.7rem] font-semibold text-sky-200 no-underline hover:bg-sky-400/35"
                >
                    {n}
                </a>
            );
        }
        if (part.startsWith("**") && part.endsWith("**")) {
            return <strong key={idx} className="font-semibold text-white">{part.slice(2, -2)}</strong>;
        }
        return <Fragment key={idx}>{part}</Fragment>;
    });
}

/** Minimal Markdown renderer for the answer: headings, bullet/numbered lists and paragraphs. */
function AnswerMarkdown({ markdown, citations }: { markdown: string; citations: Map<number, AnswerCitation> }) {
    const blocks: ReactNode[] = [];
    let list: { ordered: boolean; items: string[] } | null = null;
    let paragraph: string[] = [];

    const flushParagraph = () => {
        if (paragraph.length) {
            blocks.push(
                <p key={`p-${blocks.length}`} className="leading-7 text-white/80">
                    {renderInline(paragraph.join(" "), citations)}
                </p>
            );
            paragraph = [];
        }
    };
    const flushList = () => {
        if (list) {
            const items = list.items.map((item, i) => (
                <li key={i} className="leading-7 text-white/80">{renderInline(item, citations)}</li>
            ));
            blocks.push(
                list.ordered
                    ? <ol key={`l-${blocks.length}`} className="ml-5 list-decimal space-y-1">{items}</ol>
                    : <ul key={`l-${blocks.length}`} className="ml-5 list-disc space-y-1">{items}</ul>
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
                <h3 key={`h-${blocks.length}`} className="pt-3 text-lg font-semibold text-white">
                    {renderInline(heading[2], citations)}
                </h3>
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

    return <div className="space-y-3 text-[0.95rem]">{blocks}</div>;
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
        "inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/5 px-3 py-1.5 text-xs text-white/75 hover:bg-white/10 hover:text-white";
    return (
        <div className="flex shrink-0 gap-2">
            <button type="button" onClick={copy} className={buttonClass}>
                {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "Copied" : "Copy"}
            </button>
            <button type="button" onClick={download} className={buttonClass}>
                <Download className="h-3.5 w-3.5" /> Download .md
            </button>
        </div>
    );
}

const STATUS_STYLE: Record<string, { icon: ReactNode; label: string; className: string }> = {
    answered: { icon: <CheckCircle2 className="h-4 w-4" />, label: "Answered", className: "text-emerald-300" },
    partial: { icon: <CircleDashed className="h-4 w-4" />, label: "Partial", className: "text-amber-300" },
    unanswered: { icon: <CircleHelp className="h-4 w-4" />, label: "Not found", className: "text-white/45" },
};

export function AnswerPanel({ answer, sessionStatus }: AnswerPanelProps) {
    if (!answer) {
        return (
            <div className="glass-card flex flex-col items-center gap-3 p-10 text-center text-white/60">
                <FileText className="h-8 w-8 text-white/40" />
                <p className="text-base text-white/80">
                    {sessionStatus === "finished" ? "No answer was generated for this session." : "The answer is written once research finishes."}
                </p>
                <p className="max-w-md text-sm">
                    {sessionStatus === "finished"
                        ? "Check the Timeline tab for the failed step."
                        : "Follow progress in the Overview tab. This page updates automatically."}
                </p>
            </div>
        );
    }

    const citations = new Map(answer.citations.map((c) => [c.number, c]));

    return (
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_360px]">
            <article className="glass-card space-y-4 p-6 lg:p-8">
                <div>
                    <div className="flex items-center justify-between gap-3">
                        <div className="text-xs uppercase tracking-[0.25em] text-white/45">Answer</div>
                        <ExportButtons answer={answer} />
                    </div>
                    <h2 className="mt-2 text-2xl font-semibold leading-snug text-white">{answer.question}</h2>
                    <p className="mt-2 text-xs text-white/45">
                        {answer.sources_considered} sources read · {answer.citations.length} cited · {answer.model_name}
                    </p>
                </div>
                <AnswerMarkdown markdown={answer.answer_markdown} citations={citations} />
            </article>

            <aside className="space-y-6">
                {answer.sub_questions.length > 0 && (
                    <section className="glass-card p-5">
                        <div className="flex items-baseline justify-between">
                            <h3 className="text-sm font-semibold uppercase tracking-wider text-white/50">Coverage</h3>
                            <span className="text-sm text-white/70">{Math.round(answer.coverage * 100)}%</span>
                        </div>
                        <ul className="mt-3 space-y-2">
                            {answer.sub_questions.map((item) => {
                                const style = STATUS_STYLE[item.status] ?? STATUS_STYLE.unanswered;
                                return (
                                    <li key={item.sub_question} className="flex gap-2 text-sm">
                                        <span className={cn("mt-0.5 shrink-0", style.className)} title={style.label}>{style.icon}</span>
                                        <span className="text-white/75">{item.sub_question}</span>
                                    </li>
                                );
                            })}
                        </ul>
                    </section>
                )}

                <section className="glass-card p-5">
                    <h3 className="text-sm font-semibold uppercase tracking-wider text-white/50">Sources</h3>
                    {answer.citations.length === 0 && (
                        <p className="mt-3 text-sm text-white/55">The answer does not cite any source.</p>
                    )}
                    <ol className="mt-3 space-y-3">
                        {answer.citations.map((source) => (
                            <li key={source.number} id={`source-${source.number}`} className="scroll-mt-24 rounded-xl border border-white/10 bg-white/5 p-3 target:border-primary/60">
                                <div className="flex items-start gap-2">
                                    <span className="rounded bg-sky-400/20 px-1.5 text-xs font-semibold text-sky-200">{source.number}</span>
                                    <a
                                        href={source.url}
                                        target="_blank"
                                        rel="noreferrer noopener"
                                        className="flex min-w-0 items-start gap-1 text-sm font-medium text-white hover:text-primary"
                                    >
                                        <span className="break-words">{source.title || source.url}</span>
                                        <ExternalLink className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                                    </a>
                                </div>
                                <details className="mt-2 text-xs text-white/55">
                                    <summary className="cursor-pointer select-none text-white/45 hover:text-white/70">Cited passage</summary>
                                    <p className="mt-2 whitespace-pre-line leading-5">{source.passage}</p>
                                </details>
                            </li>
                        ))}
                    </ol>
                </section>
            </aside>
        </div>
    );
}
