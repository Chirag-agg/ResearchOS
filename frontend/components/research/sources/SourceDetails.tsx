"use client";

import { ExternalLink } from "lucide-react";
import type { ResearchSourceRead } from "@/types/workspace";

interface SourceDetailsProps {
    source: ResearchSourceRead;
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
    return (
        <section className="mt-7">
            <h3 className="text-lg font-bold tracking-tight">{title}</h3>
            <div className="mt-2">{children}</div>
        </section>
    );
}

/** What was taken from one source. Sections with nothing to show are left out. */
export function SourceDetails({ source }: SourceDetailsProps) {
    const facts: [string, string][] = [
        ["Kind of source", source.source_type],
        ["Trust", `${Math.round(source.credibility_score * 100)}%`],
        ["Length", `${source.word_count.toLocaleString()} words`],
    ];

    return (
        <article className="rounded-xl bg-surface p-6 sm:p-8">
            <h2 className="text-2xl font-bold leading-tight tracking-tight">{source.title}</h2>
            <a
                href={source.url}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-2 inline-flex items-baseline gap-1.5 break-all font-medium underline decoration-line decoration-2 underline-offset-4 hover:decoration-ink"
            >
                {source.domain} <ExternalLink className="h-3.5 w-3.5 shrink-0" />
            </a>
            <dl className="mt-5 flex flex-wrap gap-x-10 gap-y-3">
                {facts.map(([label, value]) => (
                    <div key={label}>
                        <dt className="text-sm text-ink-soft">{label}</dt>
                        <dd className="font-semibold first-letter:uppercase">{value}</dd>
                    </div>
                ))}
            </dl>
            {source.summary && (
                <Section title="Summary">
                    <p className="font-reading leading-relaxed">{source.summary}</p>
                </Section>
            )}
            <Section title="Facts taken from it">
                {source.key_claims.length > 0 ? (
                    <ul className="ml-5 list-disc space-y-2 font-reading leading-relaxed marker:text-ink-soft">
                        {source.key_claims.map((claim) => (
                            <li key={claim}>{claim}</li>
                        ))}
                    </ul>
                ) : (
                    <p className="text-ink-soft">None. It was read, but nothing on it helped answer the question.</p>
                )}
            </Section>
            {source.entities.length > 0 && (
                <Section title="Names on the page">
                    <p>{source.entities.join(", ")}</p>
                </Section>
            )}
            {source.relationships.length > 0 && (
                <Section title="Connections">
                    <ul className="ml-5 list-disc space-y-1">
                        {source.relationships.map((item) => (
                            <li key={item}>{item}</li>
                        ))}
                    </ul>
                </Section>
            )}
        </article>
    );
}
