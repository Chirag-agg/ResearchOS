"use client";

import { useEffect } from "react";
import { X } from "lucide-react";
import type { MentionSite } from "@/types/mentions";

/** Splits text around the search terms, so each mention can be highlighted. */
function Highlighted({ text, terms }: { text: string; terms: string[] }) {
  const escaped = terms.map((term) =>
    term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/[\s-]+/g, "[\\s-]*")
  );
  if (!escaped.length) return <>{text}</>;
  const parts = text.split(new RegExp(`(${escaped.join("|")})`, "gi"));
  return (
    <>
      {parts.map((part, i) =>
        i % 2 ? (
          <mark key={i} className="rounded-[2px] bg-marker text-marker-ink">
            {part}
          </mark>
        ) : (
          part
        )
      )}
    </>
  );
}

const MEANING_NOTE: Partial<Record<MentionSite["meaning"], string>> = {
  different: "Uses this name for something else.",
  unsure: "Not clear whether this is the same thing.",
};

interface SitePanelProps {
  site: MentionSite;
  terms: string[];
  onClose: () => void;
}

export function SitePanel({ site, terms, onClose }: SitePanelProps) {

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <aside
      aria-label={site.site}
      key={site.site}
      className="slide-in max-lg:[--from-x:0] max-lg:[--from-y:40px] rounded-xl bg-surface max-lg:fixed max-lg:inset-x-0 max-lg:bottom-0 max-lg:z-20 max-lg:max-h-[65svh] max-lg:overflow-y-auto max-lg:rounded-b-none max-lg:border-t max-lg:border-line lg:sticky lg:top-6 lg:max-h-[calc(100svh-3rem)] lg:overflow-y-auto"
    >
      <div className="sticky top-0 flex items-start justify-between gap-4 bg-surface px-5 pb-3 pt-5">
        <div className="min-w-0">
          <h2 className="break-all text-xl font-bold tracking-tight">{site.site}</h2>
          <p className="mt-1 text-sm text-ink-soft">
            {site.status === "confirmed"
              ? "Opened and checked: the name is on the page."
              : "Could not be opened. A search result or link shows the name."}{" "}
            {MEANING_NOTE[site.meaning]}
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close"
          className="grid h-9 w-9 shrink-0 place-items-center rounded-md hover:bg-paper"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
      <ol className="grid gap-6 px-5 pb-6 pt-2">
        {site.pages.slice(0, 30).map((page) => (
          <li key={page.url}>
            <a
              href={page.url}
              target="_blank"
              rel="noopener noreferrer"
              className="break-words font-semibold underline decoration-line decoration-2 underline-offset-4 hover:decoration-ink"
            >
              {page.title || page.url}
            </a>
            {page.excerpt && (
              <p className="mt-2 break-words font-reading text-[15px] leading-relaxed">
                <Highlighted text={page.excerpt} terms={terms} />
              </p>
            )}
          </li>
        ))}
      </ol>
      {(site.pages.length > 30 || site.found_by.startsWith("link from ")) && (
        <p className="break-all px-5 pb-6 text-sm text-ink-soft">
          {site.pages.length > 30 && `${site.pages.length - 30} more pages are in the CSV. `}
          {site.found_by.startsWith("link from ") && `Found by following a ${site.found_by}.`}
        </p>
      )}
    </aside>
  );
}
