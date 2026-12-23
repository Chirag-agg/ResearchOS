import { memo } from "react";
import { cn } from "@/lib/utils";
import { SAMPLE_SITES } from "@/lib/sample-sites";

/** Too common in site names, or too common in questions, to say anything about the topic. */
const IGNORED = new Set("what when where which does with from that this have help read docs blog site work your they them".split(" "));

interface HomeWallProps {
  /** What is being typed: site names containing any of its words light up. */
  typed: string;
  /** A search is starting: run a wave of highlighter through the names. */
  reading?: boolean;
}

/** Sites one real search found, set as running text so they flow around whatever is floated beside them. */
export const HomeWall = memo(function HomeWall({ typed, reading = false }: HomeWallProps) {
  const words = typed
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((word) => word.length >= 4 && !IGNORED.has(word));

  return (
    <span aria-hidden="true" className={cn("wall-arrive pointer-events-none select-none", reading && "wall-reading")}>
      {SAMPLE_SITES.map(([site, weight], i) => {
        const hit = words.some((word) => site.includes(word));
        return (
          <span key={site} style={{ "--i": i } as React.CSSProperties}>
            <span
              className={cn(
                `site-${weight} whitespace-nowrap px-[0.25em] transition-colors duration-200`,
                hit ? "bg-field-ink text-field" : "text-transparent"
              )}
            >
              {site}
            </span>{" "}
          </span>
        );
      })}
    </span>
  );
});
