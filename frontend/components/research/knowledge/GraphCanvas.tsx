"use client";

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useReducedMotion } from "@/hooks/useReducedMotion";
import { layoutGraph, type Point } from "@/lib/graph-layout";
import { cn } from "@/lib/utils";
import type { SourceGraph } from "@/types/source-graph";

const MOVE_MS = 1100;
const STAGGER_MS = 9;
/** Below this the names no longer fit, so the graph scrolls sideways instead */
const MIN_WIDTH = 700;
/** Room each name gets, so the graph grows taller when it is narrower or has more names */
const AREA_PER_NAME = 9800;

type LineKind = "topic" | "agreement" | "link";

interface Line {
  id: string;
  from: string;
  to: string;
  kind: LineKind;
}

const STRENGTH: Record<LineKind, number> = { topic: 1, agreement: 1.4, link: 1.2 };

interface GraphCanvasProps {
  graph: SourceGraph;
  selected: string | null;
  onSelect: (id: string | null) => void;
}

export function GraphCanvas({ graph, selected, onSelect }: GraphCanvasProps) {
  const still = useReducedMotion();
  const frameRef = useRef<HTMLDivElement>(null);
  const labels = useRef(new Map<string, HTMLButtonElement>());
  const strokes = useRef(new Map<string, SVGLineElement>());
  const shown = useRef(new Map<string, Point>());
  const target = useRef(new Map<string, Point>());
  const [hovered, setHovered] = useState<string | null>(null);
  const [width, setWidth] = useState(0);

  const lines = useMemo<Line[]>(
    () => [
      ...graph.topic_lines.map((l) => ({ id: `${l.topic}|${l.source}`, from: l.topic, to: l.source, kind: "topic" as const })),
      ...graph.links.map((l) => ({ id: `link|${l.source}|${l.target}`, from: l.source, to: l.target, kind: "link" as const })),
      ...(graph.agreements ?? []).map((a) => ({ id: `same|${a.source}|${a.target}`, from: a.source, to: a.target, kind: "agreement" as const })),
    ],
    [graph]
  );

  const neighbours = useMemo(() => {
    const map = new Map<string, Set<string>>();
    lines.forEach(({ from, to }) => {
      map.set(from, (map.get(from) ?? new Set()).add(to));
      map.set(to, (map.get(to) ?? new Set()).add(from));
    });
    return map;
  }, [lines]);

  const count = graph.sources.length + graph.topics.length;
  const height = Math.round(Math.min(1500, Math.max(440, (count * AREA_PER_NAME) / (width || 1000))));

  useEffect(() => {
    const frame = frameRef.current;
    if (!frame) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(MIN_WIDTH, Math.floor(entry.contentRect.width))));
    observer.observe(frame);
    return () => observer.disconnect();
  }, []);

  // Names are measured as drawn, placed, and then moved from where they were to where they belong
  useLayoutEffect(() => {
    if (!width) return;
    const ids = [...graph.topics.map((t) => t.id), ...graph.sources.map((s) => s.id)];
    const nodes = ids.flatMap((id) => {
      const label = labels.current.get(id);
      return label ? [{ id, width: label.offsetWidth, height: label.offsetHeight }] : [];
    });
    target.current = layoutGraph(
      nodes,
      lines.map((l) => ({ from: l.from, to: l.to, strength: STRENGTH[l.kind] })),
      width,
      height,
      target.current
    );

    const start = new Map(ids.map((id) => [id, shown.current.get(id) ?? { x: width / 2, y: height / 2 }]));
    const isNew = new Set(ids.filter((id) => !shown.current.has(id)));
    const draw = (elapsed: number) => {
      const progress = new Map<string, number>();
      ids.forEach((id, i) => {
        const from = start.get(id)!;
        const to = target.current.get(id) ?? from;
        const t = Math.min(1, Math.max(0, (elapsed - i * STAGGER_MS) / MOVE_MS));
        const eased = 1 - Math.pow(1 - t, 4);
        const point = { x: from.x + (to.x - from.x) * eased, y: from.y + (to.y - from.y) * eased };
        shown.current.set(id, point);
        progress.set(id, isNew.has(id) ? Math.min(1, t * 3) : 1);
        const label = labels.current.get(id);
        if (label) {
          label.style.transform = `translate(${point.x}px, ${point.y}px) translate(-50%, -50%)`;
          label.style.setProperty("--arrive", String(progress.get(id)));
        }
      });
      lines.forEach(({ id, from, to }) => {
        const line = strokes.current.get(id);
        const a = shown.current.get(from);
        const b = shown.current.get(to);
        if (!line || !a || !b) return;
        line.setAttribute("x1", String(a.x));
        line.setAttribute("y1", String(a.y));
        line.setAttribute("x2", String(b.x));
        line.setAttribute("y2", String(b.y));
        line.style.setProperty("--arrive", String(Math.min(progress.get(from) ?? 1, progress.get(to) ?? 1)));
      });
    };

    const total = still ? 0 : MOVE_MS + ids.length * STAGGER_MS;
    if (!total) {
      draw(Infinity);
      return;
    }
    draw(0);
    const started = performance.now();
    let frame = requestAnimationFrame(function step(now) {
      draw(now - started);
      if (now - started < total) frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [graph, lines, width, height, still]);

  const focus = hovered ?? selected;
  const near = focus ? neighbours.get(focus) : undefined;
  const dimmed = (id: string) => Boolean(focus) && id !== focus && !near?.has(id);
  const degree = (id: string) => neighbours.get(id)?.size ?? 0;

  const labelProps = (id: string) => ({
    ref: (element: HTMLButtonElement | null) => {
      if (element) labels.current.set(id, element);
      else labels.current.delete(id);
    },
    type: "button" as const,
    "aria-pressed": selected === id,
    onClick: (event: React.MouseEvent) => {
      event.stopPropagation();
      onSelect(selected === id ? null : id);
    },
    onMouseEnter: () => setHovered(id),
    onMouseLeave: () => setHovered(null),
    onFocus: () => setHovered(id),
    onBlur: () => setHovered(null),
    style: { opacity: `calc(var(--arrive, 0) * ${dimmed(id) ? 0.16 : 1})` },
  });

  return (
    <div ref={frameRef} className="overflow-x-auto" onClick={() => onSelect(null)}>
      <div className="relative" style={{ width: width || "100%", height }}>
        <svg aria-hidden="true" width={width} height={height} className="absolute inset-0">
          {lines.map(({ id, from, to, kind }) => {
            const active = focus !== null && (from === focus || to === focus);
            return (
              <line
                key={id}
                ref={(element) => {
                  if (element) strokes.current.set(id, element);
                  else strokes.current.delete(id);
                }}
                stroke={kind === "agreement" ? "var(--confirmed)" : active ? "var(--marker-line)" : kind === "link" ? "var(--ink)" : "var(--ink-soft)"}
                strokeWidth={kind === "agreement" ? 2.5 : active ? 1.75 : kind === "link" ? 1.5 : 1}
                strokeDasharray={kind === "link" ? "5 5" : undefined}
                style={{
                  opacity: `calc(var(--arrive, 0) * ${active ? 0.95 : focus ? 0.05 : kind === "topic" ? 0.26 : 0.85})`,
                  transition: "opacity 200ms",
                }}
              />
            );
          })}
        </svg>
        {graph.topics.map((topic) => (
          <button
            key={topic.id}
            {...labelProps(topic.id)}
            className={cn(
              "absolute left-0 top-0 whitespace-nowrap rounded px-2 py-0.5 font-bold tracking-tight [transition:opacity_200ms] active:!scale-100",
              selected === topic.id ? "z-10 bg-ink text-paper" : "bg-marker text-marker-ink",
              degree(topic.id) >= 10 ? "text-lg" : degree(topic.id) >= 6 ? "text-base" : "text-sm"
            )}
          >
            {topic.name}
          </button>
        ))}
        {graph.sources.map((source) => (
          <button
            key={source.id}
            {...labelProps(source.id)}
            title={source.title}
            className={cn(
              "absolute left-0 top-0 whitespace-nowrap rounded px-1 text-[13px] leading-5 [transition:opacity_200ms] active:!scale-100",
              selected === source.id ? "z-10 bg-ink text-paper" : source.citation ? "bg-paper text-ink" : "bg-paper text-ink-soft",
              source.facts.length >= 8 ? "site-3" : source.facts.length >= 3 ? "site-2" : "site-1"
            )}
          >
            {source.site}
          </button>
        ))}
      </div>
    </div>
  );
}
