"use client";

import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { cn } from "@/lib/utils";

interface SlidingMarkerProps {
  /** Changes when the selection does. The selected child carries data-selected="true". */
  selected: string;
  className?: string;
  markerClassName: string;
  children: ReactNode;
}

/** A row of choices whose background glides to the selected one. */
export function SlidingMarker({ selected, className, markerClassName, children }: SlidingMarkerProps) {
  const rowRef = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState<{ x: number; y: number; width: number; height: number } | null>(null);
  // The first placement jumps; only changes glide
  const [ready, setReady] = useState(false);

  useLayoutEffect(() => {
    const row = rowRef.current;
    if (!row) return;
    const measure = () => {
      const item = row.querySelector<HTMLElement>('[data-selected="true"]');
      if (item) setBox({ x: item.offsetLeft, y: item.offsetTop, width: item.offsetWidth, height: item.offsetHeight });
    };
    measure();
    const frame = requestAnimationFrame(() => setReady(true));
    const observer = new ResizeObserver(measure);
    observer.observe(row);
    row.querySelectorAll("[data-selected]").forEach((item) => observer.observe(item));
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [selected, children]);

  return (
    <div ref={rowRef} className={cn("relative", className)}>
      {box && (
        <span
          aria-hidden="true"
          className={cn("absolute left-0 top-0 rounded-md", ready && "settle transition-[transform,width,height]", markerClassName)}
          style={{ width: box.width, height: box.height, transform: `translate(${box.x}px, ${box.y}px)` }}
        />
      )}
      {children}
    </div>
  );
}
