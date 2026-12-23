"use client";

import { useEffect, useRef, useState } from "react";
import { useReducedMotion } from "@/hooks/useReducedMotion";

const DURATION_MS = 900;

/** A number that rolls from the last value it showed to the new one. */
export function CountUp({ value }: { value: number }) {
  const still = useReducedMotion();
  const [shown, setShown] = useState(0);
  const shownRef = useRef(0);

  useEffect(() => {
    if (still) return;
    const from = shownRef.current;
    const started = performance.now();
    let frame = requestAnimationFrame(function step(now) {
      const t = Math.min(1, Math.max(0, (now - started) / DURATION_MS));
      shownRef.current = Math.round(from + (value - from) * (1 - Math.pow(1 - t, 4)));
      setShown(shownRef.current);
      if (t < 1) frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [value, still]);

  return (
    <span className="tabular-nums">
      <span aria-hidden="true">{(still ? value : shown).toLocaleString()}</span>
      <span className="sr-only">{value.toLocaleString()}</span>
    </span>
  );
}
