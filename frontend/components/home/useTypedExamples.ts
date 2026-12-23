"use client";

import { useEffect, useState } from "react";
import { useReducedMotion } from "@/hooks/useReducedMotion";

const TYPE_MS = 45;
const HOLD_MS = 1500;
const CLEAR_MS = 14;
const START_MS = 1500;

/**
 * Types each example out and clears it again, once through, to show what the box does.
 * Returns what is typed right now, or null when it is not playing.
 */
export function useTypedExamples(examples: string[], active: boolean): string | null {
  const still = useReducedMotion();
  const [typed, setTyped] = useState<string | null>(null);

  useEffect(() => {
    if (still || !active) {
      setTyped(null);
      return;
    }
    let cancelled = false;
    const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

    (async () => {
      await wait(START_MS);
      for (const example of examples) {
        for (let length = 1; length <= example.length && !cancelled; length++) {
          setTyped(example.slice(0, length));
          await wait(TYPE_MS);
        }
        if (cancelled) return;
        await wait(HOLD_MS);
        for (let length = example.length; length >= 0 && !cancelled; length -= 2) {
          setTyped(example.slice(0, length));
          await wait(CLEAR_MS);
        }
        if (cancelled) return;
      }
      setTyped(null);
    })();

    return () => {
      cancelled = true;
    };
  }, [examples, active, still]);

  return typed;
}
