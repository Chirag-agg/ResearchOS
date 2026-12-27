"use client";

import { useCallback, useRef, useState, type PointerEvent } from "react";
import { Wordmark } from "@/components/layout/SiteHeader";
import { ThemeToggle } from "@/components/layout/ThemeToggle";
import { SAMPLE_TERM } from "@/lib/sample-sites";
import { Composer, type ComposerTask } from "./Composer";
import { HomeWall } from "./HomeWall";
import { RecentWork } from "./RecentWork";
import { useTypedExamples } from "./useTypedExamples";

/** Typed into the empty box to show how it works. Each has words found in the site names behind it. */
const DEMO_QUESTIONS = [
  "What is deep learning good at?",
  "Which GitHub projects should I read first?",
  "How is machine learning used in science?",
];

export function HomeScreen({ initialTask = "report" }: { initialTask?: ComposerTask }) {
  const [task, setTask] = useState<ComposerTask>(initialTask);
  const [text, setText] = useState("");
  const [touched, setTouched] = useState(false);
  const [starting, setStarting] = useState(false);
  const demo = useTypedExamples(DEMO_QUESTIONS, !touched && task === "report");

  const wallRef = useRef<HTMLDivElement>(null);
  const moveLens = useCallback((event: PointerEvent<HTMLDivElement>) => {
    const wall = wallRef.current;
    if (!wall || event.pointerType !== "mouse") return;
    const box = wall.getBoundingClientRect();
    wall.style.setProperty("--lens-x", `${event.clientX - box.left}px`);
    wall.style.setProperty("--lens-y", `${event.clientY - box.top}px`);
    wall.style.setProperty("--lens-size", "240px");
  }, []);
  const hideLens = useCallback(() => wallRef.current?.style.setProperty("--lens-size", "1px"), []);

  return (
    <main>
      <section className="bg-field text-field-ink">
        <div className="flex items-center justify-between gap-6 px-4 py-4 sm:px-8">
          <Wordmark />
          <div className="flex items-center gap-4">
            <p className="text-right text-sm max-md:hidden">
              Sites found by one search for {SAMPLE_TERM}. Wider names mention it more.
            </p>
            <ThemeToggle className="text-field-ink/80 hover:bg-surface/40 hover:text-field-ink" />
          </div>
        </div>
        <div
          ref={wallRef}
          onPointerMove={moveLens}
          onPointerLeave={hideLens}
          className="lens h-[calc(100svh-4.5rem)] min-h-[640px] overflow-hidden px-4 text-[15px] leading-[1.5] sm:px-8 sm:text-[17px]"
        >
          {/* Floated, so the site names wrap around it */}
          <div className="float-left w-full max-w-2xl pb-6 pt-2 leading-normal sm:mr-6 lg:pt-[7svh]">
            <h1 className="mb-7 text-[2.6rem] font-extrabold leading-[0.98] tracking-tight [font-stretch:112%] sm:text-6xl">
              Answers you can trace back to the page.
            </h1>
            <Composer
              task={task}
              onTaskChange={setTask}
              text={text}
              onTextChange={setText}
              demo={demo}
              onTouched={() => setTouched(true)}
              onStarting={setStarting}
            />
          </div>
          <HomeWall typed={text || demo || ""} reading={starting} />
        </div>
      </section>
      <div className="mx-auto w-full max-w-5xl px-4 py-14 sm:px-8">
        <RecentWork />
      </div>
    </main>
  );
}
