"use client";

import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { useRouter } from "next/navigation";
import { useMutation } from "@tanstack/react-query";
import { ArrowUp, Loader2, SlidersHorizontal } from "lucide-react";
import { SlidingMarker } from "@/components/motion/SlidingMarker";
import { useCreateResearch } from "@/hooks/useCreateResearch";
import { toast } from "@/hooks/use-toast";
import { startMentionSearch } from "@/lib/api";
import { pushWithTransition } from "@/lib/transition";
import { cn } from "@/lib/utils";
import { MENTION_DEPTHS, type MentionDepth } from "@/types/mentions";
import { DEFAULT_RESEARCH_MODE, RESEARCH_MODES, type ResearchMode } from "@/types/research";

export type ComposerTask = "report" | "mentions";

const TASKS: { id: ComposerTask; label: string }[] = [
  { id: "report", label: "Write me a report" },
  { id: "mentions", label: "Find every mention" },
];

const EXAMPLES: Record<ComposerTask, string[]> = {
  report: [
    "How well do heat pumps work in very cold climates?",
    "Why do some batteries lose capacity in winter?",
    "What does the evidence say about four-day work weeks?",
  ],
  mentions: ["Zettelkasten", "Antikythera mechanism", "Kaiming He"],
};

const fieldClass =
  "h-10 w-full rounded-md border border-line bg-paper px-3 text-sm placeholder:text-ink-soft";

interface ComposerProps {
  task: ComposerTask;
  onTaskChange: (task: ComposerTask) => void;
  text: string;
  onTextChange: (text: string) => void;
  /** An example being typed into the empty box, or null. */
  demo: string | null;
  /** The person has started using the box. */
  onTouched: () => void;
  onStarting: (starting: boolean) => void;
}

function Choices<T extends string>({
  name,
  options,
  value,
  onChange,
}: {
  name: string;
  options: { id: T; label: string; hint: string }[];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <fieldset className="min-w-0">
      <legend className="sr-only">{name}</legend>
      <SlidingMarker selected={value} markerClassName="bg-marker" className="flex flex-wrap gap-1">
      {options.map((option) => (
        <label
          key={option.id}
          title={option.hint}
          data-selected={value === option.id}
          className={cn(
            "relative rounded-md px-2.5 py-1.5 text-sm font-medium has-[:focus-visible]:outline-3 has-[:focus-visible]:outline-ink",
            "transition-colors duration-200",
            value === option.id ? "text-marker-ink" : "text-ink-soft hover:text-ink"
          )}
        >
          <input
            type="radio"
            name={name}
            value={option.id}
            checked={value === option.id}
            onChange={() => onChange(option.id)}
            className="sr-only"
          />
          {option.label}
        </label>
      ))}
      </SlidingMarker>
    </fieldset>
  );
}

export function Composer({ task, onTaskChange, text, onTextChange, demo, onTouched, onStarting }: ComposerProps) {
  const router = useRouter();
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const [showOptions, setShowOptions] = useState(false);

  const [mode, setMode] = useState<ResearchMode>(DEFAULT_RESEARCH_MODE);
  const modeConfig = RESEARCH_MODES.find((item) => item.id === mode) ?? RESEARCH_MODES[0];
  const [rounds, setRounds] = useState<number | null>(null);

  const [depth, setDepth] = useState<MentionDepth>("deep");
  const [aliases, setAliases] = useState("");
  const [about, setAbout] = useState("");
  const [checkMeaning, setCheckMeaning] = useState(true);

  const research = useCreateResearch();
  const mentions = useMutation({
    mutationFn: startMentionSearch,
    onSuccess: (search) => pushWithTransition(router, `/mentions/${search.id}`),
    onError: (error) =>
      toast({
        variant: "destructive",
        title: "The search did not start",
        description: error.message,
      }),
  });

  // Stays on after the request succeeds, until the next screen replaces this one
  const pending = research.isPending || mentions.isPending || research.isSuccess || mentions.isSuccess;
  useEffect(() => onStarting(pending), [pending, onStarting]);
  const ready = text.trim().length >= 3 || (task === "mentions" && text.trim().length >= 2);

  const hint = useMemo(
    () =>
      task === "report"
        ? `Takes ${modeConfig.estimatedTime.replace("~", "about ")}`
        : `Up to ${MENTION_DEPTHS.find((item) => item.id === depth)?.pages.toLocaleString()} result pages`,
    [task, modeConfig, depth]
  );

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    if (!ready || pending) return;
    if (task === "report") {
      research.mutate({
        question: text.trim(),
        max_rounds: rounds ?? modeConfig.maxRounds,
        confidence_threshold: modeConfig.confidenceThreshold,
        engine: modeConfig.engine,
      });
    } else {
      mentions.mutate({
        term: text.trim(),
        aliases: aliases.split(",").map((name) => name.trim()).filter(Boolean).slice(0, 5),
        about: about.trim(),
        check_meaning: checkMeaning,
        depth,
      });
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter searches; Shift+Enter starts a new line
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <div className="text-ink">
      <div role="tablist" aria-label="What to do" className="flex">
        {TASKS.map((item) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            id={`tab-${item.id}`}
            aria-selected={task === item.id}
            aria-controls="composer"
            onClick={() => {
              onTouched();
              onTaskChange(item.id);
              inputRef.current?.focus();
            }}
            className={cn(
              "rounded-t-lg px-4 py-2.5 text-sm font-semibold sm:px-5 sm:text-base",
              task === item.id
                ? "bg-surface text-ink"
                : "text-field-ink hover:underline hover:decoration-2 hover:underline-offset-4"
            )}
          >
            {item.label}
          </button>
        ))}
      </div>

      <form
        id="composer"
        role="tabpanel"
        aria-labelledby={`tab-${task}`}
        onSubmit={submit}
        className="rounded-b-xl rounded-tr-xl bg-surface"
      >
        <label htmlFor="composer-text" className="sr-only">
          {task === "report" ? "Your question" : "Name or phrase to look for"}
        </label>
        <div className="relative">
        {demo !== null && !text && (
          <p aria-hidden="true" className="pointer-events-none absolute inset-0 px-5 pt-5 text-2xl font-medium leading-snug tracking-tight sm:px-6 sm:text-3xl">
            {demo}
            <span className="caret ml-0.5 inline-block h-[1em] w-[3px] translate-y-[0.15em] bg-ink" />
          </p>
        )}
        <textarea
          id="composer-text"
          ref={inputRef}
          value={text}
          onChange={(event) => onTextChange(event.target.value)}
          onKeyDown={handleKeyDown}
          onFocus={onTouched}
          disabled={pending}
          rows={1}
          style={{ viewTransitionName: task === "report" ? "question" : undefined }}
          maxLength={task === "report" ? 2000 : 200}
          placeholder={demo !== null ? "" : task === "report" ? "What do you want to know?" : "A name or an exact phrase"}
          className={cn(
            task === "report" ? "h-40 sm:h-44" : "h-20",
            "settle block w-full resize-none bg-transparent transition-[height] px-5 pb-2 pt-5 text-2xl font-medium leading-snug tracking-tight outline-none placeholder:text-ink-soft sm:px-6 sm:text-3xl"
          )}
        />
        </div>

        <div className="unfold" data-open={showOptions} inert={!showOptions}>
          <div>
          <div className="grid gap-4 border-t border-line px-5 py-4 text-sm sm:px-6">
            {task === "report" ? (
              <label className="flex flex-wrap items-center gap-3">
                <span className="font-medium">Rounds of research</span>
                <input
                  type="range"
                  min={1}
                  max={5}
                  value={rounds ?? modeConfig.maxRounds}
                  onChange={(event) => setRounds(Number(event.target.value))}
                  className="w-40 accent-ink"
                />
                <output className="tabular-nums">{rounds ?? modeConfig.maxRounds}</output>
              </label>
            ) : (
              <>
                <label className="grid gap-1.5">
                  <span className="font-medium">Other names for it, separated by commas</span>
                  <input
                    value={aliases}
                    onChange={(event) => setAliases(event.target.value)}
                    placeholder="slip box, card index"
                    className={fieldClass}
                  />
                </label>
                <label className="grid gap-1.5">
                  <span className="font-medium">What it is, if the name has other meanings</span>
                  <input
                    value={about}
                    onChange={(event) => setAbout(event.target.value)}
                    placeholder="A method of taking linked notes"
                    maxLength={300}
                    disabled={!checkMeaning}
                    className={cn(fieldClass, "disabled:opacity-50")}
                  />
                </label>
                <label className="flex items-start gap-2">
                  <input
                    type="checkbox"
                    checked={checkMeaning}
                    onChange={(event) => setCheckMeaning(event.target.checked)}
                    className="mt-0.5 h-4 w-4 accent-ink"
                  />
                  Set aside sites that mean something else by it. Adds a few minutes.
                </label>
              </>
            )}
          </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-3 pb-3 pt-2 sm:px-4 sm:pb-4">
          {task === "report" ? (
            <Choices
              name="How thorough"
              options={RESEARCH_MODES.map((item) => ({ id: item.id, label: item.label, hint: item.estimatedTime }))}
              value={mode}
              onChange={(value) => {
                setMode(value);
                setRounds(null);
              }}
            />
          ) : (
            <Choices
              name="How deep"
              options={MENTION_DEPTHS.map((item) => ({ id: item.id, label: item.label, hint: item.description }))}
              value={depth}
              onChange={setDepth}
            />
          )}
          <button
            type="button"
            aria-expanded={showOptions}
            aria-label="More options"
            title="More options"
            onClick={() => setShowOptions((open) => !open)}
            className="grid h-9 w-9 place-items-center rounded-md text-ink-soft hover:text-ink aria-expanded:bg-paper aria-expanded:text-ink"
          >
            <SlidersHorizontal className="h-4 w-4" />
          </button>
          <span className="ml-auto whitespace-nowrap text-sm text-ink-soft max-md:hidden">{hint}</span>
          <button
            type="submit"
            disabled={!ready || pending}
            className="inline-flex h-11 items-center gap-2 rounded-lg bg-ink px-4 font-semibold text-paper disabled:opacity-35 max-sm:ml-auto"
          >
            {pending ? <Loader2 className="h-5 w-5 animate-spin" /> : <ArrowUp className="h-5 w-5" />}
            {task === "report" ? "Start research" : "Find mentions"}
          </button>
          <p className="w-full px-1 text-xs text-ink-soft md:hidden">
            {task === "report"
              ? `${modeConfig.label}: ${hint}.`
              : `${MENTION_DEPTHS.find((item) => item.id === depth)?.label ?? depth}: ${hint}.`}
          </p>
        </div>
      </form>

      <div className="mt-4 flex flex-col items-start gap-1.5 px-1">
        {EXAMPLES[task].map((example) => (
          <button
            key={example}
            type="button"
            disabled={pending}
            onClick={() => {
              onTextChange(example);
              inputRef.current?.focus();
            }}
            className="text-left text-[15px] font-medium text-field-ink underline decoration-field-ink/35 decoration-2 underline-offset-4 hover:decoration-field-ink"
          >
            {example}
          </button>
        ))}
      </div>
    </div>
  );
}
