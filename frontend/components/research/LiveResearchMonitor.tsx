"use client";

import { useEffect, useMemo, useState, useRef } from "react";
import {
  LiveResearchStatus,
  TelemetryEventRead,
  ResearchMetrics,
} from "@/types/research";
import {
  getResearchLiveStatus,
  getResearchTimeline,
  getResearchMetrics,
  getApiBaseUrl,
} from "@/lib/api";
import { parseTime, siteOf } from "@/lib/format";
import { cn } from "@/lib/utils";

const STAGES: Record<string, string> = {
  session: "Getting started",
  query_generation: "Planning what to search",
  planning: "Planning what to search",
  search: "Searching the web",
  fetch: "Opening pages",
  claim_extraction: "Noting facts from the pages",
  validation: "Checking facts against their sources",
  page_analysis: "Summarising pages",
  knowledge_building: "Connecting what it learned",
  gap_discovery: "Looking for gaps",
  report_generation: "Writing the report",
};

/** Steps that only matter for debugging; the Log tab still shows them. */
const HIDDEN_STEPS = new Set(["llm_call_started", "llm_call_completed", "token_usage", "url_queued"]);

interface LiveResearchMonitorProps {
  sessionId: string;
}

interface StreamEvent {
  timestamp: string;
  stage: string;
  event_type: string;
  message: string;
  url?: string | null;
  progress_percent: number;
  cpu_percent: number;
  memory_mb: number;
  metadata: Record<string, unknown>;
}

function eventKey(event: Pick<TelemetryEventRead, "timestamp" | "stage" | "event_type" | "message" | "url">): string {
  return `${event.timestamp}|${event.stage}|${event.event_type}|${event.url ?? ""}|${event.message ?? ""}`;
}

export function LiveResearchMonitor({ sessionId }: LiveResearchMonitorProps) {
  const [status, setStatus] = useState<LiveResearchStatus | null>(null);
  const [events, setEvents] = useState<TelemetryEventRead[]>([]);
  const [metrics, setMetrics] = useState<ResearchMetrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [connection, setConnection] = useState<"connecting" | "live" | "reconnecting">("connecting");

  const eventsListRef = useRef<HTMLDivElement>(null);
  const seenKeysRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    // Scroll the event list only; scrollIntoView would also drag the whole page down
    const list = eventsListRef.current;
    list?.scrollTo({ top: list.scrollHeight, behavior: "smooth" });
  }, [events]);

  useEffect(() => {
    let mounted = true;
    let sse: EventSource | null = null;
    let pollInterval: ReturnType<typeof setInterval> | null = null;

    async function fetchInitial() {
      try {
        const [liveRes, timelineRes, metricsRes] = await Promise.all([
          getResearchLiveStatus(sessionId).catch(() => null),
          getResearchTimeline(sessionId).catch(() => []),
          getResearchMetrics(sessionId).catch(() => null),
        ]);
        if (mounted) {
          if (liveRes) setStatus(liveRes);
          if (timelineRes) {
            seenKeysRef.current = new Set(timelineRes.map(eventKey));
            setEvents(timelineRes);
          }
          if (metricsRes) setMetrics(metricsRes);
          return liveRes;
        }
      } catch (err) {
        console.error("Failed to fetch initial telemetry", err);
        setError("Failed to load initial telemetry data.");
      }
      return null;
    }

    async function pollLiveAndMetrics() {
      try {
        const liveRes = await getResearchLiveStatus(sessionId);
        const metricsRes = await getResearchMetrics(sessionId);
        if (mounted) {
          setStatus(liveRes);
          setMetrics(metricsRes);
          if (liveRes.state !== "running") {
            if (pollInterval) {
              clearInterval(pollInterval);
              pollInterval = null;
            }
            if (sse) {
              sse.close();
              sse = null;
            }
          }
        }
      } catch {
        // ignore polling errors
      }
    }

    fetchInitial().then((initialStatus) => {
      if (!mounted) return;
      if (initialStatus && initialStatus.state !== "running") {
        setConnection("live");
        return;
      }

      // Start SSE for instant updates
      sse = new EventSource(
        `${getApiBaseUrl()}/api/v1/research/${sessionId}/stream`
      );

      sse.onopen = () => {
        if (mounted) setConnection("live");
      };

      sse.onmessage = (e) => {
        try {
          const data = JSON.parse(e.data) as StreamEvent;
          if (mounted) setConnection("live");

          setStatus((prev) => {
            if (!prev) return prev;
            return {
              ...prev,
              progress_percent: data.progress_percent,
              current_stage: data.stage,
              cpu_percent: data.cpu_percent,
              memory_mb: data.memory_mb,
              last_message: data.message || prev.last_message,
            };
          });

          const key = eventKey(data);
          if (seenKeysRef.current.has(key)) return;
          seenKeysRef.current.add(key);

          // Append to events timeline with a deterministic key
          setEvents((prev) => [
            ...prev,
            {
              id: key,
              session_id: sessionId,
              timestamp: data.timestamp,
              stage: data.stage,
              event_type: data.event_type,
              message: data.message,
              url: data.url,
              metadata_json: JSON.stringify(data.metadata),
            } as TelemetryEventRead,
          ]);
        } catch (err) {
          console.error("Error parsing SSE event", err);
        }
      };

      sse.onerror = () => {
        if (mounted) setConnection("reconnecting");
      };

      // Poll metrics and counts every 3 seconds to keep UI completely accurate
      pollInterval = setInterval(pollLiveAndMetrics, 3000);
    });

    return () => {
      mounted = false;
      if (sse) sse.close();
      if (pollInterval) clearInterval(pollInterval);
    };
  }, [sessionId]);

  /** Pages in the order they were tried, with whether each could be read. */
  const pages = useMemo(() => {
    const seen = new Map<string, boolean | null>();
    for (const event of events) {
      if (!event.url?.startsWith("http")) continue;
      if (event.event_type === "url_queued" && !seen.has(event.url)) seen.set(event.url, null);
      if (event.event_type === "url_fetch_completed") {
        seen.set(event.url, !(event.message ?? "").startsWith("Could not read"));
      }
    }
    return [...seen];
  }, [events]);

  const log = useMemo(() => events.filter((event) => event.message && !HIDDEN_STEPS.has(event.event_type)).slice(-80), [events]);

  if (error && !status) {
    return <p className="text-missing">{error}</p>;
  }

  if (!status) {
    return <p className="working text-ink-soft">Connecting</p>;
  }

  const running = status.state === "running";
  const heading =
    status.state === "failed"
      ? "This research did not finish"
      : running
        ? STAGES[status.current_stage] ?? status.current_stage.replace(/_/g, " ")
        : "Research finished";

  const facts: [string, string][] = [
    ["Pages read", `${status.pages_completed} of ${status.pages_total}`],
    ["Facts found", status.claims_extracted.toLocaleString()],
    ["Facts confirmed", status.validated_claims.toLocaleString()],
    ["Round", status.current_round ? `${status.current_round} of ${status.total_rounds ?? "?"}` : "Not started"],
  ];

  return (
    <div className="grid gap-x-14 gap-y-10 lg:grid-cols-[minmax(0,1fr)_380px]">
      <div className="min-w-0">
        <h2 className={cn("flex flex-wrap items-center gap-3 text-3xl font-extrabold tracking-tight sm:text-4xl", status.state === "failed" && "text-missing")} role="status">
          <span key={heading} className="slide-in inline-block [--from-x:0] [--from-y:10px]">{heading}</span>
          {running && connection === "reconnecting" && (
            <span className="rounded-md bg-partial-wash px-2 py-0.5 text-xs font-semibold text-partial">
              Reconnecting...
            </span>
          )}
        </h2>
        {running && status.last_message && (
          <p className="mt-2 line-clamp-2 break-words text-ink-soft">{status.last_message}</p>
        )}

        <div
          role="progressbar"
          aria-label="Research progress"
          aria-valuenow={Math.round(status.progress_percent)}
          aria-valuemin={0}
          aria-valuemax={100}
          className="mt-6 h-5 overflow-hidden rounded-sm bg-surface"
        >
          <div
            className={cn("h-full transition-[width] duration-700", status.state === "failed" ? "bg-missing-wash" : "bg-marker")}
            style={{ width: `${status.progress_percent}%` }}
          />
        </div>

        <dl className="mt-6 grid grid-cols-2 gap-x-8 gap-y-4 sm:grid-cols-4">
          {facts.map(([label, value]) => (
            <div key={label}>
              <dt className="text-sm text-ink-soft">{label}</dt>
              <dd className="text-2xl font-bold tabular-nums tracking-tight">{value}</dd>
            </div>
          ))}
        </dl>

        <h3 className="mt-10 text-lg font-bold tracking-tight">Pages it opened</h3>
        {pages.length > 0 ? (
          <ul className="mt-3 flex flex-wrap gap-1.5">
            {pages.map(([url, readable]) => (
              <li key={url}>
                <a
                  href={url}
                  target="_blank"
                  rel="noopener noreferrer"
                  title={readable === false ? `Could not read ${url}` : url}
                  className={cn(
                    "slide-in block rounded-sm px-2 py-1 text-[15px] transition-colors duration-500 [--from-x:0] [--from-y:8px] font-medium hover:underline hover:underline-offset-4",
                    readable === null && "working bg-surface text-ink-soft",
                    readable === true && "bg-confirmed-wash text-confirmed",
                    readable === false && "bg-missing-wash text-missing line-through"
                  )}
                >
                  {siteOf(url)}
                </a>
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-2 text-ink-soft">None yet.</p>
        )}
      </div>

      <aside className="min-w-0">
        <h3 className="text-lg font-bold tracking-tight">{running ? "What it is doing" : "What it did"}</h3>
        <div ref={eventsListRef} tabIndex={0} aria-label="Recent steps" className="mt-3 h-[420px] overflow-y-auto rounded-xl bg-surface p-4">
          <ol className="grid gap-3 text-sm">
            {log.map((event, idx) => (
              <li key={event.id || idx} className="grid grid-cols-[4.75rem_minmax(0,1fr)] gap-2">
                <time className="tabular-nums text-ink-soft">
                  {parseTime(event.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })}
                </time>
                <span className="line-clamp-4 break-words">{event.message}</span>
              </li>
            ))}
          </ol>
        </div>
        {metrics && (
          <p className="mt-4 text-sm leading-relaxed text-ink-soft">
            {Math.round(metrics.total_duration_ms / 60000)} minutes, {metrics.llm_calls.toLocaleString()} model calls,{" "}
            {(metrics.total_input_tokens + metrics.total_output_tokens).toLocaleString()} tokens, all on this
            computer. CPU {status.cpu_percent.toFixed(0)}%, memory {(status.memory_mb / 1024).toFixed(1)} GB.
          </p>
        )}
      </aside>
    </div>
  );
}
