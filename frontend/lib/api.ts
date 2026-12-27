import type {
  CreateResearchRequest,
  CreateResearchResponse,
  LiveResearchStatus,
  TelemetryEventRead,
  ResearchMetrics,
  ResearchAnswer,
  ResearchSession,
} from "@/types/research";
import type {
  KnowledgeGraphResponse,
  ResearchSourcesResponse,
} from "@/types/workspace";
import type { ReasoningResponse } from "@/types/reasoning";
import type { MentionDepth, MentionResults, MentionSearch } from "@/types/mentions";

import type { SourceGraph } from "@/types/source-graph";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const REQUEST_TIMEOUT_MS = 120_000;

/** The public website: no backend, only runs recorded earlier and saved as files. */
export const RECORDED = process.env.NEXT_PUBLIC_RECORDED === "true";
const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

/** Every read goes through here, so the recorded site can answer it from a file. */
function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  if (!RECORDED) return fetch(`${getApiBaseUrl()}/api/v1${path}`, init);
  if (init?.method && init.method !== "GET") {
    throw new ApiError("This website only replays recorded runs. Install ResearchOS to start your own.");
  }
  return fetch(`${BASE_PATH}/demo/api/v1${path}.json`);
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status?: number,
    public readonly code?: "offline" | "timeout" | "invalid_response" | "unknown"
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export function getApiBaseUrl(): string {
  return API_URL.replace(/\/$/, "");
}

async function parseJsonResponse(response: Response): Promise<unknown> {
  const text = await response.text();

  if (!text) {
    return null;
  }

  try {
    return JSON.parse(text) as unknown;
  } catch {
    throw new ApiError(
      "Received an invalid response from the server.",
      response.status,
      "invalid_response"
    );
  }
}

function extractErrorMessage(data: unknown, fallback: string): string {
  if (
    data &&
    typeof data === "object" &&
    "detail" in data &&
    typeof data.detail === "string"
  ) {
    return data.detail;
  }

  return fallback;
}

export async function createResearch(
  payload: CreateResearchRequest
): Promise<CreateResearchResponse> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await apiFetch(
      "/research/run-iterative/start",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
      }
    );

    const data = await parseJsonResponse(response);

    if (!response.ok) {
      throw new ApiError(
        extractErrorMessage(
          data,
          `Research request failed with status ${response.status}.`
        ),
        response.status,
        "unknown"
      );
    }

    if (
      !data ||
      typeof data !== "object" ||
      !("session_id" in data) ||
      typeof data.session_id !== "string" ||
      !("status" in data) ||
      typeof data.status !== "string"
    ) {
      throw new ApiError(
        "The server returned an unexpected response format.",
        response.status,
        "invalid_response"
      );
    }

    return data as CreateResearchResponse;
  } catch (error) {
    if (error instanceof ApiError) {
      throw error;
    }

    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError(
        "The research request timed out. Please try again.",
        undefined,
        "timeout"
      );
    }

    if (error instanceof TypeError) {
      throw new ApiError(
        "Unable to reach the backend. Make sure the API server is running.",
        undefined,
        "offline"
      );
    }

    throw new ApiError(
      "An unexpected error occurred while creating the research session.",
      undefined,
      "unknown"
    );
  } finally {
    clearTimeout(timeoutId);
  }
}

export async function getResearchLiveStatus(
  sessionId: string
): Promise<LiveResearchStatus> {
  const response = await apiFetch(`/research/${sessionId}/live`, {
    headers: { Accept: "application/json" },
  });

  if (!response.ok) {
    const data = await parseJsonResponse(response).catch(() => null);
    throw new ApiError(
      extractErrorMessage(data, `Failed to fetch live status (${response.status})`),
      response.status
    );
  }

  return (await parseJsonResponse(response)) as LiveResearchStatus;
}

export async function getResearchTimeline(
  sessionId: string
): Promise<TelemetryEventRead[]> {
  const response = await apiFetch(`/research/${sessionId}/timeline`, {
    headers: { Accept: "application/json" },
  });

  if (!response.ok) {
    const data = await parseJsonResponse(response).catch(() => null);
    throw new ApiError(
      extractErrorMessage(data, `Failed to fetch timeline (${response.status})`),
      response.status
    );
  }

  return (await parseJsonResponse(response)) as TelemetryEventRead[];
}

export async function getResearchMetrics(
  sessionId: string
): Promise<ResearchMetrics> {
  const response = await apiFetch(`/research/${sessionId}/metrics`, {
    headers: { Accept: "application/json" },
  });

  if (!response.ok) {
    const data = await parseJsonResponse(response).catch(() => null);
    throw new ApiError(
      extractErrorMessage(data, `Failed to fetch metrics (${response.status})`),
      response.status
    );
  }

  return (await parseJsonResponse(response)) as ResearchMetrics;
}

export async function getResearchSources(
  sessionId: string
): Promise<ResearchSourcesResponse> {
  const response = await apiFetch(`/research/${sessionId}/sources`, {
    headers: { Accept: "application/json" },
  });

  if (!response.ok) {
    const data = await parseJsonResponse(response).catch(() => null);
    throw new ApiError(
      extractErrorMessage(data, `Failed to fetch sources (${response.status})`),
      response.status
    );
  }

  return (await parseJsonResponse(response)) as ResearchSourcesResponse;
}

export async function getResearchKnowledge(
  sessionId: string
): Promise<KnowledgeGraphResponse> {
  const response = await apiFetch(`/research/${sessionId}/knowledge`, {
    headers: { Accept: "application/json" },
  });

  if (!response.ok) {
    const data = await parseJsonResponse(response).catch(() => null);
    throw new ApiError(
      extractErrorMessage(data, `Failed to fetch knowledge graph (${response.status})`),
      response.status
    );
  }

  return (await parseJsonResponse(response)) as KnowledgeGraphResponse;
}

export async function getSourceGraph(sessionId: string): Promise<SourceGraph> {
  const response = await apiFetch(`/research/${sessionId}/graph`, {
    headers: { Accept: "application/json" },
  });

  if (!response.ok) {
    const data = await parseJsonResponse(response).catch(() => null);
    throw new ApiError(
      extractErrorMessage(data, `Failed to fetch the source graph (${response.status})`),
      response.status
    );
  }

  return (await parseJsonResponse(response)) as SourceGraph;
}

export async function getResearchReasoning(
  sessionId: string
): Promise<ReasoningResponse> {
  const response = await apiFetch(`/research/${sessionId}/reasoning`, {
    headers: { Accept: "application/json" },
  });

  if (!response.ok) {
    const data = await parseJsonResponse(response).catch(() => null);
    throw new ApiError(
      extractErrorMessage(data, `Failed to fetch reasoning trail (${response.status})`),
      response.status
    );
  }

  return (await parseJsonResponse(response)) as ReasoningResponse;
}

/**
 * Fetch the final cited answer for a session. Resolves to null while no answer exists yet.
 */
export async function getResearchAnswer(sessionId: string): Promise<ResearchAnswer | null> {
  const response = await apiFetch(`/research/${sessionId}/answer`, {
    headers: { Accept: "application/json" },
  });

  if (response.status === 404) {
    return null;
  }

  if (!response.ok) {
    const data = await parseJsonResponse(response).catch(() => null);
    throw new ApiError(
      extractErrorMessage(data, `Failed to fetch answer (${response.status})`),
      response.status
    );
  }

  return (await parseJsonResponse(response)) as ResearchAnswer;
}

async function mentionsRequest<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await apiFetch(`/mentions${path}`, {
      ...init,
      headers: { Accept: "application/json", "Content-Type": "application/json" },
    });
  } catch {
    throw new ApiError(
      "Unable to reach the backend. Make sure the API server is running.",
      undefined,
      "offline"
    );
  }

  const data = await parseJsonResponse(response);
  if (!response.ok) {
    throw new ApiError(
      extractErrorMessage(data, `Request failed with status ${response.status}.`),
      response.status
    );
  }
  return data as T;
}

export function startMentionSearch(payload: {
  term: string;
  aliases: string[];
  about: string;
  check_meaning: boolean;
  depth: MentionDepth;
}): Promise<MentionSearch> {
  return mentionsRequest("", { method: "POST", body: JSON.stringify(payload) });
}

export function listMentionSearches(): Promise<MentionSearch[]> {
  return mentionsRequest("");
}

export function getMentionResults(searchId: string): Promise<MentionResults> {
  return mentionsRequest(`/${searchId}`);
}

export function stopMentionSearch(searchId: string): Promise<MentionSearch> {
  return mentionsRequest(`/${searchId}/stop`, { method: "POST" });
}

export function getMentionExportUrl(searchId: string): string {
  return `${getApiBaseUrl()}/api/v1/mentions/${searchId}/export.csv`;
}

async function getJson<T>(path: string): Promise<T> {
  const response = await apiFetch(path, { headers: { Accept: "application/json" } });
  const data = await parseJsonResponse(response);
  if (!response.ok) {
    throw new ApiError(extractErrorMessage(data, `Request failed with status ${response.status}.`), response.status);
  }
  return data as T;
}

export function listResearchSessions(): Promise<ResearchSession[]> {
  return getJson("/sessions");
}

export function getResearchSession(sessionId: string): Promise<ResearchSession> {
  return getJson(`/sessions/${sessionId}`);
}
