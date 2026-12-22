export type MentionDepth = "quick" | "deep" | "max";

export interface MentionSearch {
  id: string;
  term: string;
  aliases: string[];
  depth: MentionDepth;
  state: "running" | "completed" | "failed";
  stop_reason: string | null;
  error: string | null;
  queries_run: number;
  searches_run: number;
  urls_found: number;
  urls_checked: number;
  sites_confirmed: number;
  sites_preview: number;
  engine_problems: Record<string, string>;
  created_at: string;
  finished_at: string | null;
}

export interface MentionPage {
  url: string;
  title: string;
  status: "confirmed" | "preview";
  excerpt: string;
  mention_count: number;
}

export interface MentionSite {
  site: string;
  status: "confirmed" | "preview";
  pages: MentionPage[];
}

export interface MentionResults {
  search: MentionSearch;
  sites: MentionSite[];
}

export const MENTION_DEPTHS: { id: MentionDepth; label: string; description: string }[] = [
  { id: "quick", label: "Quick", description: "Up to 40 result pages" },
  { id: "deep", label: "Deep", description: "Up to 250 result pages" },
  { id: "max", label: "Maximum", description: "Up to 1,000 result pages" },
];
