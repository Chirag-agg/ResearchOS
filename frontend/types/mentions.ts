export type MentionDepth = "quick" | "deep" | "max";

export interface MentionSearch {
  id: string;
  term: string;
  aliases: string[];
  about: string;
  check_meaning: boolean;
  meaning_error: string | null;
  depth: MentionDepth;
  state: "running" | "completed" | "failed";
  phase: "searching" | "checking_meaning";
  stop_reason: string | null;
  error: string | null;
  queries_run: number;
  searches_run: number;
  urls_found: number;
  urls_checked: number;
  links_followed: number;
  sites_confirmed: number;
  sites_preview: number;
  sites_different: number;
  sites_meaning_checked: number;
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
  meaning: "" | "same" | "different" | "unsure";
  found_by: string;
  pages: MentionPage[];
}

export interface MentionResults {
  search: MentionSearch;
  sites: MentionSite[];
}

export const MENTION_DEPTHS: { id: MentionDepth; label: string; pages: number; description: string }[] = [
  { id: "quick", label: "Quick", pages: 40, description: "40 result pages, 300 links" },
  { id: "deep", label: "Deep", pages: 250, description: "250 result pages, 3,000 links" },
  { id: "max", label: "Maximum", pages: 1000, description: "1,000 result pages, 15,000 links" },
];
