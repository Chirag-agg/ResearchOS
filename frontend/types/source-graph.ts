export interface GraphSource {
  id: string;
  url: string;
  title: string;
  site: string;
  facts: string[];
  citation: number | null;
}

export interface GraphTopic {
  id: string;
  name: string;
  description: string;
}

export interface GraphTopicLine {
  source: string;
  topic: string;
  count: number;
  sentence: string;
}

export interface GraphAgreement {
  source: string;
  target: string;
  facts: { source_fact: string; target_fact: string }[];
}

export interface SourceGraph {
  session_id: string;
  sources: GraphSource[];
  topics: GraphTopic[];
  topic_lines: GraphTopicLine[];
  links: { source: string; target: string }[];
  /** null while the facts are still being compared */
  agreements: GraphAgreement[] | null;
}
