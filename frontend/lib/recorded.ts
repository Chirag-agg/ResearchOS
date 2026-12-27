import { readFileSync } from "node:fs";
import path from "node:path";

function recordedIds(list: "sessions" | "mentions"): string[] {
  if (process.env.NEXT_PUBLIC_RECORDED !== "true") return [];
  const file = path.join(process.cwd(), `public/demo/api/v1/${list}.json`);
  return (JSON.parse(readFileSync(file, "utf8")) as { id: string }[]).map((item) => item.id);
}

/** Ids of the recorded runs, for the pages the static website needs. Build time only. */
export const recordedSessionIds = () => recordedIds("sessions");

/** The same for mention searches. An export needs at least one page, so without any there is a stand-in. */
export function recordedMentionIds(): string[] {
  const ids = recordedIds("mentions");
  return ids.length || process.env.NEXT_PUBLIC_RECORDED !== "true" ? ids : ["none"];
}
