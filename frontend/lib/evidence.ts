const COMMON = new Set(
  "the and for with from that this which their have has been were was are its into than then they such these those also more most can may not but between during while where when what how".split(" ")
);

function wordsOf(text: string): Set<string> {
  return new Set((text.toLowerCase().match(/[\p{L}\p{N}]{3,}/gu) ?? []).filter((word) => !COMMON.has(word)));
}

/** The sentence a citation marker belongs to: the text just before it. */
export function claimBefore(text: string): string {
  const plain = text.replace(/\[\d+\]|\*\*/g, "").trimEnd().replace(/[.!?]+$/, "");
  const sentences = plain.split(/(?<=[.!?])\s+/);
  return sentences[sentences.length - 1] ?? "";
}

/**
 * Splits a passage into sentences and says which one best supports a claim, by the words they share.
 * Returns -1 when none shares enough to point at.
 */
export function findEvidence(passage: string, claim: string): { sentences: string[]; best: number } {
  const sentences = passage.split(/(?<=[.!?])(\s+)|(\n+)/).filter((part): part is string => Boolean(part));
  const wanted = wordsOf(claim);
  let best = -1;
  let bestScore = 0;
  sentences.forEach((sentence, i) => {
    const words = wordsOf(sentence);
    let shared = 0;
    words.forEach((word) => wanted.has(word) && shared++);
    // Shared words, eased by length so a long sentence does not win just by being long
    const score = shared < 2 ? 0 : shared / Math.sqrt(words.size + 4);
    if (score > bestScore) {
      best = i;
      bestScore = score;
    }
  });
  return { sentences, best };
}
