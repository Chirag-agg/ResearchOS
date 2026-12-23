export interface LayoutNode {
  id: string;
  width: number;
  height: number;
}

export interface LayoutLine {
  from: string;
  to: string;
  /** Pulls the two closer together */
  strength: number;
}

export interface Point {
  x: number;
  y: number;
}

const STEPS = 320;
const GAP_X = 14;
const GAP_Y = 9;

/** The same id always gives the same number from 0 to 1, so a graph looks the same every time. */
function seeded(id: string, salt: number): number {
  let hash = 2166136261 ^ salt;
  for (let i = 0; i < id.length; i++) hash = Math.imul(hash ^ id.charCodeAt(i), 16777619);
  return ((hash ^ (hash >>> 15)) >>> 0) / 4294967296;
}

/**
 * Places the names so that connected ones are near each other and none overlap. Lines pull, names push
 * apart, and the result fills the given area. Known positions are the starting point, so a graph that
 * grows does not jump about.
 */
export function layoutGraph(
  nodes: LayoutNode[],
  lines: LayoutLine[],
  width: number,
  height: number,
  known: Map<string, Point> = new Map()
): Map<string, Point> {
  const index = new Map(nodes.map((node, i) => [node.id, i]));
  const x = nodes.map((n) => known.get(n.id)?.x ?? width * (0.2 + 0.6 * seeded(n.id, 1)));
  const y = nodes.map((n) => known.get(n.id)?.y ?? height * (0.2 + 0.6 * seeded(n.id, 2)));
  const links = lines.flatMap((line) => {
    const a = index.get(line.from);
    const b = index.get(line.to);
    return a === undefined || b === undefined ? [] : [{ a, b, strength: line.strength }];
  });
  const degree = nodes.map(() => 1);
  links.forEach(({ a, b }) => {
    degree[a]++;
    degree[b]++;
  });
  const spread = Math.sqrt((width * height) / Math.max(1, nodes.length));

  for (let step = 0; step < STEPS; step++) {
    const heat = 1 - step / STEPS;
    const dx = nodes.map(() => 0);
    const dy = nodes.map(() => 0);

    for (const { a, b, strength } of links) {
      const vx = x[b] - x[a];
      const vy = y[b] - y[a];
      const distance = Math.hypot(vx, vy) || 1;
      const pull = ((distance - spread * 0.8) / distance) * 0.09 * strength;
      dx[a] += (vx * pull) / Math.sqrt(degree[a]);
      dy[a] += (vy * pull) / Math.sqrt(degree[a]);
      dx[b] -= (vx * pull) / Math.sqrt(degree[b]);
      dy[b] -= (vy * pull) / Math.sqrt(degree[b]);
    }
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const vx = x[j] - x[i] || 0.01;
        // Names are wide, so distance up and down counts for more
        const vy = (y[j] - y[i] || 0.01) * 1.6;
        const push = Math.min(12, ((spread * spread) / (vx * vx + vy * vy)) * 1.1);
        const distance = Math.hypot(vx, vy);
        dx[i] -= (vx / distance) * push;
        dy[i] -= (vy / distance) * push;
        dx[j] += (vx / distance) * push;
        dy[j] += (vy / distance) * push;
      }
    }
    for (let i = 0; i < nodes.length; i++) {
      x[i] += Math.max(-24, Math.min(24, dx[i])) * heat + (width / 2 - x[i]) * 0.004;
      y[i] += Math.max(-24, Math.min(24, dy[i])) * heat + (height / 2 - y[i]) * 0.004;
    }
    if (step > STEPS * 0.45) separate(nodes, x, y, width, height, 1);
  }
  stretch(nodes, x, y, width, height);
  separate(nodes, x, y, width, height, 150);
  return new Map(nodes.map((node, i) => [node.id, { x: x[i], y: y[i] }]));
}

/** Scales the middle of the graph up or down to fill the area. */
function stretch(nodes: LayoutNode[], x: number[], y: number[], width: number, height: number) {
  if (nodes.length < 2) return;
  const fit = (values: number[], sizes: number[], room: number) => {
    // By rank as much as by distance, so a few far names do not squeeze the rest into the middle
    const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
    const rank = new Map(order.map((i, r) => [i, r / (order.length - 1)]));
    const low = Math.min(...values);
    const range = Math.max(1, Math.max(...values) - low);
    values.forEach((v, i) => {
      const share = 0.5 * ((v - low) / range) + 0.5 * rank.get(i)!;
      values[i] = sizes[i] / 2 + share * (room - sizes[i]);
    });
  };
  fit(x, nodes.map((n) => n.width), width);
  fit(y, nodes.map((n) => n.height), height);
}

function separate(nodes: LayoutNode[], x: number[], y: number[], width: number, height: number, rounds: number) {
  for (let round = 0; round < rounds; round++) {
    let moved = false;
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const overlapX = (nodes[i].width + nodes[j].width) / 2 + GAP_X - Math.abs(x[j] - x[i]);
        const overlapY = (nodes[i].height + nodes[j].height) / 2 + GAP_Y - Math.abs(y[j] - y[i]);
        if (overlapX <= 0 || overlapY <= 0) continue;
        moved = true;
        if (overlapY < overlapX) {
          const shift = (overlapY / 2) * (y[j] >= y[i] ? 1 : -1);
          y[i] -= shift;
          y[j] += shift;
        } else {
          const shift = (overlapX / 2) * (x[j] >= x[i] ? 1 : -1);
          x[i] -= shift;
          x[j] += shift;
        }
      }
    }
    for (let i = 0; i < nodes.length; i++) {
      x[i] = Math.max(nodes[i].width / 2, Math.min(width - nodes[i].width / 2, x[i]));
      y[i] = Math.max(nodes[i].height / 2, Math.min(height - nodes[i].height / 2, y[i]));
    }
    if (!moved) break;
  }
}
