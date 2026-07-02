/**
 * visualize.ts
 * Draws a Value's computational graph as an SVG image —
 * the TypeScript equivalent of Karpathy's draw_dot() helper.
 */

import { Value } from './micrograd';
import { instance } from '@viz-js/viz';
import * as fs from 'fs';

// ────────────────────────────────────────────────────────────
// 1. WALK THE GRAPH — same idea as Value.backward()'s topo sort,
//    but here we just collect every node and edge, no math.
// ────────────────────────────────────────────────────────────

function trace(root: Value): { nodes: Set<Value>; edges: Set<[Value, Value]> } {
  const nodes = new Set<Value>();
  const edges = new Set<[Value, Value]>();

  function build(v: Value) {
    if (!nodes.has(v)) {
      nodes.add(v);
      for (const child of v._prev) {
        edges.add([child, v]); // edge points from child -> parent (data flow direction)
        build(child);
      }
    }
  }
  build(root);
  return { nodes, edges };
}

// ────────────────────────────────────────────────────────────
// 2. CONVERT THE GRAPH INTO DOT FORMAT (Graphviz's text language)
// ────────────────────────────────────────────────────────────

let uidCounter = 0;
function idFor(v: Value, ids: Map<Value, string>): string {
  if (!ids.has(v)) ids.set(v, `n${uidCounter++}`);
  return ids.get(v)!;
}

export function toDot(root: Value): string {
  const { nodes, edges } = trace(root);
  const ids = new Map<Value, string>();

  let dot = 'digraph G {\n  rankdir=LR;\n  node [shape=record, fontsize=10, fontname="Helvetica"];\n';

  // one box per Value, showing its data and grad
  for (const v of nodes) {
    const id = idFor(v, ids);
    const label = `{ data ${v.data.toFixed(4)} | grad ${v.grad.toFixed(4)} }`;
    dot += `  ${id} [label="${label}"];\n`;

    // a small circle for the operation that created this Value (if any)
    if (v._op !== 'leaf') {
      dot += `  ${id}_op [label="${v._op}", shape=circle, fontsize=10];\n`;
      dot += `  ${id}_op -> ${id};\n`;
    }
  }

  // edges: connect each child into its parent's "op" bubble
  for (const [child, parent] of edges) {
    const childId = idFor(child, ids);
    const parentId = idFor(parent, ids);
    const target = parent._op !== 'leaf' ? `${parentId}_op` : parentId;
    dot += `  ${childId} -> ${target};\n`;
  }

  dot += '}\n';
  return dot;
}

// ────────────────────────────────────────────────────────────
// 3. RENDER DOT -> SVG (pure JS/WASM, no system Graphviz needed)
// ────────────────────────────────────────────────────────────

export async function renderGraph(root: Value, outFile = 'graph.svg'): Promise<string> {
  const dot = toDot(root);
  const viz = await instance();
  const svg = viz.renderString(dot, { format: 'svg' });
  fs.writeFileSync(outFile, svg);
  console.log(`Graph written to ${outFile}`);
  return svg;
}