import { Value } from './micrograd';
import { renderGraph } from './visualize';

const x1 = new Value(2.0);
const w1 = new Value(-0.3);
const x2 = new Value(1.0);
const w2 = new Value(0.5);
const b = new Value(0.4);

const out = x1.mul(w1).add(x2.mul(w2)).add(b).tanh();
out.backward();

renderGraph(out, 'neuron_graph.svg').then(() => {
  console.log('done');
});