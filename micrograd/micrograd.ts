// THE Value CLASS — a number that remembers how it was made

type Op = '+' | '*' | 'tanh' | 'pow' | 'leaf';

export class Value {
  data: number;
  grad: number;
  _prev: Set<Value>;
  _op: Op;
  _backward: () => void;

  constructor(data: number, children: Value[] = [], op: Op = "leaf") {
    this.data = data;
    this.grad = 0.0;
    this._prev = new Set(children);
    this._op = op;
    this._backward = () => {}; // no-op by default (leaf nodes do nothing)
  }

  // ---- operator overloading isn't possible in TS, so we use methods ----

  add(other: Value | number): Value {
    const o = other instanceof Value ? other : new Value(other);
    const out = new Value(this.data + o.data, [this, o], "+");

    out._backward = () => {
      this.grad += out.grad; // d(out)/d(this) = 1
      o.grad += out.grad; // d(out)/d(o)    = 1
    };
    return out;
  }

  mul(other: Value | number): Value {
    const o = other instanceof Value ? other : new Value(other);
    const out = new Value(this.data * o.data, [this, o], "*");

    out._backward = () => {
      this.grad += o.data * out.grad; // d(out)/d(this) = o.data
      o.grad += this.data * out.grad; // d(out)/d(o)    = this.data
    };
    return out;
  }

  pow(exponent: number): Value {
    const out = new Value(Math.pow(this.data, exponent), [this], "pow");

    out._backward = () => {
      // d(x^n)/dx = n * x^(n-1)
      this.grad += exponent * Math.pow(this.data, exponent - 1) * out.grad;
    };
    return out;
  }

  neg(): Value {
    return this.mul(-1);
  }

  sub(other: Value | number): Value {
    const o = other instanceof Value ? other : new Value(other);
    return this.add(o.neg());
  }

  tanh(): Value {
    const t = Math.tanh(this.data);
    const out = new Value(t, [this], "tanh");

    out._backward = () => {
      // d(tanh(x))/dx = 1 - tanh(x)^2
      this.grad += (1 - t * t) * out.grad;
    };
    return out;
  }

  // BACKWARD PASS — topological sort, then apply chain rule

  backward(): void {
    const topo: Value[] = [];
    const visited = new Set<Value>();

    const buildTopo = (v: Value) => {
      if (!visited.has(v)) {
        visited.add(v);
        for (const child of v._prev) {
          buildTopo(child);
        }
        topo.push(v);
      }
    };
    buildTopo(this);

    // seed gradient: d(output)/d(output) = 1
    this.grad = 1.0;

    // walk backward through the graph (reverse topological order)
    for (let i = topo.length - 1; i >= 0; i--) {
      topo[i]._backward();
    }
  }
}

// NEURON — one unit: tanh(w·x + b)

function randomWeight(): number {
  return Math.random() * 2 - 1; // uniform between -1 and 1
}

export class Neuron {
  w: Value[];
  b: Value;

  constructor(nin: number) {
    this.w = Array.from({ length: nin }, () => new Value(randomWeight()));
    this.b = new Value(randomWeight());
  }

  call(x: Value[]): Value {
    // weighted sum: w1*x1 + w2*x2 + ... + b
    let act = this.b as Value;
    for (let i = 0; i < this.w.length; i++) {
      act = act.add(this.w[i].mul(x[i]));
    }
    return act.tanh();
  }

  parameters(): Value[] {
    return [...this.w, this.b];
  }
}


// LAYER — a collection of neurons, all seeing the same input


export class Layer {
  neurons: Neuron[];

  constructor(nin: number, nout: number) {
    this.neurons = Array.from({ length: nout }, () => new Neuron(nin));
  }

  call(x: Value[]): Value[] {
    return this.neurons.map((n) => n.call(x));
  }

  parameters(): Value[] {
    return this.neurons.flatMap((n) => n.parameters());
  }
}


//  MLP — a stack of layers (Multi-Layer Perceptron)


export class MLP {
  layers: Layer[];

  constructor(nin: number, nouts: number[]) {
    const sizes = [nin, ...nouts];
    this.layers = nouts.map((nout, i) => new Layer(sizes[i], nout));
  }

  call(x: Value[]): Value[] {
    let out = x;
    for (const layer of this.layers) {
      out = layer.call(out);
    }
    return out;
  }

  parameters(): Value[] {
    return this.layers.flatMap((l) => l.parameters());
  }
}


// TRAINING LOOP — forward, backward, update


function train() {
  const mlp = new MLP(3, [4, 4, 1]); // 3 inputs -> 4 -> 4 -> 1 output

  // toy dataset: 4 examples, 3 features each
  const xs: number[][] = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
  ];
  const ys: number[] = [1.0, -1.0, -1.0, 1.0]; // desired outputs

  for (let step = 0; step < 100; step++) {
    // ---- forward pass ----
    const ypred = xs.map((x) => mlp.call(x.map((v) => new Value(v)))[0]);

    let loss = new Value(0);
    for (let i = 0; i < ys.length; i++) {
      const diff = ypred[i].sub(ys[i]);
      loss = loss.add(diff.pow(2)); // mean squared error (sum here)
    }

    // ---- backward pass ----
    for (const p of mlp.parameters()) {
      p.grad = 0.0; // reset gradients before each backward()
    }
    loss.backward();

    // ---- update (gradient descent) ----
    const learningRate = 0.05;
    for (const p of mlp.parameters()) {
      p.data -= learningRate * p.grad;
    }

    if (step % 10 === 0) {
      console.log(`step ${step}, loss = ${loss.data.toFixed(4)}`);
    }
  }

  console.log(
    'final predictions:',
    xs.map((x) => mlp.call(x.map((v) => new Value(v)))[0].data.toFixed(3))
  );
  console.log('target:', ys);
}

train();
