// LeCun 1989 CNN Reproduction in Node.js
// Faithful reproduction of the network from "Backpropagation Applied to Handwritten Zip Code Recognition"
// Based on Karpathy's lecun1989-repro (Python/PyTorch)

import fs from 'fs';
import { Tensor } from './lib/tensor.js';
import { RNG } from './lib/rng.js';

// ============================================================
// H2 sparse connectivity: each filter sees only 8 of 12 input planes
// ============================================================
const H2_CONN = [
  [0, 1, 2, 3, 4, 5, 6, 7],     // filters 0-3
  [4, 5, 6, 7, 8, 9, 10, 11],   // filters 4-7
  [0, 1, 2, 3, 8, 9, 10, 11],   // filters 8-11
];

// ============================================================
// Helpers
// ============================================================

function pad2d(data, channels, h, w, pad, padValue) {
  const ph = h + 2 * pad, pw = w + 2 * pad;
  const out = new Float64Array(channels * ph * pw);
  out.fill(padValue);
  for (let c = 0; c < channels; c++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        out[(c * ph + (y + pad)) * pw + (x + pad)] = data[(c * h + y) * w + x];
      }
    }
  }
  return out;
}

function unpad2d(data, channels, h, w, pad) {
  const oh = h - 2 * pad, ow = w - 2 * pad;
  const out = new Float64Array(channels * oh * ow);
  for (let c = 0; c < channels; c++) {
    for (let y = 0; y < oh; y++) {
      for (let x = 0; x < ow; x++) {
        out[(c * oh + y) * ow + x] = data[(c * h + (y + pad)) * w + (x + pad)];
      }
    }
  }
  return out;
}

// Weight initialization: U[-2.4/sqrt(fan_in), +2.4/sqrt(fan_in)]
function winit(rng, fanIn, shape) {
  const bound = 2.4 / Math.sqrt(fanIn);
  const size = shape.reduce((a, b) => a * b, 1);
  const data = rng.uniform(-bound, bound, size);
  return Tensor.fromData(shape, data);
}

// ============================================================
// Load preprocessed data
// ============================================================
function loadData() {
  function parse(filepath) {
    const buf = fs.readFileSync(filepath);
    const n = buf.readUInt32LE(0);
    const floats = new Float64Array(buf.buffer, buf.byteOffset + 8, n * 266);
    const X = [];
    const Y = [];
    for (let i = 0; i < n; i++) {
      const off = i * 266;
      X.push(floats.slice(off, off + 256));
      Y.push(floats.slice(off + 256, off + 266));
    }
    return { X, Y };
  }

  const train = parse('./data/train1989.bin');
  const test = parse('./data/test1989.bin');
  return { Xtr: train.X, Ytr: train.Y, Xte: test.X, Yte: test.Y };
}

// ============================================================
// Forward pass
// ============================================================
function forward(input, params) {
  const [H1w, H1b, H2w, H2b, H3w, H3b, outw, outb] = params;

  // --- H1: pad input [1,16,16] -> [1,20,20], Conv 12x1x5x5, stride 2 -> [12,8,8], tanh ---
  const x0_padded = pad2d(input, 1, 16, 16, 2, -1.0); // [1, 20, 20]

  const h1_pre = new Float64Array(12 * 8 * 8);
  for (let f = 0; f < 12; f++) {
    for (let oy = 0; oy < 8; oy++) {
      for (let ox = 0; ox < 8; ox++) {
        let sum = 0;
        for (let ky = 0; ky < 5; ky++) {
          for (let kx = 0; kx < 5; kx++) {
            sum += x0_padded[(oy * 2 + ky) * 20 + (ox * 2 + kx)]
                 * H1w.data[(f * 25) + ky * 5 + kx];
          }
        }
        const idx = (f * 8 + oy) * 8 + ox;
        h1_pre[idx] = sum + H1b.data[idx];
      }
    }
  }

  const h1 = new Float64Array(768);
  for (let i = 0; i < 768; i++) h1[i] = Math.tanh(h1_pre[i]);

  // --- H2: pad h1 [12,8,8] -> [12,12,12], Sparse Conv 12x8x5x5, stride 2 -> [12,4,4], tanh ---
  const h1_padded = pad2d(h1, 12, 8, 8, 2, -1.0); // [12, 12, 12]

  const h2_pre = new Float64Array(12 * 4 * 4);
  for (let group = 0; group < 3; group++) {
    const inPlanes = H2_CONN[group];
    for (let fi = 0; fi < 4; fi++) {
      const f = group * 4 + fi;
      for (let oy = 0; oy < 4; oy++) {
        for (let ox = 0; ox < 4; ox++) {
          let sum = 0;
          for (let ci = 0; ci < 8; ci++) {
            const c = inPlanes[ci];
            for (let ky = 0; ky < 5; ky++) {
              for (let kx = 0; kx < 5; kx++) {
                sum += h1_padded[(c * 12 + oy * 2 + ky) * 12 + (ox * 2 + kx)]
                     * H2w.data[((f * 8 + ci) * 5 + ky) * 5 + kx];
              }
            }
          }
          const idx = (f * 4 + oy) * 4 + ox;
          h2_pre[idx] = sum + H2b.data[idx];
        }
      }
    }
  }

  const h2 = new Float64Array(192);
  for (let i = 0; i < 192; i++) h2[i] = Math.tanh(h2_pre[i]);

  // --- H3: FC 192->30, tanh ---
  const h3_pre = new Float64Array(30);
  for (let j = 0; j < 30; j++) {
    let sum = 0;
    for (let i = 0; i < 192; i++) {
      sum += h2[i] * H3w.data[i * 30 + j];
    }
    h3_pre[j] = sum + H3b.data[j];
  }

  const h3 = new Float64Array(30);
  for (let i = 0; i < 30; i++) h3[i] = Math.tanh(h3_pre[i]);

  // --- Output: FC 30->10, tanh ---
  const out_pre = new Float64Array(10);
  for (let j = 0; j < 10; j++) {
    let sum = 0;
    for (let i = 0; i < 30; i++) {
      sum += h3[i] * outw.data[i * 10 + j];
    }
    out_pre[j] = sum + outb.data[j];
  }

  const out = new Float64Array(10);
  for (let i = 0; i < 10; i++) out[i] = Math.tanh(out_pre[i]);

  return {
    out,
    cache: { x0_padded, h1_pre, h1, h1_padded, h2_pre, h2, h3_pre, h3, out_pre }
  };
}

// ============================================================
// Backward pass
// ============================================================
function backward(target, result, params) {
  const [H1w, H1b, H2w, H2b, H3w, H3b, outw, outb] = params;
  const { out, cache } = result;

  // --- Loss gradient: MSE = mean((y - yhat)^2) ---
  // dL/dyhat_j = 2 * (yhat_j - y_j) / 10
  const dout = new Float64Array(10);
  for (let j = 0; j < 10; j++) {
    dout[j] = 2.0 * (out[j] - target[j]) / 10.0;
  }

  // --- Output layer backward ---
  const dout_pre = new Float64Array(10);
  for (let j = 0; j < 10; j++) {
    dout_pre[j] = dout[j] * (1.0 - out[j] * out[j]);
  }

  // outw grad: dw[i,j] = h3[i] * dout_pre[j]
  for (let i = 0; i < 30; i++) {
    for (let j = 0; j < 10; j++) {
      outw.grad[i * 10 + j] += cache.h3[i] * dout_pre[j];
    }
  }
  // outb grad
  for (let j = 0; j < 10; j++) {
    outb.grad[j] += dout_pre[j];
  }

  // dh3
  const dh3 = new Float64Array(30);
  for (let i = 0; i < 30; i++) {
    let sum = 0;
    for (let j = 0; j < 10; j++) {
      sum += outw.data[i * 10 + j] * dout_pre[j];
    }
    dh3[i] = sum;
  }

  // --- H3 backward ---
  const dh3_pre = new Float64Array(30);
  for (let j = 0; j < 30; j++) {
    dh3_pre[j] = dh3[j] * (1.0 - cache.h3[j] * cache.h3[j]);
  }

  for (let i = 0; i < 192; i++) {
    for (let j = 0; j < 30; j++) {
      H3w.grad[i * 30 + j] += cache.h2[i] * dh3_pre[j];
    }
  }
  for (let j = 0; j < 30; j++) {
    H3b.grad[j] += dh3_pre[j];
  }

  const dh2 = new Float64Array(192);
  for (let i = 0; i < 192; i++) {
    let sum = 0;
    for (let j = 0; j < 30; j++) {
      sum += H3w.data[i * 30 + j] * dh3_pre[j];
    }
    dh2[i] = sum;
  }

  // --- H2 backward (sparse conv) ---
  const dh2_pre = new Float64Array(192);
  for (let k = 0; k < 192; k++) {
    dh2_pre[k] = dh2[k] * (1.0 - cache.h2[k] * cache.h2[k]);
  }

  const dh1_padded = new Float64Array(12 * 12 * 12);

  for (let group = 0; group < 3; group++) {
    const inPlanes = H2_CONN[group];
    for (let fi = 0; fi < 4; fi++) {
      const f = group * 4 + fi;
      for (let oy = 0; oy < 4; oy++) {
        for (let ox = 0; ox < 4; ox++) {
          const d = dh2_pre[(f * 4 + oy) * 4 + ox];

          // Bias gradient (per-unit)
          H2b.grad[(f * 4 + oy) * 4 + ox] += d;

          for (let ci = 0; ci < 8; ci++) {
            const c = inPlanes[ci];
            for (let ky = 0; ky < 5; ky++) {
              for (let kx = 0; kx < 5; kx++) {
                const iy = oy * 2 + ky;
                const ix = ox * 2 + kx;
                const inp = cache.h1_padded[(c * 12 + iy) * 12 + ix];
                const wIdx = ((f * 8 + ci) * 5 + ky) * 5 + kx;
                // Weight gradient
                H2w.grad[wIdx] += inp * d;
                // Input gradient
                dh1_padded[(c * 12 + iy) * 12 + ix] += H2w.data[wIdx] * d;
              }
            }
          }
        }
      }
    }
  }

  // Strip padding [12,12,12] -> [12,8,8]
  const dh1 = unpad2d(dh1_padded, 12, 12, 12, 2);

  // --- H1 backward ---
  const dh1_pre = new Float64Array(768);
  for (let k = 0; k < 768; k++) {
    dh1_pre[k] = dh1[k] * (1.0 - cache.h1[k] * cache.h1[k]);
  }

  for (let f = 0; f < 12; f++) {
    for (let oy = 0; oy < 8; oy++) {
      for (let ox = 0; ox < 8; ox++) {
        const d = dh1_pre[(f * 8 + oy) * 8 + ox];

        // Bias gradient (per-unit)
        H1b.grad[(f * 8 + oy) * 8 + ox] += d;

        // Weight gradient
        for (let ky = 0; ky < 5; ky++) {
          for (let kx = 0; kx < 5; kx++) {
            H1w.grad[f * 25 + ky * 5 + kx] +=
              cache.x0_padded[(oy * 2 + ky) * 20 + (ox * 2 + kx)] * d;
          }
        }
      }
    }
  }
}

// ============================================================
// Evaluation
// ============================================================
function evalSplit(name, X, Y, params) {
  let totalLoss = 0;
  let misses = 0;
  const n = X.length;

  for (let i = 0; i < n; i++) {
    const { out } = forward(X[i], params);

    // MSE loss
    let sampleLoss = 0;
    for (let j = 0; j < 10; j++) {
      const diff = Y[i][j] - out[j];
      sampleLoss += diff * diff;
    }
    totalLoss += sampleLoss / 10.0;

    // Classification
    let predIdx = 0, trueIdx = 0;
    let predMax = -Infinity, trueMax = -Infinity;
    for (let j = 0; j < 10; j++) {
      if (out[j] > predMax) { predMax = out[j]; predIdx = j; }
      if (Y[i][j] > trueMax) { trueMax = Y[i][j]; trueIdx = j; }
    }
    if (predIdx !== trueIdx) misses++;
  }

  const avgLoss = totalLoss / n;
  const errPct = (misses / n) * 100;
  console.log(`  ${name.padEnd(5)} | loss ${avgLoss.toExponential(4)} | error ${errPct.toFixed(2)}% | misses: ${misses}`);
}

// ============================================================
// Main training loop
// ============================================================
function main() {
  console.log('LeCun 1989 CNN - Node.js Reproduction');
  console.log('=====================================\n');

  // Load data
  console.log('Loading preprocessed data...');
  const { Xtr, Ytr, Xte, Yte } = loadData();
  console.log(`  Train: ${Xtr.length} samples`);
  console.log(`  Test:  ${Xte.length} samples\n`);

  // Initialize network parameters
  const rng = new RNG(1337);

  const H1w = winit(rng, 25, [12, 1, 5, 5]);       // 300 weights
  const H1b = Tensor.zeros([12, 8, 8]);             // 768 biases (per-unit)
  const H2w = winit(rng, 200, [12, 8, 5, 5]);       // 2400 weights
  const H2b = Tensor.zeros([12, 4, 4]);             // 192 biases (per-unit)
  const H3w = winit(rng, 192, [192, 30]);            // 5760 weights
  const H3b = Tensor.zeros([30]);                    // 30 biases
  const outw = winit(rng, 30, [30, 10]);             // 300 weights
  const outb = Tensor.full([10], -1.0);              // 10 biases, init to -1

  const params = [H1w, H1b, H2w, H2b, H3w, H3b, outw, outb];

  // Count parameters
  const totalParams = params.reduce((s, p) => s + p.size, 0);
  console.log(`Network: ${totalParams} parameters\n`);

  // Training
  const lr = 0.03;
  const epochs = 23;

  console.log(`Training: ${epochs} epochs, lr=${lr}, SGD batch_size=1`);
  console.log('─'.repeat(60));

  for (let epoch = 0; epoch < epochs; epoch++) {
    const epochStart = Date.now();

    // Train one epoch (batch size 1, constant order)
    for (let step = 0; step < Xtr.length; step++) {
      // Zero gradients
      for (const p of params) p.zeroGrad();

      // Forward
      const result = forward(Xtr[step], params);

      // Backward
      backward(Ytr[step], result, params);

      // SGD update
      for (const p of params) {
        for (let i = 0; i < p.size; i++) {
          p.data[i] -= lr * p.grad[i];
        }
      }
    }

    const elapsed = ((Date.now() - epochStart) / 1000).toFixed(1);

    // Evaluate
    console.log(`\nEpoch ${epoch + 1}/${epochs} (${elapsed}s):`);
    evalSplit('train', Xtr, Ytr, params);
    evalSplit('test', Xte, Yte, params);
  }

  console.log('\n' + '─'.repeat(60));
  console.log('Training complete!');

  // Save weights for web UI inference
  const weightsPath = './data/weights.json';
  const weights = {};
  const names = ['H1w', 'H1b', 'H2w', 'H2b', 'H3w', 'H3b', 'outw', 'outb'];
  for (let i = 0; i < params.length; i++) {
    weights[names[i]] = {
      shape: params[i].shape,
      data: Array.from(params[i].data)
    };
  }
  fs.writeFileSync(weightsPath, JSON.stringify(weights));
  console.log(`\nWeights saved to ${weightsPath}`);
}

main();
