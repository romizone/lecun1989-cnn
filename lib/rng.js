// Seedable PRNG using Mulberry32 algorithm
// Provides deterministic random numbers for reproducible experiments

export class RNG {
  constructor(seed) {
    this.state = seed | 0;
  }

  // Core: Mulberry32 - returns float in [0, 1)
  random() {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  // Random integer in [0, max)
  randint(max) {
    return Math.floor(this.random() * max);
  }

  // Fisher-Yates shuffle, returns permutation of [0..n-1]
  permutation(n) {
    const arr = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = this.randint(i + 1);
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }

  // Uniform random Float64Array of given size in [lo, hi)
  uniform(lo, hi, size) {
    const arr = new Float64Array(size);
    const range = hi - lo;
    for (let i = 0; i < size; i++) {
      arr[i] = this.random() * range + lo;
    }
    return arr;
  }
}
