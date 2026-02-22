// Minimal N-dimensional tensor backed by flat Float64Array
// No autograd - forward/backward are done manually per layer

export class Tensor {
  constructor(shape, data = null) {
    this.shape = shape;
    this.size = shape.reduce((a, b) => a * b, 1);
    this.data = data || new Float64Array(this.size);
    this.grad = null;
  }

  // Convert multi-dim index to flat offset
  _offset(indices) {
    let off = 0;
    for (let i = 0; i < indices.length; i++) {
      off = off * this.shape[i] + indices[i];
    }
    return off;
  }

  get(...indices) {
    return this.data[this._offset(indices)];
  }

  set(value, ...indices) {
    this.data[this._offset(indices)] = value;
  }

  zeroGrad() {
    if (!this.grad) this.grad = new Float64Array(this.size);
    else this.grad.fill(0);
  }

  zero() {
    this.data.fill(0);
    return this;
  }

  fill(v) {
    this.data.fill(v);
    return this;
  }

  clone() {
    return new Tensor([...this.shape], new Float64Array(this.data));
  }

  static zeros(shape) {
    return new Tensor(shape);
  }

  static full(shape, value) {
    const t = new Tensor(shape);
    t.data.fill(value);
    return t;
  }

  static fromData(shape, data) {
    return new Tensor(shape, data instanceof Float64Array ? data : new Float64Array(data));
  }
}
