// Collects mono float32 samples (the context runs at 16 kHz) and posts 250 ms chunks.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(4000);
    this.n = 0;
  }
  process(inputs, outputs) {
    const ch = inputs[0];
    if (ch && ch.length) {
      const a = ch[0], b = ch[1];
      for (let i = 0; i < a.length; i++) {
        this.buf[this.n++] = b ? (a[i] + b[i]) / 2 : a[i];
        if (this.n === this.buf.length) {
          this.port.postMessage(this.buf.slice());
          this.n = 0;
        }
      }
    }
    // pass-through so the (muted) graph keeps pulling
    if (outputs[0] && outputs[0][0] && ch && ch[0]) outputs[0][0].set(ch[0]);
    return true;
  }
}
registerProcessor("pcm-capture", PcmCapture);
