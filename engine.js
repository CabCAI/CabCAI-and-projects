/**
 * engine.js —— CNN-LSTM 纯 JS 前向推理（无依赖，浏览器 / Node 通用）
 *
 * 网络结构（与 action_cnn_lstm.keras 完全一致）：
 *   Conv1D(64, k=5, relu, valid) -> MaxPool(2)
 *   Conv1D(128, k=5, relu, valid) -> MaxPool(2) -> Dropout(0)
 *   LSTM(100, relu, return_sequences) -> LSTM(100, relu)
 *   Dense(64, relu) -> Dense(4, softmax)
 * 输入：64 x 6（已按训练集 mean/scale 标准化），通道顺序 Ax Ay Az Gx Gy Gz
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.ImuNet = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  function b64ToF32(str) {
    var bin = (typeof atob === 'function')
      ? atob(str)
      : Buffer.from(str, 'base64').toString('binary');
    var n = bin.length;
    var u8 = new Uint8Array(n);
    for (var i = 0; i < n; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer, 0, n / 4);
  }

  function decode(def) {
    var out = {};
    for (var k in def.w) out[k] = b64ToF32(def.w[k].b64);
    return out;
  }

  function relu(x) { return x > 0 ? x : 0; }
  function sigmoid(x) {
    if (x >= 0) { var e = Math.exp(-x); return 1 / (1 + e); }
    var e2 = Math.exp(x); return e2 / (1 + e2);
  }

  function ImuNet(def) {
    this.def = def;
    this.W = decode(def);
    this.window = def.window;
    this.features = def.features;
    this.classes = def.classes;
    this.mean = new Float32Array(def.mean);
    this.scale = new Float32Array(def.scale);
    // 形状
    this.H1 = def.w.c1_k.shape[2];   // 64
    this.H2 = def.w.c2_k.shape[2];   // 128
    this.U1 = def.w.l1_k.shape[1] / 4; // 100
    this.U2 = def.w.l2_k.shape[1] / 4; // 100
    this._h1 = new Float32Array(this.U1); this._c1 = new Float32Array(this.U1);
    this._h2 = new Float32Array(this.U2); this._c2 = new Float32Array(this.U2);
  }

  /** 用训练集的 mean/scale 做标准化（输入顺序 Ax Ay Az Gx Gy Gz，单位 mg 与 deg/s） */
  ImuNet.prototype.standardize = function (raw) {
    var n = raw.length, F = this.features, out = new Float32Array(n * F);
    for (var t = 0; t < n; t++) {
      for (var c = 0; c < F; c++) {
        var v = (raw[t][c] - this.mean[c]) / this.scale[c];
        out[t * F + c] = isFinite(v) ? v : 0;
      }
    }
    return out;
  };

  function conv1d(x, T, C, K, F, kernel, bias) {
    var n = T - K + 1, out = new Float32Array(n * F);
    for (var t = 0; t < n; t++) {
      for (var f = 0; f < F; f++) out[t * F + f] = bias[f];
      for (var k = 0; k < K; k++) {
        var xoff = (t + k) * C, koff = k * C * F;
        for (var c = 0; c < C; c++) {
          var xv = x[xoff + c];
          if (xv === 0) continue;
          var ko = koff + c * F, oo = t * F;
          for (var f2 = 0; f2 < F; f2++) out[oo + f2] += xv * kernel[ko + f2];
        }
      }
    }
    return out;
  }

  function maxpool(x, T, F) {
    var n = (T / 2) | 0, out = new Float32Array(n * F);
    for (var t = 0; t < n; t++) {
      var a = 2 * t * F, b = a + F;
      for (var f = 0; f < F; f++) {
        var m = x[a + f];
        if (x[b + f] > m) m = x[b + f];
        out[t * F + f] = m;
      }
    }
    return out;
  }

  /** Keras LSTM: gates = x·W + h·U + b，顺序 [i, f, c, o]；activation=relu，recurrent=sigmoid */
  function lstm(x, T, U, H, Wk, Uw, b, h, c, keepSeq) {
    var G = 4 * H, seq = keepSeq ? new Float32Array(T * H) : null;
    var z = new Float32Array(G);
    for (var t = 0; t < T; t++) {
      for (var g = 0; g < G; g++) z[g] = b[g];
      var xo = t * U;
      for (var i = 0; i < U; i++) {
        var xv = x[xo + i];
        if (xv === 0) continue;
        var wo = i * G;
        for (var g2 = 0; g2 < G; g2++) z[g2] += xv * Wk[wo + g2];
      }
      for (var j = 0; j < H; j++) {
        var hv = h[j];
        if (hv === 0) continue;
        var uo = j * G;
        for (var g3 = 0; g3 < G; g3++) z[g3] += hv * Uw[uo + g3];
      }
      for (var u = 0; u < H; u++) {
        var ig = sigmoid(z[u]), fg = sigmoid(z[u + H]);
        var cg = relu(z[u + 2 * H]), og = sigmoid(z[u + 3 * H]);
        var cc = fg * c[u] + ig * cg;
        c[u] = cc;
        var hh = relu(cc) * og;
        h[u] = hh;
        if (seq) seq[t * H + u] = hh;
      }
    }
    return keepSeq ? seq : h;
  }

  function dense(x, U, F, k, b, activation) {
    var out = new Float32Array(F);
    for (var f = 0; f < F; f++) {
      var s = b[f];
      for (var i = 0; i < U; i++) s += x[i] * k[i * F + f];
      out[f] = activation === 'relu' ? relu(s) : s;
    }
    return out;
  }

  /** raw: 长度 64 的 [ax,ay,az,gx,gy,gz]（mg / deg/s） -> 概率数组 */
  ImuNet.prototype.predict = function (raw) {
    var W = this.W, T = raw.length;
    var x = this.standardize(raw);

    var h1 = conv1d(x, T, this.features, 5, this.H1, W.c1_k, W.c1_b);
    for (var i = 0; i < h1.length; i++) h1[i] = relu(h1[i]);
    var p1 = maxpool(h1, T - 4, this.H1);

    var T1 = ((T - 4) / 2) | 0;
    var h2 = conv1d(p1, T1, this.H1, 5, this.H2, W.c2_k, W.c2_b);
    for (var i2 = 0; i2 < h2.length; i2++) h2[i2] = relu(h2[i2]);
    var p2 = maxpool(h2, T1 - 4, this.H2);
    var T2 = ((T1 - 4) / 2) | 0;

    this._h1.fill(0); this._c1.fill(0); this._h2.fill(0); this._c2.fill(0);
    var s1 = lstm(p2, T2, this.H2, this.U1, W.l1_k, W.l1_u, W.l1_b,
                  this._h1, this._c1, true);
    var s2 = lstm(s1, T2, this.U1, this.U2, W.l2_k, W.l2_u, W.l2_b,
                  this._h2, this._c2, false);

    var d1 = dense(s2, this.U2, this.def.w.d1_k.shape[1], W.d1_k, W.d1_b, 'relu');
    var logits = dense(d1, this.def.w.d1_k.shape[1], this.def.w.d2_k.shape[1],
                       W.d2_k, W.d2_b, 'linear');

    var mx = -Infinity, k;
    for (k = 0; k < logits.length; k++) if (logits[k] > mx) mx = logits[k];
    var sum = 0, out = new Array(logits.length);
    for (k = 0; k < logits.length; k++) { out[k] = Math.exp(logits[k] - mx); sum += out[k]; }
    for (k = 0; k < out.length; k++) out[k] /= sum;
    return out;
  };

  return ImuNet;
});
