/**
 * pipeline.js —— 与 DOM 无关的实时推理管线（Node 可测）
 *   重采样 -> 滑窗 -> 静止判定(启发式) -> 神经网络 -> 概率平滑 -> 跌倒迟滞判定
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Pipe = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  /** 把设备上报的、时间间隔不均匀的样本，线性插值成固定 fs 的等间隔序列 */
  function Resampler(fs) {
    this.fs = fs;
    this.period = 1000 / fs;
    this.prev = null;
    this.tNext = null;
  }
  Resampler.prototype.reset = function () { this.prev = null; this.tNext = null; };
  Resampler.prototype.push = function (t, s) {
    var out = [];
    if (!this.prev) {
      this.prev = { t: t, s: s.slice() };
      this.tNext = t + this.period;
      return out;
    }
    var gap = t - this.prev.t;
    if (gap <= 0) return out;
    if (gap > 2000) { this.prev = { t: t, s: s.slice() }; this.tNext = t + this.period; return out; }
    while (this.tNext <= t) {
      var a = (this.tNext - this.prev.t) / gap;
      var v = new Array(s.length);
      for (var i = 0; i < s.length; i++) v[i] = this.prev.s[i] + (s[i] - this.prev.s[i]) * a;
      out.push(v);
      this.tNext += this.period;
    }
    this.prev = { t: t, s: s.slice() };
    return out;
  };

  /** 定长滑动窗口 */
  function Window(size, channels) {
    this.size = size;
    this.channels = channels;
    this.buf = [];
  }
  Window.prototype.push = function (s) {
    this.buf.push(s);
    if (this.buf.length > this.size) this.buf.shift();
    return this.buf.length === this.size;
  };
  Window.prototype.reset = function () { this.buf = []; };
  Window.prototype.data = function () { return this.buf; };

  /** 静止 / 站立判定：4 个动作里没有"静止"类，必须靠启发式兜住，否则站着会被判成某个动作 */
  function detectIdle(win) {
    var n = win.length, i, c;
    var magSum = 0, magSq = 0, gSum = 0;
    for (i = 0; i < n; i++) {
      var ax = win[i][0], ay = win[i][1], az = win[i][2];
      var gx = win[i][3], gy = win[i][4], gz = win[i][5];
      var m = Math.sqrt(ax * ax + ay * ay + az * az);
      magSum += m; magSq += m * m;
      gSum += Math.sqrt(gx * gx + gy * gy + gz * gz);
    }
    var mean = magSum / n;
    var std = Math.sqrt(Math.max(0, magSq / n - mean * mean));
    var gyro = gSum / n;
    // 训练数据的 1 g ≈ 1420（标定后手机也在这个量级），模长范围放宽到 700~1900
    var idle = std < 30 && gyro < 20 && mean > 700 && mean < 1900;
    return { idle: idle, accStd: std, gyroMean: gyro, accMean: mean };
  }

  /**
   * 概率平滑 + 跌倒迟滞判定
   *   smooth: 指数平滑系数（越大越跟手）
   *   thr:    跌倒概率阈值（fwd+bwd 之和）
   *   need:   连续多少次超阈值才报警（防抖）
   */
  function Decider(opt) {
    opt = opt || {};
    this.smooth = opt.smooth != null ? opt.smooth : 0.35;
    this.thr = opt.thr != null ? opt.thr : 0.6;
    this.need = opt.need != null ? opt.need : 3;
    this.fallIdx = opt.fallIdx || [0, 1];
    this.ema = null;
    this.hits = 0;
    this.armed = true;
  }
  Decider.prototype.reset = function () {
    this.ema = null; this.hits = 0; this.armed = true;
  };
  Decider.prototype.update = function (probs, idle, now) {
    var i;
    if (!this.ema) { this.ema = probs.slice(); }
    else {
      for (i = 0; i < probs.length; i++) {
        this.ema[i] = this.smooth * probs[i] + (1 - this.smooth) * this.ema[i];
      }
    }
    var pFall = 0;
    for (i = 0; i < this.fallIdx.length; i++) pFall += this.ema[this.fallIdx[i]] || 0;
    var fire = false;

    if (idle) {
      this.hits = 0;
    } else if (pFall >= this.thr) {
      this.hits++;
      if (this.hits >= this.need && this.armed) {
        fire = true;
        this.armed = false;
      }
    } else {
      this.hits = Math.max(0, this.hits - 1);
    }
    // 只有明确回到"非跌倒"状态才允许再次报警，避免躺着被反复触发
    if (this.armed === false && this.hits === 0 && pFall < this.thr * 0.8) this.armed = true;
    return { probs: this.ema.slice(), pFall: pFall, fire: fire, hits: this.hits };
  };

  /** 把一次完整监测串起来：raw 样本 -> 决策 */
  function Monitor(net, opt) {
    opt = opt || {};
    this.net = net;
    this.fs = opt.fs || 50;
    this.hop = opt.hop || Math.round(this.fs / 6.25); // 约每 160ms 推理一次
    this.resampler = new Resampler(this.fs);
    this.window = new Window(net.window, net.features);
    this.decider = new Decider(opt);
    this.n = 0;
    this.lastPred = null;
  }
  Monitor.prototype.setFs = function (fs) {
    this.fs = fs;
    this.hop = Math.max(1, Math.round(fs / 6.25));
    this.resampler = new Resampler(fs);
    this.window.reset();
    this.decider.reset();
    this.n = 0;
  };
  Monitor.prototype.push = function (t, s) {
    var res = this.resampler.push(t, s), out = [];
    for (var i = 0; i < res.length; i++) {
      var ready = this.window.push(res[i]);
      this.n++;
      if (ready && this.n % this.hop === 0) {
        var win = this.window.data();
        var info = detectIdle(win);
        var probs = this.net.predict(win);
        var d = this.decider.update(probs, info.idle, t);
        d.idle = info.idle;
        d.idleInfo = info;
        d.probsRaw = probs;
        d.t = t;
        this.lastPred = d;
        out.push(d);
      }
    }
    return out;
  };

  return { Resampler: Resampler, Window: Window, Decider: Decider, Monitor: Monitor, detectIdle: detectIdle };
});
