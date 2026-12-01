/* app.js —— 界面逻辑：数据源接入、实时渲染、报警、采集、标定 */
(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };

  var CFG = {
    fs: 50, thr: 0.60, need: 3, smooth: 0.35,
    accScale: 1.42, gyroScale: 10.0, axisMap: 'xyz',
    useBias: true, gyroBias: [0, 0, 0],
    refMag: 1420, wake: false
  };

  var COLORS = ['#ff4d4f', '#ff7a45', '#34d399', '#fbbf24', '#7c8ca3', '#a78bfa', '#22d3ee', '#f472b6'];
  var ICON_BY_KEY = { fall: '🤕', walk: '🚶', run: '🏃', idle: '🧍', other: '❓' };
  var HIST_SEC = 12;

  var net = null, monitor = null;
  var running = false, source = 'sensor';
  var hist = { acc: [], gyr: [] };
  var lastDecision = null, latAvg = 0, latN = 0;
  var alarmActive = false, alarmTimer = null, alarmCount = 15;

  /* ---------------- 初始化 ---------------- */
  function init() {
    if (!window.__MODEL__ || typeof window.ImuNet !== 'function' || typeof window.Pipe !== 'object') {
      badgeModel('缺少文件', false);
      return;
    }
    net = new window.ImuNet(window.__MODEL__);
    buildBars();
    monitor = new window.Pipe.Monitor(net, {
      fs: CFG.fs, thr: CFG.thr, need: CFG.need, smooth: CFG.smooth, fallIdx: net.fallIdx
    });
    badgeModel('模型就绪 · ' + net.classes.length + ' 类', true);
    bindUI();
    resizeCanvas();
    requestAnimationFrame(loop);
    log('模型已加载（' + net.window + '×' + net.features + ' 输入，' + net.classes.length + ' 分类 CNN-LSTM）', 'ok');
  }

  function classKey(name) {
    if (/跌倒/.test(name)) return 'fall';
    if (/走/.test(name)) return 'walk';
    if (/跑/.test(name)) return 'run';
    if (/静止|站|坐|躺|闲置/.test(name)) return 'idle';
    return 'other';
  }

  function buildBars() {
    net.classes = net.classes || ['向前跌倒', '向后跌倒', '走路', '跑步'];
    net.classKey = net.classes.map(classKey);
    net.fallIdx = net.classKey.map(function (k, i) { return k === 'fall' ? i : -1; })
      .filter(function (i) { return i >= 0; });
    if (!net.fallIdx.length) net.fallIdx = [0];
    net._bars = [];
    var box = $('bars');
    box.innerHTML = '';
    net.classes.forEach(function (name, i) {
      var row = document.createElement('div');
      row.className = 'bar-row';
      row.innerHTML = '<span class="lb"></span>' +
        '<span class="bar-track"><span class="bar-fill" style="background:' + COLORS[i % COLORS.length] + '"></span></span>' +
        '<span class="vl">0%</span>';
      row.querySelector('.lb').textContent = name;
      box.appendChild(row);
      net._bars.push(row);
    });
  }

  function badgeModel(text, on) {
    var t = $('badgeModelText');
    if (t) t.textContent = text;
    var p = $('badgeModel');
    if (p) p.classList.toggle('on', !!on);
  }

  /* ---------------- UI 绑定 ---------------- */
  function bindUI() {
    // 底部 Tab 切换
    $('tabbar').addEventListener('click', function (e) {
      var b = e.target.closest('.tab');
      if (!b) return;
      var name = b.dataset.tab;
      [].forEach.call(this.querySelectorAll('.tab'), function (t) {
        t.classList.toggle('active', t === b);
      });
      [].forEach.call(document.querySelectorAll('.view'), function (v) {
        v.classList.toggle('active', v.id === 'view-' + name);
      });
      $('main').scrollTop = 0;
      if (name === 'monitor') setTimeout(resizeCanvas, 40);
    });

    $('srcSeg').addEventListener('click', function (e) {
      var b = e.target.closest('button[data-src]');
      if (!b || running) return;
      source = b.dataset.src;
      [].forEach.call(this.querySelectorAll('button'), function (x) {
        x.classList.toggle('active', x === b);
      });
      $('replayBar').style.display = source === 'replay' ? 'flex' : 'none';
      $('startBtn').textContent = source === 'replay' ? '▶ 播放回放' : '▶ 开始监测';
    });

    $('startBtn').addEventListener('click', start);
    $('stopBtn').addEventListener('click', function () { stop(); });

    $('fsSel').addEventListener('change', function () {
      CFG.fs = Number(this.value);
      $('badgeFsText').textContent = CFG.fs + ' Hz';
      if (monitor) {
        monitor.setFs(CFG.fs);
        applyParams();
      }
      hist.acc = []; hist.gyr = [];
      log('采样率切换为 ' + CFG.fs + ' Hz（窗口时长 ' + (64 / CFG.fs).toFixed(2) + ' s）');
    });

    $('thrRange').addEventListener('input', function () {
      CFG.thr = Number(this.value) / 100;
      $('thrVal').textContent = CFG.thr.toFixed(2);
      applyParams();
    });
    $('needRange').addEventListener('input', function () {
      CFG.need = Number(this.value);
      $('needVal').textContent = CFG.need;
      applyParams();
    });
    $('smoothRange').addEventListener('input', function () {
      CFG.smooth = Number(this.value) / 100;
      $('smoothVal').textContent = CFG.smooth.toFixed(2);
      applyParams();
    });

    $('accScale').addEventListener('change', function () {
      CFG.accScale = clampNum(Number(this.value), 0.2, 3, 1);
    });
    $('gyroScale').addEventListener('change', function () {
      CFG.gyroScale = clampNum(Number(this.value), 0.1, 30, 10);
    });
    $('axisMap').addEventListener('change', function () { CFG.axisMap = this.value; });
    $('biasChk').addEventListener('change', function () { CFG.useBias = this.checked; });

    $('calibBtn').addEventListener('click', calibrate);

    $('pickBtn').addEventListener('click', function () { $('fileInput').click(); });
    $('fileInput').addEventListener('change', onFilesChosen);

    $('recBtn').addEventListener('click', toggleRecord);
    $('expBtn').addEventListener('click', exportRecord);
    $('clearLog').addEventListener('click', function () {
      $('logList').innerHTML = '';
    });

    $('btnImOk').addEventListener('click', function () { closeAlarm('我没事，已取消', 'ok'); });
    $('btnHelp').addEventListener('click', function () { escalate(); });

    var wake = $('wakeChk');
    if (wake) wake.addEventListener('change', function () {
      if (this.checked && !('wakeLock' in navigator)) {
        this.checked = false;
        CFG.wake = false;
        toast('当前浏览器不支持屏幕常亮（iOS Safari 暂不支持，可手动关闭自动锁屏）');
        return;
      }
      CFG.wake = this.checked;
      applyWakeLock();
    });

    window.addEventListener('resize', resizeCanvas);
    window.addEventListener('orientationchange', function () { setTimeout(resizeCanvas, 250); });
    document.addEventListener('visibilitychange', function () {
      if (document.hidden && running && (source === 'sensor' || source === 'demo')) {
        log('页面进入后台，浏览器可能暂停传感器与定时器');
      }
      if (!document.hidden) applyWakeLock();
    });
  }

  /* 监测时保持屏幕常亮（手机端很关键，锁屏会停掉传感器） */
  var wakeLock = null;
  function applyWakeLock() {
    if (!('wakeLock' in navigator)) return;
    if (CFG.wake && running) {
      if (wakeLock) return;
      navigator.wakeLock.request('screen').then(function (w) {
        wakeLock = w;
        w.addEventListener('release', function () { wakeLock = null; });
      }).catch(function () {});
    } else if (wakeLock) {
      try { wakeLock.release(); } catch (e) {}
      wakeLock = null;
    }
  }

  function applyParams() {
    if (!monitor) return;
    monitor.decider.thr = CFG.thr;
    monitor.decider.need = CFG.need;
    monitor.decider.smooth = CFG.smooth;
  }

  function clampNum(v, lo, hi, dflt) {
    if (!isFinite(v)) return dflt;
    return Math.min(hi, Math.max(lo, v));
  }

  /* ---------------- 启动 / 停止 ---------------- */
  function start() {
    if (running) return;
    if (!monitor) { toast('模型未加载'); return; }

    try {
      if (source === 'sensor') startSensor();
      else if (source === 'replay') startReplay();
      else startDemo();
    } catch (err) {
      console.error(err);
      toast('启动失败：' + err.message);
      return;
    }
    running = true;
    applyWakeLock();
    $('startBtn').disabled = true;
    $('stopBtn').disabled = false;
    $('recBtn').disabled = false;
    $('badgeFs').classList.add('on');
    log('开始监测（' + ({ sensor: '手机传感器', replay: '回放数据', demo: '演示模式' })[source] + '，' + CFG.fs + ' Hz）');
  }

  function stop() {
    running = false;
    applyWakeLock();
    $('startBtn').disabled = false;
    $('stopBtn').disabled = true;
    $('recBtn').disabled = true;
    $('badgeFs').classList.remove('on');
    stopSensor();
    stopReplay();
    stopDemo();
    if (recording) finishRecord(false);
    resetState();
    log('已停止');
  }

  function resetState() {
    lastDecision = null;
    hist.acc = []; hist.gyr = [];
    if (monitor) { monitor.window.reset(); monitor.decider.reset(); }
    $('stateBox').dataset.k = 'none';
    $('stateIcon').textContent = '⏸';
    $('stateName').textContent = '未开始';
    $('stateHint').textContent = '选择数据源后点击开始';
    setBars([0, 0, 0, 0]);
  }

  /* ---------------- 数据源：手机传感器 ---------------- */
  var motionHandler = null;

  function startSensor() {
    if (typeof DeviceMotionEvent === 'undefined') {
      throw new Error('本浏览器不支持 DeviceMotion（请用手机 Chrome/Safari，并通过 http://localhost 或 HTTPS 打开）');
    }
    var go = function () {
      motionHandler = function (e) { onMotion(e); };
      window.addEventListener('devicemotion', motionHandler, false);
      log('已订阅 devicemotion，请保持页面在前台');
      setTimeout(function () {
        if (running && !lastDecision) {
          toast('3 秒内没有收到传感器数据：请确认设备有运动传感器，并用 localhost / HTTPS 打开');
        }
      }, 3000);
    };
    if (typeof DeviceMotionEvent.requestPermission === 'function') {
      DeviceMotionEvent.requestPermission().then(function (res) {
        if (res !== 'granted') { toast('未获得运动传感器权限'); return; }
        go();
      }).catch(function (err) { toast('权限请求失败：' + err.message); });
    } else {
      go();
    }
  }

  function stopSensor() {
    if (motionHandler) {
      window.removeEventListener('devicemotion', motionHandler);
      motionHandler = null;
    }
  }

  var zeroWarned = false;
  function onMotion(e) {
    if (!running || source !== 'sensor') return;
    var a = e.accelerationIncludingGravity || e.acceleration;
    if (!a || a.x == null) return;

    var r = e.rotationRate || { alpha: 0, beta: 0, gamma: 0 };
    // m/s² -> mg（1 g ≈ 1000 mg），再乘用户刻度对齐训练数据量纲
    var s = [
      a.x * 101.97 * CFG.accScale,
      a.y * 101.97 * CFG.accScale,
      a.z * 101.97 * CFG.accScale,
      (r.gamma || 0) * CFG.gyroScale,   // 设备 X 轴
      (r.beta || 0) * CFG.gyroScale,    // 设备 Y 轴
      (r.alpha || 0) * CFG.gyroScale    // 设备 Z 轴
    ];
    if (!zeroWarned && s[0] === 0 && s[1] === 0 && s[2] === 0) {
      zeroWarned = true;
      toast('传感器读数为 0：可能是笔记本无重力传感器或权限未生效');
    }
    feed(performance.now(), s);
  }

  /* ---------------- 数据源：回放 ---------------- */
  var replayFiles = [], replayRows = null, replayIdx = 0, replayTimer = null, replayT0 = 0;

  function onFilesChosen() {
    var files = [].slice.call(this.files || []);
    if (!files.length) return;
    replayFiles = files;
    var box = $('fileInfo');
    if (files.length === 1) {
      box.textContent = files[0].name;
      readReplay(files[0]);
    } else {
      box.innerHTML = '';
      var sel = document.createElement('select');
      sel.style.cssText = 'background:#0e1620;border:1px solid #223041;color:#e8eef6;border-radius:8px;padding:5px 8px;font-size:13px';
      files.forEach(function (f, i) {
        var o = document.createElement('option');
        o.value = i; o.textContent = f.name;
        sel.appendChild(o);
      });
      sel.addEventListener('change', function () { readReplay(files[Number(this.value)]); });
      box.appendChild(sel);
      readReplay(files[0]);
    }
  }

  function parseCsvText(text) {
    var rows = [];
    text.split(/\r?\n/).forEach(function (line) {
      line = line.trim();
      if (!line) return;
      var p = line.split(',').map(Number);
      if (p.length >= 7) p = p.slice(1, 7);
      if (p.length < 6 || p.some(function (v) { return !isFinite(v); })) return;
      rows.push(p.slice(0, 6));
    });
    return rows;
  }

  function readReplay(file) {
    var fr = new FileReader();
    fr.onload = function () {
      replayRows = parseCsvText(fr.result);
      toast('已载入 ' + file.name + '：' + replayRows.length + ' 个采样点（按时长约 ' +
            (replayRows.length / CFG.fs).toFixed(1) + ' s）');
    };
    fr.readAsText(file, 'utf-8');
  }

  function startReplay() {
    if (!replayRows || !replayRows.length) throw new Error('请先选择 CSV 文件（可用 tools/xlsx_to_csv.py 转换）');
    replayIdx = 0;
    var period = 1000 / CFG.fs;
    replayTimer = setInterval(function () {
      if (!running || replayIdx >= replayRows.length) {
        if (replayIdx >= replayRows.length) {
          toast('回放结束');
          stop();
        }
        return;
      }
      feed(performance.now(), replayRows[replayIdx].slice());
      replayIdx++;
    }, period);
  }

  function stopReplay() {
    if (replayTimer) { clearInterval(replayTimer); replayTimer = null; }
  }

  /* ---------------- 数据源：演示 ---------------- */
  /* ---------------- 数据源：演示（回放内嵌的真实录制片段） ---------------- */
  var demoTimer = null, demoN = 0, demoSeq = null, demoPhase = 0;

  function buildDemoSeq() {
    var byName = {};
    (window.__DEMO__ || []).forEach(function (s) { byName[s.name] = s; });
    var seq = [{ synth: 'idle', dur: 4 }];
    if (byName['走路']) seq.push({ seg: byName['走路'] });
    if (byName['向前跌倒']) seq.push({ seg: byName['向前跌倒'] });
    seq.push({ synth: 'lie', dur: 6 });
    seq.push({ synth: 'idle', dur: 2 });
    if (byName['跑步']) seq.push({ seg: byName['跑步'] });
    if (byName['向后跌倒']) seq.push({ seg: byName['向后跌倒'] });
    seq.push({ synth: 'lie', dur: 4 });
    return seq;
  }

  function synthIdle(kind) {
    var n = function (k) { return (Math.random() - 0.5) * k; };
    if (kind === 'lie') return [1004 + n(6), -929 + n(6), -380 + n(6), n(4), n(4), n(4)];
    return [n(10), n(10), 1420 + n(10), n(6), n(6), n(6)];
  }

  function startDemo() {
    demoSeq = buildDemoSeq();
    if (!demoSeq.length) throw new Error('demo_data.js 未加载');
    demoPhase = 0;
    demoN = 0;
    demoTimer = setInterval(function () {
      if (!running || !demoSeq) return;
      var ph = demoSeq[demoPhase], s;
      if (ph.seg) {
        var data = ph.seg.data;
        s = data[demoN % data.length];
        demoN++;
        if (demoN >= data.length * (ph.loops || 1)) nextDemoPhase();
      } else {
        s = synthIdle(ph.synth);
        demoN++;
        if (demoN / CFG.fs >= ph.dur) nextDemoPhase();
      }
      feed(performance.now(), s.slice());
    }, 1000 / CFG.fs);
  }

  function nextDemoPhase() {
    demoPhase = (demoPhase + 1) % demoSeq.length;
    demoN = 0;
  }

  function stopDemo() {
    if (demoTimer) { clearInterval(demoTimer); demoTimer = null; }
  }

  /* ---------------- 统一入口 ---------------- */
  function feed(t, s) {
    if (!running || !monitor) return;

    // 轴向映射
    if (CFG.axisMap !== 'xyz') s = remap(s, CFG.axisMap);

    // 陀螺零偏
    if (CFG.useBias) {
      s[3] -= CFG.gyroBias[0];
      s[4] -= CFG.gyroBias[1];
      s[5] -= CFG.gyroBias[2];
    }

    // 显示缓存
    hist.acc.push([s[0], s[1], s[2]]);
    hist.gyr.push([s[3], s[4], s[5]]);
    var cap = Math.round(CFG.fs * HIST_SEC * 1.6);
    if (hist.acc.length > cap) hist.acc.splice(0, hist.acc.length - cap);
    if (hist.gyr.length > cap) hist.gyr.splice(0, hist.gyr.length - cap);

    if (recording) recording.rows.push([t, s[0], s[1], s[2], s[3], s[4], s[5]]);

    var t0 = performance.now();
    var ds = monitor.push(t, s);
    var dt = performance.now() - t0;
    if (ds.length) {
      latAvg = latN === 0 ? dt : latAvg * 0.9 + dt * 0.1;
      latN++;
      var lt = $('latText'); if (lt) lt.textContent = latAvg.toFixed(1) + ' ms';
    }
    for (var i = 0; i < ds.length; i++) handleDecision(ds[i]);
  }

  function remap(s, map) {
    var a = s.slice(0, 3), g = s.slice(3, 6), out;
    if (map === 'xzy') out = [a[0], a[2], a[1], g[0], g[2], g[1]];
    else if (map === 'yxz') out = [a[1], a[0], a[2], g[1], g[0], g[2]];
    else if (map === 'negz') out = [-a[2], a[0], a[1], -g[2], g[0], g[1]];
    else out = s.slice();
    return out;
  }

  /* ---------------- 决策渲染 ---------------- */
  function handleDecision(d) {
    lastDecision = d;
    var p = d.probs;
    setBars(p);

    var key, name, icon, hint;
    if (d.idle) {
      key = 'idle'; name = '静止 / 站立'; icon = '🧍';
      hint = '启发式判定（模长σ=' + d.idleInfo.accStd.toFixed(1) + ' mg，角速度=' +
             d.idleInfo.gyroMean.toFixed(1) + ' deg/s）';
    } else {
      var k = 0;
      for (var i = 1; i < p.length; i++) if (p[i] > p[k]) k = i;
      key = net.classKey[k]; name = net.classes[k]; icon = ICON_BY_KEY[key] || '❓';
      hint = '置信度 ' + (p[k] * 100).toFixed(1) + '%  ·  跌倒概率 ' + (d.pFall * 100).toFixed(0) + '%';
      if (d.hits > 0) hint += '  ·  疑似跌倒确认中 ' + d.hits + '/' + CFG.need;
    }

    $('stateBox').dataset.k = key;
    $('stateIcon').textContent = icon;
    $('stateName').textContent = name;
    $('stateHint').textContent = hint;
    $('idleTag').textContent = '静止判定：' + (d.idle ? '是' : '否');
    $('winTag').textContent = '窗口：' + net.window + '×' + net.features + ' @ ' + CFG.fs + 'Hz = ' +
                              (net.window / CFG.fs).toFixed(2) + ' s';

    if (d.fire) triggerAlarm(d);
  }

  function setBars(p) {
    for (var i = 0; i < net._bars.length; i++) {
      var v = Math.max(0, Math.min(1, p[i] || 0));
      var row = net._bars[i];
      row.querySelector('.bar-fill').style.width = (v * 100).toFixed(1) + '%';
      row.querySelector('.vl').textContent = (v * 100).toFixed(0) + '%';
    }
  }

  /* ---------------- 报警 ---------------- */
  function triggerAlarm(d) {
    if (alarmActive) return;
    alarmActive = true;
    alarmCount = 15;
    $('overlay').classList.add('show');
    $('alarmSub').textContent = '跌倒概率 ' + (d.pFall * 100).toFixed(0) + '%，请确认状态';
    $('alarmCount').textContent = alarmCount;
    beepStart();
    vibrate([300, 120, 300, 120, 600]);
    log('⚠ 触发跌倒报警（跌倒概率 ' + (d.pFall * 100).toFixed(0) + '%）', 'fall');

    alarmTimer = setInterval(function () {
      alarmCount--;
      $('alarmCount').textContent = Math.max(0, alarmCount);
      if (alarmCount <= 0) escalate();
    }, 1000);
  }

  function escalate() {
    if (!alarmActive) return;
    clearInterval(alarmTimer); alarmTimer = null;
    beepStop();
    document.querySelector('.alarm-title').textContent = '已超时 · 升级求助';
    $('alarmSub').textContent = '（示例）此处应调用短信 / 电话 / 推送通知紧急联系人';
    $('alarmCount').textContent = '🚑';
    log('报警超时未响应，已升级求助', 'fall');
    setTimeout(function () { closeAlarm('已升级求助', 'fall'); }, 6000);
  }

  function closeAlarm(msg, cls) {
    if (!alarmActive) return;
    alarmActive = false;
    clearInterval(alarmTimer); alarmTimer = null;
    beepStop();
    $('overlay').classList.remove('show');
    document.querySelector('.alarm-title').textContent = '检测到跌倒';
    $('alarmCount').textContent = '15';
    log(msg, cls || 'ok');
    // 冷却 8 秒，避免躺在地上被反复报警
    if (monitor) {
      monitor.decider.armed = false;
      monitor.decider.hits = 0;
      setTimeout(function () { if (monitor) monitor.decider.armed = true; }, 8000);
    }
  }

  var audioCtx = null, beepTimer = null;
  function beepStart() {
    try {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === 'suspended') audioCtx.resume();
      var play = function () {
        var o = audioCtx.createOscillator(), g = audioCtx.createGain();
        o.type = 'square'; o.frequency.value = 880;
        g.gain.value = 0.08;
        o.connect(g); g.connect(audioCtx.destination);
        o.start(); o.stop(audioCtx.currentTime + 0.18);
      };
      play();
      beepTimer = setInterval(play, 700);
    } catch (e) { /* 音频不可用时忽略 */ }
  }
  function beepStop() {
    if (beepTimer) { clearInterval(beepTimer); beepTimer = null; }
  }
  function vibrate(p) {
    if (navigator.vibrate) { try { navigator.vibrate(p); } catch (e) {} }
  }

  /* ---------------- 绘图 ---------------- */
  var dpr = 1;
  function resizeCanvas() {
    dpr = Math.min(2.5, window.devicePixelRatio || 1);
    [['accCanvas'], ['gyrCanvas']].forEach(function (x) {
      var c = $(x[0]);
      if (!c || !c.clientWidth) return;          // 隐藏的 Tab 里量不到宽度
      var w = c.clientWidth, h = Number(c.getAttribute('height')) || 92;
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
      c.style.height = h + 'px';
    });
  }

  var lastDraw = 0;
  function loop(ts) {
    if (ts - lastDraw > 45) { lastDraw = ts; drawCharts(); }
    requestAnimationFrame(loop);
  }

  function drawCharts() {
    drawSeries($('accCanvas'), [
      { c: '#4da3ff', d: 0, n: 'Ax' },
      { c: '#34d399', d: 1, n: 'Ay' },
      { c: '#fbbf24', d: 2, n: 'Az' }
    ], hist.acc, 'accNow');

    drawSeries($('gyrCanvas'), [
      { c: '#ff7a45', d: 3, n: 'Gx' },
      { c: '#c084fc', d: 4, n: 'Gy' },
      { c: '#22d3ee', d: 5, n: 'Gz' }
    ], hist.gyr, 'gyrNow', true);
  }

  function drawSeries(cv, series, data, nowId, isGyro) {
    if (!cv || !cv.clientWidth) return;
    var ctx = cv.getContext('2d');
    var W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#0a1017';
    ctx.fillRect(0, 0, W, H);

    // 网格
    ctx.strokeStyle = '#16202c';
    ctx.lineWidth = 1;
    for (var i = 1; i < 4; i++) {
      var y = (H / 4) * i;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }
    for (var j = 1; j < 6; j++) {
      var x = (W / 6) * j;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }

    if (!data.length) {
      ctx.fillStyle = '#3d4d61';
      ctx.font = (12 * dpr) + 'px sans-serif';
      ctx.fillText('等待数据…', 12 * dpr, H / 2);
      return;
    }

    var vmin = Infinity, vmax = -Infinity, k, v;
    for (k = 0; k < data.length; k++) {
      for (var s = 0; s < series.length; s++) {
        v = data[k][series[s].d - (isGyro ? 3 : 0)];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
      }
    }
    var span = vmax - vmin;
    if (span < (isGyro ? 60 : 120)) {
      var mid = (vmax + vmin) / 2, half = (isGyro ? 30 : 60);
      vmin = mid - half; vmax = mid + half; span = vmax - vmin;
    }
    vmin -= span * 0.08; vmax += span * 0.08; span = vmax - vmin;

    var pad = 3 * dpr;
    series.forEach(function (sr) {
      ctx.strokeStyle = sr.c;
      ctx.lineWidth = 1.7 * dpr;
      ctx.beginPath();
      for (var i = 0; i < data.length; i++) {
        var val = data[i][sr.d - (isGyro ? 3 : 0)];
        var px = (i / Math.max(1, data.length - 1)) * (W - 2 * pad) + pad;
        var py = H - ((val - vmin) / span) * (H - 2 * pad) - pad;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    });

    // 量程放右下角，图例在标题行（小屏更干净）
    ctx.font = (10 * dpr) + 'px sans-serif';
    ctx.fillStyle = '#4a5b70';
    ctx.textAlign = 'right';
    ctx.fillText(vmin.toFixed(0) + ' ~ ' + vmax.toFixed(0), W - 6 * dpr, H - 6 * dpr);
    ctx.textAlign = 'left';

    var last = data[data.length - 1];
    $(nowId).textContent = series.map(function (sr) {
      return sr.n + ' ' + last[sr.d - (isGyro ? 3 : 0)].toFixed(0);
    }).join('   ');
  }

  /* ---------------- 标定 ---------------- */
  function calibrate() {
    if (!running) { toast('请先开始监测，再进行静止标定'); return; }
    toast('保持静止 3 秒…');
    setTimeout(function () {
      var n = Math.min(hist.acc.length, Math.round(CFG.fs * 3));
      var a = hist.acc.slice(-n), g = hist.gyr.slice(-n);
      if (n < 10) { toast('样本不足，标定失败'); return; }
      var msum = 0;
      for (var i = 0; i < n; i++) {
        msum += Math.hypot(a[i][0], a[i][1], a[i][2]);
      }
      var meanMag = msum / n;
      var factor = CFG.refMag / meanMag;
      CFG.accScale = clampNum(CFG.accScale * factor, 0.2, 3, 1);
      $('accScale').value = CFG.accScale.toFixed(3);
      if (CFG.useBias) {
        var bx = 0, by = 0, bz = 0;
        for (var j = 0; j < n; j++) { bx += g[j][0]; by += g[j][1]; bz += g[j][2]; }
        CFG.gyroBias = [bx / n, by / n, bz / n];
      }
      $('calibInfo').textContent = '静止模长 ' + meanMag.toFixed(0) + ' mg → 刻度 ' +
        CFG.accScale.toFixed(3) + '；陀螺零偏 ' + CFG.gyroBias.map(function (x) { return x.toFixed(1); }).join('/') + ' deg/s';
      log('标定完成：加速度刻度 ' + CFG.accScale.toFixed(3) + '，陀螺零偏已更新', 'ok');
    }, 3000);
  }

  /* ---------------- 数据采集 ---------------- */
  var recording = null, recName = '';

  function toggleRecord() {
    if (recording) finishRecord(true);
    else beginRecord();
  }

  function beginRecord() {
    if (!running) { toast('请先开始监测'); return; }
    var dur = clampNum(Number($('recDur').value), 1, 300, 15);
    var label = $('recLabel').value;
    recording = { rows: [], t0: performance.now(), dur: dur, label: label };
    $('recBtn').textContent = '■ 停止记录';
    $('recBtn').classList.add('danger');
    $('expBtn').disabled = true;
    $('recInfo').textContent = '记录中…（' + label + '，' + dur + ' 秒）';
    setTimeout(function () {
      if (recording) finishRecord(true);
    }, dur * 1000);
  }

  function finishRecord(keep) {
    if (!recording) return;
    var rows = recording.rows;
    recName = recording.label + '_' + stamp();
    recording = null;
    $('recBtn').textContent = '● 开始记录';
    $('recBtn').classList.remove('danger');
    if (rows.length > 20) {
      lastRec = rows;
      $('expBtn').disabled = false;
      $('recInfo').textContent = '已记录 ' + rows.length + ' 个点（约 ' +
        (rows.length / CFG.fs).toFixed(1) + ' s），点“导出 CSV”保存';
      log('采集完成：' + rows.length + ' 点 → ' + recName + '.csv', 'ok');
    } else {
      $('recInfo').textContent = '样本太少，未保存';
    }
  }

  var lastRec = null;
  function exportRecord() {
    if (!lastRec) return;
    var lines = ['idx,ax,ay,az,gx,gy,gz'];
    for (var i = 0; i < lastRec.length; i++) {
      var r = lastRec[i];
      lines.push(i + ',' + r.slice(1).map(function (v) { return v.toFixed(1); }).join(','));
    }
    var blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = recName + '.csv';
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
    log('已导出 ' + recName + '.csv');
  }

  /* ---------------- 杂项 ---------------- */
  function stamp() {
    var d = new Date();
    var p = function (n) { return String(n).padStart(2, '0'); };
    return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) + 'T' +
           p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds());
  }

  function log(msg, cls) {
    var box = $('logList');
    var d = new Date();
    var p = function (n) { return String(n).padStart(2, '0'); };
    var item = document.createElement('div');
    item.className = 'log-item' + (cls ? ' ' + cls : '');
    item.innerHTML = '<span class="t">' + p(d.getHours()) + ':' + p(d.getMinutes()) + ':' +
                     p(d.getSeconds()) + '</span><span></span>';
    item.lastChild.textContent = msg;
    box.insertBefore(item, box.firstChild);
    while (box.children.length > 120) box.removeChild(box.lastChild);
  }

  var toastTimer = null;
  function toast(msg) {
    var t = $('toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove('show'); }, 3200);
  }

  /* ---------------- 自检钩子：index.html?autostart=demo ---------------- */
  window.addEventListener('error', function (e) {
    document.title = 'ERR: ' + e.message;
    var t = $('toast');
    if (t) { t.textContent = '出错：' + e.message; t.classList.add('show'); }
  });

  function selectSource(name) {
    source = name;
    [].forEach.call($('srcSeg').querySelectorAll('button'), function (b) {
      b.classList.toggle('active', b.dataset.src === name);
    });
    $('replayBar').style.display = name === 'replay' ? 'flex' : 'none';
    $('startBtn').textContent = name === 'replay' ? '▶ 播放回放' : '▶ 开始监测';
  }

  function autoStart() {
    var q = new URLSearchParams(location.search);
    var a = q.get('autostart');
    if (!a) return;
    if (a === 'demo') {
      selectSource('demo');
      start();
    } else if (a === 'replay' && q.get('file')) {
      selectSource('replay');
      fetch(q.get('file')).then(function (r) { return r.text(); }).then(function (txt) {
        replayRows = parseCsvText(txt);
        $('fileInfo').textContent = q.get('file') + '（' + replayRows.length + ' 点）';
        start();
      }).catch(function (e) { toast('回放文件载入失败：' + e.message); });
    }
  }


  function boot() {
    init();
    var q = new URLSearchParams(location.search);
    var tab = q.get('tab');
    if (tab) {
      var btn = document.querySelector('.tab[data-tab="' + tab + '"]');
      if (btn) btn.click();
    }
    autoStart();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
