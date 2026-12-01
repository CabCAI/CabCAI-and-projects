// 实验：先用前 N 个静止样本估计重力方向，旋转对齐到训练集平均重力方向，再看分类是否更稳
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const root = path.resolve(__dirname, '..');
const sandbox = { window: {}, console };
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(root, 'model_data.js'), 'utf8'), sandbox);
const ImuNet = require(path.join(root, 'engine.js'));
const Pipe = require(path.join(root, 'pipeline.js'));
const net = new ImuNet(sandbox.window.__MODEL__);
const M = sandbox.window.__MODEL__;

const files = [
  ['01_向前跌倒.csv', 0],
  ['02_向后跌倒.csv', 1],
  ['03_走路.csv', 2],
  ['04_跑步.csv', 3],
];

// 参考重力方向 = 训练集标准化均值方向
const refMag = Math.hypot(...M.mean.slice(0, 3));
const uref = M.mean.slice(0, 3).map(v => v / refMag);
console.log('训练集平均重力方向', uref.map(v => v.toFixed(3)), '|g|=', refMag.toFixed(0), 'mg');

function rotationFromTo(a, b) {
  const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  if (d > 0.99999) return null;
  let ax = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const s = Math.hypot(...ax);
  if (s < 1e-8) return null; // 反向，忽略
  ax = ax.map(v => v / s);
  const th = Math.acos(Math.max(-1, Math.min(1, d)));
  const c = Math.cos(th), si = Math.sin(th), t = 1 - c;
  const [x, y, z] = ax;
  return [
    [t * x * x + c, t * x * y - si * z, t * x * z + si * y],
    [t * x * y + si * z, t * y * y + c, t * y * z - si * x],
    [t * x * z - si * y, t * y * z + si * x, t * z * z + c],
  ];
}
function applyR(R, v) {
  if (!R) return v;
  return [R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
          R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
          R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2]];
}

function quad(p) {
  const k = p.indexOf(Math.max(...p));
  return k;
}

for (const align of [false, true]) {
  console.log(`\n===== 对齐=${align} =====`);
  for (const [f, truth] of files) {
    const rows = fs.readFileSync(path.join(root, 'replay', f), 'utf8')
      .trim().split(/\r?\n/).map(l => l.split(',').map(Number));
    // 用前 40 个样本估计重力方向（模拟静止标定）
    const head = rows.slice(0, 40);
    const g0 = [0, 1, 2].map(c => head.reduce((s, r) => s + r[c], 0) / head.length);
    const g0n = g0.map(v => v / Math.hypot(...g0));
    const R = align ? rotationFromTo(g0n, uref) : null;
    const scale = align ? refMag / Math.hypot(...g0) : 1;

    const mon = new Pipe.Monitor(net, { fs: 50 });
    const counts = [0, 0, 0, 0];
    let fire = 0, dec = 0, idle = 0;
    rows.forEach((s, i) => {
      const acc = applyR(R, s.slice(0, 3)).map(v => v * scale);
      const gyr = applyR(R, s.slice(3, 6));
      const res = mon.push(i * 20, acc.concat(gyr));
      for (const d of res) {
        dec++;
        if (d.fire) fire++;
        if (d.idle) idle++; else counts[quad(d.probs)]++;
      }
    });
    const pct = counts.map(c => (c / Math.max(1, dec - idle) * 100).toFixed(0));
    const ok = (counts[truth] / Math.max(1, dec - idle) * 100).toFixed(0);
    console.log(`  ${f} 正确类占比 ${ok}%  报警 ${fire}  分布[前跌,后跌,走,跑]=${pct.join('/')}`);
  }
}
