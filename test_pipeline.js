// 用真实录制的 CSV 回放整条管线，检查状态判定与跌倒报警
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

const files = [
  ['01_向前跌倒.csv', '向前跌倒'],
  ['02_向后跌倒.csv', '向后跌倒'],
  ['03_走路.csv', '走路'],
  ['04_跑步.csv', '跑步'],
];
const names = ['向前跌倒', '向后跌倒', '走路', '跑步'];
const FS = Number(process.argv[2] || 50);

for (const [f, truth] of files) {
  const rows = fs.readFileSync(path.join(root, 'replay', f), 'utf8')
    .trim().split(/\r?\n/).map(l => l.split(',').map(Number));
  const mon = new Pipe.Monitor(net, { fs: FS });
  let decisions = 0, fires = 0, idle = 0;
  const counts = [0, 0, 0, 0];
  rows.forEach((s, i) => {
    const out = mon.push(i * (1000 / FS), s);
    for (const d of out) {
      decisions++;
      if (d.fire) fires++;
      const k = d.probs.indexOf(Math.max(...d.probs));
      if (d.idle) idle++; else counts[k]++;
    }
  });
  const pct = counts.map(c => (c / Math.max(1, decisions - idle) * 100).toFixed(0));
  console.log(`${f} (真值=${truth}, fs=${FS})`);
  console.log(`  决策 ${decisions} 次, 静止判定 ${idle} 次, 报警 ${fires} 次`);
  console.log(`  非静止帧分类占比: 前跌 ${pct[0]}% 后跌 ${pct[1]}% 走 ${pct[2]}% 跑 ${pct[3]}%`);
}
