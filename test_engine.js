// Node 端校验：JS 引擎输出必须与 numpy 参考实现一致
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const root = path.resolve(__dirname, '..');
const sandbox = { window: {}, console };
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(root, 'model_data.js'), 'utf8'), sandbox);
const ImuNet = require(path.join(root, 'engine.js'));
const net = new ImuNet(sandbox.window.__MODEL__);

const t = JSON.parse(fs.readFileSync(path.join(__dirname, 'test_windows.json'), 'utf8'));
const names = ['向前跌倒', '向后跌倒', '走路', '跑步'];
let maxDiff = 0, agree = 0, correct = 0;

const t0 = Date.now();
for (let i = 0; i < t.windows.length; i++) {
  const p = net.predict(t.windows[i]);
  for (let k = 0; k < p.length; k++) {
    maxDiff = Math.max(maxDiff, Math.abs(p[k] - t.preds[i][k]));
  }
  const a = p.indexOf(Math.max(...p));
  const b = t.preds[i].indexOf(Math.max(...t.preds[i]));
  if (a === b) agree++;
  if (a === t.labels[i]) correct++;
  if (i < 6) {
    console.log(`#${i} JS=${names[a]} np=${names[b]} 真值=${names[t.labels[i]]} ` +
      `js=[${p.map(v => v.toFixed(4)).join(',')}]`);
  }
}
const ms = (Date.now() - t0) / t.windows.length;
console.log('---');
console.log(`样本 ${t.windows.length}  与 numpy 最大概率差 ${maxDiff.toExponential(2)}`);
console.log(`argmax 一致 ${agree}/${t.windows.length}   整体准确率 ${(correct / t.windows.length * 100).toFixed(1)}%`);
console.log(`单次推理耗时 ${ms.toFixed(2)} ms`);
if (maxDiff > 1e-3) { console.error('❌ 与 numpy 不一致'); process.exit(1); }
console.log('✅ JS 引擎与 numpy 参考实现一致');
