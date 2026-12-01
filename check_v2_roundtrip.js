// 用 v2 导出的 model_data.js 与 Keras 预测比对
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const HERE = __dirname;
const mdl = 'D:\\data\\v2_test\\model_data.js';
const sandbox = { window: {}, console };
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(mdl, 'utf8'), sandbox);
const ImuNet = require(path.join(HERE, '..', 'engine.js'));
const net = new ImuNet(sandbox.window.__MODEL__);

const t = JSON.parse(fs.readFileSync(path.join(HERE, 'test_windows.json'), 'utf8'));
const kp = JSON.parse(fs.readFileSync(path.join(HERE, 'v2_keras_preds.json'), 'utf8'));

let maxDiff = 0, agree = 0;
t.windows.forEach((w, i) => {
  const p = net.predict(w);
  p.forEach((v, k) => { maxDiff = Math.max(maxDiff, Math.abs(v - kp[i][k])); });
  if (p.indexOf(Math.max(...p)) === kp[i].indexOf(Math.max(...kp[i]))) agree++;
});
console.log('类别：', net.classes.join(' / '));
console.log('窗口：', net.window, '×', net.features);
console.log('Keras vs JS 最大差：', maxDiff.toExponential(2));
console.log('argmax 一致：', agree + '/' + t.windows.length);
if (maxDiff > 1e-3) { console.error('❌ 不一致'); process.exit(1); }
console.log('✅ v2 模型可直接被网页引擎加载');
