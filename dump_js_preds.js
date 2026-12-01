// 把 JS 引擎在 39 个窗口上的输出导出，供 verify_keras.py 比对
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
const out = t.windows.map(w => net.predict(w));
fs.writeFileSync(path.join(__dirname, 'js_preds.json'), JSON.stringify(out));
console.log('wrote js_preds.json', out.length, 'x', out[0].length);
