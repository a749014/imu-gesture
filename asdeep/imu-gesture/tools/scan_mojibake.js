const fs = require('fs');
const path = require('path');
const roots = ['web', 'imu_gesture', 'config', 'tools', '.'];
const exts = new Set(['.html', '.js', '.css', '.py', '.json', '.md', '.txt']);
const seen = new Set();
const bad = [];
function walk(p) {
  let st;
  try { st = fs.statSync(p); } catch { return; }
  if (st.isDirectory()) {
    for (const f of fs.readdirSync(p)) {
      if (f === 'data' || f === 'runs' || f === '__pycache__' || f === 'node_modules' || f.startsWith('.') || f.startsWith('tmp')) continue;
      walk(path.join(p, f));
    }
    return;
  }
  if (!exts.has(path.extname(p).toLowerCase())) return;
  if (seen.has(p)) return;
  seen.add(p);
  const t = fs.readFileSync(p, 'utf8');
  if (/[\uFFFD\uE000-\uF8FF]/.test(t)) bad.push(p);
}
for (const r of roots) walk(r);
console.log('scanned', seen.size, 'files');
console.log('mojibake files:', bad.length ? bad.join('\n  ') : 'none');
