// Copies the browser libraries from node_modules into static/vendor/ (`npm run vendor`).
// The copies are committed, so the app is served without any CDN and without Node at runtime.
const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const files = [
  // [from node_modules, to static/vendor]
  ['chart.js/dist/chart.umd.js', 'chart.umd.js'],
  ['@zxing/library/umd/index.min.js', 'zxing.min.js'],
];

const out = path.join(root, 'static', 'vendor');
fs.mkdirSync(out, { recursive: true });
for (const [from, to] of files) {
  fs.copyFileSync(path.join(root, 'node_modules', from), path.join(out, to));
  console.log(`static/vendor/${to}  <-  ${from}`);
}
