const POLL_INTERVAL = 500;
const STATS_URL = 'training_stats.json';
const AUTO_FOCUS_DURATION = 2500;
const LS_KEY = 'spokDashSettingsV53';
const STOP_API = '/api/stop';
const FOCUS_TAIL_SPAN = 15;   // jumlah titik terbaru yang terlihat saat fokus ujung
const FOCUS_TAIL_PAD  = 4;    // ruang kosong di kanan (area pasang target)

let lastEpoch = -1;
let charts = {};
let pollTimer = null;
let prevAcc = 0;
let prevLoss = 0;
let autoFocusTimer = null;
let isAutoFocusing = false;
let lastData = null;
let stopLatched = false;

const THEMES = {
  amber:  { accent:'#ffaa00', rgb:'255,170,0', bg:'#0a0500', panel:'15,8,0',   muted:'#887766' },
  purple: { accent:'#c04dff', rgb:'192,77,255', bg:'#07000f', panel:'12,0,24',  muted:'#776688' },
  red:    { accent:'#ff2d55', rgb:'255,45,85',  bg:'#0f0004', panel:'24,0,8',   muted:'#886677' },
  green:  { accent:'#00ff88', rgb:'0,255,136',  bg:'#000f07', panel:'0,24,12',  muted:'#668877' }
};

let SETTINGS = {
  skin: 'line',
  candleCharts: { acc: false, loss: false, lr: false },
  upColor: '#00ff88',
  downColor: '#ff3232',
  bestColor: '#ffaa00',
  theme: 'amber',
  showPoints: true,
  showBest: true,
  hideTooltip: false,
  focusTail: false,
  targets: { acc: null, loss: null, cwC: null, cwW: null }
};
try {
  const saved = JSON.parse(localStorage.getItem(LS_KEY) || 'null');
  if (saved && typeof saved === 'object') SETTINGS = Object.assign(SETTINGS, saved);
  if (!SETTINGS.candleCharts) SETTINGS.candleCharts = { acc:false, loss:false, lr:false };
  if (!SETTINGS.targets) SETTINGS.targets = { acc:null, loss:null, cwC:null, cwW:null };
} catch(e) {}

const STATUS_CONFIG = {
  very_good: { label: 'VERY GOOD', desc: 'Model berkinerja sangat baik. Akurasi di atas 90%.', color: '#00ff88' },
  good:      { label: 'GOOD',      desc: 'Model berkinerja baik. Akurasi 70-90%.',          color: '#ffaa00' },
  neutral:   { label: 'NEUTRAL',   desc: 'Model cukup baik. Akurasi 50-70%. Perlu latihan lebih.', color: '#ffff00' },
  bad:       { label: 'BAD',       desc: 'Model kurang baik. Akurasi 30-50%.',              color: '#ff6400' },
  very_bad:  { label: 'VERY BAD',  desc: 'Model sangat buruk. Akurasi di bawah 30%.',       color: '#ff3232' },
  idle:      { label: 'IDLE',      desc: 'Menunggu training dimulai...',                     color: '#666' }
};

function clampNum(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
function theme() { return THEMES[SETTINGS.theme] || THEMES.amber; }
function applyTheme() {
  const t = theme();
  const r = document.documentElement.style;
  r.setProperty('--accent', t.accent);
  r.setProperty('--accent-rgb', t.rgb);
  r.setProperty('--bg', t.bg);
  r.setProperty('--panel-rgb', t.panel);
  r.setProperty('--muted', t.muted);
}

function effectiveSkin(chartName) {
  if (SETTINGS.skin !== 'candle') return 'line';
  if (chartName === 'cw') return 'bar';
  return SETTINGS.candleCharts[chartName] ? 'candle' : 'line';
}

function smartFormat(val, type) {
  if (val === 0 || val === null || val === undefined || !isFinite(val)) {
    if (type === 'loss') return '0.0000';
    if (type === 'lr') return '0.00e+0';
    return '0';
  }
  const absVal = Math.abs(val);
  if (type === 'loss') {
    if (absVal < 0.0001) return val.toExponential(2);
    return val.toFixed(4);
  }
  if (type === 'lr') return val.toExponential(2);
  if (type === 'acc') return (val * 100).toFixed(2) + '%';
  return val.toString();
}

function accToColor(acc) {
  if (acc >= 0.90) return '#00ff88';
  if (acc >= 0.80) return '#66ff99';
  if (acc >= 0.70) return '#ffaa00';
  if (acc >= 0.60) return '#ffcc00';
  if (acc >= 0.50) return '#ffff00';
  if (acc >= 0.40) return '#ffaa00';
  if (acc >= 0.30) return '#ff6400';
  return '#ff3232';
}

function buildProgressGradient(accArr) {
  if (!accArr || accArr.length === 0) return 'linear-gradient(90deg, #ff3232 0%, #ff3232 100%)';
  if (accArr.length === 1) { const c = accToColor(accArr[0]); return `linear-gradient(90deg, #ff3232 0%, ${c} 100%)`; }
  const stops = [];
  const n = accArr.length;
  for (let i = 0; i < n; i++) stops.push(`${accToColor(accArr[i])} ${((i/(n-1))*100).toFixed(2)}%`);
  return `linear-gradient(90deg, ${stops.join(', ')})`;
}

function computeOHLC(arr) {
  const out = [];
  for (let i = 0; i < arr.length; i++) {
    const c = arr[i];
    const o = i > 0 ? arr[i-1] : c;
    let h = Math.max(o, c), l = Math.min(o, c);
    if (i > 1) { h = Math.max(h, arr[i-2]); l = Math.min(l, arr[i-2]); }
    out.push({ o, h, l, c });
  }
  return out;
}

// =========================================================
// PLUGINS: candleDraw + targetLine
// =========================================================
