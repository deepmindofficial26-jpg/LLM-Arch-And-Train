const candlePlugin = {
  id: 'candleDraw',
  afterDatasetsDraw(chart) {
    if (chart.$skin !== 'candle' || !chart.$ohlc) return;
    const ctx = chart.ctx;
    const ys = chart.scales.y;
    chart.data.datasets.forEach((ds, di) => {
      if (ds.type === 'line') return;
      const meta = chart.getDatasetMeta(di);
      if (meta.hidden) return;
      const ohlcArr = chart.$ohlc[di];
      if (!ohlcArr) return;
      for (let i = 0; i < meta.data.length; i++) {
        const el = meta.data[i];
        const oh = ohlcArr[i];
        if (!el || !oh) continue;
        const x = el.x;
        const yHigh = ys.getPixelForValue(oh.h);
        const yLow  = ys.getPixelForValue(oh.l);
        const color = oh.c >= oh.o ? SETTINGS.upColor : SETTINGS.downColor;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.setLineDash([]);
        ctx.beginPath(); ctx.moveTo(x, yHigh); ctx.lineTo(x, yLow); ctx.stroke();
        ctx.restore();
      }
    });
  }
};

const targetPlugin = {
  id: 'targetDraw',
  afterDatasetsDraw(chart) {
    const preview = chart.$targetPreview;
    const locked = chart.$target;
    const lockedW = chart.$targetW;
    const triggered = chart.$triggered;

    const ctx = chart.ctx;
    const ys = chart.scales.y;
    const xs = chart.scales.x;

    function drawLine(val, color, alpha, dashPattern) {
      if (val === null || val === undefined) return;
      const yPx = ys.getPixelForValue(val);
      if (yPx < ys.top - 5 || yPx > ys.bottom + 5) return;
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash(dashPattern);
      ctx.beginPath();
      ctx.moveTo(xs.left, yPx);
      ctx.lineTo(xs.right, yPx);
      ctx.stroke();
      const markerX = xs.right - 10;
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(markerX, yPx - 6);
      ctx.lineTo(markerX + 6, yPx);
      ctx.lineTo(markerX, yPx + 6);
      ctx.lineTo(markerX - 6, yPx);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 0.7;
      ctx.stroke();
      ctx.restore();
    }

    // Preview (gagang aktif, belum dikunci) — cyan
    if (locked === null || locked === undefined) {
      if (preview !== null && preview !== undefined && !triggered) {
        drawLine(preview, '#00ffff', 0.55, [3, 3]);
      }
    }
    // Locked target — amber (atau merah saat hit)
    if (locked !== null && locked !== undefined) {
      const col = triggered ? '#ff3232' : '#ffaa00';
      drawLine(locked, col, triggered ? 1 : 0.85, triggered ? [] : [6, 3]);
    }
    // CW second target (W line)
    if (lockedW !== null && lockedW !== undefined) {
      const col = triggered ? '#ff3232' : '#ff6666';
      drawLine(lockedW, col, triggered ? 1 : 0.85, triggered ? [] : [6, 3]);
    }
  }
};

Chart.register(candlePlugin);
Chart.register(targetPlugin);

// =========================================================
// POINT VISIBILITY
// =========================================================
function makePointRadius(base) {
  return function(ctx) {
    const ch = ctx.chart;
    if (ch.$skin === 'candle') return 0;
    if (ctx.dataIndex === undefined) return SETTINGS.showPoints ? base : 0;
    if (SETTINGS.showPoints) return base;
    const i = ctx.dataIndex;
    if (ch.$revealIdx === i || ch.$autoRevealIdx === i) return base;
    return 0;
  };
}
function makePointHoverRadius(base) {
  return function(ctx) {
    const ch = ctx.chart;
    if (ch.$skin === 'candle') return 0;
    if (ctx.dataIndex === undefined) return SETTINGS.showPoints ? base + 4 : 0;
    if (SETTINGS.showPoints) return base + 4;
    const i = ctx.dataIndex;
    if (ch.$revealIdx === i || ch.$autoRevealIdx === i) return base + 4;
    return 0;
  };
}
function getPointOpts(base = 4) {
  return {
    pointRadius: makePointRadius(base),
    pointHoverRadius: makePointHoverRadius(base),
    pointHitRadius: 18,
    pointHoverBorderWidth: 2,
    pointHoverBorderColor: '#fff',
    pointBorderWidth: 1,
    pointBorderColor: 'rgba(255,255,255,0.3)',
  };
}

// =========================================================
// ZOOM / PAN
//  * pan default 'x'  -> geser ke kanan melewati ujung grafik SELALU bisa
//  * pan 'xy' hanya saat sudah zoom-out melewati ukuran default
//    (geser ke bawah tidak bisa saat zoom-in / default)
//  * zoom 'xy' bebas (zoom out tanpa batas tetap boleh)
// =========================================================
function getZoomOptions() {
  return {
    zoom: {
      wheel: { enabled: true, speed: 0.08 },
      pinch: { enabled: true },
      mode: 'xy',
      onZoomStart: function({chart}) { if (!chart.$applying) chart.$latestView = null; },
      onZoomComplete: function({chart}) { refreshPanMode(chart); chart.update('none'); }
    },
    pan: {
      enabled: true,
      mode: 'x',
      modifierKey: null,
      onPanStart: function({chart}) { if (!chart.$applying) chart.$latestView = null; },
      onPanComplete: function({chart}) { updateYHandle(chart); }
    },
    limits: {
      x: { min: -500, max: 100000, minRange: 0.1 },
      y: { min: -10, max: 100000, minRange: 0.0001 }
    }
  };
}

// Izinkan pan-y HANYA ketika rentang y saat ini lebih besar dari
// rentang default (artinya user sudah zoom-out melewati ukuran awal).
function refreshPanMode(chart) {
  if (!chart || !chart.options || !chart.options.plugins || !chart.options.plugins.zoom) return;
  const ys = chart.scales.y;
  if (!ys) return;
  const def = chart.$defaultSpanY;
  const cur = ys.max - ys.min;
  const zoomedOut = (def !== undefined && def > 0) ? (cur > def * 1.15) : false;
  chart.options.plugins.zoom.pan.mode = zoomedOut ? 'xy' : 'x';
}

function applyXView(chart, min, max) {
  chart.$applying = true;
  try { chart.zoomScale('x', { min: min, max: max }, 'none'); } catch(e) {}
  chart.$applying = false;
}

// Clamp hanya mencegah nilai absurd — pan kanan bebas sampai 100000 index
function clampChartZoom(chart) {
  const len = chart.data.labels.length;
  if (len === 0) return;
  const xs = chart.scales.x;
  if (xs) {
    const min = (typeof xs.min === 'number') ? xs.min : 0;
    const max = (typeof xs.max === 'number') ? xs.max : (len - 1);
    if (min < -500) applyXView(chart, -500, max);
    if (max > 100000) applyXView(chart, min, 100000);
  }
  if (chart.$yMinBound !== undefined) {
    const ys = chart.scales.y;
    if (ys) {
      const lo = chart.$yMinBound;
      const hi = chart.$yMaxBound;
      if (ys.min < lo - 10) {
        chart.$applying = true;
        try { chart.zoomScale('y', { min: lo - 5, max: ys.max }, 'none'); } catch(e) {}
        chart.$applying = false;
      }
      if (hi !== undefined && ys.max > hi + 10) {
        chart.$applying = true;
        try { chart.zoomScale('y', { min: ys.min, max: hi + 5 }, 'none'); } catch(e) {}
        chart.$applying = false;
      }
    }
  }
}

// Auto-follow ujung: HANYA menggeser view, tidak memunculkan tooltip
// (reveal ditangani oleh epoch-baru / LATEST manual / auto-focus sequence)
function followLatest(chart) {
  const st = chart.$latestView;
  if (!st) return;
  const len = chart.data.labels.length;
  if (len === 0) return;
  const pad = st.pad || 0;
  const max = (len - 1) + pad;
  const min = Math.max(0, max - st.span + 1);
  applyXView(chart, min, max);
}

function revealActive(chart, idx, isAuto) {
  if (SETTINGS.hideTooltip) return; // papan info disembunyikan total
  if (chart === charts.cw) {
    chart.options.plugins.tooltip.mode = 'index';
    chart.options.plugins.tooltip.intersect = false;
    chart.options.interaction.mode = 'index';
    chart.options.interaction.intersect = false;
    const act = [{ datasetIndex: 0, index: idx }, { datasetIndex: 1, index: idx }];
    chart.setActiveElements(act);
    chart.tooltip.setActiveElements(act, { x: 0, y: 0 });
  } else {
    const act = [{ datasetIndex: 0, index: idx }];
    chart.setActiveElements(act);
    chart.tooltip.setActiveElements(act, { x: 0, y: 0 });
  }
  if (isAuto) chart.$autoRevealIdx = idx; else chart.$revealIdx = idx;
}

function hideAllTooltips() {
  Object.values(charts).forEach(c => {
    try {
      c.setActiveElements([]);
      c.tooltip.setActiveElements([], { x: 0, y: 0 });
    } catch(e) {}
    c.$revealIdx = null;
    c.$autoRevealIdx = null;
    c.update('none');
  });
  if (charts.cw) {
    charts.cw.options.plugins.tooltip.mode = 'nearest';
    charts.cw.options.plugins.tooltip.intersect = true;
    charts.cw.options.interaction.mode = 'nearest';
    charts.cw.options.interaction.intersect = true;
  }
}

// =========================================================
// BUILD CHARTS
// =========================================================
function baseOptions() {
  const t = theme();
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 300 },
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { display: false },
      tooltip: {
        enabled: !SETTINGS.hideTooltip,
        backgroundColor: `rgba(${t.panel},0.95)`,
        borderColor: t.accent,
        borderWidth: 1,
        titleColor: t.accent,
        bodyColor: '#fff',
        titleFont: { family: 'JetBrains Mono', weight: 'bold' },
        bodyFont: { family: 'JetBrains Mono' },
        padding: 10,
        displayColors: true,
        callbacks: {
          label: function(ctx) {
            const ch = ctx.chart;
            const id = ch.canvas.id;
            const label = ctx.dataset.label || '';
            if (ch.$skin === 'candle' && ctx.dataset.type !== 'line') {
              const oh = ch.$ohlc && ch.$ohlc[ctx.datasetIndex] && ch.$ohlc[ctx.datasetIndex][ctx.dataIndex];
              if (!oh) return label;
              const fmt = (v) => id === 'chartAcc' ? (v*100).toFixed(2)+'%' : (id === 'chartLR' ? smartFormat(v,'lr') : smartFormat(v,'loss'));
              // OHLC turun ke bawah: tiap huruf satu baris
              return [label, 'O: ' + fmt(oh.o), 'H: ' + fmt(oh.h), 'L: ' + fmt(oh.l), 'C: ' + fmt(oh.c)];
            }
            const val = ctx.parsed.y;
            if (id === 'chartLoss') return `${label}: ${smartFormat(val, 'loss')}`;
            if (id === 'chartLR') return `${label}: ${smartFormat(val, 'lr')}`;
            if (id === 'chartAcc') return `${label}: ${(val*100).toFixed(2)}%`;
            return `${label}: ${Math.round(val)}`;
          }
        }
      }
    },
    scales: {
      x: { grid: { color: `rgba(${t.rgb},0.06)` }, ticks: { color: t.muted, font: { size: 9, family: 'JetBrains Mono' } } },
      y: { grid: { color: `rgba(${t.rgb},0.06)` }, ticks: { color: t.muted, font: { size: 9, family: 'JetBrains Mono' } } }
    }
  };
}

function candleBg(ctx) {
  const ch = ctx.chart;
  const oh = ch.$ohlc && ch.$ohlc[ctx.datasetIndex] && ch.$ohlc[ctx.datasetIndex][ctx.dataIndex];
  if (!oh) return 'rgba(0,0,0,0)';
  return oh.c >= oh.o ? SETTINGS.upColor : SETTINGS.downColor;
}

// Klik: di area KANAN data terakhir -> pasang/geser target.
// Jika sudah LOCKED, klik pad memindahkan locked (tanpa perlu SET lagi).
function lineClickHandler(e, els, chart) {
  const len = chart.data.labels.length;
  if (len === 0) return;
  const xs = chart.scales.x;
  const lastPx = xs.getPixelForValue(len - 1);

  if (e.x > lastPx + 10 && chart.$targetChartName) {
    const ys = chart.scales.y;
    const val = ys.getValueForPixel(e.y);
    if (chart.$target !== null) moveLockedTarget(chart.$targetChartName, val);
    else setTargetPreview(chart.$targetChartName, val);
    return;
  }

  const pts = chart.getElementsAtEventForMode(e, 'nearest', { intersect: false }, true);
  if (!pts.length) return;
  const idx = pts[0].index;
  Object.values(charts).forEach(c => { if (c !== chart) c.$revealIdx = null; });
  chart.$revealIdx = idx;
  if (!SETTINGS.hideTooltip) {
    const act = [{ datasetIndex: pts[0].datasetIndex, index: idx }];
    chart.setActiveElements(act);
    chart.tooltip.setActiveElements(act, { x: e.x, y: e.y });
  }
  chart.update('none');
}

