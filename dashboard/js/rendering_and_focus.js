function renderData(data) {
  if (!data || !data.history) return;
  const h = data.history;
  const labels = h.map(d => d.epoch);
  const accData = h.map(d => d.accuracy);
  const bestData = h.map((d, i) => { let b=0; for(let j=0;j<=i;j++) b=Math.max(b,h[j].accuracy); return b; });
  const lossData = h.map(d => Math.max(d.loss, 1e-6));
  const correctData = h.map(d => d.correct);
  const wrongData = h.map(d => d.wrong);
  const lrData = h.map(d => Math.max(d.lr, 1e-6));
  const len = labels.length;
  const pad = Math.max(4, Math.ceil(len * 0.2));

  const dsz = data.dataset_size || 0;
  document.getElementById('tgtCWMax').textContent = 'dari ' + dsz.toLocaleString() + ' tembakan';
  document.getElementById('tgtCVal').max = dsz;
  document.getElementById('tgtWVal').max = dsz;

  function setSeries(chart, seriesArr, skinName) {
    chart.data.labels = labels;
    chart.$xPad = pad;
    const skin = effectiveSkin(skinName);
    chart.$skin = skin;
    if (skin === 'candle') {
      chart.$ohlc = seriesArr.map(arr => computeOHLC(arr));
      chart.data.datasets.forEach((ds, di) => {
        if (ds.type === 'line') { ds.data = seriesArr[di]; }
        else { ds.data = chart.$ohlc[di].map(oh => [Math.min(oh.o, oh.c), Math.max(oh.o, oh.c)]); }
      });
    } else {
      chart.$ohlc = null;
      chart.data.datasets.forEach((ds, di) => { ds.data = seriesArr[di]; });
    }
    chart.update('none');
    // catat rentang y default (untuk logika pan-y hanya saat zoom-out)
    if (chart.$defaultSpanY === undefined && chart.scales.y) {
      chart.$defaultSpanY = chart.scales.y.max - chart.scales.y.min;
    }
    refreshPanMode(chart);
  }

  setSeries(charts.acc, [accData, bestData], 'acc');
  setSeries(charts.loss, [lossData], 'loss');
  setSeries(charts.lr, [lrData], 'lr');

  charts.cw.data.labels = labels;
  charts.cw.$xPad = pad;
  charts.cw.data.datasets[0].data = correctData;
  charts.cw.data.datasets[1].data = wrongData;
  charts.cw.update('none');
  if (charts.cw.$defaultSpanY === undefined && charts.cw.scales.y) {
    charts.cw.$defaultSpanY = charts.cw.scales.y.max - charts.cw.scales.y.min;
  }
  refreshPanMode(charts.cw);

  updateAllYHandles();
}

// =========================================================
// ZOOM / LATEST / AUTO-FOCUS
// =========================================================
function resetChartZoom(name) {
  if (charts[name]) {
    charts[name].$latestView = null;
    charts[name].resetZoom();
    charts[name].update('none');
    updateYHandle(charts[name]);
  }
}
function resetAllChartsZoom() { Object.keys(charts).forEach(n => resetChartZoom(n)); }
function zoomAllCharts(factor) {
  Object.values(charts).forEach(c => {
    c.$latestView = null;
    c.zoom(factor);
    refreshPanMode(c);
    c.update('none');
    updateYHandle(c);
  });
}

function focusLatestPoint(chartName) {
  const chart = charts[chartName];
  if (!chart) return;
  const dataLen = chart.data.labels.length;
  if (dataLen === 0) return;
  const lastIdx = dataLen - 1;
  chart.resetZoom();
  let span = dataLen, pad = 0;
  if (dataLen > 10) {
    span = Math.ceil(dataLen * 0.3);
    pad = Math.max(FOCUS_TAIL_PAD, Math.ceil(span * 0.2));
    applyXView(chart, Math.max(0, lastIdx - span + 1), lastIdx + pad);
  }
  chart.$latestView = { span, pad };
  Object.values(charts).forEach(c => { if (c !== chart) c.$revealIdx = null; });
  revealActive(chart, lastIdx, false);
  chart.update('none');
  updateYHandle(chart);
  const card = document.getElementById('card' + chartName.charAt(0).toUpperCase() + chartName.slice(1));
  if (card) card.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function computeProgressState(acc, loss) {
  const accDelta = acc - prevAcc;
  const lossDelta = loss - prevLoss;
  if (accDelta < -0.005 || (prevLoss > 0 && lossDelta / prevLoss > 0.1)) return 'declining';
  if (accDelta > 0.001 && lossDelta <= 0) return 'improving';
  return 'neutral';
}

function clearAutoFocus() {
  if (autoFocusTimer) { clearTimeout(autoFocusTimer); autoFocusTimer = null; }
  isAutoFocusing = false;
  document.querySelectorAll('.chart-card').forEach(c => c.classList.remove('focused'));
  hideAllTooltips();
}

function focusChart(chartName, cardId, datasetIndex, pointIndex, duration) {
  return new Promise(resolve => {
    const chart = charts[chartName];
    const card = document.getElementById(cardId);
    if (!chart || !card) { resolve(); return; }
    document.querySelectorAll('.chart-card').forEach(c => c.classList.remove('focused'));
    card.classList.add('focused');
    card.scrollIntoView({ behavior: 'smooth', block: 'center' });
    Object.values(charts).forEach(c => { c.$autoRevealIdx = null; });
    revealActive(chart, pointIndex, true);
    chart.update('none');
    autoFocusTimer = setTimeout(() => {
      card.classList.remove('focused');
      chart.$autoRevealIdx = null;
      try {
        chart.tooltip.setActiveElements([], { x: 0, y: 0 });
        chart.setActiveElements([]);
      } catch(e) {}
      chart.update('none');
      resolve();
    }, duration);
  });
}

async function runAutoFocusSequence(dataPointIndex) {
  if (isAutoFocusing) clearAutoFocus();
  isAutoFocusing = true;
  const sequence = [
    { chart: 'acc', card: 'cardAcc', ds: 0 },
    { chart: 'loss', card: 'cardLoss', ds: 0 },
    { chart: 'cw', card: 'cardCW', ds: 0 },
    { chart: 'lr', card: 'cardLR', ds: 0 },
  ];
  for (const item of sequence) {
    if (!isAutoFocusing) break;
    await focusChart(item.chart, item.card, item.ds, dataPointIndex, AUTO_FOCUS_DURATION);
    if (!isAutoFocusing) break;
    await new Promise(r => setTimeout(r, 300));
  }
  isAutoFocusing = false;
  // Papan info TIDAK boleh tertinggal setelah grafik terakhir
  hideAllTooltips();
}

function setupInteractionListeners() {
  document.querySelectorAll('.chart-container').forEach(container => {
    container.addEventListener('mousedown', () => { if (isAutoFocusing) clearAutoFocus(); });
    container.addEventListener('wheel', () => { if (isAutoFocusing) clearAutoFocus(); }, { passive: true });
    container.addEventListener('touchstart', () => { if (isAutoFocusing) clearAutoFocus(); }, { passive: true });
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.chart-container')) {
      Object.values(charts).forEach(c => {
        if (c.$revealIdx !== null) {
          c.$revealIdx = null;
          try {
            c.tooltip.setActiveElements([], {x:0,y:0});
            c.setActiveElements([]);
          } catch(err) {}
          c.update('none');
        }
      });
    }
  });
}

// =========================================================
// UPDATE DASHBOARD
// =========================================================
function updateDashboard(data) {
  if (data.epoch < lastEpoch) { resetStopLatch(); }

  lastData = data;
  const overlay = document.getElementById('waitingOverlay');
  overlay.classList.add('hidden');
  document.getElementById('connDot').className = 'connection-dot connected';
  document.getElementById('connText').textContent = 'Terhubung — Epoch ' + data.epoch;

  document.getElementById('mEpoch').textContent = data.epoch + '/' + data.max_epochs;
  document.getElementById('mAcc').textContent = smartFormat(data.accuracy, 'acc');
  document.getElementById('mBest').textContent = smartFormat(data.best_accuracy, 'acc');
  document.getElementById('mLoss').textContent = smartFormat(data.loss, 'loss');
  document.getElementById('mLR').textContent = smartFormat(data.learning_rate, 'lr');
  document.getElementById('mDataSize').textContent = (data.dataset_size || 0).toLocaleString();
  const mins = Math.floor(data.elapsed_seconds / 60);
  const secs = data.elapsed_seconds % 60;
  document.getElementById('mTime').textContent = mins + 'm ' + secs + 's';

  const isNewEpoch = data.epoch > lastEpoch;
  const pct = (data.epoch / data.max_epochs * 100).toFixed(1);
  const progFill = document.getElementById('progFill');
  const progMarker = document.getElementById('progMarker');
  const state = computeProgressState(data.accuracy, data.loss);
  progFill.style.width = pct + '%';
  progFill.style.background = buildProgressGradient((data.history || []).map(d => d.accuracy));
  progMarker.style.left = `calc(${pct}% - 1.5px)`;
  const progBadge = document.getElementById('progBadge');
  progBadge.className = 'progress-status-badge ' + state;
  progBadge.textContent = state === 'improving' ? '↑ IMPROVING' : state === 'declining' ? '↓ DECLINING' : '● NEUTRAL';
  document.getElementById('progPct').textContent = pct + '%';
  document.getElementById('progLabel').innerHTML = `Epoch ${data.epoch} / ${data.max_epochs} <span class="progress-status-badge ${state}" id="progBadge">${progBadge.textContent}</span>`;

  prevAcc = data.accuracy;
  prevLoss = data.loss;

  const sc = STATUS_CONFIG[data.status] || STATUS_CONFIG.idle;
  document.getElementById('statusDot').className = 'status-dot ' + data.status;
  document.getElementById('statusLabel').textContent = sc.label;
  document.getElementById('statusLabel').style.color = sc.color;
  document.getElementById('statusDesc').textContent = sc.desc;

  if (data.stopped === true) {
    document.getElementById('stopBanner').classList.add('visible');
    const reason = data.stop_reason || 'unknown';
    document.getElementById('stopBanner').textContent = `⚠ TRAINING BERHENTI — alasan: ${reason} — best weights sudah diekspor`;
  }

  renderData(data);

  // FOKUS UJUNG: saat epoch baru tiba, kunci view ke ~15 titik terbaru + pad kanan
  if (isNewEpoch && SETTINGS.focusTail) {
    Object.values(charts).forEach(c => {
      c.$latestView = { span: FOCUS_TAIL_SPAN, pad: FOCUS_TAIL_PAD };
    });
  }

  Object.values(charts).forEach(c => { followLatest(c); clampChartZoom(c); });

  if (isNewEpoch) {
    checkTargets(data);
    const isBest = data.accuracy >= data.best_accuracy - 0.0001;
    addLogEntry(data, isBest, false);
    const pointIdx = (data.history || []).length - 1;
    if (pointIdx >= 0 && !stopLatched) runAutoFocusSequence(pointIdx);
    lastEpoch = data.epoch;
  }
}

