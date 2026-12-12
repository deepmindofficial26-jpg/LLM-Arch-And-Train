function buildCharts() {
  Object.values(charts).forEach(c => { try { c.destroy(); } catch(e){} });
  charts = {};
  const t = theme();
  const bo = baseOptions();

  // ---- ACCURACY ----
  const accSkin = effectiveSkin('acc');
  if (accSkin === 'candle') {
    charts.acc = new Chart(document.getElementById('chartAcc'), {
      type: 'bar',
      data: { labels: [], datasets: [
        { label: 'Accuracy', data: [], backgroundColor: candleBg, borderWidth: 0, barPercentage: 0.7, categoryPercentage: 0.8, type: 'bar' },
        { label: 'Best', data: [], borderColor: SETTINGS.bestColor + 'aa', borderDash: [5,5], fill: false, tension: 0, pointRadius: 0, pointHoverRadius: 0, borderWidth: 1.5, type: 'line', hidden: !SETTINGS.showBest }
      ]},
      options: {
        ...bo,
        onClick: lineClickHandler,
        plugins: { ...bo.plugins, legend: { display: true, labels: { color: t.muted, font: { size: 9 } } }, zoom: getZoomOptions() },
        scales: { ...bo.scales, y: { ...bo.scales.y, min: 0, max: 1, ticks: { ...bo.scales.y.ticks, callback: v => (v*100).toFixed(0)+'%' } } }
      }
    });
  } else {
    charts.acc = new Chart(document.getElementById('chartAcc'), {
      type: 'line',
      data: { labels: [], datasets: [
        { label: 'Accuracy', data: [], borderColor: '#00ff88', backgroundColor: 'rgba(0,255,136,0.1)', fill: true, tension: 0.3, borderWidth: 2, ...getPointOpts(4) },
        { label: 'Best', data: [], borderColor: SETTINGS.bestColor + '88', borderDash: [5,5], fill: false, tension: 0, pointRadius: 0, pointHoverRadius: 0, borderWidth: 1, hidden: !SETTINGS.showBest }
      ]},
      options: {
        ...bo,
        onClick: lineClickHandler,
        plugins: { ...bo.plugins, legend: { display: true, labels: { color: t.muted, font: { size: 9 } } }, zoom: getZoomOptions() },
        scales: { ...bo.scales, y: { ...bo.scales.y, min: 0, max: 1, ticks: { ...bo.scales.y.ticks, callback: v => (v*100).toFixed(0)+'%' } } }
      }
    });
  }
  charts.acc.$skin = accSkin; charts.acc.$yMinBound = 0; charts.acc.$yMaxBound = 1; charts.acc.$targetChartName = 'acc';

  // ---- LOSS ----
  const lossSkin = effectiveSkin('loss');
  if (lossSkin === 'candle') {
    charts.loss = new Chart(document.getElementById('chartLoss'), {
      type: 'bar',
      data: { labels: [], datasets: [
        { label: 'Loss', data: [], backgroundColor: candleBg, borderWidth: 0, barPercentage: 0.7, categoryPercentage: 0.8 }
      ]},
      options: {
        ...bo,
        onClick: lineClickHandler,
        plugins: { ...bo.plugins, zoom: getZoomOptions() },
        scales: { ...bo.scales, y: { ...bo.scales.y, beginAtZero: true, ticks: { ...bo.scales.y.ticks, callback: v => { const r=Math.round(v*1000)/1000; if(r===0)return '0'; if(Math.abs(r)<0.001)return r.toExponential(1); return r.toFixed(3); } } } }
      }
    });
  } else {
    charts.loss = new Chart(document.getElementById('chartLoss'), {
      type: 'line',
      data: { labels: [], datasets: [
        { label: 'Loss', data: [], borderColor: '#ff6666', backgroundColor: 'rgba(255,102,102,0.1)', fill: true, tension: 0.3, borderWidth: 2, pointBackgroundColor: '#ff6666', ...getPointOpts(5) }
      ]},
      options: {
        ...bo,
        onClick: lineClickHandler,
        plugins: { ...bo.plugins, zoom: getZoomOptions() },
        scales: { ...bo.scales, y: { ...bo.scales.y, beginAtZero: true, ticks: { ...bo.scales.y.ticks, callback: v => { const r=Math.round(v*1000)/1000; if(r===0)return '0'; if(Math.abs(r)<0.001)return r.toExponential(1); return r.toFixed(3); } } } }
      }
    });
  }
  charts.loss.$skin = lossSkin; charts.loss.$yMinBound = 0; charts.loss.$targetChartName = 'loss';

  // ---- CORRECT vs WRONG (selalu bar) ----
  charts.cw = new Chart(document.getElementById('chartCW'), {
    type: 'bar',
    data: { labels: [], datasets: [
      { label: 'Correct', data: [], backgroundColor: 'rgba(0,170,255,0.7)', borderRadius: 2 },
      { label: 'Wrong', data: [], backgroundColor: 'rgba(255,100,100,0.7)', borderRadius: 2 }
    ]},
    options: {
      ...bo,
      interaction: { mode: 'nearest', intersect: true },
      onClick: function(e, els, chart) {
        const len = chart.data.labels.length;
        if (len === 0) return;
        const xs = chart.scales.x;
        const lastPx = xs.getPixelForValue(len - 1);
        if (e.x > lastPx + 10) {
          const ys = chart.scales.y;
          const val = Math.round(ys.getValueForPixel(e.y));
          if (chart.$target !== null) moveLockedTarget('cw', val);
          else setTargetPreview('cw', val);
          return;
        }
      },
      plugins: {
        ...bo.plugins,
        legend: { display: true, labels: { color: t.muted, font: { size: 9 } } },
        zoom: getZoomOptions(),
        tooltip: { ...bo.plugins.tooltip, mode: 'nearest', intersect: true }
      },
      scales: {
        ...bo.scales,
        x: { ...bo.scales.x, stacked: true },
        y: { ...bo.scales.y, stacked: true, ticks: { ...bo.scales.y.ticks, precision: 0, callback: v => Math.round(v) } }
      }
    }
  });
  charts.cw.$skin = 'bar'; charts.cw.$yMinBound = 0; charts.cw.$targetChartName = 'cw';

  // ---- LEARNING RATE ----
  const lrSkin = effectiveSkin('lr');
  if (lrSkin === 'candle') {
    charts.lr = new Chart(document.getElementById('chartLR'), {
      type: 'bar',
      data: { labels: [], datasets: [
        { label: 'Learning Rate', data: [], backgroundColor: candleBg, borderWidth: 0, barPercentage: 0.7, categoryPercentage: 0.8 }
      ]},
      options: {
        ...bo,
        onClick: lineClickHandler,
        plugins: { ...bo.plugins, zoom: getZoomOptions() },
        scales: { ...bo.scales, y: { ...bo.scales.y, type: 'logarithmic', ticks: { color: t.muted, font: { size: 9 }, callback: v => v.toExponential(1) } } }
      }
    });
  } else {
    charts.lr = new Chart(document.getElementById('chartLR'), {
      type: 'line',
      data: { labels: [], datasets: [
        { label: 'Learning Rate', data: [], borderColor: t.accent, backgroundColor: `rgba(${t.rgb},0.1)`, fill: true, tension: 0.3, borderWidth: 2, pointBackgroundColor: t.accent, ...getPointOpts(4) }
      ]},
      options: {
        ...bo,
        onClick: lineClickHandler,
        plugins: { ...bo.plugins, zoom: getZoomOptions() },
        scales: { ...bo.scales, y: { ...bo.scales.y, type: 'logarithmic', ticks: { color: t.muted, font: { size: 9 }, callback: v => v.toExponential(1) } } }
      }
    });
  }
  charts.lr.$skin = lrSkin; charts.lr.$targetChartName = null;

  Object.values(charts).forEach(c => {
    c.$revealIdx = null; c.$autoRevealIdx = null; c.$latestView = null;
    c.$xPad = 4; c.$target = null; c.$targetW = null; c.$targetPreview = null;
    c.$triggered = false; c.$defaultSpanY = undefined;
  });

  restoreTargets();
  initTargetHandles();   // gagang selalu tampil, mulai di skala 0 (unlocked)
  updateAllYHandles();
}

// =========================================================
// TARGET SYSTEM
//  State: PREVIEW (gagang cyan, belum kunci) -> SET -> LOCK-IN (amber)
//  Setelah LOCK-IN: geser gagang = target ikut, lepas = otomatis tersimpan
//  (TIDAK perlu pencet SET lagi). CANCEL kembali ke PREVIEW.
// =========================================================
function setTargetPreview(name, val) {
  const chart = charts[name];
  if (!chart) return;

  if (name === 'acc') {
    chart.$targetPreview = clampNum(val, 0, 1);
    document.getElementById('tgtAccVal').value = +(chart.$targetPreview * 100).toFixed(2);
    updateTargetStatusUI('acc', 'preview');
  } else if (name === 'loss') {
    chart.$targetPreview = clampNum(val, 0, 1);
    document.getElementById('tgtLossVal').value = +chart.$targetPreview.toFixed(5);
    updateTargetStatusUI('loss', 'preview');
  } else if (name === 'cw') {
    chart.$targetPreview = Math.max(0, Math.round(val));
    document.getElementById('tgtCVal').value = chart.$targetPreview;
    updateTargetStatusUI('cw', 'preview');
  }
  chart.update('none');
  updateYHandle(chart);
}

// Geser target yang SUDAH terkunci — live, tanpa perlu SET ulang
function moveLockedTarget(name, val) {
  const chart = charts[name];
  if (!chart || chart.$target === null) return;

  if (name === 'acc') {
    chart.$target = clampNum(val, 0, 1);
    document.getElementById('tgtAccVal').value = +(chart.$target * 100).toFixed(2);
  } else if (name === 'loss') {
    chart.$target = clampNum(val, 0, 1);
    document.getElementById('tgtLossVal').value = +chart.$target.toFixed(5);
  } else if (name === 'cw') {
    chart.$target = Math.max(0, Math.round(val));
    document.getElementById('tgtCVal').value = chart.$target;
  }
  chart.update('none');
  updateYHandle(chart);
  updateTargetStatusUI(name, 'locked');
}

function lockTarget(name) {
  const chart = charts[name];
  if (!chart) return;

  // Sudah terkunci -> SET hanya menegaskan posisi saat ini (persist)
  if (chart.$target !== null) {
    if (name === 'acc')  SETTINGS.targets.acc  = +(chart.$target * 100).toFixed(2);
    if (name === 'loss') SETTINGS.targets.loss = +chart.$target.toFixed(5);
    if (name === 'cw')   SETTINGS.targets.cwC  = Math.round(chart.$target);
    persistSettings();
    updateTargetStatusUI(name, 'locked');
    return;
  }

  // Dari PREVIEW -> LOCK-IN (clamp ke range valid agar SET selalu berhasil)
  let pv = (chart.$targetPreview === null || chart.$targetPreview === undefined) ? 0 : chart.$targetPreview;
  if (name === 'acc') {
    const v = clampNum(pv, 0.01, 1);
    chart.$target = v; chart.$targetPreview = null; chart.$triggered = false;
    SETTINGS.targets.acc = +(v * 100).toFixed(2);
    document.getElementById('tgtAccVal').value = SETTINGS.targets.acc;
  } else if (name === 'loss') {
    const v = clampNum(pv, 0.00001, 1);
    chart.$target = v; chart.$targetPreview = null; chart.$triggered = false;
    SETTINGS.targets.loss = +v.toFixed(5);
    document.getElementById('tgtLossVal').value = SETTINGS.targets.loss;
  } else if (name === 'cw') {
    const c = Math.max(0, Math.round(pv));
    chart.$target = c; chart.$targetPreview = null; chart.$triggered = false;
    SETTINGS.targets.cwC = c;
    document.getElementById('tgtCVal').value = c;
    const wv = parseInt(document.getElementById('tgtWVal').value);
    if (!isNaN(wv) && wv >= 0) { chart.$targetW = wv; SETTINGS.targets.cwW = wv; }
  }
  persistSettings();
  updateTargetStatusUI(name, 'locked');
  navigateToRightEdge(chart);
  chart.update('none');
  updateYHandle(chart);
}

function cancelTarget(name) {
  const chart = charts[name];
  if (!chart) return;

  chart.$target = null;
  chart.$triggered = false;
  if (name === 'acc') { SETTINGS.targets.acc = null; }
  else if (name === 'loss') { SETTINGS.targets.loss = null; }
  else if (name === 'cw') {
    chart.$targetW = null;
    SETTINGS.targets.cwC = null; SETTINGS.targets.cwW = null;
    document.getElementById('tgtWVal').value = '';
  }
  // kembali ke PREVIEW di posisi terakhir (atau 0)
  if (chart.$targetPreview === null || chart.$targetPreview === undefined) chart.$targetPreview = 0;
  if (name === 'acc')  document.getElementById('tgtAccVal').value  = +(chart.$targetPreview * 100).toFixed(2);
  if (name === 'loss') document.getElementById('tgtLossVal').value = +chart.$targetPreview.toFixed(5);
  if (name === 'cw')   document.getElementById('tgtCVal').value    = Math.round(chart.$targetPreview);

  persistSettings();
  updateTargetStatusUI(name, 'preview');
  chart.update('none');
  updateYHandle(chart);
}

function navigateToRightEdge(chart) {
  const len = chart.data.labels.length;
  if (len === 0) return;
  const lastIdx = len - 1;
  const viewPad = Math.max(FOCUS_TAIL_PAD, Math.ceil(len * 0.3));
  const min = Math.max(0, lastIdx - viewPad);
  const max = lastIdx + viewPad;
  applyXView(chart, min, max);
  chart.$latestView = { span: viewPad * 2, pad: viewPad };
  chart.update('none');
}

function updateTargetStatusUI(name, state) {
  let el;
  if (name === 'acc') el = document.getElementById('tgtAccStatus');
  else if (name === 'loss') el = document.getElementById('tgtLossStatus');
  else if (name === 'cw') el = document.getElementById('tgtCWStatus');
  if (!el) return;

  const chart = charts[name];
  const triggered = chart && chart.$triggered;
  const locked = chart && (chart.$target !== null || (name === 'cw' && chart.$targetW !== null));
  const preview = chart && chart.$targetPreview !== null && chart.$targetPreview !== undefined;

  if (triggered) {
    el.className = 'tgt-status hit';
    el.textContent = 'HIT ■';
  } else if (locked) {
    el.className = 'tgt-status locked';
    el.textContent = 'LOCK-IN';
  } else if (preview || state === 'preview') {
    el.className = 'tgt-status preview';
    el.textContent = 'PREVIEW';
  } else {
    el.className = 'tgt-status off';
    el.textContent = 'OFF';
  }
}

// Gagang SELALU tampil sejak awal: jika belum ada target & preview,
// inisialisasi preview = 0 (skala grafik nol), input mengikuti, state PREVIEW.
function initTargetHandles() {
  [['acc','tgtAccVal',v=>+(v*100).toFixed(2)],
   ['loss','tgtLossVal',v=>+v.toFixed(5)],
   ['cw','tgtCVal',v=>Math.round(v)]].forEach(([name,id,fmt]) => {
    const chart = charts[name];
    if (!chart) return;
    if (chart.$target === null && (chart.$targetPreview === null || chart.$targetPreview === undefined)) {
      chart.$targetPreview = 0;
      document.getElementById(id).value = fmt(0);
    }
    updateTargetStatusUI(name, chart.$target !== null ? 'locked' : 'preview');
  });
}

function restoreTargets() {
  if (SETTINGS.targets.acc !== null && charts.acc) {
    charts.acc.$target = SETTINGS.targets.acc / 100;
    charts.acc.$targetPreview = null;
    document.getElementById('tgtAccVal').value = SETTINGS.targets.acc;
  }
  if (SETTINGS.targets.loss !== null && charts.loss) {
    charts.loss.$target = SETTINGS.targets.loss;
    charts.loss.$targetPreview = null;
    document.getElementById('tgtLossVal').value = SETTINGS.targets.loss;
  }
  if (SETTINGS.targets.cwC !== null && charts.cw) {
    charts.cw.$target = SETTINGS.targets.cwC;
    charts.cw.$targetPreview = null;
    document.getElementById('tgtCVal').value = SETTINGS.targets.cwC;
  }
  if (SETTINGS.targets.cwW !== null && charts.cw) {
    charts.cw.$targetW = SETTINGS.targets.cwW;
    document.getElementById('tgtWVal').value = SETTINGS.targets.cwW;
  }
}

function checkTargets(data) {
  if (stopLatched) return;
  const acc = data.accuracy;
  const loss = data.loss;
  const c = data.correct;
  const w = data.wrong;
  let triggered = false;

  // ACC: touch = |acc*100 - target| < 0.005
  if (SETTINGS.targets.acc !== null && charts.acc && !charts.acc.$triggered && charts.acc.$target !== null) {
    const diff = Math.abs(acc * 100 - SETTINGS.targets.acc);
    if (diff < 0.005) {
      charts.acc.$triggered = true; triggered = true;
      addLogEntry({epoch: data.epoch}, false, false, `ACC target ${SETTINGS.targets.acc}% TOUCHED (acc=${(acc*100).toFixed(2)}%)`);
    }
  }
  // LOSS: touch = |loss - target| < max(target*0.001, 0.000005)
  if (SETTINGS.targets.loss !== null && charts.loss && !charts.loss.$triggered && charts.loss.$target !== null) {
    const eps = Math.max(SETTINGS.targets.loss * 0.001, 0.000005);
    if (Math.abs(loss - SETTINGS.targets.loss) < eps) {
      charts.loss.$triggered = true; triggered = true;
      addLogEntry({epoch: data.epoch}, false, false, `LOSS target ${SETTINGS.targets.loss} TOUCHED (loss=${loss.toFixed(6)})`);
    }
  }
  // CW: exact integer match (OR logic)
  if (charts.cw && !charts.cw.$triggered) {
    if (SETTINGS.targets.cwC !== null && charts.cw.$target !== null && c === SETTINGS.targets.cwC) {
      charts.cw.$triggered = true; triggered = true;
      addLogEntry({epoch: data.epoch}, false, false, `CORRECT target ${SETTINGS.targets.cwC} TOUCHED (c=${c})`);
    }
    if (SETTINGS.targets.cwW !== null && charts.cw.$targetW !== null && w === SETTINGS.targets.cwW) {
      charts.cw.$triggered = true; triggered = true;
      addLogEntry({epoch: data.epoch}, false, false, `WRONG target ${SETTINGS.targets.cwW} TOUCHED (w=${w})`);
    }
  }

  if (triggered) {
    stopLatched = true;
    document.getElementById('stopBanner').classList.add('visible');
    ['acc','loss','cw'].forEach(n => updateTargetStatusUI(n, 'locked'));
    sendStopSignal();
  }
}

async function sendStopSignal() {
  try {
    const resp = await fetch(STOP_API, { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    if (resp.ok) {
      addLogEntry({epoch: lastEpoch}, false, false, '■ STOP SIGNAL SENT — trainer akan berhenti di epoch berikutnya');
    } else {
      addLogEntry({epoch: lastEpoch}, false, false, `⚠ STOP GAGAL (${resp.status}) — jalankan dashboard_server.py`);
    }
  } catch(e) {
    addLogEntry({epoch: lastEpoch}, false, false, `⚠ STOP GAGAL: ${e.message} — jalankan: python3 dashboard_server.py`);
  }
}

function resetStopLatch() {
  stopLatched = false;
  document.getElementById('stopBanner').classList.remove('visible');
  if (charts.acc) charts.acc.$triggered = false;
  if (charts.loss) charts.loss.$triggered = false;
  if (charts.cw) charts.cw.$triggered = false;
  ['acc','loss','cw'].forEach(n => {
    const chart = charts[n];
    if (chart && (chart.$target !== null || chart.$targetW !== null)) {
      updateTargetStatusUI(n, 'locked');
    } else {
      updateTargetStatusUI(n, 'preview');
    }
  });
  Object.values(charts).forEach(c => c.update('none'));
}

// =========================================================
// Y-AXIS HANDLE — selalu tampil untuk chart bertarget
// =========================================================
function updateYHandle(chart) {
  if (!chart || !chart.$targetChartName) return;
  const handleId = 'yHandle' + chart.canvas.id.replace('chart','');
  const handle = document.getElementById(handleId);
  if (!handle) return;

  const ys = chart.scales.y;
  if (!ys) return;

  if (chart.$target === null && (chart.$targetPreview === null || chart.$targetPreview === undefined)) {
    chart.$targetPreview = 0;
  }
  const val = (chart.$target !== null) ? chart.$target : chart.$targetPreview;

  handle.style.display = 'flex';
  const yPx = ys.getPixelForValue(val);
  const containerRect = chart.canvas.parentElement.getBoundingClientRect();
  const canvasRect = chart.canvas.getBoundingClientRect();
  const relY = yPx - (canvasRect.top - containerRect.top);
  handle.style.top = relY + 'px';

  handle.className = 'y-handle';
  if (chart.$triggered) handle.classList.add('hit-state');
  else if (chart.$target !== null) handle.classList.add('locked-state');
}

function updateAllYHandles() {
  Object.values(charts).forEach(c => updateYHandle(c));
}

function setupYHandles() {
  ['Acc','Loss','CW'].forEach(suffix => {
    const handle = document.getElementById('yHandle' + suffix);
    if (!handle) return;
    const chartName = suffix.toLowerCase() === 'cw' ? 'cw' : suffix.toLowerCase();
    let dragging = false;

    handle.addEventListener('mousedown', (e) => {
      e.preventDefault(); e.stopPropagation();
      dragging = true;
      handle.classList.add('dragging');
      document.body.style.cursor = 'ns-resize';
    });

    document.addEventListener('mousemove', (e) => {
      if (!dragging) return;
      const chart = charts[chartName];
      if (!chart) return;
      const ys = chart.scales.y;
      const canvasRect = chart.canvas.getBoundingClientRect();
      const relY = e.clientY - canvasRect.top;
      const val = ys.getValueForPixel(relY);
      // SUDAH LOCK-IN -> geser locked (tanpa perlu SET lagi)
      // BELUM LOCK   -> geser preview
      if (chart.$target !== null) moveLockedTarget(chartName, val);
      else setTargetPreview(chartName, val);
    });

    document.addEventListener('mouseup', () => {
      if (!dragging) return;
      dragging = false;
      handle.classList.remove('dragging');
      document.body.style.cursor = '';
      // Lepas setelah drag locked -> sim permanen (tidak perlu SET)
      const chart = charts[chartName];
      if (chart && chart.$target !== null) persistSettings();
    });

    // Touch support
    handle.addEventListener('touchstart', (e) => {
      e.preventDefault();
      dragging = true;
      handle.classList.add('dragging');
    });
    document.addEventListener('touchmove', (e) => {
      if (!dragging) return;
      const chart = charts[chartName];
      if (!chart) return;
      const ys = chart.scales.y;
      const canvasRect = chart.canvas.getBoundingClientRect();
      const touch = e.touches[0];
      const relY = touch.clientY - canvasRect.top;
      const val = ys.getValueForPixel(relY);
      if (chart.$target !== null) moveLockedTarget(chartName, val);
      else setTargetPreview(chartName, val);
    });
    document.addEventListener('touchend', () => {
      if (!dragging) return;
      dragging = false;
      handle.classList.remove('dragging');
      const chart = charts[chartName];
      if (chart && chart.$target !== null) persistSettings();
    });
  });
}

// =========================================================
// RENDER DATA
// =========================================================
