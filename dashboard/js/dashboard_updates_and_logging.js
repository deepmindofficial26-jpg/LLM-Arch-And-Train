function addLogEntry(data, isBest, isStagnant, customMsg) {
  const container = document.getElementById('logContainer');
  const now = new Date();
  const timeStr = now.toTimeString().substr(0, 8);
  let cls = 'epoch', msg = '';
  if (customMsg) {
    cls = 'stop';
    msg = customMsg;
  } else if (data.epoch === 0) {
    msg = `INIT — baseline acc=${(data.accuracy*100).toFixed(2)}% (c=${data.correct} w=${data.wrong})`;
  } else if (isBest) {
    cls = 'best';
    msg = `Epoch ${data.epoch} — acc=${(data.accuracy*100).toFixed(2)}% ✓ NEW BEST (c=${data.correct} w=${data.wrong}) lr=${data.learning_rate.toExponential(2)} loss=${smartFormat(data.loss, 'loss')}`;
  } else {
    msg = `Epoch ${data.epoch} — acc=${(data.accuracy*100).toFixed(2)}% (best ${(data.best_accuracy*100).toFixed(2)}%) c=${data.correct} w=${data.wrong} lr=${data.learning_rate.toExponential(2)}`;
  }
  const entry = document.createElement('div');
  entry.className = 'log-entry ' + cls;
  entry.innerHTML = `<span class="time">[${timeStr}]</span> ${msg}`;
  container.appendChild(entry);
  container.scrollTop = container.scrollHeight;
}

async function pollStats() {
  try {
    const response = await fetch(STATS_URL + '?t=' + Date.now());
    if (!response.ok) throw new Error('File not found');
    const data = await response.json();
    updateDashboard(data);
  } catch (e) {
    document.getElementById('connDot').className = 'connection-dot waiting';
    document.getElementById('connText').textContent = 'Menunggu training dimulai...';
  }
}

function setupZoomControls() {
  document.querySelectorAll('.zoom-btn[data-chart]').forEach(btn => {
    btn.addEventListener('click', () => {
      const chartName = btn.dataset.chart;
      const action = btn.dataset.action;
      if (action === 'reset') resetChartZoom(chartName);
      else if (action === 'latest') { if (isAutoFocusing) clearAutoFocus(); focusLatestPoint(chartName); }
    });
  });
  document.getElementById('btnResetAll').addEventListener('click', resetAllChartsZoom);
  document.getElementById('btnZoomInAll').addEventListener('click', () => zoomAllCharts(1.2));
  document.getElementById('btnZoomOutAll').addEventListener('click', () => zoomAllCharts(0.8));
}

// =========================================================
// BEST TOGGLE
// =========================================================
