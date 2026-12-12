function setupBestToggle() {
  const btn = document.getElementById('btnBestToggle');
  btn.addEventListener('click', () => {
    SETTINGS.showBest = !SETTINGS.showBest;
    btn.classList.toggle('active', SETTINGS.showBest);
    if (charts.acc) {
      charts.acc.data.datasets[1].hidden = !SETTINGS.showBest;
      charts.acc.update('none');
    }
    persistSettings();
  });
  btn.classList.toggle('active', SETTINGS.showBest);
}

// =========================================================
// TARGET BUTTON HANDLERS (SET / CANCEL)
// =========================================================
function setupTargetButtons() {
  document.querySelectorAll('.tgt-btn.set').forEach(btn => {
    btn.addEventListener('click', () => lockTarget(btn.dataset.tgt));
  });
  document.querySelectorAll('.tgt-btn.cancel').forEach(btn => {
    btn.addEventListener('click', () => cancelTarget(btn.dataset.tgt));
  });
  ['tgtAccVal','tgtLossVal','tgtCVal','tgtWVal'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        const tgtName = id.includes('Acc') ? 'acc' : id.includes('Loss') ? 'loss' : 'cw';
        lockTarget(tgtName);
      }
    });
  });
}

// =========================================================
// SETTINGS PANEL
// =========================================================
function persistSettings() {
  try { localStorage.setItem(LS_KEY, JSON.stringify(SETTINGS)); } catch(e) {}
}

function syncPanelFromSettings() {
  document.getElementById('skinLine').checked = SETTINGS.skin === 'line';
  document.getElementById('skinCandle').checked = SETTINGS.skin === 'candle';
  document.getElementById('candleAcc').checked = !!SETTINGS.candleCharts.acc;
  document.getElementById('candleLoss').checked = !!SETTINGS.candleCharts.loss;
  document.getElementById('candleLR').checked = !!SETTINGS.candleCharts.lr;
  document.getElementById('colUp').value = SETTINGS.upColor;
  document.getElementById('colDown').value = SETTINGS.downColor;
  document.getElementById('colBest').value = SETTINGS.bestColor;
  document.querySelectorAll('input[name="theme"]').forEach(r => { r.checked = (r.value === SETTINGS.theme); });
  document.getElementById('chkPoints').checked = !!SETTINGS.showPoints;
  document.getElementById('chkHideTooltip').checked = !!SETTINGS.hideTooltip;
  document.getElementById('chkFocusTail').checked = !!SETTINGS.focusTail;
  const sub = document.getElementById('candleSubPanel');
  sub.classList.toggle('open', SETTINGS.skin === 'candle');
}

function applyTooltipVisibility() {
  Object.values(charts).forEach(c => {
    if (c.options && c.options.plugins && c.options.plugins.tooltip) {
      c.options.plugins.tooltip.enabled = !SETTINGS.hideTooltip;
    }
  });
  if (SETTINGS.hideTooltip) hideAllTooltips();
}

function applyFocusTailView() {
  Object.values(charts).forEach(c => {
    if (SETTINGS.focusTail) {
      c.$latestView = { span: FOCUS_TAIL_SPAN, pad: FOCUS_TAIL_PAD };
    } else {
      c.$latestView = null;
      try { c.resetZoom(); } catch(e) {}
    }
    c.update('none');
    updateYHandle(c);
  });
}

function setupSettingsPanel() {
  const gear = document.getElementById('gearBtn');
  const panel = document.getElementById('settingsPanel');
  gear.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = panel.classList.toggle('open');
    if (open) syncPanelFromSettings();
  });
  document.getElementById('btnSetClose').addEventListener('click', () => panel.classList.remove('open'));
  document.getElementById('helpCandle').addEventListener('click', (e) => {
    e.stopPropagation();
    document.getElementById('candleSubPanel').classList.toggle('open');
  });
  document.getElementById('skinCandle').addEventListener('change', () => {
    document.getElementById('candleSubPanel').classList.toggle('open', document.getElementById('skinCandle').checked);
  });
  document.getElementById('skinLine').addEventListener('change', () => {
    document.getElementById('candleSubPanel').classList.remove('open');
  });
  document.getElementById('btnSetApply').addEventListener('click', () => {
    SETTINGS.skin = document.getElementById('skinCandle').checked ? 'candle' : 'line';
    SETTINGS.candleCharts = {
      acc: document.getElementById('candleAcc').checked,
      loss: document.getElementById('candleLoss').checked,
      lr: document.getElementById('candleLR').checked
    };
    SETTINGS.upColor = document.getElementById('colUp').value;
    SETTINGS.downColor = document.getElementById('colDown').value;
    SETTINGS.bestColor = document.getElementById('colBest').value;
    const th = document.querySelector('input[name="theme"]:checked');
    SETTINGS.theme = th ? th.value : 'amber';
    SETTINGS.showPoints = document.getElementById('chkPoints').checked;
    SETTINGS.hideTooltip = document.getElementById('chkHideTooltip').checked;
    SETTINGS.focusTail = document.getElementById('chkFocusTail').checked;
    persistSettings();
    applyTheme();
    buildCharts();
    setupBestToggle();
    setupYHandles();
    applyTooltipVisibility();
    if (lastData) { renderData(lastData); Object.values(charts).forEach(c => clampChartZoom(c)); }
    applyFocusTailView();
    panel.classList.remove('open');
  });
}

// INIT
applyTheme();
buildCharts();
setupZoomControls();
setupInteractionListeners();
setupSettingsPanel();
setupBestToggle();
setupTargetButtons();
setupYHandles();
applyTooltipVisibility();
pollTimer = setInterval(pollStats, POLL_INTERVAL);
pollStats();
