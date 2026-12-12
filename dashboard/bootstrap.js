// Dashboard bootstrap: muat markup dan modul JavaScript sesuai urutan asli.
(async function () {
  const root = document.getElementById('dashboardRoot');
  try {
    const response = await fetch('dashboard/markup.html', { cache: 'no-store' });
    if (!response.ok) throw new Error('HTTP ' + response.status);
    root.innerHTML = await response.text();

    const modules = [
      'dashboard/js/state_and_format.js',
      'dashboard/js/chart_plugins_and_options.js',
      'dashboard/js/chart_creation_and_target_controls.js',
      'dashboard/js/rendering_and_focus.js',
      'dashboard/js/dashboard_updates_and_logging.js',
      'dashboard/js/polling_controls_and_settings.js'
    ];

    for (const src of modules) {
      await new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = src;
        script.onload = resolve;
        script.onerror = () => reject(new Error('Gagal memuat ' + src));
        document.body.appendChild(script);
      });
    }
  } catch (error) {
    root.textContent = 'Dashboard gagal dimuat: ' + error.message;
    console.error(error);
  }
})();
