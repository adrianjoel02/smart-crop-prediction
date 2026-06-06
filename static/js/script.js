/**
 * Smart Crop Prediction System — Main JavaScript
 * MMJ44603 | Artificial Intelligence for Agriculture
 */

/* ── Dark Mode ──────────────────────────────────────────── */
(function initTheme() {
  const saved = localStorage.getItem('theme') || 'light';
  document.documentElement.setAttribute('data-theme', saved);
  updateToggleIcon(saved);
})();

function updateToggleIcon(theme) {
  const btn = document.getElementById('darkModeToggle');
  if (!btn) return;
  btn.innerHTML = theme === 'dark'
    ? '<i class="bi bi-sun-fill"></i> Light'
    : '<i class="bi bi-moon-fill"></i> Dark';
}

function toggleDarkMode() {
  const cur = document.documentElement.getAttribute('data-theme');
  const next = cur === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  localStorage.setItem('theme', next);
  updateToggleIcon(next);
}

/* ── Scroll-triggered Fade Animations ──────────────────── */
function initFadeIn() {
  const els = document.querySelectorAll('.fade-in');
  if (!els.length) return;
  const obs = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        e.target.classList.add('visible');
        obs.unobserve(e.target);
      }
    });
  }, { threshold: 0.12 });
  els.forEach(el => obs.observe(el));
}

/* ── Prediction Loader ──────────────────────────────────── */
function showLoader() {
  const l = document.getElementById('loader');
  if (l) l.classList.add('active');
}

/* ── Form Validation ────────────────────────────────────── */
function initPredictForm() {
  const form = document.getElementById('predictForm');
  if (!form) return;

  const rules = {
    N:           { min: 0,    max: 150,  label: 'Nitrogen'     },
    P:           { min: 0,    max: 150,  label: 'Phosphorus'   },
    K:           { min: 0,    max: 210,  label: 'Potassium'    },
    temperature: { min: 0,    max: 50,   label: 'Temperature'  },
    humidity:    { min: 0,    max: 110,  label: 'Humidity'     },
    ph:          { min: 3,    max: 11,   label: 'pH'           },
    rainfall:    { min: 0,    max: 310,  label: 'Rainfall'     },
  };

  // Real-time validation
  Object.entries(rules).forEach(([id, rule]) => {
    const input = form.querySelector(`[name="${id}"]`);
    if (!input) return;
    input.addEventListener('input', () => validateField(input, rule));
    input.addEventListener('blur',  () => validateField(input, rule));
  });

  form.addEventListener('submit', e => {
    let valid = true;
    Object.entries(rules).forEach(([id, rule]) => {
      const input = form.querySelector(`[name="${id}"]`);
      if (!validateField(input, rule)) valid = false;
    });
    if (!valid) { e.preventDefault(); return; }
    showLoader();
  });
}

function validateField(input, rule) {
  const val = parseFloat(input.value);
  const err = input.parentElement.querySelector('.field-error')
            || input.parentElement.parentElement.querySelector('.field-error');

  const clearErr = () => {
    input.classList.remove('is-invalid');
    if (err) err.textContent = '';
  };

  if (input.value.trim() === '') {
    setErr(input, err, `${rule.label} is required.`);
    return false;
  }
  if (isNaN(val)) {
    setErr(input, err, `${rule.label} must be a number.`);
    return false;
  }
  if (val < rule.min || val > rule.max) {
    setErr(input, err, `${rule.label} must be between ${rule.min} and ${rule.max}.`);
    return false;
  }
  clearErr();
  return true;
}

function setErr(input, errEl, msg) {
  input.classList.add('is-invalid');
  if (errEl) errEl.textContent = msg;
}

/* ── Confidence Ring Animation ──────────────────────────── */
function animateConfidenceRing() {
  const ring = document.querySelector('.ring-fill');
  if (!ring) return;
  const pct = parseFloat(ring.dataset.pct) || 0;
  const r   = 54;
  const circ = 2 * Math.PI * r;
  ring.style.strokeDasharray  = circ;
  ring.style.strokeDashoffset = circ;
  setTimeout(() => {
    ring.style.strokeDashoffset = circ - (pct / 100) * circ;
  }, 200);
}

/* ── Progress Bars ──────────────────────────────────────── */
function animateProgressBars() {
  document.querySelectorAll('.progress-fill[data-pct]').forEach(bar => {
    const pct = parseFloat(bar.dataset.pct) || 0;
    bar.style.width = '0%';
    setTimeout(() => { bar.style.width = pct + '%'; }, 100);
  });
}

/* ── Download Prediction as PDF ─────────────────────────── */
function downloadPDF() {
  const el = document.getElementById('resultContent');
  if (!el) return;

  // Simple print-based PDF
  const w = window.open('', '_blank');
  w.document.write(`
    <html><head><title>Crop Prediction Report</title>
    <style>
      body { font-family: Arial, sans-serif; padding: 2rem; }
      h1 { color: #1f6b1f; } table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
      th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: left; }
      th { background: #1f6b1f; color: white; }
    </style></head><body>
    ${el.innerHTML}
    <p style="color:#888;font-size:0.75rem;margin-top:2rem;">Generated by Smart Crop Prediction System — MMJ44603</p>
    </body></html>
  `);
  w.document.close();
  w.print();
}

/* ── API Predict (AJAX) ─────────────────────────────────── */
async function quickPredict(inputs) {
  try {
    const res  = await fetch('/api/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(inputs),
    });
    return await res.json();
  } catch (e) {
    return { status: 'error', message: e.message };
  }
}

/* ── Dashboard Charts (Chart.js) ────────────────────────── */
function initDashboardCharts(meta) {
  if (!meta) return;

  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  const textColor = isDark ? 'rgba(208,232,204,0.8)' : 'rgba(30,60,30,0.7)';
  const gridColor = isDark ? 'rgba(90,200,90,0.1)'   : 'rgba(45,138,45,0.08)';

  Chart.defaults.font.family   = "'DM Sans', sans-serif";
  Chart.defaults.color         = textColor;

  const pluginDefaults = {
    legend:  { labels: { color: textColor } },
    tooltip: { backgroundColor: isDark ? '#162416' : '#1a4a1a', titleColor: '#fff', bodyColor: 'rgba(255,255,255,0.75)' },
  };

  // 1. Model Accuracy Comparison (Bar)
  const accCtx = document.getElementById('accuracyChart');
  if (accCtx && meta.model_results) {
    const names  = Object.keys(meta.model_results);
    const accs   = names.map(n => meta.model_results[n].accuracy);
    const colors = names.map(n =>
      n === meta.best_model
        ? 'rgba(45,138,45,0.9)'
        : 'rgba(45,138,45,0.35)'
    );
    new Chart(accCtx, {
      type: 'bar',
      data: {
        labels:   names,
        datasets: [{
          label:           'Accuracy (%)',
          data:            accs,
          backgroundColor: colors,
          borderColor:     colors.map(c => c.replace('0.35','0.9').replace('0.9','1')),
          borderWidth:     2,
          borderRadius:    8,
          borderSkipped:   false,
        }],
      },
      options: {
        responsive: true,
        plugins: {
          ...pluginDefaults,
          legend: { display: false },
        },
        scales: {
          y: {
            min: 85,
            grid:  { color: gridColor },
            ticks: { color: textColor, callback: v => v + '%' },
          },
          x: { grid: { display: false }, ticks: { color: textColor } },
        },
        animation: { duration: 1200, easing: 'easeInOutQuart' },
      },
    });
  }

  // 2. Feature Importance (Horizontal Bar)
  const fiCtx = document.getElementById('featureChart');
  if (fiCtx && meta.feature_importances) {
    const sorted = Object.entries(meta.feature_importances)
      .sort(([,a],[,b]) => b - a);
    const labels = sorted.map(([k]) => k);
    const values = sorted.map(([,v]) => v);
    new Chart(fiCtx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label:           'Importance (%)',
          data:            values,
          backgroundColor: [
            'rgba(45,138,45,0.85)', 'rgba(58,170,58,0.75)', 'rgba(90,200,90,0.65)',
            'rgba(141,217,141,0.6)','rgba(212,160,23,0.6)', 'rgba(212,160,23,0.45)',
            'rgba(141,217,141,0.5)',
          ],
          borderRadius:  6,
          borderSkipped: false,
        }],
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        plugins: { ...pluginDefaults, legend: { display: false } },
        scales: {
          x: { grid: { color: gridColor }, ticks: { color: textColor, callback: v => v + '%' } },
          y: { grid: { display: false },   ticks: { color: textColor } },
        },
        animation: { duration: 1200, easing: 'easeInOutQuart' },
      },
    });
  }

  // 3. Crop Distribution (Doughnut)
  const cdCtx = document.getElementById('cropDistChart');
  if (cdCtx && meta.crop_counts) {
    const sorted = Object.entries(meta.crop_counts).sort(([,a],[,b]) => b - a);
    const PALETTE = [
      '#2d8a2d','#3aaa3a','#5cc85c','#8dd98d','#d4a017',
      '#f5c842','#c87941','#8b2e2e','#3d3d3d','#8e44ad',
      '#e74c3c','#e67e22','#f1c40f','#1f6b1f','#27ae60',
      '#6F4E37','#c8a96e','#a0784a','#c0392b','#bdc3c7',
      '#c8b560','#5a8a3c',
    ];
    new Chart(cdCtx, {
      type: 'doughnut',
      data: {
        labels:   sorted.map(([k]) => k),
        datasets: [{ data: sorted.map(([,v]) => v), backgroundColor: PALETTE,
                     borderWidth: 2, borderColor: isDark ? '#111f11' : '#fff' }],
      },
      options: {
        responsive: true,
        cutout: '65%',
        plugins: {
          ...pluginDefaults,
          legend: { position: 'right', labels: { color: textColor, boxWidth: 12, padding: 14 } },
        },
        animation: { duration: 1200 },
      },
    });
  }

  // 4. Multi-metric Radar
  const radarCtx = document.getElementById('radarChart');
  if (radarCtx && meta.model_results) {
    const names   = Object.keys(meta.model_results);
    const metrics = ['accuracy','precision','recall','f1_score','kappa'];
    const COLORS  = ['rgba(45,138,45,0.7)','rgba(212,160,23,0.7)',
                     'rgba(90,200,90,0.7)','rgba(231,76,60,0.7)','rgba(142,68,173,0.7)'];
    const datasets = names.map((n, i) => ({
      label:            n,
      data:             metrics.map(m => meta.model_results[n][m]),
      borderColor:      COLORS[i],
      backgroundColor:  COLORS[i].replace('0.7', '0.08'),
      pointBackgroundColor: COLORS[i],
      borderWidth:      2,
    }));
    new Chart(radarCtx, {
      type: 'radar',
      data: { labels: ['Accuracy','Precision','Recall','F1 Score','Kappa'], datasets },
      options: {
        responsive: true,
        scales: {
          r: {
            min: 80,
            grid:       { color: gridColor },
            pointLabels: { color: textColor, font: { size: 12 } },
            ticks:       { color: textColor, backdropColor: 'transparent', callback: v => v + '%' },
          },
        },
        plugins: { ...pluginDefaults },
        animation: { duration: 1200 },
      },
    });
  }
}

/* ── Dataset Stats Charts ───────────────────────────────── */
function initDatasetCharts(meta) {
  if (!meta) return;
  const isDark  = document.documentElement.getAttribute('data-theme') === 'dark';
  const textClr = isDark ? 'rgba(208,232,204,0.8)' : 'rgba(30,60,30,0.7)';
  const gridClr = isDark ? 'rgba(90,200,90,0.1)'   : 'rgba(45,138,45,0.08)';

  // N P K box-plot style (using bar for mean values)
  const statsCtx = document.getElementById('statsChart');
  if (statsCtx && meta.dataset_stats) {
    const feats  = Object.keys(meta.dataset_stats);
    const means  = feats.map(f => meta.dataset_stats[f].mean);
    const maxVals = feats.map(f => meta.dataset_stats[f].max);
    new Chart(statsCtx, {
      type: 'bar',
      data: {
        labels: feats,
        datasets: [
          { label: 'Mean', data: means, backgroundColor: 'rgba(45,138,45,0.75)',
            borderRadius: 6, borderSkipped: false },
          { label: 'Max',  data: maxVals, backgroundColor: 'rgba(212,160,23,0.45)',
            borderRadius: 6, borderSkipped: false },
        ],
      },
      options: {
        responsive: true,
        plugins: {
          legend: { labels: { color: textClr } },
          tooltip: { backgroundColor: isDark ? '#162416' : '#1a4a1a', titleColor: '#fff', bodyColor: 'rgba(255,255,255,0.75)' },
        },
        scales: {
          y: { grid: { color: gridClr }, ticks: { color: textClr } },
          x: { grid: { display: false }, ticks: { color: textClr } },
        },
        animation: { duration: 1200 },
      },
    });
  }
}

/* ── Init ───────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  initFadeIn();
  initPredictForm();
  animateConfidenceRing();
  animateProgressBars();
});
