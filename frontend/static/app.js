// ================================================================
// BC-XAI Frontend
// ================================================================

const API = '';  // same origin
const state = {
  results: null,
  datasets: null,
  perfDs: 'wdbc',
  gaModel: 'Random Forest',
  gaDs: 'wdbc',
  limeDs: 'wdbc',
  limeModel: 'Random Forest',
  limeInstance: 0,
  demoDs: 'wdbc',
  demoModel: 'Random Forest',
  formValues: {},
  charts: { perf: null, ga: null },
};

// Match the wine palette in styles.css
const COLORS = {
  ink: '#1A1410',
  inkMute: '#8A7B6C',
  border: '#D9CDB7',
  wine: '#7B2D26',
  wineSoft: '#B26B5F',
  benign: '#5B7553',
  malignant: '#9B3324',
  ochre: '#B8860B',
  bg: '#F5F1EA',
};

const FONT_BODY = "'Geist', system-ui, sans-serif";
const FONT_MONO = "'JetBrains Mono', monospace";

// ================================================================
// Boot
// ================================================================

async function boot() {
  try {
    const [resultsResp, dsResp] = await Promise.all([
      fetch(`${API}/api/results`),
      fetch(`${API}/api/datasets`),
    ]);
    if (!resultsResp.ok) throw new Error('Could not load /api/results');
    state.results = await resultsResp.json();
    state.datasets = await dsResp.json();

    Chart.defaults.font.family = FONT_BODY;
    Chart.defaults.font.size = 12;
    Chart.defaults.color = COLORS.ink;

    renderHeroStats();
    renderDatasetCards();
    renderPerf();
    renderGA();
    renderLIME();
    renderDemo();
    renderFooter();
    wireToggles();
  } catch (e) {
    document.body.innerHTML = `
      <div style="padding:80px;font-family:Geist,sans-serif;max-width:760px;margin:0 auto">
        <h1 style="font-family:Fraunces,serif">Could not connect to the API</h1>
        <p>${e.message}</p>
        <p>Did you run <code>python train.py --quick --no-fidelity</code> and then <code>python app.py</code>?</p>
      </div>`;
  }
}

// ================================================================
// Hero stats — picked to match the headline numbers in the paper
// ================================================================

function renderHeroStats() {
  const r = state.results;
  let bestAcc = 0, lifts = [], featuresDropped = 0;
  for (const dsKey of Object.keys(r.datasets)) {
    const ds = r.datasets[dsKey];
    for (const m of Object.values(ds.models)) {
      bestAcc = Math.max(bestAcc, m.with_ga.cv_accuracy_mean);
      lifts.push(m.with_ga.cv_accuracy_mean - m.no_ga.cv_accuracy_mean);
    }
  }
  const wdbcRF = r.datasets.wdbc.models['Random Forest'];
  featuresDropped = r.datasets.wdbc.n_features - wdbcRF.with_ga.n_features_selected;
  const meanLift = lifts.reduce((a, b) => a + b, 0) / lifts.length;

  document.getElementById('stat-best-acc').textContent = `${(bestAcc * 100).toFixed(1)}%`;
  document.getElementById('stat-ga-lift').textContent = `+${(meanLift * 100).toFixed(2)}%`;
  document.getElementById('stat-features').textContent = `${featuresDropped}/30`;
}

// ================================================================
// Dataset cards
// ================================================================

function renderDatasetCards() {
  const wrap = document.getElementById('dataset-cards');
  wrap.innerHTML = '';
  for (const dsKey of Object.keys(state.results.datasets)) {
    const ds = state.results.datasets[dsKey];
    const total = ds.class_balance.benign + ds.class_balance.malignant;
    const bPct = (ds.class_balance.benign / total) * 100;
    const mPct = 100 - bPct;
    const card = document.createElement('div');
    card.className = 'dataset-card';
    card.innerHTML = `
      <div class="ds-eyebrow">${dsKey === 'wdbc' ? 'Dataset 01 · Diagnostic' : 'Dataset 02 · Original'}</div>
      <h3>${ds.dataset_name}</h3>
      <div class="ds-stats">
        <div>
          <div class="ds-stat-num">${ds.n_samples}</div>
          <div class="ds-stat-label">samples</div>
        </div>
        <div>
          <div class="ds-stat-num">${ds.n_features}</div>
          <div class="ds-stat-label">features</div>
        </div>
      </div>
      <div class="balance-bar">
        <div class="balance-segment b" style="width:${bPct}%">${ds.class_balance.benign}</div>
        <div class="balance-segment m" style="width:${mPct}%">${ds.class_balance.malignant}</div>
      </div>
      <div class="balance-legend">
        <span class="b">benign · ${bPct.toFixed(1)}%</span>
        <span class="m">malignant · ${mPct.toFixed(1)}%</span>
      </div>
    `;
    wrap.appendChild(card);
  }
}

// ================================================================
// Performance chart + table
// ================================================================

function renderPerf() {
  const ds = state.results.datasets[state.perfDs];
  const labels = Object.keys(ds.models);
  const noGA = labels.map(m => ds.models[m].no_ga.cv_accuracy_mean * 100);
  const withGA = labels.map(m => ds.models[m].with_ga.cv_accuracy_mean * 100);

  const ctx = document.getElementById('perf-chart').getContext('2d');
  if (state.charts.perf) state.charts.perf.destroy();
  state.charts.perf = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        { label: 'Without GA', data: noGA, backgroundColor: COLORS.inkMute, borderRadius: 0, barPercentage: 0.85, categoryPercentage: 0.65 },
        { label: 'With GA', data: withGA, backgroundColor: COLORS.wine, borderRadius: 0, barPercentage: 0.85, categoryPercentage: 0.65 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: 'top',
          align: 'end',
          labels: { boxWidth: 12, boxHeight: 12, color: COLORS.ink, font: { family: FONT_MONO, size: 11 } },
        },
        tooltip: {
          backgroundColor: COLORS.ink,
          titleFont: { family: FONT_MONO, size: 12 },
          bodyFont: { family: FONT_MONO, size: 12 },
          padding: 12,
          callbacks: { label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(2)}%` },
        },
      },
      scales: {
        y: {
          min: Math.max(80, Math.min(...noGA) - 3),
          max: 100,
          grid: { color: 'rgba(217, 205, 183, 0.5)' },
          ticks: { font: { family: FONT_MONO, size: 11 }, color: COLORS.inkMute, callback: (v) => v + '%' },
        },
        x: {
          grid: { display: false },
          ticks: { font: { family: FONT_BODY, size: 12 }, color: COLORS.ink },
        },
      },
    },
  });

  // Table
  const table = document.getElementById('perf-table');
  let html = `<thead><tr><th>Classifier</th><th class="num">No GA</th><th class="num">+ GA</th><th class="num">Δ</th><th class="num">Test (with GA)</th><th class="num">Features</th></tr></thead><tbody>`;
  for (const m of labels) {
    const nb = ds.models[m].no_ga.cv_accuracy_mean * 100;
    const wb = ds.models[m].with_ga.cv_accuracy_mean * 100;
    const lift = wb - nb;
    const cls = lift > 0.001 ? 'lift-pos' : (lift < -0.001 ? 'lift-neg' : 'lift-zero');
    const sign = lift > 0 ? '+' : (lift < 0 ? '' : '±');
    html += `<tr>
      <td>${m}</td>
      <td class="num">${nb.toFixed(2)}%</td>
      <td class="num">${wb.toFixed(2)}%</td>
      <td class="num ${cls}">${sign}${lift.toFixed(2)}%</td>
      <td class="num">${(ds.models[m].with_ga.test_accuracy * 100).toFixed(2)}%</td>
      <td class="num">${ds.models[m].with_ga.n_features_selected}/${ds.n_features}</td>
    </tr>`;
  }
  html += '</tbody>';
  table.innerHTML = html;
}

// ================================================================
// GA convergence + feature pickrate
// ================================================================

function renderGA() {
  // Populate model select
  const sel = document.getElementById('ga-model-select');
  if (!sel.options.length) {
    const ds = state.results.datasets[state.gaDs];
    for (const m of Object.keys(ds.models)) {
      const o = document.createElement('option');
      o.value = m; o.textContent = m; sel.appendChild(o);
    }
    sel.value = state.gaModel;
    sel.addEventListener('change', () => { state.gaModel = sel.value; renderGAChart(); });
  }

  renderGAChart();
  renderFeatureBars();
}

function renderGAChart() {
  const ds = state.results.datasets[state.gaDs];
  const m = ds.models[state.gaModel];
  const best = m.with_ga.ga_history_best;
  const mean = m.with_ga.ga_history_mean;
  const labels = best.map((_, i) => i);

  const ctx = document.getElementById('ga-chart').getContext('2d');
  if (state.charts.ga) state.charts.ga.destroy();
  state.charts.ga = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: 'Best fitness', data: best.map(v => v * 100), borderColor: COLORS.wine, backgroundColor: 'rgba(123, 45, 38, 0.08)', borderWidth: 2, pointRadius: 0, pointHoverRadius: 5, tension: 0.15, fill: true },
        { label: 'Mean fitness', data: mean.map(v => v * 100), borderColor: COLORS.ochre, backgroundColor: 'transparent', borderWidth: 1.5, borderDash: [4, 4], pointRadius: 0, pointHoverRadius: 4, tension: 0.15 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: 'top', align: 'end', labels: { boxWidth: 16, boxHeight: 4, color: COLORS.ink, font: { family: FONT_MONO, size: 11 } } },
        tooltip: { backgroundColor: COLORS.ink, titleFont: { family: FONT_MONO, size: 12 }, bodyFont: { family: FONT_MONO, size: 12 }, padding: 12, callbacks: { label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(2)}%`, title: (c) => `Generation ${c[0].label}` } },
      },
      scales: {
        y: { grid: { color: 'rgba(217, 205, 183, 0.5)' }, ticks: { font: { family: FONT_MONO, size: 11 }, color: COLORS.inkMute, callback: (v) => v.toFixed(1) + '%' } },
        x: { title: { display: true, text: 'Generation', font: { family: FONT_MONO, size: 11 }, color: COLORS.inkMute }, grid: { display: false }, ticks: { font: { family: FONT_MONO, size: 10 }, color: COLORS.inkMute } },
      },
    },
  });
}

function renderFeatureBars() {
  const ds = state.results.datasets[state.gaDs];
  const wrap = document.getElementById('feature-bars');
  document.getElementById('ga-feat-ds').textContent = state.gaDs === 'wdbc' ? 'WDBC' : 'Original';

  const freq = ds.feature_frequency_pct;
  const sorted = Object.entries(freq).sort((a, b) => b[1] - a[1]);

  wrap.innerHTML = sorted.map(([name, pct]) => `
    <div class="feat-row">
      <div class="feat-name" title="${name}">${name}</div>
      <div class="feat-bar-track"><div class="feat-bar-fill" style="width:${pct}%"></div></div>
      <div class="feat-pct">${pct.toFixed(0)}%</div>
    </div>
  `).join('');
}

// ================================================================
// LIME explanations (precomputed)
// ================================================================

function renderLIME() {
  const modelSel = document.getElementById('lime-model-select');
  if (!modelSel.options.length) {
    for (const m of Object.keys(state.results.datasets[state.limeDs].models)) {
      const o = document.createElement('option'); o.value = m; o.textContent = m; modelSel.appendChild(o);
    }
    modelSel.value = state.limeModel;
    modelSel.addEventListener('change', () => { state.limeModel = modelSel.value; state.limeInstance = 0; renderLIMEInstanceSelect(); renderLIMEDisplay(); });
  }
  renderLIMEInstanceSelect();
  renderLIMEDisplay();
}

function renderLIMEInstanceSelect() {
  const sel = document.getElementById('lime-instance-select');
  const exps = state.results.datasets[state.limeDs].models[state.limeModel].explanations || [];
  sel.innerHTML = '';
  exps.forEach((e, i) => {
    const o = document.createElement('option');
    o.value = i;
    const correct = e.predicted_label === e.true_label;
    const mark = correct ? '✓' : '✗';
    o.textContent = `Test #${e.test_index} · true: ${e.true_class} · predicted: ${e.predicted_class} ${mark}`;
    sel.appendChild(o);
  });
  sel.value = state.limeInstance;
  sel.onchange = () => { state.limeInstance = parseInt(sel.value); renderLIMEDisplay(); };
}

function renderLIMEDisplay() {
  const exps = state.results.datasets[state.limeDs].models[state.limeModel].explanations || [];
  const wrap = document.getElementById('lime-display');
  if (!exps.length) {
    wrap.innerHTML = '<p class="empty-state">No explanations stored for this combination. Re-run train.py without --no-explanations.</p>';
    return;
  }
  const e = exps[state.limeInstance];
  const probs = e.probabilities;
  const bPct = (probs.benign * 100).toFixed(1);
  const mPct = (probs.malignant * 100).toFixed(1);

  // Sort contributions by absolute weight, top N already from server
  // Render with bars centered on a midline; positive weights push toward predicted class
  const contribsHTML = e.contributions.map(c => {
    const sign = c.weight >= 0 ? 'pos' : 'neg';
    // Normalise width relative to max |w| in this list
    const maxW = Math.max(...e.contributions.map(x => Math.abs(x.weight)));
    const widthPct = Math.min(50, (Math.abs(c.weight) / maxW) * 50);
    return `
      <div class="contrib-row">
        <div class="contrib-feat">${c.feature}</div>
        <div class="contrib-bar-track">
          <div class="contrib-bar-fill ${sign}" style="width:${widthPct}%"></div>
        </div>
        <div class="contrib-weight ${sign}">${c.weight >= 0 ? '+' : ''}${c.weight.toFixed(3)}</div>
      </div>
    `;
  }).join('');

  // Direction labels depend on which class is predicted: positive contributions push *toward* predicted class
  const towardLabel = e.predicted_class;
  const awayLabel = e.predicted_class === 'benign' ? 'malignant' : 'benign';

  wrap.innerHTML = `
    <div class="lime-prediction">
      <div class="lime-class-badge ${e.predicted_class}">${e.predicted_class}</div>
      <div class="lime-prob-bars">
        <div class="prob-row"><span>benign</span><div class="prob-track"><div class="prob-fill b" style="width:${bPct}%"></div></div><span class="prob-val">${bPct}%</span></div>
        <div class="prob-row"><span>malignant</span><div class="prob-track"><div class="prob-fill m" style="width:${mPct}%"></div></div><span class="prob-val">${mPct}%</span></div>
      </div>
      <div class="lime-truth">Ground truth: <strong>${e.true_class}</strong> · ${e.predicted_label === e.true_label ? '<span style="color:var(--benign)">correct</span>' : '<span style="color:var(--malignant)">misclassified</span>'}</div>
    </div>
    <div class="contrib-list">${contribsHTML}</div>
    <div class="contrib-legend">
      <span class="lg-${awayLabel === 'benign' ? 'benign' : 'malignant'}">← supports ${awayLabel}</span>
      <span class="lg-${towardLabel === 'benign' ? 'benign' : 'malignant'}">supports ${towardLabel} →</span>
    </div>
  `;
}

// ================================================================
// Live demo
// ================================================================

function renderDemo() {
  const dsSel = document.getElementById('demo-ds-select');
  const modelSel = document.getElementById('demo-model-select');

  function refreshModelSelect() {
    modelSel.innerHTML = '';
    for (const m of Object.keys(state.results.datasets[state.demoDs].models)) {
      const o = document.createElement('option'); o.value = m; o.textContent = m; modelSel.appendChild(o);
    }
    modelSel.value = state.demoModel = Object.keys(state.results.datasets[state.demoDs].models)[0];
  }
  refreshModelSelect();

  dsSel.addEventListener('change', () => { state.demoDs = dsSel.value; refreshModelSelect(); buildFeatureForm(); });
  modelSel.addEventListener('change', () => { state.demoModel = modelSel.value; });

  buildFeatureForm();

  document.getElementById('reset-btn').addEventListener('click', () => buildFeatureForm('median'));
  document.getElementById('benign-btn').addEventListener('click', () => loadSample('benign'));
  document.getElementById('malignant-btn').addEventListener('click', () => loadSample('malignant'));
  document.getElementById('predict-btn').addEventListener('click', runPrediction);
}

function buildFeatureForm(mode = 'median') {
  const ds = state.results.datasets[state.demoDs];
  const wrap = document.getElementById('feature-form');
  state.formValues = {};
  wrap.innerHTML = '';

  ds.feature_names.forEach((name, i) => {
    const min = ds.feature_ranges.min[i];
    const max = ds.feature_ranges.max[i];
    const median = ds.feature_ranges.median[i];
    const value = mode === 'median' ? median : median;
    state.formValues[name] = value;

    const range = max - min;
    const step = range > 100 ? 1 : range > 10 ? 0.1 : range > 1 ? 0.01 : 0.001;

    const div = document.createElement('div');
    div.className = 'feature-input';
    div.innerHTML = `
      <label>${name}<span class="feat-val" id="val-${i}">${formatNumber(value)}</span></label>
      <input type="range" min="${min}" max="${max}" step="${step}" value="${value}" data-name="${name}" data-idx="${i}">
    `;
    wrap.appendChild(div);
    const input = div.querySelector('input');
    input.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      state.formValues[e.target.dataset.name] = v;
      document.getElementById(`val-${e.target.dataset.idx}`).textContent = formatNumber(v);
    });
  });
}

function loadSample(kind) {
  // Walk the precomputed explanations to find a stored raw_values vector
  const ds = state.results.datasets[state.demoDs];
  for (const m of Object.values(ds.models)) {
    for (const e of (m.explanations || [])) {
      if (e.true_class === kind && e.raw_values) {
        for (const [name, v] of Object.entries(e.raw_values)) {
          state.formValues[name] = v;
          const idx = ds.feature_names.indexOf(name);
          const inp = document.querySelector(`#feature-form input[data-idx="${idx}"]`);
          if (inp) {
            inp.value = v;
            const valEl = document.getElementById(`val-${idx}`);
            if (valEl) valEl.textContent = formatNumber(v);
          }
        }
        return;
      }
    }
  }
}

function formatNumber(v) {
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 10) return v.toFixed(1);
  if (Math.abs(v) >= 1) return v.toFixed(2);
  return v.toFixed(4);
}

async function runPrediction() {
  const out = document.getElementById('demo-output-area');
  out.innerHTML = `
    <div class="loading-state">
      <div class="loading-spinner"></div>
      <div>Computing fresh LIME explanation…</div>
    </div>`;
  try {
    const resp = await fetch(`${API}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dataset: state.demoDs, model: state.demoModel, features: state.formValues }),
    });
    if (!resp.ok) {
      const t = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${t}`);
    }
    const r = await resp.json();
    const probs = r.probabilities;
    const bPct = (probs.benign * 100).toFixed(1);
    const mPct = (probs.malignant * 100).toFixed(1);
    const maxW = Math.max(...r.contributions.map(c => Math.abs(c.weight)));
    const towardLabel = r.predicted_class;
    const awayLabel = r.predicted_class === 'benign' ? 'malignant' : 'benign';

    const contribsHTML = r.contributions.map(c => {
      const sign = c.weight >= 0 ? 'pos' : 'neg';
      const widthPct = Math.min(50, (Math.abs(c.weight) / maxW) * 50);
      return `
        <div class="contrib-row">
          <div class="contrib-feat">${c.feature}</div>
          <div class="contrib-bar-track"><div class="contrib-bar-fill ${sign}" style="width:${widthPct}%"></div></div>
          <div class="contrib-weight ${sign}">${c.weight >= 0 ? '+' : ''}${c.weight.toFixed(3)}</div>
        </div>`;
    }).join('');

    out.innerHTML = `
      <div class="lime-prediction">
        <div class="lime-class-badge ${r.predicted_class}">${r.predicted_class}</div>
        <div class="lime-prob-bars">
          <div class="prob-row"><span>benign</span><div class="prob-track"><div class="prob-fill b" style="width:${bPct}%"></div></div><span class="prob-val">${bPct}%</span></div>
          <div class="prob-row"><span>malignant</span><div class="prob-track"><div class="prob-fill m" style="width:${mPct}%"></div></div><span class="prob-val">${mPct}%</span></div>
        </div>
      </div>
      <p style="font-family:var(--mono); font-size:11px; color:var(--ink-mute); text-transform:uppercase; letter-spacing:0.06em; margin: 0 0 16px 0;">${r.note}</p>
      <div class="contrib-list">${contribsHTML}</div>
      <div class="contrib-legend">
        <span class="lg-${awayLabel === 'benign' ? 'benign' : 'malignant'}">← supports ${awayLabel}</span>
        <span class="lg-${towardLabel === 'benign' ? 'benign' : 'malignant'}">supports ${towardLabel} →</span>
      </div>`;
  } catch (e) {
    out.innerHTML = `<p style="font-family:var(--mono); color:var(--malignant); padding:24px;">Prediction failed: ${e.message}</p>`;
  }
}

// ================================================================
// Toggles + footer
// ================================================================

function wireToggles() {
  document.querySelectorAll('#perf-ds-toggle button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#perf-ds-toggle button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.perfDs = btn.dataset.ds;
      renderPerf();
    });
  });
  document.querySelectorAll('#ga-ds-toggle button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#ga-ds-toggle button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.gaDs = btn.dataset.ds;
      renderGAChart();
      renderFeatureBars();
    });
  });
  document.querySelectorAll('#lime-ds-toggle button').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#lime-ds-toggle button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.limeDs = btn.dataset.ds;
      state.limeInstance = 0;
      renderLIMEInstanceSelect();
      renderLIMEDisplay();
    });
  });
}

function renderFooter() {
  const t = state.results.wall_time_sec;
  document.getElementById('footer-runtime').textContent = `pipeline: ${t}s`;
}

boot();
