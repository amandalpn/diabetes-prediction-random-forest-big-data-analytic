const PRESETS = {
  low: {
    gender: 'Female',
    age: 29,
    bmi: 22.1,
    smoking_history: 'non-smoker',
    HbA1c_level: 5.2,
    blood_glucose_level: 95,
    hypertension: false,
    heart_disease: false,
  },
  moderate: {
    gender: 'Male',
    age: 49,
    bmi: 27.6,
    smoking_history: 'past_smoker',
    HbA1c_level: 6.1,
    blood_glucose_level: 145,
    hypertension: false,
    heart_disease: false,
  },
  high: {
    gender: 'Male',
    age: 62,
    bmi: 32.8,
    smoking_history: 'current',
    HbA1c_level: 7.4,
    blood_glucose_level: 210,
    hypertension: true,
    heart_disease: true,
  },
};

const form = document.getElementById('predict-form');
const submitBtn = document.getElementById('submit-btn');

async function loadMetrics() {
  try {
    const res = await fetch('/api/metrics');
    if (!res.ok) return;
    const data = await res.json();

    document.getElementById('dataset-count').textContent = data.dataset_rows_cleaned.toLocaleString('en-US');
    document.getElementById('metric-accuracy').textContent = `${(data.accuracy * 100).toFixed(1)}%`;
    document.getElementById('metric-recall').textContent = `${(data.positive_recall * 100).toFixed(1)}%`;
    document.getElementById('metric-f1').textContent = data.positive_f1.toFixed(2);

    const impList = document.getElementById('importance-list');
    impList.innerHTML = '';
    const maxImp = Math.max(...data.top_features.map((f) => f.importance), 0.01);

    data.top_features.forEach((item) => {
      const row = document.createElement('div');
      row.className = 'imp-row';

      const meta = document.createElement('div');
      meta.className = 'imp-meta';

      const name = document.createElement('span');
      name.textContent = item.feature;

      const val = document.createElement('span');
      val.className = 'mono';
      val.textContent = `${(item.importance * 100).toFixed(1)}%`;

      meta.append(name, val);

      const track = document.createElement('div');
      track.className = 'imp-bar-track';

      const fill = document.createElement('div');
      fill.className = 'imp-bar-fill';
      fill.style.width = `${(item.importance / maxImp) * 100}%`;

      track.appendChild(fill);
      row.append(meta, track);
      impList.appendChild(row);
    });
  } catch (err) {
    console.error('Failed to load metrics:', err);
  }
}

function renderResult(data) {
  const badge = document.getElementById('risk-badge');
  badge.textContent = data.risk_level;
  badge.className = `risk-pill ${data.risk_code}`;

  document.getElementById('risk-binary').textContent =
    data.prediction === 1 ? 'Class 1 (Positive)' : 'Class 0 (Negative)';
  document.getElementById('prob-percent').textContent = `${data.probability_percent.toFixed(1)}%`;

  const ring = document.getElementById('donut-ring');
  const circumference = 301.59;
  const offset = circumference - (data.probability_percent / 100) * circumference;
  ring.style.strokeDashoffset = Math.min(Math.max(offset, 0), circumference).toFixed(2);
  ring.setAttribute('class', `donut-fill ${data.risk_code}`);

  document.getElementById('result-summary').textContent = data.summary;

  const list = document.getElementById('factors-list');
  list.innerHTML = '';
  data.factors.forEach((factor) => {
    const card = document.createElement('div');
    card.className = 'factor-item neu-pressed';

    const top = document.createElement('div');
    top.className = 'factor-top';

    const title = document.createElement('span');
    title.className = 'factor-name';
    title.textContent = factor.name;

    const pill = document.createElement('span');
    pill.className = `factor-pill ${factor.status} mono`;
    pill.textContent = factor.value;

    top.append(title, pill);

    const note = document.createElement('div');
    note.className = 'factor-note';
    note.textContent = factor.note;

    card.append(top, note);
    list.appendChild(card);
  });
}

async function runPrediction() {
  submitBtn.disabled = true;
  submitBtn.textContent = 'Running...';

  const payload = {
    gender: document.getElementById('gender').value,
    age: parseFloat(document.getElementById('age').value),
    hypertension: document.getElementById('hypertension').checked ? 1 : 0,
    heart_disease: document.getElementById('heart_disease').checked ? 1 : 0,
    smoking_history: document.getElementById('smoking_history').value,
    bmi: parseFloat(document.getElementById('bmi').value),
    HbA1c_level: parseFloat(document.getElementById('HbA1c_level').value),
    blood_glucose_level: parseFloat(document.getElementById('blood_glucose_level').value),
  };

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error('Prediction request failed');
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    document.getElementById('result-summary').textContent =
      'Unable to run prediction. Please check your input values.';
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = 'Run Screening';
  }
}

document.querySelectorAll('.preset-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.preset-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    const preset = PRESETS[btn.dataset.preset];
    if (!preset) return;
    document.getElementById('gender').value = preset.gender;
    document.getElementById('age').value = preset.age;
    document.getElementById('bmi').value = preset.bmi;
    document.getElementById('smoking_history').value = preset.smoking_history;
    document.getElementById('HbA1c_level').value = preset.HbA1c_level;
    document.getElementById('blood_glucose_level').value = preset.blood_glucose_level;
    document.getElementById('hypertension').checked = preset.hypertension;
    document.getElementById('heart_disease').checked = preset.heart_disease;
    runPrediction();
  });
});

form.addEventListener('submit', (e) => {
  e.preventDefault();
  runPrediction();
});

document.querySelectorAll('.nav-item[data-section]').forEach((link) => {
  link.addEventListener('click', (e) => {
    e.preventDefault();
    document.querySelectorAll('.nav-item[data-section]').forEach((el) => el.classList.remove('active'));
    link.classList.add('active');

    const targetId = link.dataset.section;
    const target = document.getElementById(targetId);
    if (!target) return;

    target.scrollIntoView({ behavior: 'smooth', block: 'center' });
    if (target.classList.contains('panel')) {
      target.classList.add('panel-focus-ring');
      setTimeout(() => target.classList.remove('panel-focus-ring'), 1200);
    }
  });
});

loadMetrics();
runPrediction();
