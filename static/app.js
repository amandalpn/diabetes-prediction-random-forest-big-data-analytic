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
let cachedBrowserModel = null;

async function loadBrowserModel() {
  if (cachedBrowserModel) return cachedBrowserModel;
  const res = await fetch('./static/model.json');
  if (!res.ok) throw new Error('Unable to load static/model.json');
  cachedBrowserModel = await res.json();
  return cachedBrowserModel;
}

function interpretFactors(payload) {
  const factors = [];

  if (payload.HbA1c_level >= 6.5) {
    factors.push({ name: 'HbA1c Level', value: `${payload.HbA1c_level.toFixed(1)}%`, status: 'high', note: 'Above 6.5% clinical threshold (strongest model predictor).' });
  } else if (payload.HbA1c_level >= 5.7) {
    factors.push({ name: 'HbA1c Level', value: `${payload.HbA1c_level.toFixed(1)}%`, status: 'moderate', note: 'Within 5.7% to 6.4% pre-diabetic range.' });
  } else {
    factors.push({ name: 'HbA1c Level', value: `${payload.HbA1c_level.toFixed(1)}%`, status: 'normal', note: 'Within normal glycemic range (< 5.7%).' });
  }

  if (payload.blood_glucose_level >= 140) {
    factors.push({ name: 'Blood Glucose', value: `${Math.round(payload.blood_glucose_level)} mg/dL`, status: 'high', note: 'Elevated glucose level (>= 140 mg/dL).' });
  } else {
    factors.push({ name: 'Blood Glucose', value: `${Math.round(payload.blood_glucose_level)} mg/dL`, status: 'normal', note: 'Within typical baseline range (< 140 mg/dL).' });
  }

  if (payload.bmi >= 30) {
    factors.push({ name: 'BMI', value: payload.bmi.toFixed(1), status: 'high', note: 'Obesity range (>= 30.0), increases metabolic risk.' });
  } else if (payload.bmi >= 25) {
    factors.push({ name: 'BMI', value: payload.bmi.toFixed(1), status: 'moderate', note: 'Overweight range (25.0 to 29.9).' });
  } else {
    factors.push({ name: 'BMI', value: payload.bmi.toFixed(1), status: 'normal', note: 'Healthy or lean range (< 25.0).' });
  }

  if (payload.age >= 45 || payload.hypertension === 1 || payload.heart_disease === 1) {
    const notes = [];
    if (payload.age >= 45) notes.push(`age ${Math.round(payload.age)}`);
    if (payload.hypertension === 1) notes.push('hypertension');
    if (payload.heart_disease === 1) notes.push('heart disease');
    factors.push({ name: 'Clinical History', value: notes.join(', '), status: 'moderate', note: 'Additional demographic or cardiovascular risk factors present.' });
  } else {
    factors.push({ name: 'Clinical History', value: 'No comorbidities', status: 'normal', note: 'No hypertension or heart disease reported.' });
  }

  return factors;
}

async function predictLocally(payload) {
  const model = await loadBrowserModel();
  const numVals = model.num_features.map((key, idx) => {
    const raw = Number(payload[key]);
    return (raw - model.scaler_mean[idx]) / model.scaler_scale[idx];
  });
  const genderVec = model.cat_categories[0].map((c) => (c === payload.gender ? 1 : 0));
  const smokingVec = model.cat_categories[1].map((c) => (c === payload.smoking_history ? 1 : 0));
  const features = numVals.concat(genderVec, smokingVec);

  let probSum = 0;
  for (const tree of model.trees) {
    let node = 0;
    while (tree.l[node] !== -1) {
      const fIdx = tree.f[node];
      node = features[fIdx] <= tree.t[node] ? tree.l[node] : tree.r[node];
    }
    probSum += tree.p[node];
  }

  const proba = probSum / model.trees.length;
  const pred = proba >= 0.5 ? 1 : 0;

  let riskLevel = 'Low Risk';
  let riskCode = 'low';
  let summary = 'The model estimates a low likelihood of diabetes given the current clinical profile.';
  if (proba >= 0.6) {
    riskLevel = 'Elevated Risk';
    riskCode = 'high';
    summary = 'The model estimates an elevated likelihood of diabetes based on the submitted clinical markers. Clinical follow-up is recommended.';
  } else if (proba >= 0.3) {
    riskLevel = 'Moderate Risk';
    riskCode = 'moderate';
    summary = 'The model indicates borderline risk signals. Monitoring HbA1c, blood glucose, and lifestyle factors is advisable.';
  }

  return {
    prediction: pred,
    probability: Number(proba.toFixed(4)),
    probability_percent: Number((proba * 100).toFixed(1)),
    risk_level: riskLevel,
    risk_code: riskCode,
    summary,
    factors: interpretFactors(payload),
  };
}

async function loadMetrics() {
  try {
    let res = await fetch('/api/metrics').catch(() => null);
    if (!res || !res.ok) {
      res = await fetch('./static/model_metrics.json');
    }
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
    let data = null;
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.ok) data = await res.json();
    } catch (_) {
      data = null;
    }

    if (!data) {
      data = await predictLocally(payload);
    }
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
