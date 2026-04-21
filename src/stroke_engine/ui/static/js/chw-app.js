/**
 * CHW Stroke Screening PWA — main application logic.
 *
 * Features:
 *   - PIN authentication with 15-min session timeout
 *   - Multi-step screening wizard (consent → demographics → FAST → timing → vitals → history)
 *   - Offline-first: stores screenings in IndexedDB, syncs when online
 *   - i18n: 4 SA languages (en, af, xh, zu) via chw-i18n.js
 *   - Audit logging (local)
 */

/* global t, getAvailableLanguages, CHW_I18N */

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
const CHW_PIN = '1234'; // Demo PIN — in production, validate server-side
const SESSION_TIMEOUT_MS = 15 * 60 * 1000; // 15 minutes
const DB_NAME = 'CHWScreeningDB';
const DB_VERSION = 1;
const API_SCREEN = '/api/v1/chw/screen';
const API_SYNC = '/api/v1/chw/sync';

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
let currentLang = localStorage.getItem('chw_lang') || 'en';
let currentStep = 0;
let sessionTimer = null;
let db = null;

const STEPS = ['consent', 'demographics', 'fast', 'timing', 'vitals', 'history'];

// Form state
const formData = {
  patient_consent_given: false,
  consent_witness: '',
  patient_age: null,
  patient_sex: null,
  fast_face: null,
  fast_arm: null,
  fast_speech: null,
  symptom_onset_known: false,
  hours_since_onset: null,
  sbp_mmhg: null,
  dbp_mmhg: null,
  blood_glucose_mmol: null,
  history_seizures: false,
  history_bells_palsy: false,
  history_migraine_aura: false,
  on_diabetes_medication: false,
  similar_episodes_past: false,
  episodes_in_last_month: null,
};

// ---------------------------------------------------------------------------
// IndexedDB
// ---------------------------------------------------------------------------
function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = (e) => {
      const idb = e.target.result;
      if (!idb.objectStoreNames.contains('screenings')) {
        const store = idb.createObjectStore('screenings', { keyPath: 'id', autoIncrement: true });
        store.createIndex('synced', 'synced', { unique: false });
        store.createIndex('created_at', 'created_at', { unique: false });
      }
      if (!idb.objectStoreNames.contains('auditLog')) {
        idb.createObjectStore('auditLog', { keyPath: 'id', autoIncrement: true });
      }
    };
    req.onsuccess = (e) => { db = e.target.result; resolve(db); };
    req.onerror = (e) => reject(e.target.error);
  });
}

function saveScreening(data) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction('screenings', 'readwrite');
    const store = tx.objectStore('screenings');
    store.add({ ...data, synced: false, created_at: new Date().toISOString() });
    tx.oncomplete = () => resolve();
    tx.onerror = (e) => reject(e.target.error);
  });
}

function getUnsyncedScreenings() {
  return new Promise((resolve, reject) => {
    const tx = db.transaction('screenings', 'readonly');
    const store = tx.objectStore('screenings');
    const idx = store.index('synced');
    const req = idx.getAll(false);
    req.onsuccess = () => resolve(req.result);
    req.onerror = (e) => reject(e.target.error);
  });
}

function markSynced(id) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction('screenings', 'readwrite');
    const store = tx.objectStore('screenings');
    const getReq = store.get(id);
    getReq.onsuccess = () => {
      const record = getReq.result;
      if (record) {
        record.synced = true;
        record.synced_at = new Date().toISOString();
        store.put(record);
      }
      resolve();
    };
    getReq.onerror = (e) => reject(e.target.error);
  });
}

function logAudit(action, detail) {
  if (!db) return;
  try {
    const tx = db.transaction('auditLog', 'readwrite');
    tx.objectStore('auditLog').add({
      action, detail, timestamp: new Date().toISOString(),
      chw_id: localStorage.getItem('chw_id') || 'unknown',
    });
  } catch (_) { /* audit logging is best-effort */ }
}

// ---------------------------------------------------------------------------
// PIN Authentication
// ---------------------------------------------------------------------------
function checkSession() {
  const lastActivity = parseInt(localStorage.getItem('chw_last_activity') || '0', 10);
  if (Date.now() - lastActivity > SESSION_TIMEOUT_MS) {
    logout();
    return false;
  }
  resetSessionTimer();
  return true;
}

function resetSessionTimer() {
  localStorage.setItem('chw_last_activity', Date.now().toString());
  clearTimeout(sessionTimer);
  sessionTimer = setTimeout(() => {
    logout();
    showToast(t('session_expired', currentLang), 'warning');
  }, SESSION_TIMEOUT_MS);
}

function login(pin) {
  if (pin === CHW_PIN) {
    localStorage.setItem('chw_authenticated', 'true');
    resetSessionTimer();
    logAudit('login', 'CHW authenticated');
    showApp();
    return true;
  }
  return false;
}

function logout() {
  localStorage.removeItem('chw_authenticated');
  localStorage.removeItem('chw_last_activity');
  clearTimeout(sessionTimer);
  logAudit('logout', 'Session ended');
  showLogin();
}

// ---------------------------------------------------------------------------
// UI Rendering
// ---------------------------------------------------------------------------
function showLogin() {
  document.getElementById('login-screen').classList.remove('hidden');
  document.getElementById('app-screen').classList.add('hidden');
  document.getElementById('result-screen').classList.add('hidden');
  updateI18nElements();
}

function showApp() {
  document.getElementById('login-screen').classList.add('hidden');
  document.getElementById('app-screen').classList.remove('hidden');
  document.getElementById('result-screen').classList.add('hidden');
  currentStep = 0;
  resetForm();
  renderStep();
  updateSyncBadge();
}

function showResult(result) {
  document.getElementById('login-screen').classList.add('hidden');
  document.getElementById('app-screen').classList.add('hidden');
  document.getElementById('result-screen').classList.remove('hidden');
  renderResult(result);
}

function renderStep() {
  if (!checkSession()) return;

  const container = document.getElementById('step-container');
  const stepName = STEPS[currentStep];
  const stepFn = {
    consent: renderConsent,
    demographics: renderDemographics,
    fast: renderFAST,
    timing: renderTiming,
    vitals: renderVitals,
    history: renderHistory,
  }[stepName];

  container.innerHTML = stepFn();

  // Progress
  document.getElementById('step-indicator').textContent =
    `${currentStep + 1} ${t('step_of', currentLang)} ${STEPS.length}`;
  document.getElementById('progress-fill').style.width =
    `${((currentStep + 1) / STEPS.length) * 100}%`;

  // Navigation buttons
  document.getElementById('btn-back').classList.toggle('hidden', currentStep === 0);
  const isLast = currentStep === STEPS.length - 1;
  document.getElementById('btn-next').textContent = isLast ? t('submit', currentLang) : t('next', currentLang);
}

function renderConsent() {
  return `
    <h2 class="step-title">${t('consent_title', currentLang)}</h2>
    <p class="step-desc">${t('consent_text', currentLang)}</p>
    <label class="checkbox-label">
      <input type="checkbox" id="consent-check" ${formData.patient_consent_given ? 'checked' : ''}
        onchange="formData.patient_consent_given = this.checked">
      ${t('consent_given', currentLang)}
    </label>
    <div class="field-group">
      <label>${t('consent_witness', currentLang)}</label>
      <input type="text" id="consent-witness" value="${formData.consent_witness}"
        onchange="formData.consent_witness = this.value" placeholder="${t('consent_witness', currentLang)}">
    </div>
  `;
}

function renderDemographics() {
  return `
    <h2 class="step-title">${t('demo_title', currentLang)}</h2>
    <div class="field-group">
      <label>${t('demo_age', currentLang)}</label>
      <input type="number" id="demo-age" min="0" max="120"
        value="${formData.patient_age || ''}"
        onchange="formData.patient_age = parseInt(this.value) || null"
        inputmode="numeric">
    </div>
    <div class="field-group">
      <label>${t('demo_sex', currentLang)}</label>
      <div class="toggle-group">
        <button type="button" class="toggle-btn ${formData.patient_sex === 'male' ? 'active' : ''}"
          onclick="formData.patient_sex = 'male'; renderStep()">
          ${t('demo_male', currentLang)}
        </button>
        <button type="button" class="toggle-btn ${formData.patient_sex === 'female' ? 'active' : ''}"
          onclick="formData.patient_sex = 'female'; renderStep()">
          ${t('demo_female', currentLang)}
        </button>
      </div>
    </div>
  `;
}

function renderFAST() {
  function fastBtn(field, value, label) {
    const isActive = formData[field] === value;
    return `<button type="button" class="toggle-btn ${isActive ? 'active' : ''}"
      onclick="formData['${field}'] = ${value}; renderStep()">${label}</button>`;
  }
  function fastRow(field, question) {
    return `
      <div class="fast-item">
        <p class="fast-question">${question}</p>
        <div class="toggle-group">
          ${fastBtn(field, true, t('fast_yes', currentLang))}
          ${fastBtn(field, false, t('fast_no', currentLang))}
          ${fastBtn(field, null, t('fast_skip', currentLang))}
        </div>
      </div>
    `;
  }
  return `
    <h2 class="step-title">${t('fast_title', currentLang)}</h2>
    <p class="step-desc">${t('fast_intro', currentLang)}</p>
    ${fastRow('fast_face', t('fast_face', currentLang))}
    ${fastRow('fast_arm', t('fast_arm', currentLang))}
    ${fastRow('fast_speech', t('fast_speech', currentLang))}
  `;
}

function renderTiming() {
  return `
    <h2 class="step-title">${t('time_title', currentLang)}</h2>
    <label class="checkbox-label">
      <input type="checkbox" ${formData.symptom_onset_known ? 'checked' : ''}
        onchange="formData.symptom_onset_known = this.checked; renderStep()">
      ${t('time_known', currentLang)}
    </label>
    ${formData.symptom_onset_known ? `
      <div class="field-group">
        <label>${t('time_hours', currentLang)}</label>
        <input type="number" min="0" max="168" step="0.5"
          value="${formData.hours_since_onset || ''}"
          onchange="formData.hours_since_onset = parseFloat(this.value) || null"
          inputmode="decimal">
      </div>
    ` : `
      <p class="info-text">${t('time_unknown', currentLang)}</p>
    `}
  `;
}

function renderVitals() {
  return `
    <h2 class="step-title">${t('vitals_title', currentLang)}</h2>
    <div class="field-group">
      <label>${t('vitals_sbp', currentLang)}</label>
      <input type="number" min="50" max="300"
        value="${formData.sbp_mmhg || ''}"
        onchange="formData.sbp_mmhg = parseInt(this.value) || null"
        inputmode="numeric" placeholder="120">
    </div>
    <div class="field-group">
      <label>${t('vitals_dbp', currentLang)}</label>
      <input type="number" min="30" max="200"
        value="${formData.dbp_mmhg || ''}"
        onchange="formData.dbp_mmhg = parseInt(this.value) || null"
        inputmode="numeric" placeholder="80">
    </div>
    <div class="field-group">
      <label>${t('vitals_glucose', currentLang)}</label>
      <input type="number" min="0.5" max="40" step="0.1"
        value="${formData.blood_glucose_mmol || ''}"
        onchange="formData.blood_glucose_mmol = parseFloat(this.value) || null"
        inputmode="decimal" placeholder="5.5">
    </div>
  `;
}

function renderHistory() {
  function histCheck(field, label) {
    return `
      <label class="checkbox-label">
        <input type="checkbox" ${formData[field] ? 'checked' : ''}
          onchange="formData['${field}'] = this.checked; renderStep()">
        ${label}
      </label>
    `;
  }
  return `
    <h2 class="step-title">${t('history_title', currentLang)}</h2>
    ${histCheck('history_seizures', t('history_seizures', currentLang))}
    ${histCheck('history_bells_palsy', t('history_bells', currentLang))}
    ${histCheck('history_migraine_aura', t('history_migraine', currentLang))}
    ${histCheck('on_diabetes_medication', t('history_diabetes_meds', currentLang))}
    ${histCheck('similar_episodes_past', t('history_similar', currentLang))}
    ${formData.similar_episodes_past ? `
      <div class="field-group">
        <label>${t('history_episodes', currentLang)}</label>
        <input type="number" min="0" max="100"
          value="${formData.episodes_in_last_month || ''}"
          onchange="formData.episodes_in_last_month = parseInt(this.value) || null"
          inputmode="numeric">
      </div>
    ` : ''}
  `;
}

// ---------------------------------------------------------------------------
// Result rendering
// ---------------------------------------------------------------------------
function renderResult(result) {
  const tierColors = {
    immediate: '#b91c1c',
    urgent: '#b45309',
    routine: '#1e40af',
    safety_net: '#64748b',
  };
  const tierKey = 'tier_' + result.referral_tier;
  const color = tierColors[result.referral_tier] || '#64748b';

  let html = `
    <h2 class="step-title">${t('result_title', currentLang)}</h2>
    <div class="result-tier" style="background: ${color}; color: white; padding: 16px; border-radius: 8px; text-align: center; margin: 12px 0;">
      <div style="font-size: 1.4rem; font-weight: 700;">${t(tierKey, currentLang)}</div>
      <div style="font-size: 0.85rem; margin-top: 4px;">${result.time_frame}</div>
    </div>
    <div class="result-section">
      <strong>${t('action_label', currentLang)}:</strong>
      <p>${result.action_required}</p>
    </div>
    <div class="result-section">
      <strong>${t('facility_label', currentLang)}:</strong>
      <p>${result.facility_instruction}</p>
    </div>
  `;

  if (result.mimic_flags && result.mimic_flags.length > 0) {
    const detected = result.mimic_flags.filter(f => f.detected);
    if (detected.length > 0) {
      html += `<div class="result-section warning-box">
        <strong>${t('mimics_label', currentLang)}:</strong>
        <ul>${detected.map(f => `<li><strong>${f.condition}</strong>: ${f.detail}</li>`).join('')}</ul>
      </div>`;
    }
  }

  if (result.warnings && result.warnings.length > 0) {
    html += `<div class="result-section">
      <strong>${t('warnings_label', currentLang)}:</strong>
      <ul>${result.warnings.map(w => `<li>${w}</li>`).join('')}</ul>
    </div>`;
  }

  html += `<div class="result-section">
    <strong>${t('handover_label', currentLang)}:</strong>
    <p class="handover-text">${result.handover_summary}</p>
  </div>`;

  document.getElementById('result-container').innerHTML = html;
}

// ---------------------------------------------------------------------------
// Form validation & submission
// ---------------------------------------------------------------------------
function validateStep() {
  const step = STEPS[currentStep];
  if (step === 'consent' && !formData.patient_consent_given) {
    showToast(t('consent_required', currentLang), 'warning');
    return false;
  }
  if (step === 'demographics') {
    if (!formData.patient_age || !formData.patient_sex) {
      showToast(t('demo_age', currentLang) + ' / ' + t('demo_sex', currentLang), 'warning');
      return false;
    }
  }
  return true;
}

async function submitScreening() {
  const payload = {
    patient_age: formData.patient_age,
    patient_sex: formData.patient_sex,
    fast: {
      face_droop: formData.fast_face,
      arm_weakness: formData.fast_arm,
      speech_difficulty: formData.fast_speech,
    },
    symptom_onset_known: formData.symptom_onset_known,
    hours_since_onset: formData.hours_since_onset,
    sbp_mmhg: formData.sbp_mmhg,
    dbp_mmhg: formData.dbp_mmhg,
    blood_glucose_mmol: formData.blood_glucose_mmol,
    history_seizures: formData.history_seizures,
    history_bells_palsy: formData.history_bells_palsy,
    history_migraine_aura: formData.history_migraine_aura,
    on_diabetes_medication: formData.on_diabetes_medication,
    similar_episodes_past: formData.similar_episodes_past,
    episodes_in_last_month: formData.episodes_in_last_month,
    patient_consent_given: formData.patient_consent_given,
    consent_witness: formData.consent_witness,
    chw_id: localStorage.getItem('chw_id') || null,
    created_offline: !navigator.onLine,
  };

  // Try online submission first
  if (navigator.onLine) {
    try {
      const resp = await fetch(API_SCREEN, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (resp.ok) {
        const result = await resp.json();
        await saveScreening({ request: payload, result, synced: true });
        logAudit('screening_submitted', `tier=${result.referral_tier}`);
        showResult(result);
        return;
      }
    } catch (_) {
      // Fall through to offline
    }
  }

  // Offline: save locally, show client-side result placeholder
  payload.created_offline = true;
  await saveScreening({ request: payload, result: null, synced: false });
  logAudit('screening_saved_offline', 'Saved for later sync');
  updateSyncBadge();

  // Show a basic offline result
  showResult({
    referral_tier: guessOfflineTier(payload),
    action_required: 'Screening saved offline. Full recommendation will be available after sync.',
    time_frame: 'Sync when online',
    facility_instruction: 'Refer based on FAST result and vitals.',
    mimic_flags: [],
    warnings: ['This result was generated offline — sync for full analysis.'],
    handover_summary: `FAST: F:${payload.fast.face_droop ? '+' : '-'} A:${payload.fast.arm_weakness ? '+' : '-'} S:${payload.fast.speech_difficulty ? '+' : '-'}`,
  });
}

/** Basic offline tier guess — conservative (over-refers). */
function guessOfflineTier(p) {
  const fastPos = p.fast.face_droop || p.fast.arm_weakness || p.fast.speech_difficulty;
  if (fastPos && p.symptom_onset_known && p.hours_since_onset <= 6) return 'immediate';
  if (fastPos) return 'urgent';
  if (p.sbp_mmhg > 180 || p.dbp_mmhg > 110) return 'urgent';
  if (p.similar_episodes_past) return 'routine';
  return 'safety_net';
}

// ---------------------------------------------------------------------------
// Sync
// ---------------------------------------------------------------------------
async function syncScreenings() {
  if (!navigator.onLine) return;
  const unsynced = await getUnsyncedScreenings();
  if (unsynced.length === 0) return;

  const syncBtn = document.getElementById('sync-btn');
  if (syncBtn) syncBtn.textContent = t('syncing', currentLang);

  const cases = unsynced.map(s => ({ case: s.request }));
  try {
    const resp = await fetch(API_SYNC, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cases }),
    });
    if (resp.ok) {
      for (const s of unsynced) {
        await markSynced(s.id);
      }
      logAudit('sync_completed', `${unsynced.length} screenings synced`);
    }
  } catch (e) {
    logAudit('sync_failed', e.message);
  }
  updateSyncBadge();
}

async function updateSyncBadge() {
  try {
    const unsynced = await getUnsyncedScreenings();
    const badge = document.getElementById('sync-badge');
    const btn = document.getElementById('sync-btn');
    if (badge && btn) {
      if (unsynced.length > 0) {
        badge.textContent = `${unsynced.length} ${t('sync_pending', currentLang)}`;
        badge.classList.remove('hidden');
        btn.classList.remove('hidden');
        btn.textContent = t('sync_now', currentLang);
      } else {
        badge.classList.add('hidden');
        btn.classList.add('hidden');
      }
    }
  } catch (_) { /* IndexedDB may not be ready */ }
}

// ---------------------------------------------------------------------------
// i18n
// ---------------------------------------------------------------------------
function setLanguage(lang) {
  currentLang = lang;
  localStorage.setItem('chw_lang', lang);
  updateI18nElements();
  // Re-render current view
  if (!document.getElementById('login-screen').classList.contains('hidden')) {
    showLogin();
  } else if (!document.getElementById('app-screen').classList.contains('hidden')) {
    renderStep();
  }
}

function updateI18nElements() {
  document.querySelectorAll('[data-i18n]').forEach(el => {
    el.textContent = t(el.dataset.i18n, currentLang);
  });
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function resetForm() {
  Object.keys(formData).forEach(k => {
    if (typeof formData[k] === 'boolean') formData[k] = false;
    else formData[k] = null;
  });
  formData.consent_witness = '';
}

function showToast(msg, type) {
  const toast = document.getElementById('toast');
  if (!toast) return;
  toast.textContent = msg;
  toast.className = 'toast ' + (type || 'info');
  toast.classList.remove('hidden');
  setTimeout(() => toast.classList.add('hidden'), 3000);
}

// ---------------------------------------------------------------------------
// Navigation
// ---------------------------------------------------------------------------
function nextStep() {
  if (!validateStep()) return;
  if (currentStep < STEPS.length - 1) {
    currentStep++;
    renderStep();
  } else {
    submitScreening();
  }
  resetSessionTimer();
}

function prevStep() {
  if (currentStep > 0) {
    currentStep--;
    renderStep();
  }
  resetSessionTimer();
}

function startNewScreening() {
  showApp();
}

// ---------------------------------------------------------------------------
// Connectivity
// ---------------------------------------------------------------------------
function updateOnlineStatus() {
  const badge = document.getElementById('online-badge');
  if (!badge) return;
  if (navigator.onLine) {
    badge.textContent = t('online', currentLang);
    badge.className = 'status-badge status-online';
    syncScreenings();
  } else {
    badge.textContent = t('offline', currentLang);
    badge.className = 'status-badge status-offline';
  }
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
document.addEventListener('DOMContentLoaded', async () => {
  await openDB();

  // Language selector
  const langSelect = document.getElementById('lang-select');
  if (langSelect) {
    getAvailableLanguages().forEach(l => {
      const opt = document.createElement('option');
      opt.value = l.code;
      opt.textContent = l.name;
      if (l.code === currentLang) opt.selected = true;
      langSelect.appendChild(opt);
    });
    langSelect.addEventListener('change', (e) => setLanguage(e.target.value));
  }

  // PIN form
  const pinForm = document.getElementById('pin-form');
  if (pinForm) {
    pinForm.addEventListener('submit', (e) => {
      e.preventDefault();
      const pin = document.getElementById('pin-input').value;
      if (!login(pin)) {
        document.getElementById('pin-error').textContent = t('pin_error', currentLang);
        document.getElementById('pin-error').classList.remove('hidden');
      }
    });
  }

  // Nav buttons
  document.getElementById('btn-next').addEventListener('click', nextStep);
  document.getElementById('btn-back').addEventListener('click', prevStep);
  document.getElementById('btn-new').addEventListener('click', startNewScreening);
  document.getElementById('sync-btn').addEventListener('click', syncScreenings);

  // Online/offline
  window.addEventListener('online', updateOnlineStatus);
  window.addEventListener('offline', updateOnlineStatus);
  updateOnlineStatus();

  // Check session
  if (localStorage.getItem('chw_authenticated') === 'true' && checkSession()) {
    showApp();
  } else {
    showLogin();
  }
});
