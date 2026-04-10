/**
 * Main PWA application logic for the Stroke Triage tool.
 *
 * Handles:
 *   - Service worker registration
 *   - Form data collection from the triage UI
 *   - Client-side triage evaluation (offline-capable)
 *   - Result display and action list rendering
 *   - IndexedDB persistence (save case + result)
 *   - Background sync queue management
 *   - Online/offline status indicators
 */

const TriageApp = (() => {
  'use strict';

  // -----------------------------------------------------------------
  // Service Worker Registration
  // -----------------------------------------------------------------

  async function registerServiceWorker() {
    if (!('serviceWorker' in navigator)) {
      console.warn('[App] Service workers not supported');
      return;
    }
    try {
      const registration = await navigator.serviceWorker.register('/sw.js', {
        scope: '/',
      });
      console.log('[App] Service worker registered:', registration.scope);

      // Listen for sync completion messages
      navigator.serviceWorker.addEventListener('message', (event) => {
        if (event.data.type === 'SYNC_COMPLETE') {
          console.log(`[App] Background sync completed: ${event.data.synced} cases`);
          updateSyncStatus();
        }
      });
    } catch (error) {
      console.error('[App] Service worker registration failed:', error);
    }
  }

  // -----------------------------------------------------------------
  // Online / Offline Status
  // -----------------------------------------------------------------

  function initConnectivityMonitor() {
    updateOnlineStatus();
    window.addEventListener('online', () => {
      updateOnlineStatus();
      triggerSync();
    });
    window.addEventListener('offline', updateOnlineStatus);
  }

  function updateOnlineStatus() {
    const indicator = document.getElementById('connectivity-status');
    if (!indicator) return;

    if (navigator.onLine) {
      indicator.textContent = 'Online';
      indicator.className = 'status-badge status-online';
    } else {
      indicator.textContent = 'Offline';
      indicator.className = 'status-badge status-offline';
    }
  }

  async function updateSyncStatus() {
    const el = document.getElementById('sync-status');
    if (!el) return;

    try {
      const stats = await TriageDB.getStats();
      const dlqItems = await TriageDB.getDeadLetterQueue();
      const dlqCount = dlqItems.length;

      if (dlqCount > 0) {
        el.textContent = `${stats.pending} pending, ${dlqCount} failed (max retries)`;
        el.className = 'sync-info sync-error';
      } else if (stats.pending > 0) {
        el.textContent = `${stats.pending} case(s) pending sync`;
        el.className = 'sync-info sync-pending';
      } else {
        el.textContent = `${stats.total} case(s) saved`;
        el.className = 'sync-info sync-ok';
      }
    } catch (e) {
      el.textContent = '';
    }
  }

  // -----------------------------------------------------------------
  // Sync
  // -----------------------------------------------------------------

  async function triggerSync() {
    if (!navigator.onLine) return;

    // Try Background Sync API first
    if ('serviceWorker' in navigator && 'SyncManager' in window) {
      try {
        const reg = await navigator.serviceWorker.ready;
        await reg.sync.register('sync-triage-cases');
        console.log('[App] Background sync registered');
        return;
      } catch (e) {
        console.warn('[App] Background sync registration failed, using fallback');
      }
    }

    // Fallback: manual sync
    await manualSync();
  }

  async function manualSync() {
    try {
      const queue = await TriageDB.getSyncQueue();
      for (const item of queue) {
        try {
          const payload = JSON.parse(item.payload);
          const response = await fetch('/api/v1/triage/evaluate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          });
          if (response.ok) {
            await TriageDB.removeSyncItem(item.id);
            await TriageDB.markSynced(item.case_id);
          }
        } catch (e) {
          console.warn(`[App] Sync failed for case ${item.case_id}`);
        }
      }
      updateSyncStatus();
    } catch (e) {
      console.error('[App] Manual sync error:', e);
    }
  }

  // -----------------------------------------------------------------
  // Form Data Collection
  // -----------------------------------------------------------------

  /**
   * Collect form data and build a triage case object.
   * @returns {Object} Case data matching TriageCase schema
   */
  function collectFormData() {
    const val = (id) => {
      const el = document.getElementById(id);
      return el ? el.value : null;
    };
    const intVal = (id) => {
      const v = val(id);
      return v !== null && v !== '' ? parseInt(v, 10) : null;
    };
    const boolVal = (id) => {
      const el = document.getElementById(id);
      if (!el) return null;
      if (el.type === 'checkbox') return el.checked;
      if (el.value === 'true') return true;
      if (el.value === 'false') return false;
      return null;
    };
    const radioVal = (name) => {
      const el = document.querySelector(`input[name="${name}"]:checked`);
      return el ? el.value : null;
    };

    // Build RACE assessment
    let race = null;
    const raceFacial = intVal('race-facial-palsy');
    const raceArm = intVal('race-arm-motor');
    const raceLeg = intVal('race-leg-motor');
    const raceGaze = intVal('race-gaze-deviation');
    const raceAphasia = intVal('race-aphasia-agnosia');
    if (raceFacial != null || raceArm != null || raceLeg != null ||
        raceGaze != null || raceAphasia != null) {
      race = {
        facial_palsy: raceFacial,
        arm_motor: raceArm,
        leg_motor: raceLeg,
        gaze_deviation: raceGaze,
        aphasia_agnosia: raceAphasia,
      };
    }

    // Build LAMS assessment
    let lams = null;
    const lamsFace = intVal('lams-facial-droop');
    const lamsArm = intVal('lams-arm-drift');
    const lamsGrip = intVal('lams-grip-strength');
    if (lamsFace != null || lamsArm != null || lamsGrip != null) {
      lams = {
        facial_droop: lamsFace,
        arm_drift: lamsArm,
        grip_strength: lamsGrip,
      };
    }

    // Build FAST assessment
    let fast = null;
    const fastFace = boolVal('fast-face-droop');
    const fastArm = boolVal('fast-arm-weakness');
    const fastSpeech = boolVal('fast-speech-difficulty');
    if (fastFace != null || fastArm != null || fastSpeech != null) {
      fast = {
        face_droop: fastFace,
        arm_weakness: fastArm,
        speech_difficulty: fastSpeech,
      };
    }

    // Parse onset time
    let symptomOnset = null;
    const onsetType = radioVal('onset-type');
    if (onsetType === 'known') {
      const onsetVal = val('symptom-onset');
      if (onsetVal) symptomOnset = new Date(onsetVal).toISOString();
    }

    return {
      case_id: crypto.randomUUID(),
      age: intVal('patient-age'),
      sex: val('patient-sex') || 'unknown',
      symptom_onset: symptomOnset,
      onset_unknown: onsetType === 'unknown',
      wake_up_stroke: onsetType === 'wake-up',
      last_known_well: null,
      race,
      lams,
      fast,
      sbp_mmhg: intVal('sbp'),
      dbp_mmhg: intVal('dbp'),
      heart_rate: intVal('heart-rate'),
      glucose_mmol: null,
      on_blood_thinners: boolVal('on-blood-thinners'),
      history_of_stroke: boolVal('history-stroke'),
      facility_tier: val('facility-tier') || null,
      province: val('province') || null,
      estimated_transfer_minutes: intVal('transfer-time'),
      created_offline: !navigator.onLine,
    };
  }

  // -----------------------------------------------------------------
  // Evaluation & Display
  // -----------------------------------------------------------------

  /**
   * Run triage evaluation and display results.
   */
  async function evaluateAndDisplay() {
    const caseData = collectFormData();

    // Run client-side evaluation
    const result = TriageEngine.evaluate(caseData);

    // Save to IndexedDB
    try {
      await TriageDB.saveCase(caseData);
      await TriageDB.saveResult(result);

      // Queue for sync if offline
      if (!navigator.onLine) {
        await TriageDB.addToSyncQueue(caseData.case_id, caseData);
      }
    } catch (e) {
      console.error('[App] Failed to save to IndexedDB:', e);
    }

    // Display results
    displayResult(result);
    updateSyncStatus();

    // Trigger sync if online
    if (navigator.onLine) {
      triggerSync();
    }
  }

  /**
   * Render triage result into the results panel.
   */
  function displayResult(result) {
    const panel = document.getElementById('result-panel');
    if (!panel) return;

    panel.style.display = 'block';
    panel.scrollIntoView({ behavior: 'smooth' });

    // Urgency banner
    const urgencyColors = {
      emergent: { bg: '#dc2626', text: '#ffffff', label: 'EMERGENT' },
      urgent: { bg: '#f59e0b', text: '#000000', label: 'URGENT' },
      routine: { bg: '#3b82f6', text: '#ffffff', label: 'ROUTINE' },
      observe: { bg: '#6b7280', text: '#ffffff', label: 'OBSERVE' },
    };
    const uc = urgencyColors[result.urgency] || urgencyColors.observe;

    const html = `
      <div class="result-urgency" style="background:${uc.bg};color:${uc.text}">
        <div class="urgency-label">${uc.label}</div>
        <div class="urgency-detail">
          ${result.stroke_suspected ? 'Stroke suspected' : 'Stroke not suspected'}
          ${result.lvo_suspected ? ' — <strong>LVO likely</strong>' : ''}
        </div>
      </div>

      <div class="result-section">
        <h3>Assessment</h3>
        <div class="result-grid">
          <div class="result-item">
            <span class="result-label">Scale Used</span>
            <span class="result-value">${result.scale_used.toUpperCase()}${result.scale_score != null ? ` (score: ${result.scale_score})` : ''}</span>
          </div>
          <div class="result-item">
            <span class="result-label">LVO Probability</span>
            <span class="result-value">${Math.round(result.lvo_probability * 100)}%</span>
          </div>
          <div class="result-item">
            <span class="result-label">Treatment Window</span>
            <span class="result-value">${result.within_treatment_window === true ? 'Within window' :
              result.within_treatment_window === false ? 'Outside window' : 'Unknown'}</span>
          </div>
          <div class="result-item">
            <span class="result-label">Confidence</span>
            <span class="result-value">${Math.round(result.confidence * 100)}% (${result.confidence_level})</span>
          </div>
        </div>
      </div>

      <div class="result-section">
        <h3>Recommendation</h3>
        <div class="result-destination">${result.recommended_destination}</div>
        ${result.thrombolytic_recommendation ? `
          <div class="result-thrombolytic">${result.thrombolytic_recommendation}</div>
        ` : ''}
      </div>

      ${result.immediate_actions.length > 0 ? `
      <div class="result-section">
        <h3>Immediate Actions</h3>
        <ul class="action-list">
          ${result.immediate_actions.map(a => `<li class="${a.startsWith('CRITICAL') || a.startsWith('EMERGENT') ? 'action-critical' : a.startsWith('CAUTION') ? 'action-warning' : ''}">${a}</li>`).join('')}
        </ul>
      </div>
      ` : ''}

      ${result.pre_notification ? `
      <div class="result-section">
        <h3>Pre-Notification Message</h3>
        <div class="pre-notification">${result.pre_notification}</div>
        <button class="btn btn-copy" onclick="TriageApp.copyPreNotification()">Copy to Clipboard</button>
      </div>
      ` : ''}

      ${result.warnings.length > 0 ? `
      <div class="result-section">
        <h3>Warnings</h3>
        <ul class="warning-list">
          ${result.warnings.map(w => `<li>${w}</li>`).join('')}
        </ul>
      </div>
      ` : ''}

      ${result.missing_data.length > 0 ? `
      <div class="result-section">
        <h3>Missing Data</h3>
        <ul class="missing-list">
          ${result.missing_data.map(m => `<li>${m}</li>`).join('')}
        </ul>
      </div>
      ` : ''}

      <div class="result-meta">
        Engine v${result.engine_version} |
        ${result.evaluated_offline ? 'Evaluated offline' : 'Evaluated online'} |
        ${new Date(result.evaluated_at).toLocaleTimeString()}
      </div>
    `;

    panel.innerHTML = html;

    // Store result for copy-to-clipboard
    panel.dataset.preNotification = result.pre_notification || '';
  }

  /**
   * Copy pre-notification message to clipboard.
   */
  function copyPreNotification() {
    const panel = document.getElementById('result-panel');
    if (!panel) return;
    const text = panel.dataset.preNotification || '';
    if (text && navigator.clipboard) {
      navigator.clipboard.writeText(text).then(() => {
        const btn = panel.querySelector('.btn-copy');
        if (btn) {
          btn.textContent = 'Copied!';
          setTimeout(() => { btn.textContent = 'Copy to Clipboard'; }, 2000);
        }
      });
    }
  }

  // -----------------------------------------------------------------
  // History
  // -----------------------------------------------------------------

  async function loadHistory() {
    const container = document.getElementById('history-list');
    if (!container) return;

    try {
      const cases = await TriageDB.getAllCases(10);
      if (cases.length === 0) {
        container.innerHTML = '<p class="text-muted">No triage cases yet.</p>';
        return;
      }

      const urgencyIcons = {
        emergent: '🔴', urgent: '🟡', routine: '🔵', observe: '⚪',
      };

      let html = '';
      for (const c of cases) {
        const result = await TriageDB.getResult(c.case_id);
        const urgency = result ? result.urgency : 'unknown';
        const icon = urgencyIcons[urgency] || '⚪';
        const time = new Date(c.created_at).toLocaleString();
        const age = c.age ? `${c.age}yo` : '?';
        const synced = c.synced ? '✓' : '⏳';

        html += `
          <div class="history-item" data-case-id="${c.case_id}">
            <span class="history-icon">${icon}</span>
            <div class="history-detail">
              <span class="history-main">${age} ${c.sex || ''} — ${urgency.toUpperCase()}</span>
              <span class="history-time">${time} ${synced}</span>
            </div>
          </div>
        `;
      }
      container.innerHTML = html;
    } catch (e) {
      container.innerHTML = '<p class="text-muted">Could not load history.</p>';
    }
  }

  // -----------------------------------------------------------------
  // Initialisation
  // -----------------------------------------------------------------

  function init() {
    registerServiceWorker();
    initConnectivityMonitor();
    updateSyncStatus();
    loadHistory();

    // Bind evaluate button
    const evalBtn = document.getElementById('btn-evaluate');
    if (evalBtn) {
      evalBtn.addEventListener('click', (e) => {
        e.preventDefault();
        evaluateAndDisplay();
      });
    }

    // Bind reset button
    const resetBtn = document.getElementById('btn-reset');
    if (resetBtn) {
      resetBtn.addEventListener('click', (e) => {
        e.preventDefault();
        document.getElementById('triage-form').reset();
        const panel = document.getElementById('result-panel');
        if (panel) panel.style.display = 'none';
      });
    }
  }

  // Public API
  return {
    init,
    evaluateAndDisplay,
    copyPreNotification,
    triggerSync,
    loadHistory,
  };
})();

// Initialize on DOM ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', TriageApp.init);
} else {
  TriageApp.init();
}
