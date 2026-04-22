/**
 * Hub specialist dashboard integration for telestroke real-time updates.
 *
 * Combines:
 *   - Real-time WebSocket session sync (realtime.js)
 *   - Browser push notifications (notifications.js)
 *   - Audio alerts for urgent sessions
 *
 * Usage on hub dashboard page:
 *   <script src="/static/js/realtime.js"></script>
 *   <script src="/static/js/notifications.js"></script>
 *   <script src="/static/js/telestroke-hub.js"></script>
 *   <script>
 *     const hub = new TelestrokeHub();
 *     await hub.initialize();
 *   </script>
 */

class TelestrokeHub {
  /**
   * @param {Object} options - Configuration options
   * @param {boolean} options.notificationsEnabled - Enable push notifications (default: true)
   * @param {boolean} options.soundEnabled - Enable audio alerts (default: true)
   * @param {string} options.baseUrl - Base URL for session links
   */
  constructor(options = {}) {
    this.notificationsEnabled = options.notificationsEnabled !== false;
    this.soundEnabled = options.soundEnabled !== false;
    this.baseUrl = options.baseUrl || '/telestroke/sessions';

    this.notifier = null;
    this.hubFeed = null; // Global hub feed WebSocket connection
    this.activeSessions = new Map(); // sessionId -> WebSocket connection
    this.sessionListeners = new Map(); // sessionId -> TelestrokeRealtime instance
  }

  /**
   * Initialize the hub dashboard.
   * Requests notification permission and sets up listeners.
   * @returns {Promise<void>}
   */
  async initialize() {
    console.log('[Hub] Initializing telestroke hub dashboard');

    // Initialize notifier
    if (this.notificationsEnabled) {
      this.notifier = new TelestrokeNotifier({
        baseUrl: this.baseUrl,
        soundEnabled: this.soundEnabled,
      });

      // Request notification permission
      const granted = await this.notifier.requestPermission();
      if (!granted) {
        console.warn('[Hub] Notification permission denied - using fallback banners');
      }
    }

    // Set up global session listeners (for dashboard-level events)
    this.setupDashboardListeners();

    // Connect to hub feed for system-wide session notifications
    this.connectToHubFeed();

    console.log('[Hub] Initialization complete');
  }

  /**
   * Set up listeners for dashboard-level events.
   * These handle notifications for new sessions arriving.
   */
  setupDashboardListeners() {
    // Listen for custom events dispatched by the dashboard
    window.addEventListener('telestroke:new_session', (event) => {
      const { sessionId, facilityName, urgency, patientAge, nihss } = event.detail;
      this.handleNewSession({ sessionId, facilityName, urgency, patientAge, nihss });
    });

    window.addEventListener('telestroke:urgent_update', (event) => {
      const { sessionId, facilityName, message } = event.detail;
      this.handleUrgentUpdate({ sessionId, facilityName, message });
    });
  }

  /**
   * Connect to the global hub feed for system-wide session notifications.
   * This WebSocket broadcasts new sessions, urgent updates, etc. to all hub users.
   */
  connectToHubFeed() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${protocol}//${location.host}/api/v1/telestroke/sessions/hub-feed/ws`;

    console.log('[Hub] Connecting to hub feed:', url);
    this.hubFeed = new WebSocket(url);

    this.hubFeed.onopen = () => {
      console.log('[Hub] Hub feed connected');
      this.startHubFeedHeartbeat();
    };

    this.hubFeed.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'pong') return;

        console.log('[Hub] Hub feed message:', data.type, data);
        this.handleHubFeedEvent(data);
      } catch (error) {
        console.error('[Hub] Failed to parse hub feed message:', error);
      }
    };

    this.hubFeed.onerror = (error) => {
      console.error('[Hub] Hub feed error:', error);
    };

    this.hubFeed.onclose = () => {
      console.log('[Hub] Hub feed closed, reconnecting in 5s...');
      setTimeout(() => this.connectToHubFeed(), 5000);
    };
  }

  /**
   * Start heartbeat for hub feed connection.
   */
  startHubFeedHeartbeat() {
    setInterval(() => {
      if (this.hubFeed && this.hubFeed.readyState === WebSocket.OPEN) {
        this.hubFeed.send(JSON.stringify({ type: 'ping' }));
      }
    }, 30000);
  }

  /**
   * Handle events from the hub feed.
   * @param {Object} data - Event data from WebSocket
   */
  handleHubFeedEvent(data) {
    switch (data.type) {
      case 'new_session':
        this.handleNewSessionFromFeed(data);
        break;
      case 'urgent_update':
        this.handleUrgentUpdateFromFeed(data);
        break;
      default:
        console.log('[Hub] Unknown hub feed event:', data.type);
    }
  }

  /**
   * Handle new session event from hub feed.
   * @param {Object} data - Session data
   */
  handleNewSessionFromFeed(data) {
    const { session_id, facility_name, facility_tier, ct_available } = data;

    // Determine urgency based on facility tier and CT status
    let urgency = 'medium';
    if (facility_tier === 'district' && !ct_available) {
      urgency = 'high'; // District hospital without CT is urgent
    }

    // Show notification
    if (this.notifier) {
      this.notifier.notify({
        type: 'new_session',
        sessionId: session_id,
        facilityName: facility_name,
        urgency: urgency,
      });
    }

    // Dispatch custom event for UI update
    window.dispatchEvent(new CustomEvent('hub:session_added', {
      detail: {
        sessionId: session_id,
        facilityName: facility_name,
        urgency: urgency,
        facilityTier: facility_tier,
        ctAvailable: ct_available,
      }
    }));
  }

  /**
   * Handle urgent update from hub feed.
   * @param {Object} data - Update data
   */
  handleUrgentUpdateFromFeed(data) {
    const { session_id, facility_name, message } = data;

    if (this.notifier) {
      this.notifier.notify({
        type: 'urgent_update',
        sessionId: session_id,
        facilityName: facility_name,
        urgency: 'high',
        message: message,
      });
    }
  }

  /**
   * Connect to a specific session's WebSocket for real-time updates.
   * @param {string} sessionId - UUID of the session
   * @param {Object} callbacks - Event callbacks
   * @returns {TelestrokeRealtime} The realtime connection instance
   */
  connectToSession(sessionId, callbacks = {}) {
    if (this.sessionListeners.has(sessionId)) {
      console.log('[Hub] Already connected to session:', sessionId);
      return this.sessionListeners.get(sessionId);
    }

    console.log('[Hub] Connecting to session:', sessionId);
    const realtime = new TelestrokeRealtime(sessionId);

    // Register default event handlers
    realtime.on('clinical_updated', (data) => {
      this.handleClinicalUpdate(sessionId, data);
      if (callbacks.onClinicalUpdate) callbacks.onClinicalUpdate(data);
    });

    realtime.on('engine_result', (data) => {
      this.handleEngineResult(sessionId, data);
      if (callbacks.onEngineResult) callbacks.onEngineResult(data);
    });

    realtime.on('decision_made', (data) => {
      this.handleDecisionMade(sessionId, data);
      if (callbacks.onDecisionMade) callbacks.onDecisionMade(data);
    });

    realtime.on('session_completed', (data) => {
      this.handleSessionCompleted(sessionId, data);
      if (callbacks.onSessionCompleted) callbacks.onSessionCompleted(data);
    });

    this.sessionListeners.set(sessionId, realtime);
    return realtime;
  }

  /**
   * Disconnect from a session's WebSocket.
   * @param {string} sessionId - UUID of the session
   */
  disconnectFromSession(sessionId) {
    const realtime = this.sessionListeners.get(sessionId);
    if (realtime) {
      realtime.disconnect();
      this.sessionListeners.delete(sessionId);
      console.log('[Hub] Disconnected from session:', sessionId);
    }
  }

  /**
   * Handle new session notification.
   * @param {Object} data - Session data
   */
  handleNewSession(data) {
    const { sessionId, facilityName, urgency = 'medium', patientAge, nihss } = data;

    console.log('[Hub] New session:', sessionId, 'from', facilityName);

    if (this.notifier) {
      this.notifier.notify({
        type: 'new_session',
        sessionId,
        facilityName,
        urgency,
        patientAge,
        nihss,
      });
    }

    // Update dashboard UI (dispatch event for dashboard to handle)
    window.dispatchEvent(new CustomEvent('hub:session_added', {
      detail: { sessionId, facilityName, urgency, patientAge, nihss }
    }));
  }

  /**
   * Handle urgent update notification.
   * @param {Object} data - Update data
   */
  handleUrgentUpdate(data) {
    const { sessionId, facilityName, message } = data;

    console.log('[Hub] Urgent update for session:', sessionId);

    if (this.notifier) {
      this.notifier.notify({
        type: 'urgent_update',
        sessionId,
        facilityName,
        urgency: 'high',
        message,
      });
    }
  }

  /**
   * Handle clinical data update.
   * @param {string} sessionId - Session UUID
   * @param {Object} data - Clinical update data
   */
  handleClinicalUpdate(sessionId, data) {
    console.log('[Hub] Clinical update for session:', sessionId, data);

    const facilityName = data.spoke_facility_name || data.facility_name || 'Unknown facility';

    // Check if CT images were uploaded
    if (data.ct_available && data.fields_updated.includes('ct_available')) {
      if (this.notifier) {
        this.notifier.notify({
          type: 'ct_uploaded',
          sessionId,
          facilityName: facilityName,
          urgency: 'medium',
        });
      }
    }

    // Check if NIHSS increased (patient deteriorating)
    if (data.nihss_score && data.fields_updated.includes('nihss_score')) {
      const previousNihss = this.getPreviousNihss(sessionId);
      if (previousNihss && data.nihss_score > previousNihss + 3) {
        if (this.notifier) {
          this.notifier.notify({
            type: 'patient_deteriorating',
            sessionId,
            facilityName: facilityName,
            urgency: 'high',
            nihss: data.nihss_score,
          });
        }
      }
      this.storePreviousNihss(sessionId, data.nihss_score);
    }

    // Dispatch event for UI update
    window.dispatchEvent(new CustomEvent('hub:clinical_updated', {
      detail: { sessionId, data }
    }));
  }

  /**
   * Handle decision engine result.
   * @param {string} sessionId - Session UUID
   * @param {Object} data - Engine result data
   */
  handleEngineResult(sessionId, data) {
    console.log('[Hub] Engine result for session:', sessionId, data);

    if (this.notifier) {
      this.notifier.notify({
        type: 'engine_complete',
        sessionId,
        facilityName: data.spoke_facility_name || data.facility_name || 'Unknown facility',
        urgency: 'medium',
      });
    }

    // Dispatch event for UI update
    window.dispatchEvent(new CustomEvent('hub:engine_result', {
      detail: { sessionId, data }
    }));
  }

  /**
   * Handle specialist decision submission.
   * @param {string} sessionId - Session UUID
   * @param {Object} data - Decision data
   */
  handleDecisionMade(sessionId, data) {
    console.log('[Hub] Decision made for session:', sessionId, data);

    // Dispatch event for UI update
    window.dispatchEvent(new CustomEvent('hub:decision_made', {
      detail: { sessionId, data }
    }));
  }

  /**
   * Handle session completion.
   * @param {string} sessionId - Session UUID
   * @param {Object} data - Completion data
   */
  handleSessionCompleted(sessionId, data) {
    console.log('[Hub] Session completed:', sessionId, data);

    // Disconnect from session
    this.disconnectFromSession(sessionId);

    // Dispatch event for UI update
    window.dispatchEvent(new CustomEvent('hub:session_completed', {
      detail: { sessionId, data }
    }));
  }

  /**
   * Get previous NIHSS score for comparison (stored in sessionStorage).
   * @param {string} sessionId - Session UUID
   * @returns {number|null}
   */
  getPreviousNihss(sessionId) {
    const key = `nihss_${sessionId}`;
    const value = sessionStorage.getItem(key);
    return value ? parseInt(value, 10) : null;
  }

  /**
   * Store NIHSS score for future comparison.
   * @param {string} sessionId - Session UUID
   * @param {number} nihss - NIHSS score
   */
  storePreviousNihss(sessionId, nihss) {
    const key = `nihss_${sessionId}`;
    sessionStorage.setItem(key, nihss.toString());
  }

  /**
   * Enable or disable notifications.
   * @param {boolean} enabled - Whether to enable notifications
   */
  setNotificationsEnabled(enabled) {
    this.notificationsEnabled = enabled;
    if (enabled && !this.notifier) {
      this.notifier = new TelestrokeNotifier({
        baseUrl: this.baseUrl,
        soundEnabled: this.soundEnabled,
      });
      this.notifier.requestPermission();
    }
  }

  /**
   * Enable or disable sound alerts.
   * @param {boolean} enabled - Whether to enable sound
   */
  setSoundEnabled(enabled) {
    this.soundEnabled = enabled;
    if (this.notifier) {
      this.notifier.soundEnabled = enabled;
    }
  }
}

// Export for use in other scripts
if (typeof module !== 'undefined' && module.exports) {
  module.exports = TelestrokeHub;
}
