/**
 * Browser push notifications for telestroke sessions.
 *
 * Handles:
 *   - Requesting notification permission
 *   - Displaying browser notifications for new sessions and urgent updates
 *   - Playing audio alerts for high-urgency sessions
 *   - Graceful fallback to in-page banners if notifications are denied
 *   - Notification click → navigate to session detail page
 *
 * Usage:
 *   const notifier = new TelestrokeNotifier({
 *     baseUrl: '/telestroke/sessions',
 *     soundEnabled: true
 *   });
 *   await notifier.requestPermission();
 *   notifier.notify({
 *     type: 'new_session',
 *     sessionId: 'uuid',
 *     facilityName: 'District Hospital',
 *     urgency: 'high'
 *   });
 */

class TelestrokeNotifier {
  /**
   * @param {Object} options - Configuration options
   * @param {string} options.baseUrl - Base URL for session links (default: '/telestroke/sessions')
   * @param {boolean} options.soundEnabled - Enable audio alerts (default: true)
   * @param {string} options.bannerContainerId - ID of fallback banner container (default: 'notification-banner')
   */
  constructor(options = {}) {
    this.baseUrl = options.baseUrl || '/telestroke/sessions';
    this.soundEnabled = options.soundEnabled !== false;
    this.bannerContainerId = options.bannerContainerId || 'notification-banner';
    this.permission = this.checkPermission();
    this.audioContext = null;
    this.loadAudioContext();
  }

  /**
   * Check current notification permission status.
   * @returns {string} 'granted', 'denied', or 'default'
   */
  checkPermission() {
    if (!('Notification' in window)) {
      console.warn('[Notifications] Browser does not support notifications');
      return 'denied';
    }
    return Notification.permission;
  }

  /**
   * Request notification permission from the user.
   * @returns {Promise<boolean>} true if granted, false otherwise
   */
  async requestPermission() {
    if (!('Notification' in window)) {
      console.warn('[Notifications] Browser does not support notifications');
      return false;
    }

    if (this.permission === 'granted') {
      return true;
    }

    try {
      const permission = await Notification.requestPermission();
      this.permission = permission;
      console.log('[Notifications] Permission:', permission);
      return permission === 'granted';
    } catch (error) {
      console.error('[Notifications] Permission request failed:', error);
      return false;
    }
  }

  /**
   * Initialize Web Audio API for sound alerts.
   */
  loadAudioContext() {
    if (!this.soundEnabled) return;

    try {
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      if (AudioContext) {
        this.audioContext = new AudioContext();
      }
    } catch (error) {
      console.warn('[Notifications] Web Audio API not available:', error);
    }
  }

  /**
   * Play an alert sound for urgent notifications.
   * Uses Web Audio API to generate a short beep tone.
   * @param {string} urgency - 'high', 'medium', or 'low'
   */
  playAlertSound(urgency = 'medium') {
    if (!this.soundEnabled || !this.audioContext) return;

    try {
      const oscillator = this.audioContext.createOscillator();
      const gainNode = this.audioContext.createGain();

      oscillator.connect(gainNode);
      gainNode.connect(this.audioContext.destination);

      // Frequency based on urgency
      const frequencies = {
        high: 880,    // A5 (urgent)
        medium: 660,  // E5 (normal)
        low: 440      // A4 (low priority)
      };
      oscillator.frequency.value = frequencies[urgency] || frequencies.medium;

      // Volume and duration
      gainNode.gain.value = urgency === 'high' ? 0.3 : 0.2;
      const duration = urgency === 'high' ? 0.3 : 0.2;

      oscillator.start(this.audioContext.currentTime);
      oscillator.stop(this.audioContext.currentTime + duration);

      // For high urgency, play two beeps
      if (urgency === 'high') {
        setTimeout(() => {
          const osc2 = this.audioContext.createOscillator();
          const gain2 = this.audioContext.createGain();
          osc2.connect(gain2);
          gain2.connect(this.audioContext.destination);
          osc2.frequency.value = 880;
          gain2.gain.value = 0.3;
          osc2.start(this.audioContext.currentTime);
          osc2.stop(this.audioContext.currentTime + 0.3);
        }, 400);
      }
    } catch (error) {
      console.warn('[Notifications] Failed to play alert sound:', error);
    }
  }

  /**
   * Display a browser notification or fallback banner.
   * @param {Object} data - Notification data
   * @param {string} data.type - Notification type ('new_session', 'ct_uploaded', 'engine_complete', 'urgent_update')
   * @param {string} data.sessionId - UUID of the session
   * @param {string} data.facilityName - Name of the facility
   * @param {string} data.urgency - Urgency level ('high', 'medium', 'low')
   * @param {string} data.message - Custom message (optional)
   * @param {string} data.patientAge - Patient age (optional)
   * @param {number} data.nihss - NIHSS score (optional)
   */
  notify(data) {
    const {
      type,
      sessionId,
      facilityName,
      urgency = 'medium',
      message,
      patientAge,
      nihss
    } = data;

    // Generate notification content
    const content = this.generateNotificationContent(data);

    // Play sound for high urgency
    if (urgency === 'high') {
      this.playAlertSound('high');
    }

    // Show browser notification or fallback
    if (this.permission === 'granted') {
      this.showBrowserNotification(sessionId, content, urgency);
    } else {
      this.showFallbackBanner(sessionId, content, urgency);
    }
  }

  /**
   * Generate notification title and body based on type.
   * @param {Object} data - Notification data
   * @returns {Object} {title, body, icon}
   */
  generateNotificationContent(data) {
    const { type, facilityName, urgency, message, patientAge, nihss } = data;

    let title = '';
    let body = '';
    const icon = '/static/icons/icon-192.png';

    switch (type) {
      case 'new_session':
        title = urgency === 'high'
          ? '🚨 Urgent Stroke Consultation'
          : '📞 New Stroke Consultation';
        body = `From ${facilityName}`;
        if (patientAge) body += ` • Patient: ${patientAge}yo`;
        if (nihss) body += ` • NIHSS: ${nihss}`;
        break;

      case 'ct_uploaded':
        title = '🖼️ CT Images Available';
        body = `${facilityName} has uploaded CT scans`;
        break;

      case 'engine_complete':
        title = '🧠 Decision Engine Complete';
        body = `Analysis ready for ${facilityName} session`;
        break;

      case 'urgent_update':
        title = '⚠️ Urgent Session Update';
        body = message || `Update from ${facilityName}`;
        break;

      case 'patient_deteriorating':
        title = '🚨 Patient Deteriorating';
        body = `${facilityName} reports worsening condition`;
        if (nihss) body += ` • New NIHSS: ${nihss}`;
        break;

      default:
        title = 'Telestroke Update';
        body = message || `Update from ${facilityName}`;
    }

    return { title, body, icon };
  }

  /**
   * Show a native browser notification.
   * @param {string} sessionId - Session UUID
   * @param {Object} content - {title, body, icon}
   * @param {string} urgency - Urgency level
   */
  showBrowserNotification(sessionId, content, urgency) {
    try {
      const notification = new Notification(content.title, {
        body: content.body,
        icon: content.icon,
        badge: content.icon,
        tag: `telestroke-${sessionId}`, // Prevent duplicates
        requireInteraction: urgency === 'high', // Stay visible for urgent
        silent: false,
      });

      // Navigate to session on click
      notification.onclick = () => {
        window.focus();
        window.location.href = `${this.baseUrl}/${sessionId}`;
        notification.close();
      };

      console.log('[Notifications] Browser notification shown:', content.title);
    } catch (error) {
      console.error('[Notifications] Failed to show browser notification:', error);
      this.showFallbackBanner(sessionId, content, urgency);
    }
  }

  /**
   * Show an in-page banner as fallback.
   * @param {string} sessionId - Session UUID
   * @param {Object} content - {title, body}
   * @param {string} urgency - Urgency level
   */
  showFallbackBanner(sessionId, content, urgency) {
    const container = document.getElementById(this.bannerContainerId);
    if (!container) {
      console.warn('[Notifications] Banner container not found:', this.bannerContainerId);
      return;
    }

    // Create banner element
    const banner = document.createElement('div');
    const bgColor = urgency === 'high' ? '#dc2626' : '#2563eb';
    banner.style.cssText = `background: ${bgColor}; color: #fff; padding: 1rem; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin-bottom: 1rem; cursor: pointer; transition: opacity 0.2s;`;
    banner.onmouseenter = () => { banner.style.opacity = '0.9'; };
    banner.onmouseleave = () => { banner.style.opacity = '1'; };

    // Build DOM without innerHTML to prevent XSS
    const outerRow = document.createElement('div');
    outerRow.style.cssText = 'display: flex; align-items: flex-start; justify-content: space-between;';

    const textCol = document.createElement('div');
    textCol.style.cssText = 'flex: 1;';

    const titleEl = document.createElement('h4');
    titleEl.style.cssText = 'font-weight: 600; font-size: 1.125rem; margin: 0 0 0.25rem 0;';
    titleEl.textContent = content.title;

    const bodyEl = document.createElement('p');
    bodyEl.style.cssText = 'font-size: 0.875rem; margin: 0;';
    bodyEl.textContent = content.body;

    textCol.appendChild(titleEl);
    textCol.appendChild(bodyEl);

    const closeBtn = document.createElement('button');
    closeBtn.style.cssText = 'margin-left: 1rem; background: none; border: none; color: #fff; cursor: pointer; padding: 0;';
    closeBtn.addEventListener('click', () => banner.remove());

    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('width', '20');
    svg.setAttribute('height', '20');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('viewBox', '0 0 24 24');

    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('stroke-linecap', 'round');
    path.setAttribute('stroke-linejoin', 'round');
    path.setAttribute('stroke-width', '2');
    path.setAttribute('d', 'M6 18L18 6M6 6l12 12');

    svg.appendChild(path);
    closeBtn.appendChild(svg);

    outerRow.appendChild(textCol);
    outerRow.appendChild(closeBtn);
    banner.appendChild(outerRow);

    // Navigate to session on click
    banner.addEventListener('click', (e) => {
      if (e.target.tagName !== 'BUTTON' && e.target.tagName !== 'svg' && e.target.tagName !== 'path') {
        window.location.href = `${this.baseUrl}/${sessionId}`;
      }
    });

    // Add to container (prepend to show at top)
    container.insertBefore(banner, container.firstChild);

    // Auto-remove after 10 seconds (or 30s for high urgency)
    const timeout = urgency === 'high' ? 30000 : 10000;
    setTimeout(() => {
      banner.remove();
    }, timeout);

    console.log('[Notifications] Fallback banner shown:', content.title);
  }

  /**
   * Clear all notifications for a specific session.
   * @param {string} sessionId - Session UUID
   */
  clearSession(sessionId) {
    // Can't clear browser notifications retroactively, but can clear banners
    const banners = document.querySelectorAll(`[data-session-id="${sessionId}"]`);
    banners.forEach(banner => banner.remove());
  }
}

// Export for use in other scripts
if (typeof module !== 'undefined' && module.exports) {
  module.exports = TelestrokeNotifier;
}
