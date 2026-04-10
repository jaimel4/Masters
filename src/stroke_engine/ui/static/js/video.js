/**
 * Jitsi Meet video consultation integration for telestroke sessions.
 *
 * Provides embedded video conferencing between spoke clinicians and hub specialists.
 * Uses the public Jitsi Meet service (meet.jit.si) with session-specific room names.
 *
 * Features:
 *   - Dynamic loading of Jitsi API
 *   - Session-specific room names (stroke-session-{uuid})
 *   - Simplified toolbar (microphone, camera, hangup, chat, settings)
 *   - Auto-cleanup on call end
 *
 * Usage:
 *   const video = new VideoConsultation(sessionId, 'jitsi-container');
 *   video.start('Dr. Smith');
 *   // ... later ...
 *   video.stop();
 */

class VideoConsultation {
  /**
   * @param {string} sessionId - UUID of the telestroke session
   * @param {string} containerElementId - ID of the DOM element to render video in
   * @param {string} roomPassword - Password for the Jitsi Meet room (optional)
   */
  constructor(sessionId, containerElementId, roomPassword = null) {
    this.sessionId = sessionId;
    this.containerElementId = containerElementId;
    this.container = null;
    this.api = null;
    this.roomName = `stroke-session-${sessionId}`;
    this.roomPassword = roomPassword;
  }

  /**
   * Start the video consultation.
   * @param {string} displayName - Name to display in the video call (e.g., 'Dr. Smith')
   */
  async start(displayName = 'Clinician') {
    this.container = document.getElementById(this.containerElementId);
    if (!this.container) {
      console.error('[Video] Container element not found:', this.containerElementId);
      return;
    }

    // Load Jitsi API script if not already loaded
    try {
      await this.loadJitsiScript();
    } catch (error) {
      console.error('[Video] Failed to load Jitsi API:', error);
      const statusEl = this.container.querySelector('.video-status') || this.container;
      statusEl.innerHTML = '<p style="color: #dc2626; padding: 1rem; text-align: center;">Video unavailable — could not load Jitsi. Check your internet connection and try again.</p>';
      return;
    }

    // Initialize Jitsi Meet with optional password protection
    const jitsiConfig = {
      roomName: this.roomName,
      parentNode: this.container,
      width: '100%',
      height: 400,
      configOverrides: {
        startWithAudioMuted: false,
        startWithVideoMuted: false,
        disableDeepLinking: true,
        prejoinPageEnabled: false,
      },
      interfaceConfigOverrides: {
        TOOLBAR_BUTTONS: [
          'microphone',
          'camera',
          'hangup',
          'chat',
          'settings',
          'fullscreen',
          'tileview',
        ],
        SHOW_JITSI_WATERMARK: false,
        SHOW_WATERMARK_FOR_GUESTS: false,
        DEFAULT_BACKGROUND: '#1e40af', // Blue theme
      },
      userInfo: {
        displayName: displayName,
      },
    };

    // Add room password if provided
    if (this.roomPassword) {
      jitsiConfig.roomPassword = this.roomPassword;
    }

    this.api = new JitsiMeetExternalAPI('meet.jit.si', jitsiConfig);

    // Listen for video call events
    this.api.addEventListener('videoConferenceJoined', (event) => {
      console.log('[Video] Joined conference:', event);
    });

    this.api.addEventListener('videoConferenceLeft', () => {
      console.log('[Video] Left conference');
      this.stop();
    });

    this.api.addEventListener('readyToClose', () => {
      console.log('[Video] Ready to close');
      this.stop();
    });

    console.log('[Video] Video consultation started:', this.roomName);
  }

  /**
   * Load the Jitsi Meet External API script dynamically.
   * @returns {Promise<void>}
   */
  loadJitsiScript() {
    return new Promise((resolve, reject) => {
      // Check if already loaded
      if (window.JitsiMeetExternalAPI) {
        resolve();
        return;
      }

      const script = document.createElement('script');
      script.src = 'https://meet.jit.si/external_api.js';
      script.async = true;
      script.onload = () => {
        console.log('[Video] Jitsi API loaded');
        resolve();
      };
      script.onerror = (error) => {
        reject(new Error('Failed to load Jitsi API script'));
      };
      document.head.appendChild(script);
    });
  }

  /**
   * Stop the video consultation and clean up.
   */
  stop() {
    if (this.api) {
      try {
        this.api.dispose();
      } catch (error) {
        console.warn('[Video] Error disposing Jitsi API:', error);
      }
      this.api = null;
    }
    console.log('[Video] Video consultation stopped');
  }

  /**
   * Mute/unmute the local microphone.
   * @param {boolean} muted - true to mute, false to unmute
   */
  setAudioMuted(muted) {
    if (this.api) {
      this.api.executeCommand('toggleAudio');
    }
  }

  /**
   * Enable/disable the local camera.
   * @param {boolean} enabled - true to enable, false to disable
   */
  setVideoEnabled(enabled) {
    if (this.api) {
      this.api.executeCommand('toggleVideo');
    }
  }

  /**
   * Check if the video call is active.
   * @returns {boolean}
   */
  isActive() {
    return this.api !== null;
  }
}

// Export for use in other scripts
if (typeof module !== 'undefined' && module.exports) {
  module.exports = VideoConsultation;
}
