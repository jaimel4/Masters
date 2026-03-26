/**
 * Real-time telestroke session sync via WebSockets.
 *
 * Handles:
 *   - WebSocket connection management with auto-reconnect
 *   - Event-driven updates for session state changes
 *   - Heartbeat ping/pong for keepalive
 *   - Exponential backoff reconnection strategy
 *
 * Usage:
 *   const realtime = new TelestrokeRealtime(sessionId);
 *   realtime.on('specialist_connected', (data) => {
 *     console.log('Specialist joined:', data.specialist_name);
 *   });
 */

class TelestrokeRealtime {
  /**
   * @param {string} sessionId - UUID of the telestroke session
   */
  constructor(sessionId) {
    this.sessionId = sessionId;
    this.ws = null;
    this.reconnectAttempts = 0;
    this.maxReconnectAttempts = 10;
    this.handlers = {};
    this.heartbeatInterval = null;
    this.connect();
  }

  /**
   * Establish WebSocket connection to the session endpoint.
   */
  connect() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    let url = `${protocol}//${location.host}/api/v1/telestroke/sessions/${this.sessionId}/ws`;

    // Pass auth token via query param (cookies aren't sent with WebSocket upgrades in all browsers)
    const role = document.cookie.split('; ').find(c => c.startsWith('user_role='));
    if (role) {
      url += `?role=${encodeURIComponent(role.split('=')[1])}`;
    }

    console.log('[Realtime] Connecting to', url);
    this.ws = new WebSocket(url);

    this.ws.onopen = () => {
      console.log('[Realtime] Connected');
      this.reconnectAttempts = 0;
      this.startHeartbeat();
      if (this.handlers.connected) {
        this.handlers.connected();
      }
    };

    this.ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        // Ignore pong responses
        if (data.type === 'pong') {
          return;
        }
        console.log('[Realtime] Message received:', data.type, data);
        if (this.handlers[data.type]) {
          this.handlers[data.type](data);
        }
      } catch (error) {
        console.error('[Realtime] Failed to parse message:', error);
      }
    };

    this.ws.onerror = (error) => {
      console.error('[Realtime] WebSocket error:', error);
      if (typeof Toast !== 'undefined' && this.reconnectAttempts === 0) {
        Toast.warning('Real-time connection lost. Attempting to reconnect...');
      }
    };

    this.ws.onclose = () => {
      console.log('[Realtime] Connection closed');
      this.stopHeartbeat();
      if (this.handlers.disconnected) {
        this.handlers.disconnected();
      }
      this.reconnect();
    };
  }

  /**
   * Register an event handler for a specific message type.
   * @param {string} type - Message type (e.g., 'specialist_connected', 'clinical_updated')
   * @param {Function} handler - Callback function that receives the message data
   */
  on(type, handler) {
    this.handlers[type] = handler;
  }

  /**
   * Attempt to reconnect with exponential backoff.
   */
  reconnect() {
    if (this.reconnectAttempts >= this.maxReconnectAttempts) {
      console.error('[Realtime] Max reconnect attempts reached');
      if (typeof Toast !== 'undefined') {
        Toast.error('Unable to establish real-time connection. Please refresh the page.', 0);
      }
      return;
    }

    const delay = Math.min(1000 * Math.pow(2, this.reconnectAttempts), 30000);
    this.reconnectAttempts++;

    console.log(`[Realtime] Reconnecting in ${delay}ms (attempt ${this.reconnectAttempts}/${this.maxReconnectAttempts})`);
    setTimeout(() => this.connect(), delay);
  }

  /**
   * Start periodic heartbeat to keep connection alive.
   */
  startHeartbeat() {
    this.heartbeatInterval = setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: 'ping' }));
      }
    }, 30000); // Ping every 30 seconds
  }

  /**
   * Stop heartbeat interval.
   */
  stopHeartbeat() {
    if (this.heartbeatInterval) {
      clearInterval(this.heartbeatInterval);
      this.heartbeatInterval = null;
    }
  }

  /**
   * Close the WebSocket connection.
   */
  disconnect() {
    this.stopHeartbeat();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}

// Export for use in other scripts
if (typeof module !== 'undefined' && module.exports) {
  module.exports = TelestrokeRealtime;
}
