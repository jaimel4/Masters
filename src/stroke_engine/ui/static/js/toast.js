/**
 * Simple toast notification system for user feedback.
 *
 * Handles:
 *   - Success, error, warning, and info messages
 *   - Auto-dismiss with configurable duration
 *   - Multiple toasts stacked vertically
 *   - Manual dismissal
 *   - Accessible (ARIA attributes)
 *
 * Usage:
 *   Toast.success('Session created successfully');
 *   Toast.error('Failed to load data', 5000);
 *   Toast.warning('Connection unstable');
 *   Toast.info('New update available');
 */

class Toast {
  /**
   * Initialize the toast container if it doesn't exist.
   */
  static init() {
    if (!document.getElementById('toast-container')) {
      const container = document.createElement('div');
      container.id = 'toast-container';
      container.setAttribute('aria-live', 'polite');
      container.setAttribute('aria-atomic', 'true');
      container.style.cssText = `
        position: fixed;
        top: 1rem;
        right: 1rem;
        z-index: 9999;
        display: flex;
        flex-direction: column;
        gap: 0.5rem;
        max-width: 400px;
        pointer-events: none;
      `;
      document.body.appendChild(container);
    }
  }

  /**
   * Show a toast notification.
   * @param {string} message - Message to display
   * @param {string} type - Type: 'success', 'error', 'warning', 'info'
   * @param {number} duration - Duration in ms (0 = no auto-dismiss)
   */
  static show(message, type = 'info', duration = 4000) {
    Toast.init();

    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    const toastId = `toast-${Date.now()}`;
    toast.id = toastId;
    toast.setAttribute('role', 'alert');
    toast.style.cssText = `
      background: ${Toast.getColor(type)};
      color: white;
      padding: 1rem 1.25rem;
      border-radius: 8px;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
      display: flex;
      align-items: flex-start;
      gap: 0.75rem;
      pointer-events: auto;
      animation: slideIn 0.3s ease-out;
      max-width: 100%;
      word-wrap: break-word;
    `;

    // Icon based on type
    const icon = Toast.getIcon(type);

    toast.innerHTML = `
      <div style="flex-shrink: 0;">${icon}</div>
      <div style="flex: 1; font-size: 0.9375rem; line-height: 1.5;">${Toast.escapeHtml(message)}</div>
      <button
        onclick="document.getElementById('${toastId}').remove()"
        style="
          background: none;
          border: none;
          color: white;
          cursor: pointer;
          padding: 0;
          margin-left: 0.5rem;
          flex-shrink: 0;
          opacity: 0.8;
          transition: opacity 0.2s;
        "
        onmouseover="this.style.opacity='1'"
        onmouseout="this.style.opacity='0.8'"
        aria-label="Close notification"
      >
        <svg width="16" height="16" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"></path>
        </svg>
      </button>
    `;

    container.appendChild(toast);

    // Auto-dismiss
    if (duration > 0) {
      setTimeout(() => {
        Toast.dismiss(toastId);
      }, duration);
    }

    return toastId;
  }

  /**
   * Dismiss a toast by ID.
   * @param {string} toastId - ID of the toast element
   */
  static dismiss(toastId) {
    const toast = document.getElementById(toastId);
    if (toast) {
      toast.style.animation = 'slideOut 0.2s ease-in';
      setTimeout(() => toast.remove(), 200);
    }
  }

  /**
   * Get background color for toast type.
   * @param {string} type - Toast type
   * @returns {string} CSS color
   */
  static getColor(type) {
    const colors = {
      success: '#059669', // green-600
      error: '#dc2626',   // red-600
      warning: '#d97706', // amber-600
      info: '#2563eb'     // blue-600
    };
    return colors[type] || colors.info;
  }

  /**
   * Get SVG icon for toast type.
   * @param {string} type - Toast type
   * @returns {string} SVG HTML
   */
  static getIcon(type) {
    const icons = {
      success: `<svg width="20" height="20" fill="currentColor" viewBox="0 0 20 20">
        <path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clip-rule="evenodd"/>
      </svg>`,
      error: `<svg width="20" height="20" fill="currentColor" viewBox="0 0 20 20">
        <path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clip-rule="evenodd"/>
      </svg>`,
      warning: `<svg width="20" height="20" fill="currentColor" viewBox="0 0 20 20">
        <path fill-rule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clip-rule="evenodd"/>
      </svg>`,
      info: `<svg width="20" height="20" fill="currentColor" viewBox="0 0 20 20">
        <path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clip-rule="evenodd"/>
      </svg>`
    };
    return icons[type] || icons.info;
  }

  /**
   * Escape HTML to prevent XSS.
   * @param {string} str - Text to escape
   * @returns {string} Escaped text
   */
  static escapeHtml(str) {
    const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
    return String(str).replace(/[&<>"']/g, c => map[c]);
  }

  // Convenience methods
  static success(message, duration = 4000) {
    return Toast.show(message, 'success', duration);
  }

  static error(message, duration = 6000) {
    return Toast.show(message, 'error', duration);
  }

  static warning(message, duration = 5000) {
    return Toast.show(message, 'warning', duration);
  }

  static info(message, duration = 4000) {
    return Toast.show(message, 'info', duration);
  }
}

// Add CSS animations
if (!document.getElementById('toast-styles')) {
  const style = document.createElement('style');
  style.id = 'toast-styles';
  style.textContent = `
    @keyframes slideIn {
      from {
        transform: translateX(400px);
        opacity: 0;
      }
      to {
        transform: translateX(0);
        opacity: 1;
      }
    }
    @keyframes slideOut {
      from {
        transform: translateX(0);
        opacity: 1;
      }
      to {
        transform: translateX(400px);
        opacity: 0;
      }
    }
    @media (max-width: 640px) {
      #toast-container {
        left: 1rem;
        right: 1rem;
        max-width: none;
      }
      @keyframes slideIn {
        from {
          transform: translateY(-100px);
          opacity: 0;
        }
        to {
          transform: translateY(0);
          opacity: 1;
        }
      }
      @keyframes slideOut {
        from {
          transform: translateY(0);
          opacity: 1;
        }
        to {
          transform: translateY(-100px);
          opacity: 0;
        }
      }
    }
  `;
  document.head.appendChild(style);
}

// Export for use in other scripts
if (typeof module !== 'undefined' && module.exports) {
  module.exports = Toast;
}
