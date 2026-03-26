/**
 * Global error handling for spoke UI.
 *
 * Handles:
 *   - Unhandled promise rejections
 *   - Network errors
 *   - HTTP error responses
 *   - Automatic retry with exponential backoff
 *   - User-friendly error messages
 *
 * Usage:
 *   ErrorHandler.init(); // Call once on page load
 *
 *   // Enhanced fetch with error handling and retries
 *   const data = await ErrorHandler.fetchWithRetry('/api/endpoint', {
 *     method: 'POST',
 *     body: JSON.stringify(payload)
 *   });
 */

class ErrorHandler {
  /**
   * Initialize global error handlers.
   */
  static init() {
    // Handle unhandled promise rejections
    window.addEventListener('unhandledrejection', (event) => {
      console.error('[ErrorHandler] Unhandled promise rejection:', event.reason);
      ErrorHandler.handleError(event.reason);
      event.preventDefault();
    });

    // Handle global errors
    window.addEventListener('error', (event) => {
      console.error('[ErrorHandler] Global error:', event.error);
      // Only show toast for uncaught errors that aren't already handled
      if (event.error && !event.error._handled) {
        ErrorHandler.handleError(event.error);
      }
    });

    console.log('[ErrorHandler] Global error handlers initialized');
  }

  /**
   * Handle an error and show user-friendly message.
   * @param {Error|string} error - Error object or message
   */
  static handleError(error) {
    const message = ErrorHandler.getErrorMessage(error);
    if (typeof Toast !== 'undefined') {
      Toast.error(message);
    } else {
      // Fallback if Toast not loaded
      alert(`Error: ${message}`);
    }
  }

  /**
   * Extract user-friendly error message.
   * @param {Error|string|any} error - Error object or message
   * @returns {string} User-friendly message
   */
  static getErrorMessage(error) {
    if (typeof error === 'string') {
      return error;
    }

    if (error instanceof Error) {
      // Network errors
      if (error.message.includes('Failed to fetch') || error.message.includes('NetworkError')) {
        return 'Network connection lost. Please check your internet connection.';
      }

      // Timeout errors
      if (error.message.includes('timeout') || error.message.includes('Timeout')) {
        return 'Request timed out. Please try again.';
      }

      // Server errors
      if (error.message.includes('500') || error.message.includes('Internal Server')) {
        return 'Server error. Please try again later.';
      }

      // Validation errors
      if (error.message.includes('400') || error.message.includes('validation')) {
        return 'Invalid input. Please check your data and try again.';
      }

      // Auth errors
      if (error.message.includes('401') || error.message.includes('403') || error.message.includes('Unauthorized')) {
        return 'Session expired. Please log in again.';
      }

      // Not found
      if (error.message.includes('404')) {
        return 'Resource not found.';
      }

      return error.message || 'An unexpected error occurred';
    }

    // HTTP response error
    if (error && typeof error === 'object' && 'status' in error) {
      if (error.status >= 500) {
        return 'Server error. Please try again later.';
      }
      if (error.status === 404) {
        return 'Resource not found.';
      }
      if (error.status === 401 || error.status === 403) {
        return 'Session expired. Please log in again.';
      }
      if (error.status === 400) {
        return error.message || 'Invalid request. Please check your input.';
      }
      return error.message || `Request failed with status ${error.status}`;
    }

    return 'An unexpected error occurred';
  }

  /**
   * Enhanced fetch with automatic retry and error handling.
   * @param {string} url - Request URL
   * @param {Object} options - Fetch options
   * @param {number} maxRetries - Max retry attempts (default: 3)
   * @param {number} timeout - Request timeout in ms (default: 30000)
   * @returns {Promise<any>} Response data
   */
  static async fetchWithRetry(url, options = {}, maxRetries = 3, timeout = 30000) {
    let lastError = null;

    for (let attempt = 1; attempt <= maxRetries; attempt++) {
      try {
        const response = await ErrorHandler.fetchWithTimeout(url, options, timeout);

        // Check HTTP status
        if (!response.ok) {
          const errorData = await ErrorHandler.parseErrorResponse(response);
          const error = new Error(errorData.message || `HTTP ${response.status}`);
          error.status = response.status;
          error.data = errorData;
          throw error;
        }

        // Parse response
        const contentType = response.headers.get('content-type');
        if (contentType && contentType.includes('application/json')) {
          return await response.json();
        } else {
          return await response.text();
        }

      } catch (error) {
        lastError = error;
        console.warn(`[ErrorHandler] Fetch attempt ${attempt}/${maxRetries} failed:`, error);

        // Don't retry on 4xx errors (client errors) except 408 (timeout)
        if (error.status && error.status >= 400 && error.status < 500 && error.status !== 408) {
          break;
        }

        // Wait before retry with exponential backoff
        if (attempt < maxRetries) {
          const delay = Math.min(1000 * Math.pow(2, attempt - 1), 5000);
          await ErrorHandler.sleep(delay);
        }
      }
    }

    // All retries failed
    lastError._handled = true; // Mark as handled to prevent double-toast
    throw lastError;
  }

  /**
   * Fetch with timeout.
   * @param {string} url - Request URL
   * @param {Object} options - Fetch options
   * @param {number} timeout - Timeout in ms
   * @returns {Promise<Response>} Fetch response
   */
  static async fetchWithTimeout(url, options = {}, timeout = 30000) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeout);

    try {
      const response = await fetch(url, {
        ...options,
        signal: controller.signal
      });
      clearTimeout(timeoutId);
      return response;
    } catch (error) {
      clearTimeout(timeoutId);
      if (error.name === 'AbortError') {
        throw new Error('Request timeout. Please try again.');
      }
      throw error;
    }
  }

  /**
   * Parse error response body.
   * @param {Response} response - Fetch response
   * @returns {Promise<Object>} Error data
   */
  static async parseErrorResponse(response) {
    try {
      const contentType = response.headers.get('content-type');
      if (contentType && contentType.includes('application/json')) {
        return await response.json();
      } else {
        const text = await response.text();
        return { message: text || response.statusText };
      }
    } catch (e) {
      return { message: response.statusText || 'Unknown error' };
    }
  }

  /**
   * Sleep for a given duration.
   * @param {number} ms - Duration in milliseconds
   * @returns {Promise<void>}
   */
  static sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  /**
   * Set loading state on a button.
   * @param {HTMLButtonElement} button - Button element
   * @param {boolean} loading - Loading state
   * @param {string} loadingText - Text to show when loading (default: "Loading...")
   */
  static setButtonLoading(button, loading, loadingText = 'Loading...') {
    if (loading) {
      button.dataset.originalText = button.textContent;
      button.textContent = loadingText;
      button.disabled = true;
      button.style.opacity = '0.7';
      button.style.cursor = 'not-allowed';
    } else {
      button.textContent = button.dataset.originalText || button.textContent;
      button.disabled = false;
      button.style.opacity = '1';
      button.style.cursor = 'pointer';
      delete button.dataset.originalText;
    }
  }

  /**
   * Wrap a form submission with error handling and loading state.
   * @param {HTMLFormElement} form - Form element
   * @param {Function} handler - Async form submission handler
   */
  static handleFormSubmit(form, handler) {
    form.addEventListener('submit', async (event) => {
      event.preventDefault();

      const submitButton = form.querySelector('button[type="submit"]');
      if (!submitButton) {
        console.warn('[ErrorHandler] No submit button found in form');
        return;
      }

      ErrorHandler.setButtonLoading(submitButton, true, submitButton.dataset.loadingText || 'Submitting...');

      try {
        await handler(event);
        if (typeof Toast !== 'undefined') {
          Toast.success(submitButton.dataset.successMessage || 'Saved successfully');
        }
      } catch (error) {
        console.error('[ErrorHandler] Form submission failed:', error);
        ErrorHandler.handleError(error);
      } finally {
        ErrorHandler.setButtonLoading(submitButton, false);
      }
    });
  }
}

// Export for use in other scripts
if (typeof module !== 'undefined' && module.exports) {
  module.exports = ErrorHandler;
}
