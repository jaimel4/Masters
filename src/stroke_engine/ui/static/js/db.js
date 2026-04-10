/**
 * IndexedDB wrapper for offline triage case storage.
 *
 * Stores triage cases and their results locally so the PWA can
 * function without network connectivity. Cases are marked with
 * sync status and queued for upload when connectivity returns.
 *
 * Database schema (v2 with dead-letter queue):
 *   - triageCases: { case_id (key), ...caseData, synced, created_at }
 *   - triageResults: { case_id (key), ...resultData, synced, evaluated_at }
 *   - syncQueue: { id (autoIncrement), case_id, action, payload, created_at, retry_count }
 *   - deadLetterQueue: { id (autoIncrement), case_id, payload, failed_at, retry_count, error }
 *
 * Sync retry policy:
 *   - Max 3 retries per item
 *   - After 3 failures, move to dead-letter queue
 *   - Dead-letter items require manual intervention or app update
 */

const TriageDB = (() => {
  'use strict';

  const DB_NAME = 'StrokeTriageDB';
  const DB_VERSION = 2; // Incremented for DLQ + retry_count field
  const MAX_RETRIES = 3;

  let _db = null;

  /**
   * Open (or create) the IndexedDB database.
   * Handles migration from v1 to v2 (adds DLQ store and retry_count field).
   * @returns {Promise<IDBDatabase>}
   */
  function open() {
    if (_db) return Promise.resolve(_db);

    return new Promise((resolve, reject) => {
      const request = indexedDB.open(DB_NAME, DB_VERSION);

      request.onupgradeneeded = (event) => {
        const db = event.target.result;
        const oldVersion = event.oldVersion;

        console.log(`[DB] Upgrading from v${oldVersion} to v${DB_VERSION}`);

        // v1 schema: triageCases, triageResults, syncQueue
        if (oldVersion < 1) {
          const caseStore = db.createObjectStore('triageCases', { keyPath: 'case_id' });
          caseStore.createIndex('synced', 'synced', { unique: false });
          caseStore.createIndex('created_at', 'created_at', { unique: false });

          const resultStore = db.createObjectStore('triageResults', { keyPath: 'case_id' });
          resultStore.createIndex('synced', 'synced', { unique: false });

          const syncStore = db.createObjectStore('syncQueue', {
            keyPath: 'id',
            autoIncrement: true,
          });
          syncStore.createIndex('created_at', 'created_at', { unique: false });
        }

        // v2 schema: add deadLetterQueue store + retry_count to syncQueue
        if (oldVersion < 2) {
          // Add dead-letter queue store
          if (!db.objectStoreNames.contains('deadLetterQueue')) {
            const dlqStore = db.createObjectStore('deadLetterQueue', {
              keyPath: 'id',
              autoIncrement: true,
            });
            dlqStore.createIndex('failed_at', 'failed_at', { unique: false });
            dlqStore.createIndex('case_id', 'case_id', { unique: false });
            console.log('[DB] Created deadLetterQueue store');
          }

          // Migration note: retry_count field will be added on read
          // (can't alter existing records in onupgradeneeded)
          console.log('[DB] Migration complete: retry_count will default to 0');
        }
      };

      request.onsuccess = (event) => {
        _db = event.target.result;
        resolve(_db);
      };

      request.onerror = (event) => {
        console.error('IndexedDB open failed:', event.target.error);
        reject(event.target.error);
      };
    });
  }

  // -----------------------------------------------------------------
  // Case CRUD
  // -----------------------------------------------------------------

  /**
   * Save a triage case to local storage.
   * @param {Object} caseData - The triage case data
   * @returns {Promise<string>} The case_id
   */
  async function saveCase(caseData) {
    const db = await open();
    const record = {
      ...caseData,
      case_id: caseData.case_id || crypto.randomUUID(),
      synced: false,
      created_at: new Date().toISOString(),
      created_offline: !navigator.onLine,
    };

    return new Promise((resolve, reject) => {
      const tx = db.transaction('triageCases', 'readwrite');
      tx.objectStore('triageCases').put(record);
      tx.oncomplete = () => resolve(record.case_id);
      tx.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Save a triage result.
   * @param {Object} result - The triage evaluation result
   * @returns {Promise<string>} The case_id
   */
  async function saveResult(result) {
    const db = await open();
    const record = {
      ...result,
      synced: false,
    };

    return new Promise((resolve, reject) => {
      const tx = db.transaction('triageResults', 'readwrite');
      tx.objectStore('triageResults').put(record);
      tx.oncomplete = () => resolve(result.case_id);
      tx.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Get a triage case by ID.
   * @param {string} caseId
   * @returns {Promise<Object|null>}
   */
  async function getCase(caseId) {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('triageCases', 'readonly');
      const request = tx.objectStore('triageCases').get(caseId);
      request.onsuccess = () => resolve(request.result || null);
      request.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Get a triage result by case ID.
   * @param {string} caseId
   * @returns {Promise<Object|null>}
   */
  async function getResult(caseId) {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('triageResults', 'readonly');
      const request = tx.objectStore('triageResults').get(caseId);
      request.onsuccess = () => resolve(request.result || null);
      request.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Get all triage cases, ordered by created_at desc.
   * @param {number} [limit=50]
   * @returns {Promise<Object[]>}
   */
  async function getAllCases(limit = 50) {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('triageCases', 'readonly');
      const index = tx.objectStore('triageCases').index('created_at');
      const results = [];
      const request = index.openCursor(null, 'prev'); // Descending

      request.onsuccess = (event) => {
        const cursor = event.target.result;
        if (cursor && results.length < limit) {
          results.push(cursor.value);
          cursor.continue();
        } else {
          resolve(results);
        }
      };
      request.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Get unsynced cases (for background sync).
   * @returns {Promise<Object[]>}
   */
  async function getUnsyncedCases() {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('triageCases', 'readonly');
      const index = tx.objectStore('triageCases').index('synced');
      const request = index.getAll(false);
      request.onsuccess = () => resolve(request.result || []);
      request.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Mark a case as synced.
   * @param {string} caseId
   */
  async function markSynced(caseId) {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(['triageCases', 'triageResults'], 'readwrite');

      const caseReq = tx.objectStore('triageCases').get(caseId);
      caseReq.onsuccess = () => {
        if (caseReq.result) {
          caseReq.result.synced = true;
          tx.objectStore('triageCases').put(caseReq.result);
        }
      };

      const resultReq = tx.objectStore('triageResults').get(caseId);
      resultReq.onsuccess = () => {
        if (resultReq.result) {
          resultReq.result.synced = true;
          tx.objectStore('triageResults').put(resultReq.result);
        }
      };

      tx.oncomplete = () => resolve();
      tx.onerror = (e) => reject(e.target.error);
    });
  }

  // -----------------------------------------------------------------
  // Sync Queue
  // -----------------------------------------------------------------

  /**
   * Add an item to the sync queue.
   * @param {string} caseId
   * @param {Object} payload - Data to sync
   */
  async function addToSyncQueue(caseId, payload) {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('syncQueue', 'readwrite');
      tx.objectStore('syncQueue').add({
        case_id: caseId,
        action: 'sync_triage',
        payload: JSON.stringify(payload),
        created_at: new Date().toISOString(),
        retry_count: 0,
      });
      tx.oncomplete = () => resolve();
      tx.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Get all pending sync items.
   * Normalizes retry_count field (defaults to 0 for v1 records).
   * @returns {Promise<Object[]>}
   */
  async function getSyncQueue() {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('syncQueue', 'readonly');
      const request = tx.objectStore('syncQueue').getAll();
      request.onsuccess = () => {
        const items = (request.result || []).map((item) => ({
          ...item,
          retry_count: item.retry_count ?? 0, // Default to 0 for v1 records
        }));
        resolve(items);
      };
      request.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Remove an item from the sync queue after successful sync.
   * @param {number} id
   */
  async function removeSyncItem(id) {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('syncQueue', 'readwrite');
      tx.objectStore('syncQueue').delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Increment retry count for a sync queue item.
   * If retries exceed MAX_RETRIES, moves item to dead-letter queue.
   * @param {number} id - Sync queue item ID
   * @param {string} error - Error message from failed sync attempt
   * @returns {Promise<boolean>} True if moved to DLQ, false if retrying
   */
  async function incrementRetryCount(id, error = 'Unknown error') {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(['syncQueue', 'deadLetterQueue'], 'readwrite');
      const syncStore = tx.objectStore('syncQueue');
      const dlqStore = tx.objectStore('deadLetterQueue');

      const getReq = syncStore.get(id);
      getReq.onsuccess = () => {
        const item = getReq.result;
        if (!item) {
          reject(new Error(`Sync queue item ${id} not found`));
          return;
        }

        const retryCount = (item.retry_count ?? 0) + 1;

        if (retryCount >= MAX_RETRIES) {
          // Move to dead-letter queue
          dlqStore.add({
            case_id: item.case_id,
            payload: item.payload,
            failed_at: new Date().toISOString(),
            retry_count: retryCount,
            error: error,
          });
          syncStore.delete(id);
          console.warn(`[DB] Moved item ${id} to DLQ after ${retryCount} retries`);
          resolve(true); // Moved to DLQ
        } else {
          // Increment retry count
          item.retry_count = retryCount;
          syncStore.put(item);
          console.log(`[DB] Incremented retry count for item ${id}: ${retryCount}/${MAX_RETRIES}`);
          resolve(false); // Still retrying
        }
      };

      getReq.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Get all items in the dead-letter queue.
   * @returns {Promise<Object[]>}
   */
  async function getDeadLetterQueue() {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('deadLetterQueue', 'readonly');
      const request = tx.objectStore('deadLetterQueue').getAll();
      request.onsuccess = () => resolve(request.result || []);
      request.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Clear the dead-letter queue (for manual intervention/cleanup).
   */
  async function clearDeadLetterQueue() {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('deadLetterQueue', 'readwrite');
      tx.objectStore('deadLetterQueue').clear();
      tx.oncomplete = () => {
        console.log('[DB] Dead-letter queue cleared');
        resolve();
      };
      tx.onerror = (e) => reject(e.target.error);
    });
  }

  // -----------------------------------------------------------------
  // Stats
  // -----------------------------------------------------------------

  /**
   * Get sync statistics.
   * @returns {Promise<{total: number, synced: number, pending: number}>}
   */
  async function getStats() {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('triageCases', 'readonly');
      const store = tx.objectStore('triageCases');
      let total = 0;
      let synced = 0;

      const request = store.openCursor();
      request.onsuccess = (event) => {
        const cursor = event.target.result;
        if (cursor) {
          total++;
          if (cursor.value.synced) synced++;
          cursor.continue();
        } else {
          resolve({ total, synced, pending: total - synced });
        }
      };
      request.onerror = (e) => reject(e.target.error);
    });
  }

  // Public API
  return {
    open,
    saveCase,
    saveResult,
    getCase,
    getResult,
    getAllCases,
    getUnsyncedCases,
    markSynced,
    addToSyncQueue,
    getSyncQueue,
    removeSyncItem,
    incrementRetryCount,
    getDeadLetterQueue,
    clearDeadLetterQueue,
    getStats,
    MAX_RETRIES,
  };
})();

if (typeof module !== 'undefined' && module.exports) {
  module.exports = TriageDB;
}
