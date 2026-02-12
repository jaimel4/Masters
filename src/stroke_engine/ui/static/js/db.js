/**
 * IndexedDB wrapper for offline triage case storage.
 *
 * Stores triage cases and their results locally so the PWA can
 * function without network connectivity. Cases are marked with
 * sync status and queued for upload when connectivity returns.
 *
 * Database schema:
 *   - triageCases: { case_id (key), ...caseData, synced, created_at }
 *   - triageResults: { case_id (key), ...resultData, synced, evaluated_at }
 *   - syncQueue: { id (autoIncrement), case_id, action, payload, created_at }
 */

const TriageDB = (() => {
  'use strict';

  const DB_NAME = 'StrokeTriageDB';
  const DB_VERSION = 1;

  let _db = null;

  /**
   * Open (or create) the IndexedDB database.
   * @returns {Promise<IDBDatabase>}
   */
  function open() {
    if (_db) return Promise.resolve(_db);

    return new Promise((resolve, reject) => {
      const request = indexedDB.open(DB_NAME, DB_VERSION);

      request.onupgradeneeded = (event) => {
        const db = event.target.result;

        // Triage cases store
        if (!db.objectStoreNames.contains('triageCases')) {
          const caseStore = db.createObjectStore('triageCases', { keyPath: 'case_id' });
          caseStore.createIndex('synced', 'synced', { unique: false });
          caseStore.createIndex('created_at', 'created_at', { unique: false });
        }

        // Triage results store
        if (!db.objectStoreNames.contains('triageResults')) {
          const resultStore = db.createObjectStore('triageResults', { keyPath: 'case_id' });
          resultStore.createIndex('synced', 'synced', { unique: false });
        }

        // Sync queue for background sync
        if (!db.objectStoreNames.contains('syncQueue')) {
          const syncStore = db.createObjectStore('syncQueue', {
            keyPath: 'id',
            autoIncrement: true,
          });
          syncStore.createIndex('created_at', 'created_at', { unique: false });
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
      });
      tx.oncomplete = () => resolve();
      tx.onerror = (e) => reject(e.target.error);
    });
  }

  /**
   * Get all pending sync items.
   * @returns {Promise<Object[]>}
   */
  async function getSyncQueue() {
    const db = await open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction('syncQueue', 'readonly');
      const request = tx.objectStore('syncQueue').getAll();
      request.onsuccess = () => resolve(request.result || []);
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
    getStats,
  };
})();

if (typeof module !== 'undefined' && module.exports) {
  module.exports = TriageDB;
}
