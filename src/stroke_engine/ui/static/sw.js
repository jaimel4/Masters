/**
 * Service Worker for Stroke Triage PWA.
 *
 * Caching strategy:
 *   - App shell (HTML, CSS, JS): Cache-first, update in background
 *   - API calls: Network-first, fall back to cache
 *   - Triage evaluations: Run entirely offline via client-side engine
 *
 * Background sync:
 *   - Queues offline triage cases for upload when connectivity returns
 *   - Uses Background Sync API where available, polling fallback otherwise
 *   - Implements retry logic with dead-letter queue (max 3 retries)
 *
 * Version: v2 (added DLQ support)
 */

const CACHE_NAME = 'stroke-triage-v2';
const API_CACHE_NAME = 'stroke-api-v2';

// App shell files to pre-cache on install
const APP_SHELL = [
  '/triage',
  '/static/js/triage-engine.js',
  '/static/js/db.js',
  '/static/js/app.js',
  '/static/manifest.json',
];

// -----------------------------------------------------------------
// Install: Pre-cache app shell
// -----------------------------------------------------------------

self.addEventListener('install', (event) => {
  console.log('[SW] Installing service worker', CACHE_NAME);
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      console.log('[SW] Pre-caching app shell');
      return cache.addAll(APP_SHELL);
    }).then(() => {
      // Activate immediately (don't wait for old SW to stop)
      return self.skipWaiting();
    })
  );
});

// -----------------------------------------------------------------
// Activate: Clean old caches
// -----------------------------------------------------------------

self.addEventListener('activate', (event) => {
  console.log('[SW] Activating service worker');
  event.waitUntil(
    caches.keys().then((cacheNames) => {
      return Promise.all(
        cacheNames
          .filter((name) => name !== CACHE_NAME && name !== API_CACHE_NAME)
          .map((name) => {
            console.log('[SW] Deleting old cache:', name);
            return caches.delete(name);
          })
      );
    }).then(() => {
      // Take control of all clients immediately
      return self.clients.claim();
    })
  );
});

// -----------------------------------------------------------------
// Fetch: Strategy depends on request type
// -----------------------------------------------------------------

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);

  // Skip non-GET requests (POST triage evaluations are handled client-side)
  if (event.request.method !== 'GET') return;

  // API requests: network-first
  if (url.pathname.startsWith('/api/')) {
    event.respondWith(networkFirst(event.request));
    return;
  }

  // Static assets and pages: cache-first
  event.respondWith(cacheFirst(event.request));
});

/**
 * Cache-first strategy: serve from cache, fall back to network.
 * Updates the cache in the background after serving.
 */
async function cacheFirst(request) {
  const cached = await caches.match(request);
  if (cached) {
    // Update cache in background (stale-while-revalidate)
    updateCache(request).catch(() => { /* ignore network errors */ });
    return cached;
  }

  try {
    const response = await fetch(request);
    if (response.ok) {
      const cache = await caches.open(CACHE_NAME);
      cache.put(request, response.clone());
    }
    return response;
  } catch (error) {
    // Offline and not cached — return offline fallback
    return offlineFallback();
  }
}

/**
 * Network-first strategy: try network, fall back to cache.
 */
async function networkFirst(request) {
  try {
    const response = await fetch(request);
    if (response.ok) {
      const cache = await caches.open(API_CACHE_NAME);
      cache.put(request, response.clone());
    }
    return response;
  } catch (error) {
    const cached = await caches.match(request);
    if (cached) return cached;
    return new Response(
      JSON.stringify({ error: 'Offline', detail: 'No cached response available' }),
      { status: 503, headers: { 'Content-Type': 'application/json' } }
    );
  }
}

/**
 * Update cache in background (for stale-while-revalidate).
 */
async function updateCache(request) {
  const response = await fetch(request);
  if (response.ok) {
    const cache = await caches.open(CACHE_NAME);
    await cache.put(request, response);
  }
}

/**
 * Offline fallback page.
 */
function offlineFallback() {
  return new Response(
    `<!DOCTYPE html>
    <html>
    <head><title>Offline</title><meta name="viewport" content="width=device-width, initial-scale=1"></head>
    <body style="font-family: system-ui; text-align: center; padding: 2rem;">
      <h1>You are offline</h1>
      <p>The triage tool requires an initial load with connectivity.</p>
      <p>Once loaded, it works fully offline.</p>
      <button onclick="location.reload()">Try Again</button>
    </body>
    </html>`,
    { status: 200, headers: { 'Content-Type': 'text/html' } }
  );
}

// -----------------------------------------------------------------
// Background Sync: Upload queued triage cases
// -----------------------------------------------------------------

self.addEventListener('sync', (event) => {
  if (event.tag === 'sync-triage-cases') {
    console.log('[SW] Background sync triggered');
    event.waitUntil(syncTriageCases());
  }
});

/**
 * Sync all queued triage cases to the server.
 *
 * Strategy: batch POST to /api/v1/triage/sync (single request).
 * Falls back to individual /evaluate calls if the batch endpoint fails.
 *
 * Retry policy:
 * - Each sync item tracks retry_count (0 to MAX_RETRIES)
 * - On failure, increment retry_count
 * - After MAX_RETRIES failures, move to dead-letter queue
 * - Dead-letter items require manual intervention
 */
async function syncTriageCases() {
  const db = await openDB();
  const queue = await getAllFromStore(db, 'syncQueue');

  if (queue.length === 0) {
    console.log('[SW] No cases to sync');
    return;
  }

  console.log(`[SW] Syncing ${queue.length} queued cases via batch endpoint`);

  // Build batch payload
  const batchCases = queue.map((item) => ({
    case: JSON.parse(item.payload),
  }));

  try {
    const response = await fetch('/api/v1/triage/sync', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cases: batchCases }),
    });

    if (response.ok) {
      const data = await response.json();
      console.log(`[SW] Batch sync complete: ${data.synced_count} synced, ${data.error_count} errors`);

      // Clear synced items from queue and mark cases
      for (let i = 0; i < queue.length; i++) {
        const item = queue[i];
        const result = data.results[i];
        if (result && result.synced) {
          await deleteFromStore(db, 'syncQueue', item.id);
          await markCaseSynced(db, item.case_id);
        } else {
          // Increment retry count on failure
          const movedToDLQ = await incrementRetryCount(db, item.id, result?.error || 'Batch sync failed');
          if (movedToDLQ) {
            console.warn(`[SW] Item ${item.id} moved to DLQ after max retries`);
          }
        }
      }
    } else {
      console.warn('[SW] Batch sync failed, falling back to individual calls');
      await syncTriageCasesIndividual(db, queue);
    }
  } catch (error) {
    console.warn('[SW] Batch sync error, falling back to individual calls:', error);
    await syncTriageCasesIndividual(db, queue);
  }

  // Notify clients about sync completion
  const clients = await self.clients.matchAll();
  clients.forEach((client) => {
    client.postMessage({ type: 'SYNC_COMPLETE', synced: queue.length });
  });
}

/**
 * Fallback: sync cases one-by-one via /evaluate if batch endpoint fails.
 * Implements retry logic with dead-letter queue.
 */
async function syncTriageCasesIndividual(db, queue) {
  for (const item of queue) {
    try {
      const payload = JSON.parse(item.payload);
      const response = await fetch('/api/v1/triage/evaluate?persist=true', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (response.ok) {
        await deleteFromStore(db, 'syncQueue', item.id);
        await markCaseSynced(db, item.case_id);
        console.log(`[SW] Synced case ${item.case_id} (individual)`);
      } else {
        // Server error: increment retry count
        const errorText = await response.text();
        const movedToDLQ = await incrementRetryCount(db, item.id, `HTTP ${response.status}: ${errorText}`);
        if (movedToDLQ) {
          console.warn(`[SW] Case ${item.case_id} moved to DLQ after max retries`);
        }
      }
    } catch (error) {
      // Network error: increment retry count
      const movedToDLQ = await incrementRetryCount(db, item.id, error.message);
      if (movedToDLQ) {
        console.warn(`[SW] Case ${item.case_id} moved to DLQ after max retries`);
      } else {
        console.warn(`[SW] Failed to sync case ${item.case_id}, will retry:`, error);
      }
    }
  }
}

// -----------------------------------------------------------------
// IndexedDB helpers (for use within service worker context)
// -----------------------------------------------------------------

// Must match TriageDB's DB_VERSION in db.js. IndexedDB throws a
// VersionError if opened with a version LOWER than the database's
// current version, so this cannot be left behind when db.js is upgraded.
const DB_VERSION = 2;

function openDB() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('StrokeTriageDB', DB_VERSION);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function getAllFromStore(db, storeName) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readonly');
    const request = tx.objectStore(storeName).getAll();
    request.onsuccess = () => resolve(request.result || []);
    request.onerror = () => reject(request.error);
  });
}

function deleteFromStore(db, storeName, key) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readwrite');
    tx.objectStore(storeName).delete(key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

function markCaseSynced(db, caseId) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction('triageCases', 'readwrite');
    const store = tx.objectStore('triageCases');
    const request = store.get(caseId);
    request.onsuccess = () => {
      if (request.result) {
        request.result.synced = true;
        store.put(request.result);
      }
    };
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

/**
 * Increment retry count for a sync queue item.
 * Moves to dead-letter queue after MAX_RETRIES (3).
 * @param {IDBDatabase} db
 * @param {number} id - Sync queue item ID
 * @param {string} error - Error message
 * @returns {Promise<boolean>} True if moved to DLQ, false if retrying
 */
function incrementRetryCount(db, id, error) {
  const MAX_RETRIES = 3;
  return new Promise((resolve, reject) => {
    const tx = db.transaction(['syncQueue', 'deadLetterQueue'], 'readwrite');
    const syncStore = tx.objectStore('syncQueue');
    const dlqStore = tx.objectStore('deadLetterQueue');

    const getReq = syncStore.get(id);
    getReq.onsuccess = () => {
      const item = getReq.result;
      if (!item) {
        resolve(false); // Item already removed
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
          error: error || 'Unknown error',
        });
        syncStore.delete(id);
        resolve(true); // Moved to DLQ
      } else {
        // Increment retry count
        item.retry_count = retryCount;
        syncStore.put(item);
        resolve(false); // Still retrying
      }
    };

    getReq.onerror = () => reject(getReq.error);
  });
}
