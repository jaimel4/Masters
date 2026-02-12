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
 */

const CACHE_NAME = 'stroke-triage-v1';
const API_CACHE_NAME = 'stroke-api-v1';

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
  console.log('[SW] Installing service worker v1');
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
      }
    } catch (error) {
      console.warn(`[SW] Failed to sync case ${item.case_id}:`, error);
    }
  }
}

// -----------------------------------------------------------------
// IndexedDB helpers (for use within service worker context)
// -----------------------------------------------------------------

function openDB() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('StrokeTriageDB', 1);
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
