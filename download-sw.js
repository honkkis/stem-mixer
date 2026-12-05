// Serve prepared downloads from this device only. Never fetch the network for this scope.
const CACHE = 'stem-mixer-downloads-v1';
self.addEventListener('install', event => event.waitUntil(self.skipWaiting()));
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  if (!url.href.startsWith(self.registration.scope)) return;
  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const response = await cache.match(url.href);
    if (!response || Number(response.headers.get('X-Download-Expires')) < Date.now()) {
      if (response) await cache.delete(url.href);
      return new Response('Download expired. Prepare the file again in Stem Mixer.', {status: 410});
    }
    return response;
  })());
});
