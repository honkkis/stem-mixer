import { STEMS } from '../dsp.js';

let database;

function openDatabase() {
  if (!database) {
    database = new Promise((resolve, reject) => {
      const request = indexedDB.open('htdemucs-stem-mixer', 1);
      request.onupgradeneeded = () => {
        const db = request.result;
        db.createObjectStore('projects', { keyPath: 'id' });
        db.createObjectStore('stems');
      };
      request.onsuccess = () => {
        request.result.onversionchange = () => {
          request.result.close();
          database = undefined;
        };
        resolve(request.result);
      };
      request.onerror = () => reject(request.error);
    }).catch(error => {
      database = undefined;
      throw error;
    });
  }
  return database;
}

async function transaction(names, mode, operation) {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(names, mode);
    tx.onabort = () => reject(tx.error || new Error('Storage transaction aborted.'));
    try {
      const result = operation(tx);
      tx.oncomplete = () => resolve(result());
    } catch (error) {
      tx.abort();
      reject(error);
    }
  });
}

export function listProjects() {
  return transaction(['projects'], 'readonly', tx => {
    const request = tx.objectStore('projects').getAll();
    return () => request.result.sort((a, b) => b.createdAt - a.createdAt);
  });
}

export function getProject(id) {
  return transaction(['projects', 'stems'], 'readonly', tx => {
    const project = tx.objectStore('projects').get(id);
    const stems = STEMS.map(stem => tx.objectStore('stems').get([id, stem]));
    return () => ({ project: project.result, blobs: stems.map(request => request.result) });
  });
}

export function saveProject(project, blobs) {
  return transaction(['projects', 'stems'], 'readwrite', tx => {
    tx.objectStore('projects').put(project);
    STEMS.forEach((stem, i) => tx.objectStore('stems').put(blobs[i], [project.id, stem]));
    return () => undefined;
  });
}

export function saveSettings(project) {
  return transaction(['projects'], 'readwrite', tx => {
    const store = tx.objectStore('projects');
    const existing = store.getKey(project.id);
    existing.onsuccess = () => { if (existing.result) store.put(project); };
    return () => undefined;
  });
}

export function deleteProject(id) {
  return transaction(['projects', 'stems'], 'readwrite', tx => {
    tx.objectStore('projects').delete(id);
    STEMS.forEach(stem => tx.objectStore('stems').delete([id, stem]));
    return () => undefined;
  });
}
