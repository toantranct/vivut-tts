/** In the first page of the website on the simulated iPhone: its button is as large as the page, and the server hears what comes of a touch. */
globalThis.document?.addEventListener('DOMContentLoaded', () => { // `node --test` runs every file of this folder
  const button = document.querySelector('#speak'), told = { touches: [], loudest: 0 };
  button.setAttribute('form', button.form.id); // it stays that of its form
  document.body.append(button); // where nothing around it can make it smaller
  button.style.cssText = 'position: fixed; inset: 0; width: 100%; height: 100%; z-index: 99999';
  button.addEventListener('click', () => told.touches.push('click'));
  setInterval(() => (told.loudest = Math.max(told.loudest, window.level())), 20);
  setInterval(() => {
    Object.assign(told, { state: button.dataset.state, readout: document.querySelector('#readout').textContent, wants: button.dataset.state === 'idle' && !told.loudest });
    fetch('/real/report', { method: 'POST', body: JSON.stringify(told) });
  }, 500);
});
