// Written so that every browser can read it. When the other scripts could not start, it says why nothing happens.
window.addEventListener('load', function () {
  if (document.documentElement.hasAttribute('data-alive')) return;
  document.getElementById('readout').textContent = '';
  document.getElementById('too-old').removeAttribute('hidden');
  document.getElementById('demo').addEventListener('submit', function (event) { event.preventDefault(); });
});
