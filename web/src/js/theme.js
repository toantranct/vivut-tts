// Light or dark. A small script that runs before the style sheet, so that no page flashes in the other theme. Light is the default.
(function () {
  var root = document.documentElement, KEY = 'theme';
  function kept() {
    try { return localStorage.getItem(KEY); } catch (error) { return null; } // storage can be forbidden
  }
  function meta(name, value) {
    var element = document.querySelector('meta[name="' + name + '"]');
    if (element) element.setAttribute('content', value);
  }
  function set(theme) {
    root.setAttribute('data-theme', theme);
    meta('color-scheme', theme);
    meta('theme-color', theme === 'light' ? '#ffffff' : '#151515'); // --paper
    var button = document.querySelector('.theme');
    if (button) button.setAttribute('aria-label', button.getAttribute(theme === 'light' ? 'data-dark' : 'data-light'));
  }
  function again() { set((kept() || root.getAttribute('data-theme')) === 'dark' ? 'dark' : 'light'); }

  again();
  document.addEventListener('DOMContentLoaded', again);
  document.addEventListener('click', function (event) {
    if (!event.target.closest || !event.target.closest('.theme')) return;
    var theme = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    try { localStorage.setItem(KEY, theme); } catch (error) { /* it lasts as long as the page */ }
    set(theme);
  });
  // Chosen in another tab, or on another page before somebody comes back to this one.
  window.addEventListener('storage', function (event) {
    if (event.key === KEY || event.key === null) set(event.newValue === 'dark' ? 'dark' : 'light');
  });
  window.addEventListener('pageshow', function (event) { if (event.persisted) again(); });
})();
