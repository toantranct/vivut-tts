/** After the first visit the pages, and the voice once it was loaded, are there without a network. */
if ('serviceWorker' in navigator) addEventListener('load', () => navigator.serviceWorker.register('/sw.js').catch(() => {}));
