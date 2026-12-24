// Keep the command visible everywhere. With two columns there is room for the first example as well.
const sections = document.querySelector('#sections');
if (sections) {
  const narrow = matchMedia('(max-width: 56rem)');
  if (!narrow.matches) {
    for (const recipe of document.querySelectorAll('[data-quick]')) recipe.open = true;
  }
  if (sections.hidePopover) {
    const close = () => { if (sections.matches(':popover-open')) sections.hidePopover(); };
    sections.addEventListener('click', (event) => { if (event.target.closest('a')) close(); });
    narrow.addEventListener('change', close);
  }
}

/** Tabs. Those with the same title belong together: who has chosen JavaScript once sees it everywhere on the page. */
const sets = [...document.querySelectorAll('[data-tabs]')].map((root) => [...root.querySelectorAll(':scope > [role=tablist] > [role=tab]')]);

function choose(chosen) {
  const before = chosen.getBoundingClientRect().top;
  for (const tabs of sets) {
    const index = tabs.includes(chosen) ? tabs.indexOf(chosen) : tabs.findIndex(({ textContent }) => textContent === chosen.textContent);
    if (index < 0) continue;
    tabs.forEach((tab, i) => {
      tab.setAttribute('aria-selected', i === index);
      tab.tabIndex = i === index ? 0 : -1;
      document.getElementById(tab.getAttribute('aria-controls')).hidden = i !== index;
    });
  }
  // What stands above may have another height now: the tab stays where it was pressed.
  scrollBy({ top: chosen.getBoundingClientRect().top - before, behavior: 'instant' });
}

const onWindows = /Windows/.test(navigator.userAgent);
for (const tabs of sets) {
  // Between systems, that of the reader comes first.
  const names = tabs.map(({ textContent }) => textContent), first = onWindows && names.includes('Linux, macOS') ? Math.max(names.indexOf('PowerShell'), 0) : 0;
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => choose(tab));
    tab.setAttribute('aria-selected', i === first);
    tab.tabIndex = i === first ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = i !== first;
  });
  const list = tabs[0].parentNode;
  list.parentNode.dataset.ready = '';
  list.addEventListener('keydown', (event) => {
    const at = tabs.indexOf(event.target), to = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: tabs.length - 1 }[event.key];
    if (at < 0 || to === undefined) return;
    event.preventDefault();
    const tab = tabs[(to + tabs.length) % tabs.length];
    choose(tab);
    tab.focus();
  });
}

// A small explanation goes away when something else is pressed.
const tips = document.querySelectorAll('.tip');
document.addEventListener('click', ({ target }) => tips.forEach((tip) => tip.contains(target) || (tip.open = false)));
document.addEventListener('keydown', ({ key }) => key === 'Escape' && tips.forEach((tip) => (tip.open = false)));

const words = document.documentElement.lang === 'vi'
  ? { copy: 'Sao chép', done: 'Đã chép', install: 'lệnh cài', code: 'mã', selected: 'Đã chọn nội dung. Dùng lệnh Sao chép trên thiết bị của bạn.', copied: 'Đã sao chép', failed: 'Không tải được trang. Hãy kiểm tra kết nối.' }
  : { copy: 'Copy', done: 'Copied', install: 'install command for', code: 'code', selected: 'Text selected. Use your device’s Copy command.', copied: 'Copied', failed: 'Couldn’t load the page. Check your connection.' };

for (const code of document.querySelectorAll('.code pre code')) {
  const box = code.closest('.code'), panel = box.closest('[role=tabpanel]');
  const platform = panel && document.getElementById(panel.getAttribute('aria-labelledby')).textContent;
  let subject = platform || words.code;
  if (box.matches('.terminal > :first-child')) subject = `${words.install} ${platform}`;
  else if (box.previousElementSibling?.matches('.terminal > p')) subject = `${words.install} ${box.previousElementSibling.textContent}`;
  else if (box.closest('dd')) subject = `${words.install} ${box.closest('dd').previousElementSibling.textContent}`;
  else if (box.previousElementSibling?.matches('h3')) subject = box.previousElementSibling.textContent;
  else if (box.closest('.terminal')) subject = `${words.code} ${platform}`;
  const button = Object.assign(document.createElement('button'), { type: 'button', className: 'copy', title: `${words.copy} ${subject}` });
  button.setAttribute('aria-label', button.title);
  const label = document.createElement('span');
  label.textContent = words.copy;
  const status = Object.assign(document.createElement('span'), { className: 'unseen' });
  status.setAttribute('role', 'status');
  button.append(label);
  box.append(button, status);
  let timer;
  button.addEventListener('click', async () => {
    clearTimeout(timer);
    try {
      await navigator.clipboard.writeText(code.textContent);
      status.className = 'unseen';
      button.dataset.copied = '';
      label.textContent = status.textContent = words.done;
    } catch {
      // In an insecure context or with clipboard access denied, leave the exact text selected.
      window.getSelection().selectAllChildren(code);
      status.className = 'copy-help';
      status.textContent = words.selected;
    }
    timer = setTimeout(() => {
      delete button.dataset.copied;
      label.textContent = words.copy;
      status.textContent = '';
      status.className = 'unseen';
    }, button.hasAttribute('data-copied') ? 1600 : 6000);
  });
}

/** Into the clipboard: a text or the promise of one. Safari allows it only while the press is being handled, so it gets the promise itself. */
const intoClipboard = (text) => (typeof text === 'string' || typeof ClipboardItem !== 'function' ? Promise.resolve(text).then((ready) => navigator.clipboard.writeText(ready))
  : navigator.clipboard.write([new ClipboardItem({ 'text/plain': text.then((ready) => new Blob([ready], { type: 'text/plain' })) })]));

// For assistants: a prompt that the page brings along (data-text), or the page itself as Markdown (data-from).
for (const button of document.querySelectorAll('.ai')) {
  const { text, from, done } = button.dataset, label = button.textContent, box = button.closest('.for-ai'), status = box.querySelector('[role=status]');
  let page = null, timer;
  const content = () => text ?? (page ??= fetch(from).then((answer) => (answer.ok ? answer.text() : Promise.reject(new Error(`${from}: ${answer.status}`)))).catch((error) => {
    page = null;
    throw error;
  }));
  if (from) button.addEventListener('pointerenter', () => content().catch(() => {}), { once: true });
  button.addEventListener('click', async () => {
    clearTimeout(timer);
    button.style.minWidth = `${button.offsetWidth}px`;
    box.querySelector('textarea')?.remove();
    try {
      await intoClipboard(content());
      button.dataset.copied = '';
      button.textContent = words.copied;
      status.textContent = done;
    } catch (error) {
      console.error(error);
      try { // without the right to use the clipboard: selected, to be copied by hand
        const byHand = Object.assign(document.createElement('textarea'), { readOnly: true, value: await content() });
        box.append(byHand);
        byHand.select();
        status.textContent = words.selected;
      } catch {
        status.textContent = words.failed;
      }
      box.dataset.trouble = '';
      return;
    }
    delete box.dataset.trouble;
    timer = setTimeout(() => {
      delete button.dataset.copied;
      button.textContent = label;
      status.textContent = '';
    }, 8000);
  });
}

// Code or a table that is wider than its place can be moved with the keys, too.
const watch = new ResizeObserver((entries) => {
  for (const { target } of entries) {
    if (target.scrollWidth > target.clientWidth) target.tabIndex = 0;
    else target.removeAttribute('tabindex');
  }
});
for (const element of document.querySelectorAll('.scroll, pre')) watch.observe(element);
