/** Sentences in the documentation that can be heard. While the voice is being loaded, the line under the sentence grows. */
import { load, onState, say, state, tooOld } from './voice.js';

const WORDS = document.documentElement.lang === 'vi'
  ? { failed: 'Không tải được giọng đọc. Kiểm tra kết nối mạng rồi thử lại.', old: 'Trình duyệt này không chạy được ViVút.',
    stuck: 'Giọng đọc không phản hồi. Tải lại trang rồi thử lại.', blocked: 'Trình duyệt chưa phát được âm thanh. Bấm lần nữa hoặc kiểm tra thiết bị âm thanh.' }
  : { failed: 'The voice could not be loaded. Check your connection and try again.', old: 'This browser cannot run ViVút.',
    stuck: 'The voice does not respond. Reload the page and try again.', blocked: 'The browser is not playing audio. Press again or check your audio device.' };
const trouble = Object.assign(document.createElement('span'), { className: 'trouble', role: 'status' });
let speaking = null; // { button, speech }

function show() {
  if (!speaking) return;
  speaking.button.dataset.state = state.ready ? 'speaking' : 'loading';
  speaking.button.style.setProperty('--loaded', state.total ? state.loaded / state.total : 0);
}

for (const button of document.querySelectorAll('.say')) {
  button.addEventListener('pointerenter', () => load().catch(() => {}), { once: true });
  button.addEventListener('click', () => {
    const mine = speaking?.button === button;
    speaking?.speech.stop();
    if (mine) return;
    const { voice, mood, text } = button.dataset;
    button.after(trouble); // before there is any, so that it is read aloud when it comes
    trouble.textContent = '';
    const speech = say(text ?? button.textContent, { voice, mood }, {
      first: () => (trouble.textContent = ''),
      silent: (why) => (trouble.textContent = WORDS[why]),
      end({ failed }) {
        if (failed) {
          console.error(failed);
          trouble.textContent = tooOld(failed) ? WORDS.old : WORDS.failed;
        }
        delete button.dataset.state;
        if (speaking?.button === button) speaking = null;
      },
    });
    speaking = { button, speech };
    show();
  });
}
onState(show);

// The menu: this page can be so far down in it that it has to be moved there. On phones a link to a part of this page leaves it open otherwise.
const menu = document.querySelector('#menu'), here = menu?.querySelector('[aria-current]');
function toHere() {
  const { offsetTop, offsetHeight } = here.parentNode;
  if (offsetTop + offsetHeight > menu.clientHeight) menu.scrollTop = Math.min(offsetTop - 16, offsetTop + offsetHeight + 16 - menu.clientHeight);
}
if (here) {
  toHere();
  menu.addEventListener('toggle', toHere);
  menu.addEventListener('click', ({ target }) => target.closest('a') && menu.matches(':popover-open') && menu.hidePopover());
}
