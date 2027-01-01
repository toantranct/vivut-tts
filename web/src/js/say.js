/** Sentences in the documentation that can be heard. While the voice is being loaded, the line under the sentence grows. */
import { load, onState, say, states, tooOld } from './voice.js';

const WORDS = document.documentElement.lang === 'vi'
  ? { failed: 'Không tải được giọng đọc. Kiểm tra kết nối mạng rồi thử lại.', old: 'Trình duyệt này không chạy được ViVút.', simd: 'Trình duyệt này không chạy được ViVút Pro.',
    stuck: 'Giọng đọc không phản hồi. Tải lại trang rồi thử lại.', blocked: 'Trình duyệt chưa phát được âm thanh. Bấm lần nữa hoặc kiểm tra thiết bị âm thanh.' }
  : { failed: 'The voice could not be loaded. Check your connection and try again.', old: 'This browser cannot run ViVút.', simd: 'This browser cannot run ViVút Pro.',
    stuck: 'The voice does not respond. Reload the page and try again.', blocked: 'The browser is not playing audio. Press again or check your audio device.' };
const trouble = Object.assign(document.createElement('span'), { className: 'trouble', role: 'status' });
let speaking = null; // { button, speech }

function show() {
  if (!speaking) return;
  const { button } = speaking, { ready, loaded, total } = states[button.dataset.edition ?? 'light'];
  button.dataset.state = ready ? 'speaking' : 'loading';
  button.style.setProperty('--loaded', total ? loaded / total : 0);
}

for (const button of document.querySelectorAll('.say')) {
  if (!button.dataset.edition) button.addEventListener('pointerenter', () => load().catch(() => {}), { once: true });
  button.addEventListener('click', () => {
    const mine = speaking?.button === button;
    speaking?.speech.stop();
    if (mine) return;
    const { voice, mood, text, edition } = button.dataset;
    button.after(trouble); // before there is any, so that it is read aloud when it comes
    trouble.textContent = '';
    const speech = say(text ?? button.textContent, { voice, mood }, {
      first: () => (trouble.textContent = ''),
      silent: (why) => (trouble.textContent = WORDS[why]),
      end({ failed }) {
        if (failed) {
          console.error(failed);
          trouble.textContent = failed.code === 'NO_SIMD' ? WORDS.simd : tooOld(failed) ? WORDS.old : WORDS.failed;
        }
        delete button.dataset.state;
        if (speaking?.button === button) speaking = null;
      },
    }, edition);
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
