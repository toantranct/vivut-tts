/** The other places of the first page that speak: they say what the player says while the voice is loaded, and when there is trouble. */
import { onState, say, state, tooOld } from './voice.js';

const words = document.querySelector('#readout').dataset, old = document.querySelector('#too-old');
const megabytes = (bytes) => (bytes / 1e6).toLocaleString(document.documentElement.lang, { maximumFractionDigits: 1, minimumFractionDigits: 1 });
let mine = null; // { button, line, heard }

function show() {
  if (!mine || mine.heard) return;
  const { button, line } = mine;
  button.dataset.state = state.ready ? 'speaking' : 'loading';
  button.style.setProperty('--loaded', state.total ? state.loaded / state.total : 0);
  if (!state.ready) line.textContent = words.load.replace('{loaded}', megabytes(state.loaded)).replace('{total}', megabytes(state.total));
}

/** Trouble has to be seen: the line can be below the edge of the screen. */
function trouble(line, ...message) {
  line.replaceChildren(...message);
  line.scrollIntoView({ block: 'nearest' });
}

/** `say`, for the `button` that was pressed. `line` is the element for the messages; it is empty again when the voice is heard. */
export function sayAloud(source, options, { button, line }, { first, end, ...others }) {
  const speech = say(source, options, {
    ...others,
    first(numbers) {
      here.heard = true;
      line.textContent = '';
      first?.(numbers);
    },
    silent: (why) => trouble(line, words[why]),
    end(numbers) {
      if (mine === here) mine = null;
      delete button.dataset.state;
      if (numbers.failed) {
        console.error(numbers.failed);
        trouble(line, ...(tooOld(numbers.failed) ? old.cloneNode(true).childNodes : [words.failed]));
      } else if (!numbers.blocked) line.textContent = '';
      end?.(numbers);
    },
  });
  const here = (mine = { button, line, heard: false });
  line.textContent = '';
  show();
  return speech;
}
onState(show);
