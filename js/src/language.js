/** The text part alone, for those who only want to know how a text is read. */
import { addresses, loader } from './files.js';
import { unzip } from './file.js';
import { loadText } from './text/text.js';

export async function loadLanguage(edition) {
  if (edition !== 'pro') return loadText(await unzip(await loader(addresses())('text.bin')));
  const [{ PRO }, { loadProText }] = await Promise.all([import('./pro/edition.js'), import('./pro/text.js')]);
  PRO.check({ kernels: 'none are needed for this' });
  const get = PRO.loader(PRO.addresses());
  return loadProText(...await Promise.all(['text.bin', 'pro/text.bin'].map(async (name) => unzip(await get(name)))));
}
