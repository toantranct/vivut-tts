/** ../worker.js for ViVút Pro. */
import { use } from '../worker.js';
import { ProCore } from './core.js';
import { PRO } from './edition.js';
// All that these need in turn, as in ../worker.js.
import './engine.js';
import './english.js';
import './kernels.js';
import './live.js';
import './random.js';
import './reader.js';
import './signs.js';
import './simd.js';
import './sizes.js';
import './text.js';
import './units.js';

use({ load: ProCore.load, needed: PRO.needed, loader: PRO.loader });
