"""A loudspeaker for examples that are only checked: it counts what it is given and says so at the end."""
import atexit

import numpy as np


class Speaker:
    heard = 0

    def write(self, chunk):
        if not isinstance(chunk, np.ndarray) or chunk.dtype != np.float32 or not np.isfinite(chunk).all():
            raise TypeError(f"This is no sound: {chunk!r}")
        Speaker.heard += len(chunk)


speaker = Speaker()
atexit.register(lambda: print(f"HEARD {Speaker.heard / 24000:.2f} s"))
