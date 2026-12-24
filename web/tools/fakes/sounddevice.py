"""In place of the package of this name, so that the examples can be checked without a sound card."""
from fakes import Speaker


class PortAudioError(Exception):
    pass


class OutputStream(Speaker):
    def __init__(self, samplerate, channels, dtype="float32"):
        assert (samplerate, channels, dtype) == (24000, 1, "float32")

    def start(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass
