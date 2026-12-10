"""Placeholder: BeatNet imports pyaudio only for microphone streaming, which the teacher never uses."""


def __getattr__(name):
    raise ImportError("pyaudio is not installed (only needed for BeatNet's stream mode)")
