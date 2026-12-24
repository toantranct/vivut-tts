import sounddevice  # pip install sounddevice
from vivut import ViVut

tts = ViVut()
text = "Chiều xuống, gió từ sông thổi lên mát rượi. Đám trẻ ra bãi cỏ thả diều."

with sounddevice.OutputStream(samplerate=tts.sample_rate, channels=1) as speaker:
    for chunk in tts.stream(text):
        speaker.write(chunk)
