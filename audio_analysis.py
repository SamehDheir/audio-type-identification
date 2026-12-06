import wave
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

AUDIO_PATH = "1-100210-A-36.wav"

# Step 1: Basic properties
with wave.open(AUDIO_PATH, "rb") as w:
    n_channels = w.getnchannels()
    sr         = w.getframerate()
    sampwidth  = w.getsampwidth()
    n_frames   = w.getnframes()
    raw        = w.readframes(n_frames)

bit_depth = sampwidth * 8
duration  = n_frames / sr
nyquist   = sr / 2

print("Step 1: Basic properties")
print(f"Sampling rate: {sr} Hz")
print(f"Duration: {duration:.3f} s")
print(f"Channels: {n_channels}")
print(f"Bit depth: {bit_depth} bits")
print(f"Nyquist freq: {nyquist:.0f} Hz")
print(f"Nyquist check: fs = {sr} Hz > 2*f_max (f_max <= {nyquist:.0f} Hz), so no aliasing")

# PCM to float conversion
dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[sampwidth]
x = np.frombuffer(raw, dtype=dtype).astype(np.float32)
if sampwidth == 1:
    x = (x - 128) / 128
else:
    x = x / np.iinfo(dtype).max
if n_channels > 1:
    x = x.reshape(-1, n_channels).mean(axis=1)

# Step 2: Time-domain plot
t = np.arange(len(x)) / sr
fig, axes = plt.subplots(2, 1, figsize=(12, 7))

axes[0].plot(t, x, lw=0.3)
axes[0].set_title("Full waveform")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude")

zoom_ms = 80
half = int(sr * zoom_ms / 1000) // 2
i_max = int(np.argmax(np.abs(x)))
a, b = max(0, i_max - half), min(len(x), i_max + half)
axes[1].plot(t[a:b] * 1000, x[a:b], lw=0.8)
axes[1].set_title(f"Zoomed-in segment ({zoom_ms} ms) around the strongest peak at {t[i_max]:.2f} s")
axes[1].set_xlabel("Time (ms)")
axes[1].set_ylabel("Amplitude")

plt.tight_layout()
plt.savefig("step2_waveform.png", dpi=150)
plt.show()

# Step 3: Spectrogram
f, t_spec, Sxx = spectrogram(x, fs=sr, nperseg=1024, noverlap=512)

plt.figure(figsize=(12, 5))
plt.pcolormesh(t_spec, f, 10 * np.log10(Sxx + 1e-12), shading="gouraud", cmap="magma")
plt.ylim(0, min(8000, nyquist))
plt.colorbar(label="Power (dB)")
plt.title("Spectrogram")
plt.xlabel("Time (s)")
plt.ylabel("Frequency (Hz)")
plt.tight_layout()
plt.savefig("step3_spectrogram.png", dpi=150)
plt.show()

# Numbers to back up the written analysis
rms = np.sqrt(np.mean(x ** 2))
zcr = np.mean(np.abs(np.diff(np.sign(x))) > 0)
flat = np.exp(np.mean(np.log(Sxx + 1e-12))) / np.mean(Sxx + 1e-12)
mean_spec = Sxx.mean(axis=1)
peak_f = f[np.argmax(mean_spec[f > 200]) + np.sum(f <= 200)]
print(f"RMS amplitude: {rms:.3f}")
print(f"Zero-crossing rate: {zcr:.3f}")
print(f"Spectral flatness: {flat:.3f}  (1 = white noise, 0 = pure tone)")
print(f"Strongest avg. peak: {peak_f:.0f} Hz")
