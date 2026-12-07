#!/usr/bin/env python3
"""Remove noise from an audio file and keep only speech.

Pipeline:
  1. Decode any audio format with ffmpeg into mono float samples.
  2. Band-pass filter to the speech band (removes rumble, hum and hiss).
  3. Spectral noise reduction (noisereduce) using a noise profile taken
     automatically from the quietest parts of the recording.
  4. Voice activity detection: frames that are not speech are silenced
     (or removed entirely with --cut), with short fades to avoid clicks.
  5. Encode the result with ffmpeg; format is chosen by the output extension.

Usage:
  python speech_cleaner.py --i input.mp3 --o output.mp3
"""

import argparse
import shutil
import subprocess
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

try:
    import noisereduce as nr
except ImportError:  # noise reduction step becomes a no-op
    nr = None

FRAME_SEC = 0.02  # analysis frame length for VAD


# ---------------------------------------------------------------- audio I/O
def require_ffmpeg():
    if shutil.which("ffmpeg") is None:
        sys.exit("Error: ffmpeg was not found in PATH.")


def load_audio(path, sr):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr),
           "-f", "f32le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        sys.exit(f"Error reading '{path}':\n{proc.stderr.decode(errors='replace')}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def save_audio(path, audio, sr, bitrate):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr),
           "-ac", "1", "-i", "-"]
    if path.lower().endswith((".mp3", ".m4a", ".aac", ".ogg", ".opus")):
        cmd += ["-b:a", bitrate]
    cmd.append(path)
    proc = subprocess.run(cmd, input=audio.astype(np.float32).tobytes(),
                          stderr=subprocess.PIPE)
    if proc.returncode != 0:
        sys.exit(f"Error writing '{path}':\n{proc.stderr.decode(errors='replace')}")


# ---------------------------------------------------------------- filtering
def bandpass(audio, sr, low, high):
    high = min(high, sr / 2 * 0.95)
    sos = butter(6, [low, high], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def frame_rms_db(audio, hop):
    n = len(audio) // hop
    frames = audio[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms)


def noise_profile(audio, sr, seconds=10.0):
    """Collect the quietest frames of the recording as a noise sample."""
    hop = int(sr * FRAME_SEC)
    db = frame_rms_db(audio, hop)
    count = max(1, min(len(db), int(seconds / FRAME_SEC)))
    idx = np.sort(np.argsort(db)[:count])
    return np.concatenate([audio[i * hop:(i + 1) * hop] for i in idx])


def reduce_noise(audio, sr, strength):
    if nr is None:
        print("  noisereduce not installed - skipping spectral denoise "
              "(pip install noisereduce)")
        return audio
    noise = noise_profile(audio, sr)
    out = nr.reduce_noise(y=audio, sr=sr, y_noise=noise, stationary=True,
                          prop_decrease=strength, n_fft=2048)
    return out.astype(np.float32)


# ---------------------------------------------------------------- VAD
def speech_mask(audio, sr, threshold_db, min_speech, min_gap, pad):
    """Return boolean per-frame mask of speech activity."""
    hop = int(sr * FRAME_SEC)
    # Energy in the core voice band (300-3400 Hz) is the main cue.
    voice = bandpass(audio, sr, 300, 3400)
    db = frame_rms_db(voice, hop)
    db = uniform_filter1d(db, size=5)  # ~100 ms smoothing

    floor = np.percentile(db, 10)
    peak = np.percentile(db, 99)
    thr = floor + threshold_db
    thr = min(thr, peak - 6)  # stay below loud speech even for clean files
    active = db > thr

    # Hysteresis: extend active regions while energy stays above a lower bar.
    low_thr = thr - 4
    active = _hysteresis(active, db > low_thr)

    active = _fill_gaps(active, int(min_gap / FRAME_SEC))
    active = _drop_short(active, int(min_speech / FRAME_SEC))
    active = _dilate(active, int(pad / FRAME_SEC))
    return active, hop


def _runs(mask):
    """Yield (start, end) of True runs."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return zip(np.where(d == 1)[0], np.where(d == -1)[0])


def _hysteresis(strong, weak):
    out = np.zeros_like(strong)
    for s, e in _runs(weak):
        if strong[s:e].any():
            out[s:e] = True
    return out


def _fill_gaps(mask, max_gap):
    out = mask.copy()
    inv = ~mask
    for s, e in _runs(inv):
        if s > 0 and e < len(mask) and e - s <= max_gap:
            out[s:e] = True
    return out


def _drop_short(mask, min_len):
    out = mask.copy()
    for s, e in _runs(mask):
        if e - s < min_len:
            out[s:e] = False
    return out


def _dilate(mask, n):
    if n <= 0:
        return mask
    k = np.ones(2 * n + 1)
    return np.convolve(mask.astype(float), k, mode="same") > 0


def apply_mask(audio, mask, hop, sr, fade_sec, cut):
    gain = np.repeat(mask.astype(np.float32), hop)
    gain = np.pad(gain, (0, len(audio) - len(gain)), constant_values=gain[-1] if len(gain) else 0)
    fade = max(1, int(sr * fade_sec))
    gain = uniform_filter1d(gain, size=fade)  # smooth ramps, no clicks
    out = audio * gain
    if cut:
        out = out[gain > 1e-3]
    return out


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Filter noise from an audio file and keep only speech.")
    p.add_argument("--i", required=True, metavar="INPUT", help="input audio file")
    p.add_argument("--o", required=True, metavar="OUTPUT", help="output audio file (format from extension)")
    p.add_argument("--sr", type=int, default=48000, help="processing sample rate (default 48000)")
    p.add_argument("--strength", type=float, default=0.9,
                   help="noise reduction strength 0..1 (default 0.9)")
    p.add_argument("--threshold", type=float, default=10.0,
                   help="speech detection threshold in dB above noise floor (default 10)")
    p.add_argument("--min-speech", type=float, default=0.15, help="min speech segment, sec (default 0.15)")
    p.add_argument("--min-gap", type=float, default=0.4, help="pauses shorter than this stay, sec (default 0.4)")
    p.add_argument("--pad", type=float, default=0.15, help="padding kept around speech, sec (default 0.15)")
    p.add_argument("--cut", action="store_true", help="remove non-speech parts instead of silencing them")
    p.add_argument("--no-vad", action="store_true", help="only denoise, do not gate non-speech parts")
    p.add_argument("--bitrate", default="128k", help="bitrate for lossy output formats (default 128k)")
    args = p.parse_args()

    require_ffmpeg()

    print(f"Reading {args.i} ...")
    audio = load_audio(args.i, args.sr)
    if audio.size == 0:
        sys.exit("Error: input contains no audio.")
    print(f"  {len(audio) / args.sr:.1f} s at {args.sr} Hz")

    print("Band-pass filtering (80-8000 Hz) ...")
    audio = bandpass(audio, args.sr, 80, 8000)

    print("Spectral noise reduction ...")
    audio = reduce_noise(audio, args.sr, args.strength)

    if not args.no_vad:
        print("Detecting speech ...")
        mask, hop = speech_mask(audio, args.sr, args.threshold,
                                args.min_speech, args.min_gap, args.pad)
        print(f"  speech: {mask.sum() * FRAME_SEC:.1f} s of {len(mask) * FRAME_SEC:.1f} s")
        audio = apply_mask(audio, mask, hop, args.sr, 0.01, args.cut)

    # Loudness normalization robust to isolated spikes (clicks, bumps):
    # scale by a high percentile instead of the absolute peak, then soft-limit.
    level = np.percentile(np.abs(audio), 99.95) if audio.size else 0
    if level > 0:
        audio = audio * (0.8 / level)
        audio = np.tanh(audio)  # soft limiter, keeps output within [-1, 1]

    print(f"Writing {args.o} ...")
    save_audio(args.o, audio, args.sr, args.bitrate)
    print("Done.")


if __name__ == "__main__":
    main()
