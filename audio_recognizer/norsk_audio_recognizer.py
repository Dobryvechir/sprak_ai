#!/usr/bin/env python3
"""
norsk_audio_recognizer.py — offline Norwegian speech -> text -> Ukrainian translation.

Pipeline (see README.md and DESIGN.md for the full story):

  1. ffprobe  : read duration / streams of the input media.
  2. ffmpeg   : decode to 16 kHz mono 16-bit WAV (optionally with an audio filter).
  3. ffmpeg   : `silencedetect` to find pauses (used to place sentence boundaries).
  4. faster-whisper (CTranslate2) with a Norwegian Whisper model (default: NbAiLab nb-whisper-large,
     converted to CTranslate2) -> segments with word-level timestamps.
  5. Words are regrouped into sentences (punctuation, pauses, max length), boundaries snapped to silences.
  6. Translation nb -> uk with NLLB-200 (CTranslate2) or Argos Translate (nb -> en -> uk), fully offline.
  7. Output JSON in the format read by norsk_flutter_app (lib/services/recording_texts.dart,
     `parseExportedJson`):

     {
       "audio": {"nb": {"url": "...", "audio_key": "...", "start_ms": [...], "end_ms": [...]}},
       "sentences": {"nb": ["...", ...], "uk": ["...", ...]}
     }

Usage examples:

  python norsk_audio_recognizer.py --check
  python norsk_audio_recognizer.py pr20261115.mp3 --url-prefix http://localhost:5000/music/winter2026/
  python norsk_audio_recognizer.py --translate-json pr20261115.json      # (re)translate an edited file

Heavy libraries (faster_whisper, ctranslate2, transformers, argostranslate) are imported lazily, so
`--help` and `--check` work even when some of them are missing.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

__version__ = "0.1.0"

log = logging.getLogger("norsk_audio_recognizer")

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = SCRIPT_DIR / "models"
DEFAULT_WHISPER_MODEL = DEFAULT_MODELS_DIR / "nb-whisper-large-ct2"
DEFAULT_NLLB_MODEL = DEFAULT_MODELS_DIR / "nllb-200-distilled-1.3B-ct2"

# JSON language key (as used by the Flutter app) -> NLLB-200 language code.
NLLB_CODES = {
    "nb": "nob_Latn", "nn": "nno_Latn", "no": "nob_Latn",
    "uk": "ukr_Cyrl", "en": "eng_Latn", "ru": "rus_Cyrl", "pl": "pol_Latn", "de": "deu_Latn",
    "fr": "fra_Latn", "es": "spa_Latn", "it": "ita_Latn", "pt": "por_Latn", "sv": "swe_Latn",
    "da": "dan_Latn", "cs": "ces_Latn", "bg": "bul_Cyrl", "el": "ell_Grek", "he": "heb_Hebr",
    "ro": "ron_Latn", "hu": "hun_Latn", "lt": "lit_Latn", "lv": "lvs_Latn", "et": "est_Latn", "fi": "fin_Latn",
}

# Words ending with "." that do NOT end a Norwegian sentence (compared lower-case, without quotes).
NORWEGIAN_ABBREVIATIONS = {
    "f.eks.", "eks.", "bl.a.", "osv.", "dvs.", "ca.", "nr.", "kl.", "mht.", "pga.", "evt.", "ev.",
    "jf.", "jfr.", "mv.", "m.m.", "o.l.", "ifm.", "iflg.", "inkl.", "ekskl.", "vs.", "st.", "dr.",
    "prof.", "hr.", "fr.", "t.o.m.", "f.o.m.", "o.a.", "a.s.", "kap.", "s.", "vol.", "mill.", "mrd.",
    "jan.", "feb.", "mar.", "apr.", "aug.", "sep.", "sept.", "okt.", "nov.", "des.",
}

# Known Whisper hallucinations on Norwegian audio (subtitle credits learnt from NRK/TV data).
# Matched case-insensitively against whole sentences; matching sentences are dropped.
DEFAULT_HALLUCINATION_PATTERNS = [
    r"^\W*(teksting|tekstet|undertekst(er|ing)?|tekst)\b.{0,60}\b(nrk|av|ved)\b.*$",
    r"^\W*(norsk )?teksting\W*$",
    r"^\W*undertekster? (laget )?av .*$",
    r"^\W*www\.\S+\W*$",
]

SENTENCE_END_CHARS = ".!?…"
CLOSING_CHARS = "\"'»”’)]}"
CLAUSE_END_CHARS = ",;:–—"


# =============================================================================================
# Small utilities
# =============================================================================================

def fmt_ms(ms: float) -> str:
    """12345 -> '0:12.345' (for logs / SRT-like display)."""
    ms = int(round(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms_ = divmod(rem, 1000)
    return f"{h}:{m:02d}:{s:02d}.{ms_:03d}" if h else f"{m}:{s:02d}.{ms_:03d}"


def srt_time(ms: int) -> str:
    h, rem = divmod(int(ms), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms_ = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms_:03d}"


def write_json(path: Path, data: object) -> None:
    """Writes UTF-8 JSON (2-space indent, non-ASCII kept) atomically via a temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path: Path) -> object:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


class Stopwatch:
    def __init__(self, what: str):
        self.what = what

    def __enter__(self):
        self.t0 = time.perf_counter()
        log.info("%s ...", self.what)
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            log.info("%s done in %.1f s", self.what, time.perf_counter() - self.t0)
        return False


# =============================================================================================
# ffmpeg / ffprobe
# =============================================================================================

def find_tool(name: str, override: str | None) -> str:
    """Path of ffmpeg/ffprobe: the override, else from PATH. Raises if missing."""
    if override:
        if Path(override).is_file() or shutil.which(override):
            return override
        raise FileNotFoundError(f"{name} not found at {override!r}")
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(f"{name} not found in PATH; install it or pass --{name} <path>")
    return found


def run_cmd(cmd: Sequence[str], what: str) -> subprocess.CompletedProcess:
    log.debug("run: %s", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"{what} failed (exit {proc.returncode}):\n{proc.stderr.strip()[-3000:]}")
    return proc


@dataclass
class MediaInfo:
    duration_ms: int
    format_name: str
    audio_streams: int
    codec: str
    sample_rate: int
    channels: int
    bit_rate: int | None


def probe_media(ffprobe: str, path: Path) -> MediaInfo:
    proc = run_cmd([ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                    str(path)], "ffprobe")
    data = json.loads(proc.stdout or "{}")
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise RuntimeError(f"No audio stream in {path}")
    a = streams[0]
    fmt = data.get("format", {})
    duration = fmt.get("duration") or a.get("duration") or 0
    br = fmt.get("bit_rate") or a.get("bit_rate")
    return MediaInfo(
        duration_ms=int(round(float(duration) * 1000)),
        format_name=str(fmt.get("format_name", "?")),
        audio_streams=len(streams),
        codec=str(a.get("codec_name", "?")),
        sample_rate=int(a.get("sample_rate") or 0),
        channels=int(a.get("channels") or 0),
        bit_rate=int(br) if br else None,
    )


def convert_to_wav(ffmpeg: str, src: Path, dst: Path, audio_filter: str | None, stream: int) -> None:
    """Decodes any media to 16 kHz mono PCM WAV — the format Whisper works on internally."""
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
           "-map", f"0:a:{stream}", "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"]
    if audio_filter:
        cmd += ["-af", audio_filter]
    cmd.append(str(dst))
    run_cmd(cmd, "ffmpeg conversion")


_SIL_START = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SIL_END = re.compile(r"silence_end:\s*(-?[\d.]+)")


def detect_silences(ffmpeg: str, wav: Path, noise_db: float, min_ms: int, duration_ms: int) -> list[tuple[int, int]]:
    """Pauses in the audio as (start_ms, end_ms), using ffmpeg's silencedetect filter."""
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info", "-i", str(wav),
           "-af", f"silencedetect=noise={noise_db}dB:d={min_ms / 1000:.3f}", "-f", "null", "-"]
    proc = run_cmd(cmd, "ffmpeg silencedetect")
    silences: list[tuple[int, int]] = []
    start: float | None = None
    for line in proc.stderr.splitlines():
        if (m := _SIL_START.search(line)):
            start = max(0.0, float(m.group(1)))
        elif (m := _SIL_END.search(line)) and start is not None:
            silences.append((int(start * 1000), int(float(m.group(1)) * 1000)))
            start = None
    if start is not None:  # silence running until the end of the file
        silences.append((int(start * 1000), duration_ms))
    return silences


# =============================================================================================
# Speech recognition (faster-whisper)
# =============================================================================================

def resolve_device(device: str, compute_type: str) -> tuple[str, str]:
    """'auto' -> cuda if CTranslate2 sees a GPU, else cpu; compute type float16 on GPU, int8 on CPU."""
    if device == "auto":
        try:
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:  # noqa: BLE001 - any import/driver problem -> CPU
            device = "cpu"
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


def load_wav_16k_mono(wav: Path):
    """Reads the 16 kHz mono s16le WAV made by ffmpeg into a float32 numpy array in [-1, 1].

    Passing an array instead of a path keeps faster-whisper from decoding via PyAV, whose API changes
    between versions (e.g. faster-whisper 1.2.1 + PyAV >= 15: "unexpected keyword 'metadata_errors'").
    """
    import wave
    import numpy as np  # installed with faster-whisper / ctranslate2

    with wave.open(str(wav), "rb") as w:
        if w.getnchannels() != 1 or w.getframerate() != 16000 or w.getsampwidth() != 2:
            raise ValueError(f"{wav}: expected 16 kHz mono 16-bit PCM, got {w.getnchannels()} ch, "
                             f"{w.getframerate()} Hz, {8 * w.getsampwidth()} bit")
        pcm = w.readframes(w.getnframes())
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def transcribe(wav: Path, args: argparse.Namespace, duration_ms: int) -> dict:
    """Runs faster-whisper. Returns a JSON-serialisable dict with segments and words (seconds)."""
    from faster_whisper import WhisperModel  # lazy import

    device, compute_type = resolve_device(args.device, args.compute_type)
    model_ref = str(args.whisper_model)
    log.info("Whisper model: %s (device=%s, compute_type=%s)", model_ref, device, compute_type)
    looks_like_path = Path(model_ref).is_absolute() or "\\" in model_ref or model_ref.startswith(".")
    if looks_like_path and not Path(model_ref).is_dir():
        raise FileNotFoundError(f"Whisper model directory not found: {model_ref} (run setup_models.py)")
    # Otherwise it is a name ("large-v3", "NbAiLab/...") resolved by faster-whisper / the Hugging Face
    # cache; without --allow-download it must already be in the cache.

    with Stopwatch("Loading Whisper model"):
        model = WhisperModel(model_ref, device=device, compute_type=compute_type,
                             cpu_threads=args.threads, local_files_only=not args.allow_download)

    vad_params = dict(min_silence_duration_ms=args.vad_min_silence_ms, speech_pad_ms=200)
    segments_iter, info = model.transcribe(
        load_wav_16k_mono(wav),
        language=args.whisper_lang,
        task="transcribe",
        beam_size=args.beam_size,
        best_of=args.beam_size,
        temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        word_timestamps=True,
        vad_filter=not args.no_vad,
        vad_parameters=vad_params if not args.no_vad else None,
        condition_on_previous_text=args.condition_on_previous_text,
        initial_prompt=args.initial_prompt,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
    )
    log.info("Detected language: %s (p=%.2f); audio %s", info.language, info.language_probability,
             fmt_ms(duration_ms))

    segments: list[dict] = []
    t0 = time.perf_counter()
    for seg in segments_iter:  # the generator does the actual work
        words = [dict(start=float(w.start), end=float(w.end), text=w.word, prob=float(w.probability))
                 for w in (seg.words or [])]
        segments.append(dict(start=float(seg.start), end=float(seg.end), text=seg.text.strip(),
                             avg_logprob=float(seg.avg_logprob), no_speech_prob=float(seg.no_speech_prob),
                             compression_ratio=float(seg.compression_ratio), words=words))
        pct = 100.0 * seg.end * 1000 / duration_ms if duration_ms else 0.0
        elapsed = time.perf_counter() - t0
        log.info("[%5.1f%% | %6.0fs] %s  %s", min(pct, 100.0), elapsed, fmt_ms(seg.start * 1000),
                 seg.text.strip()[:100])

    return dict(
        tool=f"norsk_audio_recognizer {__version__}",
        model=model_ref, device=device, compute_type=compute_type,
        language=info.language, language_probability=float(info.language_probability),
        options=dict(beam_size=args.beam_size, vad=not args.no_vad, whisper_lang=args.whisper_lang,
                     condition_on_previous_text=args.condition_on_previous_text,
                     initial_prompt=args.initial_prompt, audio_filter=args.audio_filter),
        duration_ms=duration_ms,
        segments=segments,
    )


# =============================================================================================
# Sentence building
# =============================================================================================

@dataclass
class Word:
    start_ms: float
    end_ms: float
    text: str  # with Whisper's leading space, e.g. " hei"


@dataclass
class Sentence:
    words: list[Word]

    @property
    def text(self) -> str:
        t = "".join(w.text for w in self.words).strip()
        return re.sub(r"\s+", " ", t)

    @property
    def start_ms(self) -> float:
        return self.words[0].start_ms

    @property
    def end_ms(self) -> float:
        return self.words[-1].end_ms

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms


def words_from_transcript(transcript: dict) -> list[Word]:
    """Flattens segments into words; segments without word timings become one pseudo-word each."""
    words: list[Word] = []
    for seg in transcript["segments"]:
        if seg.get("words"):
            for w in seg["words"]:
                if w["text"].strip():
                    words.append(Word(w["start"] * 1000, max(w["end"], w["start"]) * 1000, w["text"]))
        elif seg["text"].strip():
            words.append(Word(seg["start"] * 1000, seg["end"] * 1000, " " + seg["text"].strip()))
    words.sort(key=lambda w: w.start_ms)  # stable; should already be sorted
    return words


def _bare(token: str) -> str:
    """Word without surrounding whitespace and closing quotes/brackets."""
    return token.strip().rstrip(CLOSING_CHARS)


def ends_sentence(token: str) -> bool:
    t = _bare(token)
    if not t or t[-1] not in SENTENCE_END_CHARS:
        return False
    if t[-1] == ".":
        low = t.lower().lstrip("\"'«“‘([{")
        if low in NORWEGIAN_ABBREVIATIONS:
            return False
        if re.fullmatch(r"\d{1,3}\.", low):  # ordinal, e.g. "17. mai"
            return False
        if re.fullmatch(r"(\w\.){2,}", low):  # initials / dotted abbreviations, e.g. "a.s."
            return False
    return True


def ends_clause(token: str) -> bool:
    t = _bare(token)
    return bool(t) and t[-1] in CLAUSE_END_CHARS


def split_into_sentences(words: list[Word], pause_split_ms: int) -> list[Sentence]:
    """First pass: a sentence ends at . ! ? … or at a long pause between words."""
    sentences: list[Sentence] = []
    current: list[Word] = []
    for i, w in enumerate(words):
        if current and w.start_ms - current[-1].end_ms >= pause_split_ms:
            sentences.append(Sentence(current))
            current = []
        current.append(w)
        if ends_sentence(w.text):
            # Do not split "..." in the middle of a thought when the next word starts lower-case
            # and follows immediately (Whisper sometimes writes "..." for hesitation).
            nxt = words[i + 1] if i + 1 < len(words) else None
            hesitation = (_bare(w.text).endswith("...") and nxt is not None
                          and nxt.text.strip()[:1].islower() and nxt.start_ms - w.end_ms < 300)
            if not hesitation:
                sentences.append(Sentence(current))
                current = []
    if current:
        sentences.append(Sentence(current))
    return sentences


def split_long(sentence: Sentence, max_ms: int, min_part_ms: int) -> list[Sentence]:
    """Recursively splits a too-long sentence: at the clause mark (, ; :) nearest the middle,
    otherwise at the biggest pause between words."""
    if sentence.duration_ms <= max_ms or len(sentence.words) < 2:
        return [sentence]
    ws = sentence.words
    mid = (sentence.start_ms + sentence.end_ms) / 2

    def ok(i: int) -> bool:  # split after word i; both parts long enough
        return (ws[i].end_ms - ws[0].start_ms >= min_part_ms and ws[-1].end_ms - ws[i + 1].start_ms >= min_part_ms)

    candidates = [i for i in range(len(ws) - 1) if ends_clause(ws[i].text) and ok(i)]
    if candidates:
        cut = min(candidates, key=lambda i: abs(ws[i].end_ms - mid))
    else:
        inner = [i for i in range(len(ws) - 1) if ok(i)] or list(range(len(ws) - 1))
        # biggest gap, ties broken by closeness to the middle
        cut = max(inner, key=lambda i: (ws[i + 1].start_ms - ws[i].end_ms, -abs(ws[i].end_ms - mid)))
    left, right = Sentence(ws[: cut + 1]), Sentence(ws[cut + 1:])
    return split_long(left, max_ms, min_part_ms) + split_long(right, max_ms, min_part_ms)


def merge_short(sentences: list[Sentence], min_ms: int, max_ms: int, max_gap_ms: int) -> list[Sentence]:
    """Merges fragments shorter than min_ms that do not end a sentence into a neighbour
    (only when the pause is short and the result is not too long)."""
    out: list[Sentence] = []
    for s in sentences:
        if out:
            prev = out[-1]
            gap = s.start_ms - prev.end_ms
            prev_unfinished = not ends_sentence(prev.words[-1].text)
            some_short = prev.duration_ms < min_ms or s.duration_ms < min_ms
            if prev_unfinished and some_short and gap < max_gap_ms and s.end_ms - prev.start_ms <= max_ms:
                out[-1] = Sentence(prev.words + s.words)
                continue
        out.append(s)
    return out


def drop_hallucinations(sentences: list[Sentence], patterns: list[str]) -> list[Sentence]:
    regexes = [re.compile(p, re.IGNORECASE) for p in patterns]
    out: list[Sentence] = []
    for s in sentences:
        text = s.text
        if not re.search(r"\w", text):
            log.info("Dropped empty/punctuation-only sentence at %s: %r", fmt_ms(s.start_ms), text)
            continue
        if any(r.search(text) for r in regexes):
            log.warning("Dropped probable hallucination at %s: %r", fmt_ms(s.start_ms), text)
            continue
        # Whisper repetition loops: same text 3+ times in a row -> keep only the first two.
        if len(out) >= 2 and out[-1].text.lower() == text.lower() == out[-2].text.lower():
            log.warning("Dropped repeated sentence at %s: %r", fmt_ms(s.start_ms), text)
            continue
        out.append(s)
    return out


def build_sentences(transcript: dict, args: argparse.Namespace) -> list[Sentence]:
    words = words_from_transcript(transcript)
    if not words:
        return []
    sentences = split_into_sentences(words, args.pause_split_ms)
    long_split: list[Sentence] = []
    for s in sentences:
        long_split.extend(split_long(s, args.max_sentence_ms, args.min_sentence_ms))
    merged = merge_short(long_split, args.min_sentence_ms, args.max_sentence_ms, args.pause_split_ms)
    patterns = [] if args.keep_hallucinations else DEFAULT_HALLUCINATION_PATTERNS
    return drop_hallucinations(merged, patterns)


# =============================================================================================
# Timing: snap sentence boundaries to detected silences
# =============================================================================================

def _best_silence(silences: list[tuple[int, int]], lo: float, hi: float) -> tuple[int, int] | None:
    """Silence with the largest overlap with [lo, hi] (None if none overlaps)."""
    best, best_overlap = None, 0.0
    for s, e in silences:
        if e < lo:
            continue
        if s > hi:
            break
        overlap = min(e, hi) - max(s, lo)
        if overlap > best_overlap:
            best, best_overlap = (s, e), overlap
    return best


def compute_timings(sentences: list[Sentence], silences: list[tuple[int, int]], duration_ms: int,
                    args: argparse.Namespace) -> tuple[list[int], list[int]]:
    """start_ms / end_ms per sentence.

    Between sentence i and i+1 we look for a detected silence overlapping the gap between the last word
    of i and the first word of i+1 (widened by --snap-tolerance-ms, since word timestamps are approximate).
    The sentence ends `tail_pad` after the silence starts and the next one starts `lead_pad` before
    the silence ends. If the resulting pause between them is <= --max-gap-fill-ms, both are set to the
    same boundary (contiguous, like the hand-made files: end_ms[i] == start_ms[i+1]).
    """
    n = len(sentences)
    starts = [0] * n
    ends = [0] * n
    lead, tail, tol = args.lead_pad_ms, args.tail_pad_ms, args.snap_tolerance_ms
    if n == 0:
        return starts, ends
    total = duration_ms or int(sentences[-1].end_ms + tail)

    starts[0] = int(max(0, sentences[0].start_ms - lead))
    for i in range(n - 1):
        e_i, s_next = sentences[i].end_ms, sentences[i + 1].start_ms
        sil = None if args.no_silence_snap else _best_silence(silences, min(e_i, s_next) - tol, max(e_i, s_next) + tol)
        if sil is not None:
            cut_end, cut_start = sil[0] + tail, sil[1] - lead
            # never cut into recognised speech by more than the tolerance
            cut_end = max(cut_end, e_i - tol)
            cut_start = min(cut_start, s_next + tol)
        else:
            cut_end, cut_start = e_i + tail, s_next - lead
        if cut_start <= cut_end or cut_start - cut_end <= args.max_gap_fill_ms:
            boundary = (cut_end + cut_start) / 2 if cut_start <= cut_end else cut_start
            cut_end = cut_start = boundary
        ends[i] = int(round(cut_end))
        starts[i + 1] = int(round(cut_start))
    ends[-1] = int(min(total, sentences[-1].end_ms + tail))

    # Enforce the app's rules: starts non-decreasing, every end > its start, within the audio.
    for i in range(n):
        if i > 0 and starts[i] < starts[i - 1]:
            starts[i] = starts[i - 1]
        starts[i] = max(0, min(starts[i], total - 1))
        if ends[i] <= starts[i]:
            ends[i] = min(total, starts[i] + max(1, int(sentences[i].duration_ms)))
            if ends[i] <= starts[i]:
                ends[i] = starts[i] + 1
    return starts, ends


# =============================================================================================
# Translation
# =============================================================================================

class Translator:
    name = "base"

    def translate(self, texts: list[str]) -> list[str]:  # pragma: no cover - interface
        raise NotImplementedError


class NllbTranslator(Translator):
    """NLLB-200 converted to CTranslate2 (see setup_models.py). Direct nob_Latn -> ukr_Cyrl."""
    name = "nllb"

    def __init__(self, model_dir: Path, src_key: str, tgt_key: str, device: str, compute_type: str,
                 beam_size: int, batch_size: int, threads: int):
        import ctranslate2  # lazy
        from transformers import AutoTokenizer  # lazy (only the tokenizer; torch is not needed)

        if not (model_dir / "model.bin").is_file():
            raise FileNotFoundError(f"NLLB CTranslate2 model not found in {model_dir} (run setup_models.py)")
        self.src = NLLB_CODES.get(src_key, src_key)
        self.tgt = NLLB_CODES.get(tgt_key, tgt_key)
        device, compute_type = resolve_device(device, compute_type)
        log.info("NLLB model: %s (%s -> %s, device=%s, compute_type=%s)", model_dir, self.src, self.tgt,
                 device, compute_type)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), src_lang=self.src, local_files_only=True)
        self.translator = ctranslate2.Translator(str(model_dir), device=device, compute_type=compute_type,
                                                 inter_threads=1, intra_threads=threads)
        self.beam_size = beam_size
        self.batch_size = batch_size

    def translate(self, texts: list[str]) -> list[str]:
        idx = [i for i, t in enumerate(texts) if t.strip()]
        out = [""] * len(texts)
        for b in range(0, len(idx), self.batch_size):
            chunk = idx[b: b + self.batch_size]
            source = [self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(texts[i])) for i in chunk]
            results = self.translator.translate_batch(
                source, target_prefix=[[self.tgt]] * len(source), beam_size=self.beam_size,
                max_batch_size=self.batch_size, max_decoding_length=400, repetition_penalty=1.1,
                no_repeat_ngram_size=0)
            for i, r in zip(chunk, results):
                tokens = r.hypotheses[0]
                if tokens and tokens[0] == self.tgt:
                    tokens = tokens[1:]
                out[i] = self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(tokens),
                                               skip_special_tokens=True).strip()
            log.info("Translated %d / %d", min(b + self.batch_size, len(idx)), len(idx))
        return out


class ArgosTranslator(Translator):
    """Argos Translate (OpenNMT models). Uses a direct package if installed, else pivots through English."""
    name = "argos"

    def __init__(self, src_key: str, tgt_key: str):
        import argostranslate.translate as at  # lazy

        langs = {lang.code: lang for lang in at.get_installed_languages()}

        def find(code: str):
            for c in ([code] + (["nb", "no"] if code in ("nb", "no") else [])):
                if c in langs:
                    return langs[c]
            raise RuntimeError(f"Argos language {code!r} not installed (installed: {sorted(langs)}); "
                               "run setup_models.py --argos")

        src, tgt = find(src_key), find(tgt_key)
        direct = src.get_translation(tgt)
        if direct is not None:
            self.steps = [direct]
            log.info("Argos: direct %s -> %s", src.code, tgt.code)
        else:
            en = find("en")
            a, b = src.get_translation(en), en.get_translation(tgt)
            if a is None or b is None:
                raise RuntimeError(f"Argos packages {src.code}->en and en->{tgt.code} are required")
            self.steps = [a, b]
            log.info("Argos: pivot %s -> en -> %s", src.code, tgt.code)

    def translate(self, texts: list[str]) -> list[str]:
        out = []
        for k, t in enumerate(texts, 1):
            for step in self.steps:
                t = step.translate(t) if t.strip() else ""
            out.append(t.strip())
            if k % 25 == 0 or k == len(texts):
                log.info("Translated %d / %d", k, len(texts))
        return out


def make_translator(args: argparse.Namespace, tgt_key: str) -> Translator | None:
    if args.translator == "none":
        return None
    if args.translator == "argos":
        return ArgosTranslator(args.source_lang, tgt_key)
    return NllbTranslator(Path(args.nllb_model), args.source_lang, tgt_key, args.device, args.compute_type,
                          args.translation_beam_size, args.translation_batch_size, args.threads)


def translate_all(texts: list[str], args: argparse.Namespace) -> dict[str, list[str]]:
    """{target_key: translations} for every --target-langs entry."""
    result: dict[str, list[str]] = {}
    for tgt in args.target_langs:
        if tgt == args.source_lang:
            continue
        translator = make_translator(args, tgt)
        if translator is None:
            break
        with Stopwatch(f"Translating {len(texts)} sentences {args.source_lang} -> {tgt} ({translator.name})"):
            result[tgt] = translator.translate(texts)
    return result


# =============================================================================================
# Output
# =============================================================================================

def build_output(args: argparse.Namespace, audio_key: str, url: str, starts: list[int], ends: list[int],
                 source_texts: list[str], translations: dict[str, list[str]]) -> dict:
    """The JSON structure read by norsk_flutter_app (parseExportedJson in recording_texts.dart)."""
    sentences = {args.source_lang: source_texts}
    sentences.update(translations)
    return {
        "audio": {args.source_lang: {"url": url, "audio_key": audio_key, "start_ms": starts, "end_ms": ends}},
        "sentences": sentences,
    }


def validate_output(data: dict, source_lang: str) -> list[str]:
    """Checks the rules the Flutter app enforces; returns a list of problems (empty = OK)."""
    problems = []
    entry = data["audio"][source_lang]
    starts, ends = entry["start_ms"], entry["end_ms"]
    texts = data["sentences"][source_lang]
    if len(starts) != len(ends) or len(starts) != len(texts):
        problems.append(f"length mismatch: start_ms={len(starts)} end_ms={len(ends)} texts={len(texts)}")
    for i in range(len(starts)):
        if i > 0 and starts[i] < starts[i - 1]:
            problems.append(f"sentence {i + 1}: start {starts[i]} before previous start {starts[i - 1]}")
        if i < len(ends) and ends[i] <= starts[i]:
            problems.append(f"sentence {i + 1}: end {ends[i]} <= start {starts[i]}")
    for lang, lst in data["sentences"].items():
        if len(lst) != len(texts):
            problems.append(f"sentences.{lang} has {len(lst)} items, expected {len(texts)}")
    if not any(t.strip() for t in texts):
        problems.append("no text in source language")
    return problems


def write_srt(path: Path, starts: list[int], ends: list[int], texts: list[str],
              second: list[str] | None = None) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, (s, e, t) in enumerate(zip(starts, ends, texts), 1):
            f.write(f"{i}\n{srt_time(s)} --> {srt_time(e)}\n{t}\n")
            if second and i - 1 < len(second) and second[i - 1]:
                f.write(f"{second[i - 1]}\n")
            f.write("\n")


# =============================================================================================
# Modes
# =============================================================================================

def run_recognize(args: argparse.Namespace) -> int:
    src = Path(args.input).resolve()
    if not src.is_file():
        log.error("Input file not found: %s", src)
        return 2
    out_path = Path(args.output).resolve() if args.output else src.with_suffix(".json")
    if out_path.exists() and not args.overwrite:
        log.error("Output %s already exists; use --overwrite or -o <other file>", out_path)
        return 2
    work_dir = Path(args.work_dir).resolve() if args.work_dir else out_path.parent / ".audio_recognizer_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    stem = out_path.stem
    transcript_path = work_dir / f"{stem}.transcript.json"
    silences_path = work_dir / f"{stem}.silences.json"

    ffmpeg = find_tool("ffmpeg", args.ffmpeg)
    ffprobe = find_tool("ffprobe", args.ffprobe)

    info = probe_media(ffprobe, src)
    log.info("Input: %s | %s, %s, %d Hz, %d ch, %s kbit/s, duration %s", src.name, info.format_name, info.codec,
             info.sample_rate, info.channels, (info.bit_rate or 0) // 1000, fmt_ms(info.duration_ms))

    need_transcript = args.retranscribe or not transcript_path.is_file()
    if not need_transcript:
        cached_model = read_json(transcript_path).get("model")
        if cached_model != str(args.whisper_model):
            log.warning("Cached transcript was made with model %s, not %s; add --retranscribe to redo it",
                        cached_model, args.whisper_model)
    need_silences = not args.no_silence_snap and (args.retranscribe or not silences_path.is_file())
    if not need_silences and not args.no_silence_snap:
        cached = read_json(silences_path)
        if cached.get("noise_db") != args.silence_db or cached.get("min_ms") != args.silence_min_ms:
            need_silences = True  # silencedetect parameters changed

    tmp_dir = None
    wav = work_dir / f"{stem}.16k.wav" if args.keep_wav else None
    try:
        if need_transcript or need_silences:
            if wav is None:
                tmp_dir = tempfile.mkdtemp(prefix="nar_")
                wav = Path(tmp_dir) / "audio.16k.wav"
            if not (args.keep_wav and wav.is_file() and not args.retranscribe):
                with Stopwatch("Converting audio with ffmpeg (16 kHz mono WAV)"):
                    convert_to_wav(ffmpeg, src, wav, args.audio_filter, args.stream)

        if need_silences:
            with Stopwatch("Detecting silences with ffmpeg"):
                silences = detect_silences(ffmpeg, wav, args.silence_db, args.silence_min_ms, info.duration_ms)
            write_json(silences_path, {"noise_db": args.silence_db, "min_ms": args.silence_min_ms,
                                       "silences": silences})
            log.info("Found %d silences >= %d ms", len(silences), args.silence_min_ms)
        elif args.no_silence_snap:
            silences = []
        else:
            silences = [tuple(x) for x in read_json(silences_path)["silences"]]
            log.info("Reusing silences from %s", silences_path)

        if need_transcript:
            with Stopwatch("Speech recognition (faster-whisper)"):
                transcript = transcribe(wav, args, info.duration_ms)
            write_json(transcript_path, transcript)
            log.info("Raw transcript saved: %s", transcript_path)
        else:
            transcript = read_json(transcript_path)
            log.info("Reusing transcript %s (use --retranscribe to redo speech recognition)", transcript_path)
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    sentences = build_sentences(transcript, args)
    if not sentences:
        log.error("No speech recognised.")
        return 1
    starts, ends = compute_timings(sentences, silences, info.duration_ms, args)
    texts = [s.text for s in sentences]
    log.info("Built %d sentences (avg %.1f s)", len(texts),
             sum(e - s for s, e in zip(starts, ends)) / len(texts) / 1000)

    translations = translate_all(texts, args)

    audio_key = args.audio_key or src.stem
    url = args.url if args.url else (args.url_prefix + src.name if args.url_prefix else "")
    data = build_output(args, audio_key, url, starts, ends, texts, translations)
    problems = validate_output(data, args.source_lang)
    for p in problems:
        log.warning("Validation: %s", p)
    write_json(out_path, data)
    log.info("Written %s (%d sentences, languages: %s)", out_path, len(texts), ", ".join(data["sentences"]))

    if args.srt:
        srt = out_path.with_suffix(".srt")
        first_tr = next(iter(translations.values()), None)
        write_srt(srt, starts, ends, texts, first_tr)
        log.info("Written %s", srt)
    return 0 if not problems else 1


def run_translate_json(args: argparse.Namespace) -> int:
    """Adds / replaces translations in an existing app JSON (e.g. after hand-editing the Norwegian text)."""
    path = Path(args.translate_json).resolve()
    data = read_json(path)
    if not (isinstance(data, dict) and isinstance(data.get("sentences"), dict)):
        log.error("%s is not an app JSON file (no 'sentences' object)", path)
        return 2
    texts = data["sentences"].get(args.source_lang)
    if not isinstance(texts, list):
        log.error("%s has no sentences.%s list", path, args.source_lang)
        return 2
    texts = ["" if t is None else str(t) for t in texts]
    if args.only_missing:
        # translate only the entries that are empty/missing in the existing target lists
        for tgt in args.target_langs:
            old = list(data["sentences"].get(tgt) or [])
            old += [""] * (len(texts) - len(old))
            todo = [i for i, t in enumerate(old[: len(texts)]) if not str(t).strip()]
            if not todo:
                continue
            sub = argparse.Namespace(**{**vars(args), "target_langs": [tgt]})
            new = translate_all([texts[i] for i in todo], sub).get(tgt, [])
            for i, t in zip(todo, new):
                old[i] = t
            data["sentences"][tgt] = old[: len(texts)]
    else:
        data["sentences"].update(translate_all(texts, args))
    out_path = Path(args.output).resolve() if args.output else path
    if out_path.exists() and out_path != path and not args.overwrite:
        log.error("Output %s already exists; use --overwrite", out_path)
        return 2
    if out_path == path and not args.no_backup:
        backup = path.with_suffix(path.suffix + ".bak")
        shutil.copy2(path, backup)
        log.info("Backup: %s", backup)
    write_json(out_path, data)
    log.info("Written %s", out_path)
    return 0


def run_check(args: argparse.Namespace) -> int:
    """Reports whether tools, packages and models are present (no audio processing)."""
    ok = True

    def report(good: bool, what: str, detail: str = "") -> None:
        nonlocal ok
        ok = ok and good
        print(f"  [{'OK' if good else 'MISSING'}] {what}{(' - ' + detail) if detail else ''}")

    print(f"norsk_audio_recognizer {__version__}, Python {sys.version.split()[0]}")
    print("Tools:")
    for tool, override in (("ffmpeg", args.ffmpeg), ("ffprobe", args.ffprobe)):
        try:
            p = find_tool(tool, override)
            first = run_cmd([p, "-version"], tool).stdout.splitlines()[0]
            report(True, tool, first)
        except Exception as e:  # noqa: BLE001
            report(False, tool, str(e))
    print("Python packages:")
    needed = [("faster_whisper", True), ("ctranslate2", True), ("transformers", args.translator == "nllb"),
              ("sentencepiece", args.translator == "nllb"), ("argostranslate", args.translator == "argos")]
    for mod, required in needed:
        try:
            m = __import__(mod)
            report(True, mod, getattr(m, "__version__", ""))
        except Exception as e:  # noqa: BLE001
            if required:
                report(False, mod, f"{type(e).__name__}: {e}")
            else:
                print(f"  [--] {mod} (optional for this configuration) not installed")
    try:
        device, ct = resolve_device(args.device, args.compute_type)
        print(f"Device: {device}, compute type: {ct}")
    except Exception as e:  # noqa: BLE001
        print(f"Device: unknown ({e})")
    print("Models:")
    wm = Path(args.whisper_model)
    if wm.exists():
        # preprocessor_config.json matters: large-v3-based models (nb-whisper) use 128 mel bins, and
        # without this file faster-whisper would assume 80.
        missing = [f for f in ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")
                   if not (wm / f).is_file()]
        report(not missing, f"Whisper {wm}", f"missing {missing}" if missing else "complete")
    else:
        report(args.allow_download, f"Whisper {wm}",
               "not a local directory" + ("; will be downloaded (--allow-download)" if args.allow_download else ""))
    if args.translator == "nllb":
        nm = Path(args.nllb_model)
        missing = [f for f in ("model.bin", "config.json", "tokenizer_config.json") if not (nm / f).is_file()]
        has_sp = (nm / "sentencepiece.bpe.model").is_file() or (nm / "tokenizer.json").is_file()
        report(not missing and has_sp, f"NLLB {nm}", f"missing {missing}" if missing or not has_sp else "complete")
    elif args.translator == "argos":
        try:
            import argostranslate.translate as at
            codes = sorted(lang.code for lang in at.get_installed_languages())
            report({"en", "uk"} <= set(codes) and bool({"nb", "no"} & set(codes)), "Argos languages", ", ".join(codes))
        except Exception as e:  # noqa: BLE001
            report(False, "Argos languages", str(e))
    print("Result:", "everything needed is present" if ok else "something is missing (see README.md)")
    return 0 if ok else 1


# =============================================================================================
# CLI
# =============================================================================================

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="norsk_audio_recognizer",
        description="Offline Norwegian speech recognition (faster-whisper) + translation to Ukrainian "
                    "(NLLB-200 / Argos), producing the sentence JSON used by norsk_flutter_app.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", nargs="?", help="audio/video file (anything ffmpeg can read)")
    mode = p.add_argument_group("modes")
    mode.add_argument("--check", action="store_true", help="check tools, packages and models, then exit")
    mode.add_argument("--translate-json", metavar="FILE",
                      help="do not recognise audio: (re)translate sentences.<source> of an existing app JSON")
    mode.add_argument("--only-missing", action="store_true",
                      help="with --translate-json: translate only empty/missing target sentences")
    mode.add_argument("--no-backup", action="store_true", help="with --translate-json: no .bak copy")

    o = p.add_argument_group("output")
    o.add_argument("-o", "--output", help="output JSON (default: <input name>.json next to the input)")
    o.add_argument("--overwrite", action="store_true", help="allow replacing an existing output file")
    o.add_argument("--url", default=None, help="exact value for audio.<lang>.url")
    o.add_argument("--url-prefix", default="http://localhost:5000/music/",
                   help="audio.<lang>.url = prefix + input file name (ignored when --url is given)")
    o.add_argument("--audio-key", default=None, help="audio.<lang>.audio_key (default: input file stem)")
    o.add_argument("--source-lang", default="nb", help="JSON language key of the spoken language")
    o.add_argument("--target-langs", default="uk", type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
                   help="comma-separated JSON language keys to translate into, e.g. 'uk' or 'uk,en'")
    o.add_argument("--srt", action="store_true", help="also write <output>.srt (source + first translation)")

    a = p.add_argument_group("audio (ffmpeg)")
    a.add_argument("--ffmpeg", default=None, help="path to ffmpeg (default: from PATH)")
    a.add_argument("--ffprobe", default=None, help="path to ffprobe (default: from PATH)")
    a.add_argument("--stream", type=int, default=0, help="index of the audio stream to use")
    a.add_argument("--audio-filter", default=None,
                   help="ffmpeg -af filter applied before recognition, e.g. 'highpass=f=80,loudnorm' or "
                        "'afftdn' (noise reduction)")
    a.add_argument("--work-dir", default=None,
                   help="folder for cached transcript/silences (default: .audio_recognizer_work next to output)")
    a.add_argument("--keep-wav", action="store_true", help="keep the converted 16 kHz WAV in the work dir")
    a.add_argument("--retranscribe", action="store_true",
                   help="ignore the cached transcript/silences and run recognition again")

    r = p.add_argument_group("speech recognition (faster-whisper)")
    r.add_argument("--whisper-model", default=str(DEFAULT_WHISPER_MODEL),
                   help="CTranslate2 Whisper model directory (or a faster-whisper name like 'large-v3' "
                        "together with --allow-download)")
    r.add_argument("--whisper-lang", default="no", help="Whisper language code ('no' = Norwegian; 'nn' Nynorsk)")
    r.add_argument("--beam-size", type=int, default=5)
    r.add_argument("--no-vad", action="store_true", help="disable Silero VAD (voice activity detection)")
    r.add_argument("--vad-min-silence-ms", type=int, default=700)
    r.add_argument("--condition-on-previous-text", action="store_true",
                   help="feed previous text as context (better consistency, but higher risk of loops)")
    r.add_argument("--initial-prompt", default=None,
                   help="text that primes Whisper: names, spelling, style (e.g. 'Lovsang, menighet, Jesus.')")
    r.add_argument("--keep-hallucinations", action="store_true",
                   help="do not drop known hallucinated subtitle credits like 'Teksting av NRK'")

    s = p.add_argument_group("sentences and timing")
    s.add_argument("--max-sentence-ms", type=int, default=12000, help="split sentences longer than this")
    s.add_argument("--min-sentence-ms", type=int, default=1200,
                   help="merge unfinished fragments shorter than this into a neighbour")
    s.add_argument("--pause-split-ms", type=int, default=1500, help="a pause this long always ends a sentence")
    s.add_argument("--lead-pad-ms", type=int, default=150, help="start a sentence this much before its speech")
    s.add_argument("--tail-pad-ms", type=int, default=250, help="end a sentence this much after its speech")
    s.add_argument("--max-gap-fill-ms", type=int, default=1500,
                   help="pauses up to this long are given to the sentences (end == next start)")
    s.add_argument("--snap-tolerance-ms", type=int, default=300,
                   help="how far a silence may be from Whisper's word edges to be used as boundary")
    s.add_argument("--silence-db", type=float, default=-35.0, help="silencedetect noise threshold (dB)")
    s.add_argument("--silence-min-ms", type=int, default=250, help="silencedetect minimum pause length")
    s.add_argument("--no-silence-snap", action="store_true", help="use only Whisper word timestamps")

    t = p.add_argument_group("translation")
    t.add_argument("--translator", choices=["nllb", "argos", "none"], default="nllb")
    t.add_argument("--nllb-model", default=str(DEFAULT_NLLB_MODEL), help="CTranslate2 NLLB-200 model directory")
    t.add_argument("--translation-beam-size", type=int, default=4)
    t.add_argument("--translation-batch-size", type=int, default=16)

    g = p.add_argument_group("general")
    g.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    g.add_argument("--compute-type", default="auto",
                   help="CTranslate2 compute type: auto, int8, int8_float16, float16, float32")
    g.add_argument("--threads", type=int, default=0, help="CPU threads (0 = library default)")
    g.add_argument("--allow-download", action="store_true",
                   help="allow Hugging Face downloads (default: strictly offline)")
    g.add_argument("-v", "--verbose", action="store_true")
    g.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = p.parse_args(argv)
    if not args.check and not args.translate_json and not args.input:
        p.error("an input file is required (or --check / --translate-json)")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows console: print Norwegian/Ukrainian correctly
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    if not args.verbose:
        for noisy in ("faster_whisper", "httpx", "huggingface_hub", "transformers", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    if not args.allow_download:
        # Must be set before huggingface_hub / transformers are imported (they are imported lazily).
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # avoids an OpenMP clash on Windows

    try:
        if args.check:
            return run_check(args)
        if args.translate_json:
            return run_translate_json(args)
        return run_recognize(args)
    except KeyboardInterrupt:
        log.error("Interrupted")
        return 130
    except (FileNotFoundError, RuntimeError, ImportError) as e:
        log.error("%s", e)
        if isinstance(e, ImportError):
            log.error("A Python package is missing; see README.md (pip install -r requirements.txt)")
        if args.verbose:
            raise
        return 1


if __name__ == "__main__":
    sys.exit(main())
