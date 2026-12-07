"""Record every distinct word of a sentences JSON file into per-language MP3 files (offline).

Input JSON (see example.json) - the "sentences" and (optional)
"word_translations" keys are used:
    {"sentences": {"nb": ["Sentence one.", ...], "uk": [...], ...},
     "word_translations": {"nb_uk": {"<nb word>": "<uk word>, <uk word>", ...}, ...},
     ...}
In "word_translations" a section "<a>_<b>" (e.g. "nb_uk") maps words of
language <a> (the keys) to comma-separated words of language <b> (the values).
Text in parentheses inside a value, e.g. "(particle)", is treated as a comment.

For every supported language present in "sentences" or "word_translations":
  * all words of all sentences and translations are collected together,
    lower-cased, de-duplicated and sorted alphabetically (using the alphabet
    of that language),
  * every word is spoken (Piper TTS, offline) into <fileName>_<lang>.mp3,
    separated by a pause (default 0.5 s, minimum 0.3 s),
  * <fileName>_<lang>.json is written:
        {"words": {"<lang>": {"<word>": [startMs, endMs], ...}}}
Finally the original JSON and all created JSON files are deep-merged into
<fileName>_whole.json.

Usage:
    python speak_word.py example.json
    python speak_word.py example.json --pause 0.6 --out-dir out --langs nb uk

Run download_models.py once beforehand (needs internet); after that this
script works fully offline.
"""

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import lameenc
import numpy as np

from voices import LANGUAGE_VOICES, SUPPORTED_LANGUAGES, voice_config_path, voice_model_path

MIN_PAUSE_SEC = 0.3
# LAME prepends this many samples of encoder delay to the MP3 stream (576 + 529).
# Timestamps are shifted by it so they match what a player/decoder outputs.
MP3_ENCODER_DELAY_SAMPLES = 1105

# --------------------------------------------------------------------------- words

# A word is a run of letters (+ combining marks such as Hebrew niqqud),
# optionally joined by an apostrophe or hyphen: "don't", "м'який", "e-post".
_LETTER = r"[^\W\d_]"
_LETTER_OR_MARK = r"(?:[^\W\d_]|[̀-֑ͯ-ׇ])"
_WORD_RE = re.compile(rf"{_LETTER}{_LETTER_OR_MARK}*(?:['\-]{_LETTER}{_LETTER_OR_MARK}*)*")
_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "‘": "'", "`": "'", "´": "'", "‐": "-", "‑": "-"})


def extract_words(sentences):
    """All distinct lower-case words of the given sentences."""
    words = set()
    for sentence in sentences:
        if not isinstance(sentence, str):
            continue
        text = unicodedata.normalize("NFC", sentence).translate(_APOSTROPHES)
        for match in _WORD_RE.finditer(text):
            words.add(match.group(0).lower())
    return words


_PARENTHESES_RE = re.compile(r"\([^()]*\)")


def as_text_list(value):
    """A string or a (nested) list of strings -> flat list of strings."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for item in value for text in as_text_list(item)]
    return []


def collect_texts(data):
    """{lang: [text, ...]} from "sentences" and "word_translations" of the input JSON."""
    texts = {}
    sentences = data.get("sentences")
    if isinstance(sentences, dict):
        for lang, values in sentences.items():
            texts.setdefault(lang, []).extend(as_text_list(values))

    translations = data.get("word_translations")
    if isinstance(translations, dict):
        for pair, mapping in translations.items():
            langs = pair.split("_")
            if len(langs) != 2 or not all(langs) or not isinstance(mapping, dict):
                print(f"Skipping word_translations section '{pair}' (expected '<lang>_<lang>' object)")
                continue
            src, dst = langs
            src_texts = texts.setdefault(src, [])
            dst_texts = texts.setdefault(dst, [])
            for word, translation in mapping.items():
                src_texts.append(word)
                for text in as_text_list(translation):
                    dst_texts.append(_PARENTHESES_RE.sub(" ", text))
    return texts


# Alphabet order per language (letters not listed are sorted by their base letter,
# e.g. French "é" with "e"; Hebrew final forms sit next to their regular form).
_LATIN = "abcdefghijklmnopqrstuvwxyz"
ALPHABETS = {
    "nb": _LATIN + "æøå",
    "nn": _LATIN + "æøå",
    "da": _LATIN + "æøå",
    "sv": _LATIN + "åäö",
    "en": _LATIN,
    "fr": _LATIN,
    "it": _LATIN,
    "pt": _LATIN,
    "es": "abcdefghijklmnñopqrstuvwxyz",
    "de": "abcdefghijklmnopqrsßtuvwxyz",
    "pl": "aąbcćdeęfghijklłmnńoópqrsśtuvwxyzźż",
    "cs": "abcčdefghijklmnopqrřsštuvwxyzž",
    "ru": "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "uk": "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя",
    "bg": "абвгдежзийклмнопрстуфхцчшщъьюя",
    "el": "αβγδεζηθικλμνξοπρσςτυφχψω",
    "he": "אבגדהוזחטיכךלמםנןסעפףצץקרשת",
    "ro": "aăâbcdefghiîjklmnopqrsștțuvwxyz",
    "hu": "abcdefghijklmnoöőpqrstuüűvwxyz",
    "lt": "aąbcčdeęėfghiįyjklmnoprsštuųūvzž",
    "lv": "aābcčdeēfgģhiījkķlļmnņoprsštuūvzž",
    "et": "abcdefghijklmnopqrsšzžtuvwõäöüxy",
    "fi": _LATIN + "åäö",
}
# letters that share a rank (primary level) with another letter
_SAME_RANK = {"ς": "σ", "ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}


def make_sort_key(lang):
    alphabet = ALPHABETS.get(lang, _LATIN)
    rank = {ch: i for i, ch in enumerate(alphabet)}
    for ch, same in _SAME_RANK.items():
        if ch in rank and same in rank:
            rank[ch] = rank[same]

    def char_rank(ch):
        if ch in rank:
            return rank[ch]
        base = unicodedata.normalize("NFD", ch)[0]
        if base in rank:
            return rank[base]
        if unicodedata.category(ch).startswith("M") or ch in "'-":
            return None  # ignorable (diacritic marks, apostrophe, hyphen)
        return 1000 + ord(ch)

    def key(word):
        primary = tuple(r for r in map(char_rank, word) if r is not None)
        return primary, word

    return key


# --------------------------------------------------------------------------- audio

def trim_silence(audio, sample_rate, threshold=0.01, margin_ms=30):
    """Cut leading/trailing silence (keeps a small margin around the speech)."""
    if audio.size == 0:
        return audio
    peak = np.abs(audio).max()
    if peak == 0:
        return audio[:0]
    loud = np.flatnonzero(np.abs(audio) > peak * threshold)
    margin = int(sample_rate * margin_ms / 1000)
    start = max(loud[0] - margin, 0)
    end = min(loud[-1] + 1 + margin, audio.size)
    return audio[start:end]


def synthesize_word(voice, word):
    chunks = [c.audio_int16_array.reshape(-1) for c in voice.synthesize(word)]
    if not chunks:
        return np.zeros(0, dtype=np.int16)
    return np.concatenate(chunks).astype(np.int16)


def encode_mp3(audio, sample_rate, bitrate):
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(1)
    encoder.set_quality(2)  # 2 = high quality, 7 = fastest
    return bytes(encoder.encode(audio.tobytes()) + encoder.flush())


def resample(audio, src_rate, dst_rate):
    if src_rate == dst_rate or audio.size == 0:
        return audio
    n = int(round(audio.size * dst_rate / src_rate))
    x = np.linspace(0, audio.size - 1, n)
    return np.interp(x, np.arange(audio.size), audio).astype(np.int16)


# Writing system of each language, and the voice used for words written in a
# different script (e.g. the English word "instagram" inside Ukrainian text).
LANGUAGE_SCRIPT = {lang: "LATIN" for lang in SUPPORTED_LANGUAGES}
LANGUAGE_SCRIPT.update({"uk": "CYRILLIC", "ru": "CYRILLIC", "bg": "CYRILLIC", "el": "GREEK", "he": "HEBREW"})
SCRIPT_FALLBACK_LANG = {"LATIN": "en", "CYRILLIC": "ru", "GREEK": "el", "HEBREW": "he"}


def word_script(word):
    for ch in word:
        if ch.isalpha():
            return unicodedata.name(ch, "UNKNOWN").split(" ", 1)[0]
    return "UNKNOWN"


_voice_cache = {}


def load_voice(lang):
    """Load (and cache) the Piper voice of a language."""
    voice_name = LANGUAGE_VOICES[lang]
    if voice_name not in _voice_cache:
        from piper_tts import PiperVoice

        model, config = voice_model_path(voice_name), voice_config_path(voice_name)
        if not model.exists() or not config.exists():
            raise FileNotFoundError(
                f"voice model for '{lang}' not found ({model.name}). "
                f"Run: python download_models.py --langs {lang}")
        _voice_cache[voice_name] = PiperVoice.load(model, config_path=config)
    return _voice_cache[voice_name]


def voice_for_word(lang, word, main_voice):
    """Main voice of the language, or a fallback voice if the word uses another script."""
    script = word_script(word)
    fallback_lang = SCRIPT_FALLBACK_LANG.get(script)
    if script == LANGUAGE_SCRIPT[lang] or fallback_lang is None:
        return main_voice
    try:
        return load_voice(fallback_lang)
    except FileNotFoundError:
        return main_voice


def record_language(lang, words, mp3_path, pause_sec, bitrate):
    """Speak all words into one MP3; return {word: [startMs, endMs]}."""
    voice = load_voice(lang)
    sample_rate = voice.config.sample_rate
    pause = np.zeros(int(round(sample_rate * pause_sec)), dtype=np.int16)

    pieces = [pause]          # start with a pause as well
    position = pause.size     # current position in samples
    timings = {}
    for i, word in enumerate(words, 1):
        word_voice = voice_for_word(lang, word, voice)
        audio = synthesize_word(word_voice, word)
        audio = resample(audio, word_voice.config.sample_rate, sample_rate)
        audio = trim_silence(audio, sample_rate)
        if audio.size == 0:
            print(f"    warning: no audio produced for '{word}', skipped")
            continue
        start_ms = round((position + MP3_ENCODER_DELAY_SAMPLES) * 1000 / sample_rate)
        position += audio.size
        end_ms = round((position + MP3_ENCODER_DELAY_SAMPLES) * 1000 / sample_rate)
        timings[word] = [start_ms, end_ms]
        pieces.extend((audio, pause))
        position += pause.size
        if i % 100 == 0 or i == len(words):
            print(f"    {i}/{len(words)} words")

    mp3_path.write_bytes(encode_mp3(np.concatenate(pieces), sample_rate, bitrate))
    return timings


# --------------------------------------------------------------------------- json

def deep_merge(target, source):
    """Recursively merge dict `source` into dict `target` (source wins on conflicts)."""
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_merge(target[key], value)
        else:
            target[key] = value
    return target


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="input JSON file (format as example.json)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output directory (default: directory of the input file)")
    parser.add_argument("--pause", type=float, default=0.5,
                        help=f"pause between words in seconds (default 0.5, minimum {MIN_PAUSE_SEC})")
    parser.add_argument("--bitrate", type=int, default=64, help="MP3 bitrate in kbit/s (default 64, plenty for speech)")
    parser.add_argument("--langs", nargs="+", choices=SUPPORTED_LANGUAGES, default=None,
                        help="process only these languages (default: all supported found in the file)")
    args = parser.parse_args()

    if args.pause < MIN_PAUSE_SEC:
        parser.error(f"--pause must be at least {MIN_PAUSE_SEC} seconds")

    with open(args.input, encoding="utf-8-sig") as f:
        original = json.load(f)
    texts = collect_texts(original)
    if not texts:
        print("error: input JSON has no 'sentences' or 'word_translations' object", file=sys.stderr)
        return 1

    out_dir = args.out_dir or args.input.resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem

    wanted = args.langs or SUPPORTED_LANGUAGES
    for lang in texts:
        if lang not in SUPPORTED_LANGUAGES:
            print(f"Skipping unsupported language code '{lang}'")

    created = []
    failed = []
    for lang in wanted:
        if lang not in texts:
            continue
        words = sorted(extract_words(texts[lang]), key=make_sort_key(lang))
        if not words:
            print(f"[{lang}] no words found, skipped")
            continue

        mp3_path = out_dir / f"{stem}_{lang}.mp3"
        json_path = out_dir / f"{stem}_{lang}.json"
        print(f"[{lang}] {len(words)} unique words -> {mp3_path.name}")
        started = time.time()
        try:
            timings = record_language(lang, words, mp3_path, args.pause, args.bitrate)
        except Exception as exc:  # noqa: BLE001
            print(f"[{lang}] ERROR: {exc}", file=sys.stderr)
            failed.append(lang)
            continue
        write_json(json_path, {"words": {lang: timings}})
        created.append(json_path)
        print(f"[{lang}] done in {time.time() - started:.1f}s -> {json_path.name}")

    # Merge: original file + every created per-language JSON file.
    with open(args.input, encoding="utf-8-sig") as f:
        whole = json.load(f)
    for json_path in created:
        with open(json_path, encoding="utf-8") as f:
            deep_merge(whole, json.load(f))
    whole_path = out_dir / f"{stem}_whole.json"
    write_json(whole_path, whole)
    print(f"Merged result -> {whole_path}")

    if failed:
        print("Failed languages: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
