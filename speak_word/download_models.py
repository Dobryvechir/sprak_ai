"""Download all Piper voice models needed by speak_word.py, so it can run fully offline.

Usage:
    python download_models.py                 # all supported languages
    python download_models.py --langs nb uk   # only some languages
    python download_models.py --force         # re-download even if files exist
    python download_models.py --verify        # also test-synthesize a word per language

Piper itself ships espeak-ng data and the Hebrew diacritization model inside the
pip package, so after this script finishes nothing else has to be downloaded.
"""

import argparse
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from voices import (
    LANGUAGE_VOICES,
    MODELS_DIR,
    PIPER_VOICES_BASE_URL,
    SUPPORTED_LANGUAGES,
    voice_config_path,
    voice_model_path,
    voice_remote_dir,
)

VERIFY_WORDS = {
    "nb": "hei", "nn": "hei", "en": "hello", "uk": "привіт", "ru": "привет",
    "pl": "cześć", "de": "hallo", "fr": "bonjour", "it": "ciao", "es": "hola",
    "pt": "olá", "bg": "здравей", "da": "hej", "sv": "hej", "el": "γεια",
    "he": "שלום", "cs": "ahoj", "ro": "bună", "hu": "szia", "lt": "labas", "lv": "sveiki",
    "et": "tere", "fi": "hei",
}


def download(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "speak_word-downloader"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            out.write(block)
            done += len(block)
            if total:
                print(f"\r    {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
    tmp.replace(dest)


def download_voice(voice: str, force: bool) -> None:
    remote_dir = voice_remote_dir(voice)
    for local in (voice_model_path(voice), voice_config_path(voice)):
        if local.exists() and local.stat().st_size > 0 and not force:
            print(f"  {local.name} already present")
            continue
        url = f"{PIPER_VOICES_BASE_URL}/{urllib.parse.quote(remote_dir)}/{urllib.parse.quote(local.name)}"
        download(url, local)


def verify(langs) -> bool:
    from piper_tts import PiperVoice

    ok = True
    for lang in langs:
        voice = LANGUAGE_VOICES[lang]
        try:
            pv = PiperVoice.load(voice_model_path(voice), voice_config_path(voice))
            samples = sum(len(c.audio_int16_array) for c in pv.synthesize(VERIFY_WORDS[lang]))
            if samples == 0:
                raise RuntimeError("no audio produced")
            print(f"  [{lang}] OK ({voice})")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  [{lang}] FAILED ({voice}): {exc}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--langs", nargs="+", choices=SUPPORTED_LANGUAGES, default=SUPPORTED_LANGUAGES,
                        help="language codes to download (default: all supported)")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    parser.add_argument("--verify", action="store_true", help="test every voice after downloading")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    voices = sorted({LANGUAGE_VOICES[lang] for lang in args.langs})
    failed = []
    for voice in voices:
        print(f"Voice {voice}")
        try:
            download_voice(voice, args.force)
        except Exception as exc:  # noqa: BLE001
            failed.append(voice)
            print(f"  ERROR: {exc}")

    if failed:
        print("\nFailed to download: " + ", ".join(failed))
        return 1

    usage = shutil.disk_usage(MODELS_DIR)
    print(f"\nAll voices are in {MODELS_DIR} (free disk space: {usage.free / 1e9:.1f} GB)")

    if args.verify:
        print("\nVerifying voices (offline synthesis test):")
        if not verify(args.langs):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
