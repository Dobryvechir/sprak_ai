#!/usr/bin/env python3
"""
translator.py - offline sentence-by-sentence translation of the "sentences" of a JSON file
(format: see example.json) with NLLB-200 / CTranslate2 (run download_model.py once first).

  python translator.py <file_name> <source_language> <target_language> [--force]

  python translator.py example.json nb en
  python translator.py example.json Norwegian German --force

Languages may be given as JSON keys (nb, en, uk, de, pl, he, el, it, fr, es, da, sv, cs, bg, ru, pt,
nn, ro, hu, lt, lv, et, fi) or
English names (Norwegian, English, ...). The translation is written to "sentences"/<target key>.

If the target language already exists in the file and --force is not given, the program stops.
Translations are kept in memory (or in a temporary file for huge texts) and inserted into the original
file only when every sentence is translated; the file is replaced atomically.

Exit codes: 0 success, 1 error, 2 bad arguments / input, 3 target exists (no --force), 130 interrupted.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from languages import DEFAULT_SIZE, LANGUAGES, NLLB_REPOS, model_dir_for, resolve_language

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_EXISTS, EXIT_INTERRUPTED = 0, 1, 2, 3, 130

# Above this amount of source text, finished translations are spooled to a temporary file instead of RAM.
SPOOL_THRESHOLD_CHARS = 2_000_000


class UsageError(Exception):
    pass


class TargetExists(Exception):
    pass


class TranslationStore:
    """Keeps finished translations in memory, or in a temporary JSON-lines file for huge texts."""

    def __init__(self, use_disk: bool):
        self._items: list[str] = []
        self._tmp = None
        if use_disk:
            self._tmp = tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".jsonl",
                                                    prefix="translator_", delete=False)

    def add(self, text: str) -> None:
        if self._tmp is None:
            self._items.append(text)
        else:
            self._tmp.write(json.dumps(text, ensure_ascii=False) + "\n")

    def all(self) -> list[str]:
        if self._tmp is None:
            return self._items
        self._tmp.flush()
        self._tmp.seek(0)
        return [json.loads(line) for line in self._tmp]

    def close(self) -> None:
        if self._tmp is not None:
            name = self._tmp.name
            self._tmp.close()
            try:
                os.unlink(name)
            except OSError:
                pass
            self._tmp = None


class NllbTranslator:
    def __init__(self, model_dir: Path, src_code: str, tgt_code: str, beam_size: int, threads: int):
        import ctranslate2
        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()  # hides an irrelevant 'Mistral regex' tokenizer warning
        self.tgt_code = tgt_code
        self.beam_size = beam_size
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), src_lang=src_code, local_files_only=True)
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        self.translator = ctranslate2.Translator(str(model_dir), device=device, compute_type=compute_type,
                                                 inter_threads=1, intra_threads=threads)

    def translate(self, sentence: str) -> str:
        if not sentence.strip():
            return sentence
        source = self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(sentence))
        result = self.translator.translate_batch(
            [source], target_prefix=[[self.tgt_code]], beam_size=self.beam_size,
            max_decoding_length=512, repetition_penalty=1.1)[0]
        tokens = result.hypotheses[0]
        if tokens and tokens[0] == self.tgt_code:
            tokens = tokens[1:]
        return self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(tokens),
                                     skip_special_tokens=True).strip()


def find_model(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).resolve()
        if not (path / "model.bin").is_file():
            raise UsageError(f"no model.bin in {path}")
        return path
    for size in [DEFAULT_SIZE] + [s for s in NLLB_REPOS if s != DEFAULT_SIZE]:
        path = model_dir_for(size)
        if (path / "model.bin").is_file():
            return path
    raise UsageError(f"no translation model in {model_dir_for(DEFAULT_SIZE).parent} - run download_model.py first")


def detect_newline(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(65536)
    return "\r\n" if b"\r\n" in head else "\n"


def write_json_atomic(path: Path, data: dict, newline: str) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def run(args: argparse.Namespace) -> int:
    try:
        src = resolve_language(args.source_language)
        tgt = resolve_language(args.target_language)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    if src == tgt:
        raise UsageError("source and target language are the same")

    path = Path(args.file_name).resolve()
    if not path.is_file():
        raise UsageError(f"file not found: {path}")
    newline = detect_newline(path)
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise UsageError(f"{path} is not valid UTF-8 JSON: {exc}") from exc

    sentences = data.get("sentences") if isinstance(data, dict) else None
    if not isinstance(sentences, dict):
        raise UsageError(f'{path} has no "sentences" object')
    source = sentences.get(src)
    if not isinstance(source, list) or not all(isinstance(s, str) for s in source):
        raise UsageError(f'{path} has no "sentences"/"{src}" array of strings')
    if not source:
        raise UsageError(f'"sentences"/"{src}" is empty')
    if tgt in sentences and not args.force:
        raise TargetExists(f'Target translation already exists for language "{tgt}" '
                           f'({LANGUAGES[tgt][0]}) in {path.name}. Use --force to overwrite it.')

    model_dir = find_model(args.model_dir)
    src_name, src_code = LANGUAGES[src]
    tgt_name, tgt_code = LANGUAGES[tgt]
    print(f"Loading model {model_dir.name} ...", flush=True)
    translator = NllbTranslator(model_dir, src_code, tgt_code, args.beam_size, args.threads)

    total = len(source)
    huge = sum(len(s) for s in source) > SPOOL_THRESHOLD_CHARS
    store = TranslationStore(use_disk=huge)
    if huge:
        print("Large text: translations are buffered in a temporary file", flush=True)
    print(f"Translating {total} sentences {src_name} ({src}) -> {tgt_name} ({tgt})", flush=True)
    started = time.monotonic()
    try:
        for i, sentence in enumerate(source, 1):
            store.add(translator.translate(sentence))
            if not args.quiet:
                print(f"\r  {i}/{total}", end="", flush=True)
        if not args.quiet:
            print()
        translated = store.all()
    finally:
        store.close()
    if len(translated) != total:
        raise RuntimeError(f"got {len(translated)} translations for {total} sentences")

    sentences[tgt] = translated
    write_json_atomic(path, data, newline)
    print(f"Done in {time.monotonic() - started:.0f} s: wrote sentences/{tgt} to {path}")
    return EXIT_OK


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file_name", help="JSON file with a \"sentences\" object (see example.json)")
    p.add_argument("source_language", help="e.g. nb or Norwegian")
    p.add_argument("target_language", help="e.g. en or English")
    p.add_argument("--force", action="store_true", help="overwrite an existing target translation")
    p.add_argument("--model-dir", help="CTranslate2 NLLB model directory (default: models/nllb-200-*-ct2)")
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = automatic)")
    p.add_argument("--quiet", action="store_true", help="no per-sentence progress")
    args = p.parse_args()  # exits with 2 on bad arguments

    try:
        return run(args)
    except TargetExists as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_EXISTS
    except UsageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("\nInterrupted - the file was not changed", file=sys.stderr)
        return EXIT_INTERRUPTED
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR: {exc} - the file was not changed", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
