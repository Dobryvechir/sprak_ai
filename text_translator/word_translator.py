#!/usr/bin/env python3
"""
word_translator.py - offline translation of the words of a dictionary JSON file (format: see a_nb.json)
with NLLB-200 / CTranslate2 (run download_model.py once first).

  python word_translator.py <file_name> <source_language> --target=<lang1,lang2,...> [--force]

  python word_translator.py a_nb.json nb --target=fr
  python word_translator.py a_nb.json Norwegian --target=en,uk,de --force

File structure: { "<word in lower case>": { "or": "<original word>", "tr": { "<lang>": "<translation>" },
                  "description": [ { "orig": "<gloss>", "tr": {...} }, ... ], "senses": [...], ... }, ... }

For every word and every target language:
  * if "tr"/<lang> already exists and --force is not given, the word is silently skipped for that language;
  * otherwise the main meaning of "or" is translated and stored in "tr"/<lang>;
  * the word is also translated in the context of each gloss of "description" ("<word>: <gloss>").
    If the word has no "senses" yet and these context translations differ from each other, "senses" are
    created (one per group of glosses with the same translation):
      { "id": "s1", "gloss": "<gloss>", "from": [<description indexes>], "tr": { "<lang>": ["..."] } }
    If the word already has "senses", "tr"/<lang> of every sense is filled in (overwritten with --force)
    from the sense's gloss.

Languages are the same as for translator.py (nb, en, uk, de, pl, he, el, it, fr, es, da, sv, cs, bg, ru, pt
or their English names).

Finished translations are cached in a temporary folder (see --work-dir), so an interrupted run resumes where
it stopped. The original file is replaced atomically only when every language is done; the temporary folder
is deleted afterwards (unless --keep-temp).

The arguments of every run are saved in the temporary folder (<temp>/word_translator/last_task.json). Started
without any arguments, the program resumes the last interrupted task with the saved arguments:

  python word_translator.py

The saved arguments are deleted when the task is finished (the original file updated or nothing to do).

Exit codes: 0 success, 1 error, 2 bad arguments / input, 130 interrupted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from languages import LANGUAGES, resolve_language
from translator import UsageError, detect_newline, find_model, write_json_atomic

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130

MAX_GLOSS_WORDS = 12          # only the beginning of a gloss is needed as context
WORD_DECODING_LENGTH = 32     # tokens; a single word / short phrase
CONTEXT_DECODING_LENGTH = 40  # tokens; only the part before ':' is used, the rest may be cut off
MIN_SENSE_GLOSSES = 2         # senses are created only for words with at least this many glosses


class BatchTranslator:
    def __init__(self, model_dir: Path, src_code: str, beam_size: int, threads: int):
        import ctranslate2
        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()  # hides an irrelevant 'Mistral regex' tokenizer warning
        self.beam_size = beam_size
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), src_lang=src_code, local_files_only=True)
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        self.translator = ctranslate2.Translator(str(model_dir), device=device, compute_type=compute_type,
                                                 inter_threads=1, intra_threads=threads)

    def tokens(self, text: str) -> list[str]:
        return self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(text))

    def translate(self, sources: list[list[str]], tgt_code: str, max_len: int) -> list[str]:
        results = self.translator.translate_batch(
            sources, target_prefix=[[tgt_code]] * len(sources), beam_size=self.beam_size,
            max_decoding_length=max_len, repetition_penalty=1.1)
        out = []
        for r in results:
            toks = r.hypotheses[0]
            if toks and toks[0] == tgt_code:
                toks = toks[1:]
            out.append(self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(toks),
                                             skip_special_tokens=True).strip())
        return out


class Cache:
    """Translation memory of one language: source text -> raw translation, appended to a JSON-lines file."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, str] = {}
        if path.is_file():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        self.data[rec["s"]] = rec["t"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        pass  # a line cut off by an interruption
        self._f = open(path, "a", encoding="utf-8")

    def add_many(self, pairs: list[tuple[str, str]]) -> None:
        for s, t in pairs:
            self.data[s] = t
            self._f.write(json.dumps({"s": s, "t": t}, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


# ---------------------------------------------------------------- text helpers

def context_text(word: str, gloss: str) -> str | None:
    gloss = gloss.split(";")[0].strip(" ,.:;")
    if not gloss:
        return None
    words = gloss.split()
    return f"{word}: {' '.join(words[:MAX_GLOSS_WORDS])}"


def fix_case(source: str, text: str, lang: str) -> str:
    """NLLB likes to capitalize single words: 'hus' -> 'House'. Keep the case of the source word."""
    if (lang != "de" and source[:1].islower() and text[:1].isupper()
            and (len(text) == 1 or not text[1].isupper())):
        return text[0].lower() + text[1:]
    return text


# Leading articles NLLB adds to single words ('banco' -> 'El banco', 'a' -> 'UN'); removed for single words.
_ARTICLES = {
    "en": "the|a|an|to", "de": "der|die|das|den|dem|des|ein|eine|einen|einem|einer|eines",
    "fr": "le|la|les|l'|l’|un|une|des|du", "es": "el|la|los|las|un|una|unos|unas",
    "it": "il|lo|la|i|gli|le|l'|l’|un|uno|una|un'", "pt": "o|a|os|as|um|uma",
    "el": "ο|η|το|οι|τα|ένας|μία|μια|ένα", "he": "", "da": "en|et|at", "sv": "en|ett|att",
    "bg": "", "cs": "", "pl": "", "ru": "", "uk": "", "nb": "en|ei|et|å",
    "nn": "ein|ei|eit|å", "ro": "un|o", "hu": "a|az|egy", "lt": "", "lv": "", "et": "", "fi": "",
}


def strip_article(source: str, text: str, lang: str) -> str:
    alts = _ARTICLES.get(lang, "")
    if not alts or " " in source.strip():
        return text
    m = re.match(rf"({alts})(?:\s+|(?<=['’])\s*)(\S.*)$", text, flags=re.IGNORECASE)
    if not m:
        return text
    # 'A-dur' -> 'A major': here 'A' is part of the word, not an article
    first = re.match(r"[^\W\d_]+", source)
    if first and first.group().casefold() == m.group(1).rstrip("'’").casefold():
        return text
    return m.group(2)


def clean_word(source: str, raw: str, lang: str) -> str | None:
    text = raw.strip()
    if not re.search(r"[.!?]$", source):
        text = text.rstrip(".!?。").strip()
    if not text:
        return None
    return fix_case(source, strip_article(source, text, lang), lang)


def clean_context(source: str, raw: str, lang: str) -> str | None:
    m = re.match(r"\s*([^:：]+?)\s*[:：]", raw)
    if not m:
        return None
    text = m.group(1).strip(" \"'«»„“”")
    if not text or len(text) > 4 * len(source) + 20:
        return None
    return fix_case(source, strip_article(source, text, lang), lang)


def norm(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.casefold()).strip()


def similar(a: str, b: str) -> bool:
    """Same translation up to case, punctuation and a short inflection ending ('déformé' ~ 'déformés')."""
    a, b = norm(a), norm(b)
    if a == b:
        return True
    common = len(os.path.commonprefix([a, b]))
    return common >= 4 and common >= max(len(a), len(b)) - 3


# ---------------------------------------------------------------- planning

def glosses_of(entry: dict) -> list[str | None]:
    desc = entry.get("description")
    if not isinstance(desc, list):
        return []
    return [d.get("orig") if isinstance(d, dict) and isinstance(d.get("orig"), str) else None for d in desc]


def sense_gloss(sense: dict, glosses: list[str | None]) -> str | None:
    if isinstance(sense.get("gloss"), str) and sense["gloss"].strip():
        return sense["gloss"]
    for i in sense.get("from") or []:
        if isinstance(i, int) and 0 <= i < len(glosses) and glosses[i]:
            return glosses[i]
    return None


def is_auto_sense(sense: dict) -> bool:
    """Senses created by this script: id 's<n>' and no hand-written fields (pos, domain, notes ...)."""
    return (isinstance(sense.get("id"), str) and re.fullmatch(r"s\d+", sense["id"]) is not None
            and set(sense) <= {"id", "gloss", "from", "tr"})


def needs(entry: dict, lang: str, force: bool) -> bool:
    tr = entry.get("tr")
    return force or not isinstance(tr, dict) or lang not in tr


def plan_texts(data: dict, keys: list[str], lang: str, force: bool) -> tuple[set[str], set[str]]:
    """Source texts to translate for one language: (single words, word-in-context texts)."""
    words, contexts = set(), set()
    for key in keys:
        entry = data[key]
        if not needs(entry, lang, force):
            continue
        word = entry["or"]
        words.add(word)
        glosses = glosses_of(entry)
        senses = entry.get("senses")
        if isinstance(senses, list) and senses:
            candidates = [sense_gloss(s, glosses) for s in senses if isinstance(s, dict)]
        elif sum(1 for g in glosses if g) >= MIN_SENSE_GLOSSES:
            candidates = glosses
        else:
            candidates = []
        for g in candidates:
            if g and (c := context_text(word, g)):
                contexts.add(c)
    return words, contexts


def translate_language(translator: BatchTranslator, cache: Cache, words: set[str], contexts: set[str],
                       lang: str, batch_size: int, quiet: bool) -> None:
    todo = [(t, WORD_DECODING_LENGTH) for t in sorted(words) if t not in cache.data]
    todo += [(t, CONTEXT_DECODING_LENGTH) for t in sorted(contexts) if t not in cache.data]
    total_all = len(words) + len(contexts)
    name, code = LANGUAGES[lang]
    print(f"{name} ({lang}): {total_all} texts, {total_all - len(todo)} already in cache, "
          f"{len(todo)} to translate", flush=True)
    if not todo:
        return
    tokenized = [(t, translator.tokens(t), max_len) for t, max_len in todo]
    tokenized.sort(key=lambda x: (x[2], len(x[1])))  # similar lengths in one batch = faster
    started = time.monotonic()
    done = 0
    for i in range(0, len(tokenized), batch_size):
        chunk = tokenized[i:i + batch_size]
        # a batch may mix the two decoding limits only at the boundary; use the larger one
        max_len = max(c[2] for c in chunk)
        outs = translator.translate([c[1] for c in chunk], code, max_len)
        cache.add_many([(c[0], o) for c, o in zip(chunk, outs)])
        done += len(chunk)
        if not quiet:
            elapsed = time.monotonic() - started
            rate = done / elapsed if elapsed else 0.0
            eta = (len(tokenized) - done) / rate if rate else 0.0
            print(f"\r  {done}/{len(tokenized)}  {rate:.1f}/s  ETA {eta / 60:.0f} min   ", end="", flush=True)
    if not quiet:
        print()


# ---------------------------------------------------------------- applying the results

def apply_entry(entry: dict, langs: list[str], caches: dict[str, Cache], force: bool) -> tuple[int, bool]:
    """Writes translations of one entry. Returns (number of languages written, senses created)."""
    word = entry["or"]
    glosses = glosses_of(entry)
    todo = [lang for lang in langs if needs(entry, lang, force)]
    written = 0
    mains: dict[str, str] = {}
    for lang in todo:
        raw = caches[lang].data.get(word)
        main = clean_word(word, raw, lang) if raw is not None else None
        if main is None:
            continue
        if not isinstance(entry.get("tr"), dict):
            entry["tr"] = {}
        entry["tr"][lang] = main
        mains[lang] = main
        written += 1
    if not mains:
        return 0, False

    def in_context(gloss: str | None, lang: str) -> str | None:
        ctx = context_text(word, gloss) if gloss else None
        raw = caches[lang].data.get(ctx) if ctx else None
        return clean_context(word, raw, lang) if raw is not None else None

    senses = entry.get("senses")
    if isinstance(senses, list) and senses:
        for sense in senses:
            if not isinstance(sense, dict):
                continue
            gloss = sense_gloss(sense, glosses)
            sense_tr = sense.setdefault("tr", {})
            for lang, main in mains.items():
                if lang in sense_tr:
                    # existing sense translations are kept; --force renews only senses made by this script
                    if not (force and is_auto_sense(sense)):
                        continue
                    sense_tr[lang] = [in_context(gloss, lang) or (sense_tr[lang] or [main])[0]]
                else:
                    sense_tr[lang] = [in_context(gloss, lang) or main]
        return written, False

    if sum(1 for g in glosses if g) < MIN_SENSE_GLOSSES:
        return written, False
    groups: list[dict] = []
    for i, gloss in enumerate(glosses):
        if not gloss:
            continue
        trs = {lang: in_context(gloss, lang) for lang in mains}
        if any(t is None for t in trs.values()):
            continue
        for g in groups:
            if all(similar(g["tr"][lang][0], t) for lang, t in trs.items()):
                g["from"].append(i)
                break
        else:
            groups.append({"gloss": gloss, "from": [i], "tr": {lang: [t] for lang, t in trs.items()}})
    if len(groups) < 2:
        return written, False
    entry["senses"] = [{"id": f"s{n}", **g} for n, g in enumerate(groups, 1)]
    return written, True


# ---------------------------------------------------------------- main

TEMP_ROOT = Path(tempfile.gettempdir()) / "word_translator"
TASK_FILE = TEMP_ROOT / "last_task.json"


def default_work_dir(path: Path) -> Path:
    digest = hashlib.sha1(str(path).lower().encode("utf-8")).hexdigest()[:10]
    return TEMP_ROOT / f"{path.stem}-{digest}"


def save_task(argv: list[str]) -> None:
    """Saves the arguments (and the current folder, for relative paths) so that a run without arguments resumes."""
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = TASK_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"cwd": os.getcwd(), "argv": argv}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, TASK_FILE)


def load_task() -> list[str] | None:
    """Restores the arguments of the interrupted task and changes to its folder; None if there is no task."""
    try:
        with open(TASK_FILE, encoding="utf-8") as f:
            task = json.load(f)
        argv, cwd = task["argv"], task["cwd"]
        if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv) or not argv:
            return None
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None
    try:
        os.chdir(cwd)
    except OSError:
        print(f"Warning: folder {cwd} of the saved task is not available", file=sys.stderr)
    return argv


def remove_task() -> None:
    try:
        TASK_FILE.unlink()
    except FileNotFoundError:
        pass
    try:
        TEMP_ROOT.rmdir()  # only if nothing else is left there
    except OSError:
        pass


def run(args: argparse.Namespace) -> int:
    try:
        src = resolve_language(args.source_language)
        langs = []
        for value in args.target.split(","):
            if value.strip():
                lang = resolve_language(value)
                if lang not in langs:
                    langs.append(lang)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    if not langs:
        raise UsageError("--target has no languages")
    if src in langs:
        raise UsageError(f"target languages contain the source language '{src}'")

    path = Path(args.file_name).resolve()
    if not path.is_file():
        raise UsageError(f"file not found: {path}")
    newline = detect_newline(path)
    print(f"Reading {path} ...", flush=True)
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise UsageError(f"{path} is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise UsageError(f"{path}: the top level must be an object of words")

    keys = [k for k, v in data.items() if isinstance(v, dict) and isinstance(v.get("or"), str) and v["or"].strip()]
    if len(keys) != len(data):
        print(f"Warning: {len(data) - len(keys)} entries without an \"or\" string are ignored", file=sys.stderr)
    if args.limit:
        keys = [k for k in keys if any(needs(data[k], lang, args.force) for lang in langs)][:args.limit]

    plans = {lang: plan_texts(data, keys, lang, args.force) for lang in langs}
    for lang in langs:
        n = sum(1 for k in keys if needs(data[k], lang, args.force))
        print(f"  {LANGUAGES[lang][0]} ({lang}): {n} words to translate", flush=True)
    if not any(words for words, _ in plans.values()):
        print("Nothing to translate - the file was not changed")
        remove_task()
        return EXIT_OK

    model_dir = find_model(args.model_dir)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else default_work_dir(path)
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"Temporary folder (resume cache): {work_dir}", flush=True)
    print(f"Loading model {model_dir.name} ...", flush=True)
    translator = BatchTranslator(model_dir, LANGUAGES[src][1], args.beam_size, args.threads)

    started = time.monotonic()
    caches: dict[str, Cache] = {}
    try:
        for lang in langs:
            words, contexts = plans[lang]
            if not words:
                continue
            caches[lang] = Cache(work_dir / f"{model_dir.name}_{src}_{lang}.jsonl")
            translate_language(translator, caches[lang], words, contexts, lang, args.batch_size, args.quiet)

        print("Updating entries ...", flush=True)
        written = senses = 0
        for key in keys:
            n, created = apply_entry(data[key], [lang for lang in langs if lang in caches], caches, args.force)
            written += n
            senses += created
    finally:
        for cache in caches.values():
            cache.close()

    write_json_atomic(path, data, newline)
    print(f"Done in {(time.monotonic() - started) / 60:.1f} min: {written} translations written, "
          f"senses created for {senses} words, file {path} updated")
    if not args.keep_temp:
        shutil.rmtree(work_dir, ignore_errors=True)
    remove_task()
    return EXIT_OK


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file_name", help="dictionary JSON file (see a_nb.json)")
    p.add_argument("source_language", help="language of the words, e.g. nb or Norwegian")
    p.add_argument("--target", required=True, help="comma-separated target languages, e.g. en,uk,fr")
    p.add_argument("--force", action="store_true", help="retranslate words that already have a translation")
    p.add_argument("--limit", type=int, default=0, help="translate only the first N words that need it (test)")
    p.add_argument("--work-dir", help="temporary folder for the resume cache (default: system temp folder)")
    p.add_argument("--keep-temp", action="store_true", help="do not delete the temporary folder at the end")
    p.add_argument("--model-dir", help="CTranslate2 NLLB model directory (default: models/nllb-200-*-ct2)")
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = automatic)")
    p.add_argument("--quiet", action="store_true", help="no progress output")
    argv = sys.argv[1:]
    resumed = not argv
    if resumed:
        argv = load_task()
        if argv is None:
            p.print_usage(sys.stderr)
            print(f"ERROR: no arguments given and no interrupted task to resume ({TASK_FILE})", file=sys.stderr)
            return EXIT_USAGE
        print(f"Resuming the interrupted task: {' '.join(argv)}  (in {os.getcwd()})", flush=True)
    args = p.parse_args(argv)  # exits with 2 on bad arguments
    if not resumed:
        try:
            save_task(argv)
        except OSError as exc:
            print(f"Warning: cannot save the arguments for resuming: {exc}", file=sys.stderr)

    try:
        return run(args)
    except UsageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        remove_task()  # these arguments cannot be resumed
        return EXIT_USAGE
    except KeyboardInterrupt:
        print("\nInterrupted - the file was not changed; run again (without arguments) to resume from the cache",
              file=sys.stderr)
        return EXIT_INTERRUPTED
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR: {exc} - the file was not changed", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
