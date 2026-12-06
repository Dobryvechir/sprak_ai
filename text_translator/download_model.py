#!/usr/bin/env python3
"""
download_model.py - ONE-TIME, ONLINE step: downloads the NLLB-200 translation model from Hugging Face and
converts it to CTranslate2 (int8) so that translator.py can run fully offline afterwards.

NLLB-200 is a single multilingual model, so one download covers every pair of the supported languages:
Norwegian, English, Ukrainian, German, Polish, Hebrew, Greek, Italian, French, Spanish, Danish, Swedish,
Czech, Bulgarian, Russian, Portuguese, Norwegian Nynorsk, Romanian, Hungarian, Lithuanian, Latvian,
Estonian, Finnish.

  python download_model.py                    # nllb-200-distilled-1.3B (default, good quality / speed)
  python download_model.py --size 600M        # smaller, faster, lower quality
  python download_model.py --size 3.3B        # best quality, slow, needs a lot of RAM
  python download_model.py --force            # rebuild even if the model already exists
  python download_model.py --from-dir ..\\audio_recognizer\\models\\nllb-200-distilled-1.3B-ct2
                                              # copy an already converted NLLB CTranslate2 model instead

Result: models/nllb-200-<size>-ct2/  (model.bin, shared_vocabulary.json, tokenizer files)
Exit code 0 on success, non-zero on any error.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from languages import DEFAULT_SIZE, NLLB_FILES, NLLB_REPOS, model_dir_for


def convert(repo: str, out_dir: Path, quantization: str) -> None:
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import list_repo_files

    available = set(list_repo_files(repo))
    copy = [f for f in NLLB_FILES if f in available]
    print(f"Converting {repo} -> {out_dir} (quantization={quantization})")
    print("This downloads several GB and needs a lot of RAM; please wait ...", flush=True)
    tmp = out_dir.with_name(out_dir.name + ".part")
    if tmp.exists():
        shutil.rmtree(tmp)
    converter = TransformersConverter(repo, copy_files=copy, low_cpu_mem_usage=True)
    converter.convert(str(tmp), quantization=quantization, force=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.replace(out_dir)


def copy_existing(src: Path, out_dir: Path) -> None:
    if not (src / "model.bin").is_file():
        raise FileNotFoundError(f"{src} does not contain model.bin")
    print(f"Copying {src} -> {out_dir}", flush=True)
    tmp = out_dir.with_name(out_dir.name + ".part")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.replace(out_dir)


def verify(model_dir: Path) -> None:
    """Loads the model and translates one sentence, so a broken download is detected now."""
    import ctranslate2
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # hides an irrelevant 'Mistral regex' tokenizer warning

    tok = AutoTokenizer.from_pretrained(str(model_dir), src_lang="eng_Latn", local_files_only=True)
    tr = ctranslate2.Translator(str(model_dir), device="cpu", compute_type="int8")
    src = tok.convert_ids_to_tokens(tok.encode("Hello, how are you?"))
    hyp = tr.translate_batch([src], target_prefix=[["nob_Latn"]], beam_size=1)[0].hypotheses[0][1:]
    text = tok.decode(tok.convert_tokens_to_ids(hyp), skip_special_tokens=True).strip()
    if not text:
        raise RuntimeError("verification translation is empty")
    print(f"Verification OK: 'Hello, how are you?' -> '{text}'")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default=DEFAULT_SIZE, choices=list(NLLB_REPOS), help="NLLB-200 model size")
    p.add_argument("--quantization", default="int8", help="int8 (small, fast on CPU) or float16")
    p.add_argument("--from-dir", help="copy an already converted NLLB CTranslate2 model directory")
    p.add_argument("--force", action="store_true", help="re-download even if the model already exists")
    p.add_argument("--no-verify", action="store_true", help="skip the test translation at the end")
    args = p.parse_args()

    out_dir = model_dir_for(args.size)
    try:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        if (out_dir / "model.bin").is_file() and not args.force:
            print(f"Model already present: {out_dir} (use --force to re-download)")
        elif args.from_dir:
            copy_existing(Path(args.from_dir).resolve(), out_dir)
        else:
            convert(NLLB_REPOS[args.size], out_dir, args.quantization)
        if not args.no_verify:
            verify(out_dir)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Done. Model: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
