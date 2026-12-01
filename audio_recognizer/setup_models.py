#!/usr/bin/env python3
"""
setup_models.py — ONE-TIME, ONLINE step: downloads the models and converts them to CTranslate2 format
so that norsk_audio_recognizer.py can run fully offline afterwards.

Needs (only for this script): pip install -r requirements-setup.txt   (torch CPU, transformers, ...)

  python setup_models.py                       # nb-whisper-large + NLLB-200 distilled 1.3B
  python setup_models.py --whisper medium      # smaller/faster Whisper (nb-whisper-medium)
  python setup_models.py --nllb 600M           # smaller/faster translation model
  python setup_models.py --argos               # also install Argos Translate nb->en, en->uk packages
  python setup_models.py --skip-whisper --skip-nllb --argos

Results (default --models-dir ./models):
  models/nb-whisper-<size>-ct2/            CTranslate2 Whisper  (model.bin, config.json, tokenizer.json,
                                           preprocessor_config.json, vocabulary.json)
  models/nllb-200-distilled-<size>-ct2/    CTranslate2 NLLB     (model.bin, sentencepiece.bpe.model,
                                           tokenizer.json, tokenizer_config.json, special_tokens_map.json)
  models/MODELS_INFO.json                  what was installed, from where, when
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

WHISPER_REPOS = {  # National Library of Norway's Whisper fine-tunes (Bokmål/Nynorsk, Apache-2.0)
    "large": "NbAiLab/nb-whisper-large",
    "medium": "NbAiLab/nb-whisper-medium",
    "small": "NbAiLab/nb-whisper-small",
    "base": "NbAiLab/nb-whisper-base",
    "tiny": "NbAiLab/nb-whisper-tiny",
}
NLLB_REPOS = {  # Meta NLLB-200 (CC-BY-NC-4.0: non-commercial use)
    "600M": "facebook/nllb-200-distilled-600M",
    "1.3B": "facebook/nllb-200-distilled-1.3B",
    "3.3B": "facebook/nllb-200-3.3B",
}
# vocabulary.json is NOT copied: the CTranslate2 Whisper converter writes its own (copying it too raises
# "vocabulary.json already exists in the model directory").
WHISPER_FILES = ["tokenizer.json", "preprocessor_config.json", "added_tokens.json",
                 "special_tokens_map.json", "generation_config.json"]
NLLB_FILES = ["sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def repo_files(repo: str) -> set[str]:
    from huggingface_hub import list_repo_files
    return set(list_repo_files(repo))


def convert(repo: str, out_dir: Path, wanted_files: list[str], quantization: str, force: bool) -> None:
    """Hugging Face Transformers model -> CTranslate2 directory, copying tokenizer files next to it."""
    from ctranslate2.converters import TransformersConverter

    if (out_dir / "model.bin").is_file() and not force:
        print(f"  {out_dir} already exists (use --force to rebuild)")
        return
    available = repo_files(repo)
    copy = [f for f in wanted_files if f in available]
    print(f"  converting {repo} -> {out_dir} (quantization={quantization}, copy_files={copy})")
    print("  this downloads several GB and needs a lot of RAM; please wait ...")
    converter = TransformersConverter(repo, copy_files=copy, low_cpu_mem_usage=True)
    converter.convert(str(out_dir), quantization=quantization, force=True)
    print(f"  OK: {out_dir}")


def install_argos(pairs: list[tuple[str, str]]) -> list[str]:
    import argostranslate.package as ap

    print("  updating Argos package index ...")
    ap.update_package_index()
    available = ap.get_available_packages()
    installed = {(p.from_code, p.to_code) for p in ap.get_installed_packages()}
    done = []
    for src, tgt in pairs:
        if (src, tgt) in installed:
            print(f"  Argos {src}->{tgt} already installed")
            done.append(f"{src}->{tgt}")
            continue
        pkg = next((p for p in available if p.from_code == src and p.to_code == tgt), None)
        if pkg is None and src == "nb":
            pkg = next((p for p in available if p.from_code == "no" and p.to_code == tgt), None)
        if pkg is None:
            print(f"  WARNING: no Argos package {src}->{tgt} in the index")
            continue
        print(f"  downloading Argos {pkg.from_code}->{pkg.to_code} {pkg.package_version} ...")
        ap.install_from_path(pkg.download())
        done.append(f"{pkg.from_code}->{pkg.to_code}")
    return done


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models-dir", default=str(SCRIPT_DIR / "models"))
    p.add_argument("--whisper", default="large",
                   help=f"one of {list(WHISPER_REPOS)} or any Hugging Face Whisper repo id")
    p.add_argument("--whisper-quantization", default="float16",
                   help="storage type; at run time CTranslate2 converts (int8 on CPU). float16 keeps quality")
    p.add_argument("--nllb", default="1.3B", help=f"one of {list(NLLB_REPOS)} or a Hugging Face repo id")
    p.add_argument("--nllb-quantization", default="int8", help="int8 (small, fast on CPU) or float16")
    p.add_argument("--skip-whisper", action="store_true")
    p.add_argument("--skip-nllb", action="store_true")
    p.add_argument("--argos", action="store_true", help="install Argos Translate nb->en and en->uk")
    p.add_argument("--force", action="store_true", help="re-convert even if the output exists")
    args = p.parse_args()

    models = Path(args.models_dir).resolve()
    models.mkdir(parents=True, exist_ok=True)
    info_path = models / "MODELS_INFO.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    now = dt.datetime.now().isoformat(timespec="seconds")

    if not args.skip_whisper:
        repo = WHISPER_REPOS.get(args.whisper, args.whisper)
        name = f"nb-whisper-{args.whisper}-ct2" if args.whisper in WHISPER_REPOS else repo.split("/")[-1] + "-ct2"
        print(f"[Whisper] {repo}")
        convert(repo, models / name, WHISPER_FILES, args.whisper_quantization, args.force)
        info[name] = {"source": f"https://huggingface.co/{repo}", "quantization": args.whisper_quantization,
                      "converted": now, "use": f"--whisper-model models/{name}"}

    if not args.skip_nllb:
        repo = NLLB_REPOS.get(args.nllb, args.nllb)
        name = f"nllb-200-distilled-{args.nllb}-ct2" if args.nllb in ("600M", "1.3B") else repo.split("/")[-1] + "-ct2"
        print(f"[NLLB] {repo}")
        convert(repo, models / name, NLLB_FILES, args.nllb_quantization, args.force)
        info[name] = {"source": f"https://huggingface.co/{repo}", "quantization": args.nllb_quantization,
                      "converted": now, "license": "CC-BY-NC-4.0 (non-commercial)",
                      "use": f"--nllb-model models/{name}"}

    if args.argos:
        print("[Argos Translate]")
        info["argos"] = {"packages": install_argos([("nb", "en"), ("en", "uk"), ("nb", "uk")]),
                         "installed": now, "use": "--translator argos"}

    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nModel info written to {info_path}")
    if shutil.which("ffmpeg") is None:
        print("WARNING: ffmpeg is not in PATH")
    print("Next: python norsk_audio_recognizer.py --check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
