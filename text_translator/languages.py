"""Shared language table and model locations for download_model.py and translator.py."""
from __future__ import annotations

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR / "models"

# Meta NLLB-200 (CC-BY-NC-4.0: non-commercial use). One multilingual model covers every language pair.
NLLB_REPOS = {
    "600M": "facebook/nllb-200-distilled-600M",
    "1.3B": "facebook/nllb-200-distilled-1.3B",
    "3.3B": "facebook/nllb-200-3.3B",
}
DEFAULT_SIZE = "1.3B"
# Tokenizer files copied next to the converted CTranslate2 model.
NLLB_FILES = ["sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def model_dir_for(size: str) -> Path:
    return MODELS_DIR / f"nllb-200-{size}-ct2"


# JSON key (as used in the "sentences" object) -> (English name, NLLB-200 code)
LANGUAGES = {
    "nb": ("Norwegian", "nob_Latn"),
    "en": ("English", "eng_Latn"),
    "uk": ("Ukrainian", "ukr_Cyrl"),
    "de": ("German", "deu_Latn"),
    "pl": ("Polish", "pol_Latn"),
    "he": ("Hebrew", "heb_Hebr"),
    "el": ("Greek", "ell_Grek"),
    "it": ("Italian", "ita_Latn"),
    "fr": ("French", "fra_Latn"),
    "es": ("Spanish", "spa_Latn"),
    "da": ("Danish", "dan_Latn"),
    "sv": ("Swedish", "swe_Latn"),
    "cs": ("Czech", "ces_Latn"),
    "bg": ("Bulgarian", "bul_Cyrl"),
    "ru": ("Russian", "rus_Cyrl"),
    "pt": ("Portuguese", "por_Latn"),
    "nn": ("Norwegian Nynorsk", "nno_Latn"),
    "ro": ("Romanian", "ron_Latn"),
    "hu": ("Hungarian", "hun_Latn"),
    "lt": ("Lithuanian", "lit_Latn"),
    "lv": ("Latvian", "lvs_Latn"),
    "et": ("Estonian", "est_Latn"),
    "fi": ("Finnish", "fin_Latn"),
}

# Extra spellings accepted on the command line -> JSON key.
_ALIASES = {
    "no": "nb", "nob": "nb", "bokmal": "nb", "bokmål": "nb", "norsk": "nb",
    "ua": "uk", "ukr": "uk", "eng": "en", "ger": "de", "deu": "de", "pol": "pl", "heb": "he", "iw": "he",
    "gr": "el", "ell": "el", "ita": "it", "fra": "fr", "fre": "fr", "spa": "es", "dan": "da", "dk": "da",
    "swe": "sv", "se": "sv", "ces": "cs", "cze": "cs", "cz": "cs", "bul": "bg", "rus": "ru", "por": "pt",
    "portugese": "pt", "portugeses": "pt",
    "nno": "nn", "nynorsk": "nn", "ron": "ro", "rum": "ro", "mo": "ro", "hun": "hu", "lit": "lt",
    "lav": "lv", "lvs": "lv", "est": "et", "fin": "fi", "suomi": "fi",
}


def resolve_language(value: str) -> str:
    """'nb', 'Norwegian', 'norsk', 'NO' ... -> 'nb'. Raises ValueError for unsupported languages."""
    v = value.strip().lower()
    if v in LANGUAGES:
        return v
    if v in _ALIASES:
        return _ALIASES[v]
    for key, (name, code) in LANGUAGES.items():
        if v in (name.lower(), code.lower()):
            return key
    supported = ", ".join(f"{k} ({n})" for k, (n, _) in LANGUAGES.items())
    raise ValueError(f"unsupported language '{value}'. Supported: {supported}")
