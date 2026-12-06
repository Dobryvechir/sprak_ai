"""Shared configuration: which Piper voice is used for each supported language."""

from pathlib import Path

# Directory where the voice models are stored (created by download_models.py).
MODELS_DIR = Path(__file__).resolve().parent / "models"

# Base URL of the official Piper voices repository on Hugging Face.
PIPER_VOICES_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

# language code used in the input JSON  ->  Piper voice name
# Voice names have the form <lang>_<REGION>-<name>-<quality>.
# You can change any entry to another voice from
# https://huggingface.co/rhasspy/piper-voices (then re-run download_models.py).
LANGUAGE_VOICES = {
    "nb": "no_NO-talesyntese-medium",   # Norwegian Bokmål
    "nn": "no_NO-talesyntese-medium",   # Norwegian Nynorsk (no dedicated voice, uses Norwegian)
    "en": "en_US-lessac-medium",        # English
    "uk": "uk_UA-ukrainian_tts-medium", # Ukrainian
    "ru": "ru_RU-irina-medium",         # Russian
    "pl": "pl_PL-gosia-medium",         # Polish
    "de": "de_DE-thorsten-medium",      # German
    "fr": "fr_FR-siwis-medium",         # French
    "it": "it_IT-paola-medium",         # Italian
    "es": "es_ES-davefx-medium",        # Spanish
    "pt": "pt_PT-tugão-medium",         # Portuguese (Portugal)
    "bg": "bg_BG-dimitar-medium",       # Bulgarian
    "da": "da_DK-talesyntese-medium",   # Danish
    "sv": "sv_SE-nst-medium",           # Swedish
    "el": "el_GR-rapunzelina-medium",   # Greek
    "he": "he_IL-saspeech-medium",      # Hebrew
    "cs": "cs_CZ-jirka-medium",         # Czech
    "ro": "ro_RO-mihai-medium",         # Romanian
    "hu": "hu_HU-anna-medium",          # Hungarian
    "lt": "lt_LT-ingute-medium",        # Lithuanian
    "lv": "lv_LV-aivars-medium",        # Latvian
    "et": "et_EE-news-medium",          # Estonian
    "fi": "fi_FI-harri-medium",         # Finnish
}

SUPPORTED_LANGUAGES = list(LANGUAGE_VOICES)


def voice_remote_dir(voice: str) -> str:
    """Relative directory of a voice in the piper-voices repo, e.g. 'no/no_NO/talesyntese/medium'."""
    locale, name, quality = voice.split("-", 2)
    family = locale.split("_", 1)[0]
    return f"{family}/{locale}/{name}/{quality}"


def voice_model_path(voice: str) -> Path:
    return MODELS_DIR / f"{voice}.onnx"


def voice_config_path(voice: str) -> Path:
    return MODELS_DIR / f"{voice}.onnx.json"
