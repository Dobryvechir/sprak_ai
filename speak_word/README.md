# speak_word

Offline word recorder: reads `sentences` and `word_translations` (if present) from a JSON file (format as `example.json`) and,
for every supported language, records all distinct words (lower-case, sorted alphabetically)
into `<fileName>_<lang>.mp3` with word timings in `<fileName>_<lang>.json`, then merges
everything into `<fileName>_whole.json`.

Supported language codes: `nb nn en uk ru pl de fr it es pt bg da sv el he cs ro hu lt lv et fi`.

## Setup (once, needs internet)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python download_models.py --verify      # ~1 GB of Piper voices into .\models
```

After that, no internet connection is needed.

## Usage

```
python speak_word.py example.json
python speak_word.py example.json --pause 0.6 --out-dir out --langs nb uk --bitrate 96
```

- `--pause` – silence between words in seconds (default 0.5, minimum 0.3)
- `--out-dir` – output directory (default: next to the input file)
- `--langs` – process only some languages
- `--bitrate` – MP3 bitrate in kbit/s (default 64)

Output `<fileName>_<lang>.json`:

```json
{"words": {"nb": {"aas": [550, 935], "abraham": [1435, 2010]}}}
```

Times are milliseconds in the MP3 and include ~30 ms of margin around each spoken word.

## Notes

- Voices are configured in `voices.py` (`LANGUAGE_VOICES`); change a voice there and re-run
  `download_models.py`. `nn` uses the Norwegian voice (there is no separate Nynorsk voice).
- Words written in another script than the language's own (e.g. `instagram` in Ukrainian text)
  are spoken with a fallback voice for that script (Latin → en, Cyrillic → ru, Greek → el, Hebrew → he).
- Numbers are not treated as words; apostrophes/hyphens inside words are kept (`don't`, `м'який`).
  Typographic apostrophes (`’`, `ʼ`) are normalized to `'`.
- Sorting uses each language's alphabet (e.g. Norwegian `æ ø å` after `z`, Ukrainian `ґ є і ї` in place).
