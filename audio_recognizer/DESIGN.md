# Design notes — norsk audio recognizer

Internal documentation for whoever (human or AI) continues this work. User-facing install/usage is in
`README.md`.

## 1. Goal

Turn a Norwegian (Bokmål) talk/sermon/lesson recording into a sentence-by-sentence study text for the
Flutter app `C:\Volodymyrvd\Dobryvechir\norsk_sprak\norsk_flutter_app`: each sentence has its audio range
and its Norwegian text plus a Ukrainian translation. The app lets a learner play/repeat sentence by sentence.
Must run **offline** on a Windows PC without NVIDIA GPU, using the installed ffmpeg/ffprobe.

## 2. Target JSON format (the contract)

Example: `pr20261115.json` (hand-made, 494 sentences). Read by the app in
`lib/services/recording_texts.dart` → `parseJsonTexts` → `parseExportedJson` (because the root has `audio`
and `sentences` maps) → `_timedTexts`.

```json
{
  "audio": {
    "nb": {
      "url": "http://localhost:5000/music/winter2026/pr20261115.mp3",
      "audio_key": "pr20261115",
      "start_ms": [0, 6000, 13000],
      "end_ms":   [6000, 13000, 17700]
    }
  },
  "sentences": {
    "nb": ["Det er gøy for meg å få lov å stå her, veldig kjekt.", "..."],
    "uk": ["...", "..."]
  }
}
```

Rules enforced by the app (violations → import error):

* `audio` keys are language codes; aliases `no`/`nob` → `nb`, `nno` → `nn`. The entry with `start_ms` is the
  audio's language. `url` and `audio_key` are **ignored** by the importer (the media is chosen in the app).
* `start_ms`: integers ≥ 0, **non-decreasing** (equal values allowed — the hand-made file has duplicates
  where one audio piece holds two sentences).
* `end_ms`: optional per item (`null` allowed → app uses next start / audio end); if given, **> start**.
* `sentences.<lang>`: list of strings; language keys must be ones the app knows (`languageNames` in
  `lib/l10n/l10n.dart`: nb, nn, uk, en, ru, pl, de, fr, es, it, pt, sv, da, cs, bg, el, he, ro, hu, lt, lv, et, fi).
  Shorter lists are padded with `''`; the audio language must have text for at least one timed sentence,
  and must not have more non-empty lines than there are timings.
* Note: in the sample, `sentences.uk` has 491 items vs 494 `nb` — the app tolerates this (pads), our
  program always writes equal lengths.

`validate_output()` in the program re-checks these rules before writing.

## 3. Pipeline and code map (`norsk_audio_recognizer.py`)

| Step | Function | Notes |
|---|---|---|
| CLI | `parse_args`, `main` | sets `HF_HUB_OFFLINE=1` unless `--allow-download`; heavy imports are lazy |
| Probe | `probe_media` | ffprobe JSON → duration, codec, channels |
| Decode | `convert_to_wav` | ffmpeg → 16 kHz mono s16 WAV (+ optional `--audio-filter`) in a temp dir |
| Pauses | `detect_silences` | ffmpeg `silencedetect` parsed from stderr → `[(start_ms, end_ms)]` |
| ASR | `transcribe` | faster-whisper, `word_timestamps=True`, Silero VAD, temperature fallback; result cached as `.audio_recognizer_work/<stem>.transcript.json` (seconds) |
| Sentences | `build_sentences` → `split_into_sentences`, `split_long`, `merge_short`, `drop_hallucinations` | see §4 |
| Timing | `compute_timings` | see §5 |
| Translate | `translate_all` → `NllbTranslator` / `ArgosTranslator` | per sentence, batched |
| Output | `build_output`, `validate_output`, `write_json`, `write_srt` | atomic write, UTF-8, `ensure_ascii=False` |
| Modes | `run_recognize`, `run_translate_json`, `run_check` | |

`setup_models.py`: `ctranslate2.converters.TransformersConverter(repo, copy_files=...)`, copying only files
that exist in the repo (checked with `huggingface_hub.list_repo_files`). Writes `models/MODELS_INFO.json`.

## 4. Sentence building

Whisper segments are ~30 s windows / arbitrary phrases, not sentences, so we rebuild sentences from words:

1. **Split** after a word ending in `. ! ? …` (closing quotes/brackets ignored), except Norwegian
   abbreviations (`NORWEGIAN_ABBREVIATIONS`: f.eks., bl.a., osv., dvs., ca., kl., ...), ordinals
   (`17.`), dotted initials, and `...` hesitation directly followed by a lower-case word.
   Also split at any inter-word pause ≥ `--pause-split-ms` (1500).
2. **Split long** sentences (> `--max-sentence-ms`, 12 s) recursively: at the `, ; : – —` nearest the middle,
   else at the largest pause; both parts must be ≥ `--min-sentence-ms`. (The sample file's sentences are
   mostly 3–10 s, often split at commas, which this imitates.)
3. **Merge short** fragments (< 1.2 s) into the neighbour only if the previous piece does not end a sentence,
   the pause is short and the result stays ≤ max. Short real sentences ("Ja.") stay alone.
4. **Drop hallucinations**: punctuation-only lines; regexes in `DEFAULT_HALLUCINATION_PATTERNS`
   (NRK subtitle credits typical for Norwegian Whisper fine-tunes); 3rd+ consecutive identical sentence.

## 5. Timing

Whisper word timestamps are approximate (±100–300 ms), so boundaries are snapped to real pauses found by
ffmpeg: for each pair of neighbouring sentences, take the silence overlapping
`[last word end − tol, next first word start + tol]` most; the sentence ends `tail_pad` after the silence
starts, the next starts `lead_pad` before the silence ends, never cutting more than `tol` into recognised
speech. If the remaining pause ≤ `--max-gap-fill-ms` both get the same boundary (`end[i] == start[i+1]`,
like the hand-made file); longer pauses (music, long silence) stay outside the sentences.
Finally starts are forced non-decreasing and each end > start.

## 6. Technology decisions

* **faster-whisper + nb-whisper-large** (National Library of Norway): best open Norwegian ASR; trained on
  Norwegian incl. NRK subtitles and parliament speech, outputs punctuation/casing. CTranslate2 int8 makes CPU
  use feasible; no PyTorch at run time. Fallbacks: `nb-whisper-medium/small`, or OpenAI `large-v3`
  (`--whisper-model large-v3 --allow-download` once, then cached).
  Whisper language code for Norwegian is `no`.
* **NLLB-200 (distilled 1.3B) on CTranslate2** for translation: direct `nob_Latn → ukr_Cyrl`, no English
  pivot, decent quality, offline, int8 ~1.4 GB. Tokenizer via `transformers.AutoTokenizer(src_lang=...)`;
  target forced with `target_prefix=[["ukr_Cyrl"]]`, first output token removed before decoding.
  **License CC-BY-NC-4.0** — fine for personal/educational use; for commercial use switch to Argos
  (MIT/CC0) or an OPUS-MT model.
* **Argos Translate** as alternative backend (direct nb→uk if a package exists, else nb→en→uk pivot).
  Optional because it pulls stanza + torch.
* Translation is sentence-by-sentence (no context). Accept for now; see open points.
* Default output never overwrites; transcript cache makes tuning sentence/timing/translation cheap.

## 7. Open points / next steps

1. **Not yet tested on real audio** (as requested on 2026-11-17). First test: `pr20261115.mp3` →
   `-o out\pr20261115.json --srt`, compare sentence count/lengths/boundaries and translations with the
   hand-made `pr20261115.json`. Tune defaults in `parse_args` accordingly.
2. Verify on real run: `setup_models.py` file list for `NbAiLab/nb-whisper-large` (tokenizer.json,
   preprocessor_config.json present?), faster-whisper parameter names for the installed version,
   NLLB tokenizer loading with `local_files_only=True` from the converted folder.
3. Possibly: translate with one sentence of context; glossary/term fixes; `--initial-prompt` per recording
   (church vocabulary: lovsang, menighet, ...).
4. Possibly: music detection (worship songs in sermons) — currently recognised as text if sung.
5. Possibly: batch mode over a folder; direct upload to the backend.
