# Norsk audio recognizer

Offline tool: **Norwegian audio → Norwegian sentences with timings → Ukrainian translation**, written as the
JSON file that `norsk_flutter_app` imports (example: `pr20261115.json` for `pr20261115.mp3`).

Everything runs locally after a one-time model download. No cloud API, no API keys.

```
audio/video ──ffprobe──► info
            ──ffmpeg───► 16 kHz mono WAV ──ffmpeg silencedetect──► pauses
                                         └─faster-whisper (nb-whisper)─► words + timestamps
words ──► sentences (punctuation, pauses, max length) ──► start_ms / end_ms snapped to pauses
sentences(nb) ──NLLB-200 (CTranslate2)──► sentences(uk)
──► <name>.json  {"audio": {"nb": {...start_ms, end_ms}}, "sentences": {"nb": [...], "uk": [...]}}
```

Files in this folder:

| File | Purpose |
|---|---|
| `norsk_audio_recognizer.py` | The program (recognition, sentence building, translation, JSON output) |
| `setup_models.py` | One-time, online: downloads and converts the models into `models/` |
| `requirements.txt` | Runtime packages (offline) |
| `requirements-setup.txt` | Extra packages needed only by `setup_models.py` (PyTorch, accelerate) |
| `requirements-argos.txt` | Optional Argos Translate backend |
| `DESIGN.md` | Internals, JSON format, algorithms, decisions, open points — read this before changing code |
| `pr20261115.mp3` / `.json` | Example audio and a hand-made JSON in the target format (do not overwrite) |

---

## 1. Software to install

| What | Version | Why | Status on this PC (2026-11-17) |
|---|---|---|---|
| Python | 3.10 – 3.12 (64-bit) | runs the program | 3.12.3 ✔ |
| ffmpeg + ffprobe | any recent (≥ 5) in `PATH` | decode audio, probe, detect silences | 6.1.1 gyan.dev ✔ |
| Python packages | see `requirements.txt` | recognition / translation | not installed yet |
| NVIDIA driver + CUDA 12 + cuDNN 9 | optional | GPU speed-up | no NVIDIA GPU → CPU mode |

### 1.1 Create a virtual environment (recommended)

PowerShell, in this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

(If activation is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.)

### 1.2 Runtime packages (needed always)

```powershell
python -m pip install -r requirements.txt
```

Installs `faster-whisper`, `ctranslate2`, `transformers` (only the tokenizer is used; **no PyTorch needed at
run time**), `sentencepiece`, `protobuf`, `huggingface_hub`. The Silero VAD model used for voice activity
detection is bundled inside `faster-whisper`, nothing to download.

### 1.3 Setup-only packages (needed once, for converting the models)

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-setup.txt
```

PyTorch (~200 MB CPU build) is only needed by `setup_models.py`. It can be uninstalled afterwards
(`pip uninstall torch accelerate`).

### 1.4 Optional: GPU (NVIDIA only)

CTranslate2 4.x needs CUDA 12 and cuDNN 9 libraries. Easiest on Windows:
`pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` and add their `bin` folders to `PATH`, or copy the DLLs
from Purfview's *whisper-standalone-win* "cuBLAS and cuDNN" archive next to `python.exe`.
The program auto-detects the GPU (`--device auto`) and then uses `float16`.

---

## 2. Models to download (once, needs internet)

| Model | Used for | Source | Size on disk (converted) | License |
|---|---|---|---|---|
| **nb-whisper-large** (default) | Norwegian speech recognition | `NbAiLab/nb-whisper-large` (National Library of Norway, fine-tuned Whisper large-v3 on Norwegian) | ~3.1 GB (float16) | Apache-2.0 |
| nb-whisper-medium / small | faster, slightly less accurate | `NbAiLab/nb-whisper-medium` / `-small` | ~1.5 GB / ~0.5 GB | Apache-2.0 |
| **NLLB-200 distilled 1.3B** (default) | Norwegian Bokmål → Ukrainian, direct | `facebook/nllb-200-distilled-1.3B` | ~1.4 GB (int8) | **CC-BY-NC-4.0 (non-commercial)** |
| NLLB-200 distilled 600M | faster, weaker | `facebook/nllb-200-distilled-600M` | ~0.6 GB (int8) | CC-BY-NC-4.0 |
| Argos Translate nb→en, en→uk (optional) | alternative translator, pivot via English | Argos package index | ~200 MB | MIT / CC0 |

The models are published in Hugging Face *Transformers* format; `faster-whisper` and the NLLB backend need
**CTranslate2** format. `setup_models.py` downloads and converts in one step:

```powershell
python setup_models.py                         # nb-whisper-large + NLLB 1.3B  (~10 GB download, needs ~16 GB RAM)
python setup_models.py --whisper medium        # if large is too slow on this CPU
python setup_models.py --nllb 600M             # smaller translator
python setup_models.py --skip-whisper --skip-nllb --argos   # only Argos packages (pip install -r requirements-argos.txt first)
```

Result:

```
models/
  nb-whisper-large-ct2/           model.bin, config.json, tokenizer.json, preprocessor_config.json, vocabulary.json
  nllb-200-distilled-1.3B-ct2/    model.bin, config.json, sentencepiece.bpe.model, tokenizer.json, tokenizer_config.json, ...
  MODELS_INFO.json                what was installed and when
```

Notes:

* `preprocessor_config.json` in the Whisper folder is **required**: large-v3-based models use 128 mel bins;
  without the file faster-whisper assumes 80 and the output becomes garbage.
* The Hugging Face download cache (`%USERPROFILE%\.cache\huggingface`) can be deleted after conversion.
* Manual alternative (same result):
  `ct2-transformers-converter --model NbAiLab/nb-whisper-large --output_dir models/nb-whisper-large-ct2 --copy_files tokenizer.json preprocessor_config.json --quantization float16`
* To move to another PC: copy the whole `models/` folder; nothing else is needed.

### Verify the installation (no audio is processed)

```powershell
python norsk_audio_recognizer.py --check
```

All lines must say `[OK]`.

---

## 3. Usage

The program is **offline by default** (`HF_HUB_OFFLINE=1`); add `--allow-download` only if you want it to
fetch a model by name (e.g. `--whisper-model large-v3 --allow-download`).

### Recognise + translate

```powershell
python norsk_audio_recognizer.py pr20261115.mp3 --url-prefix http://localhost:5000/music/winter2026/ -o out\pr20261115.json --srt
```

* Output default: `<input name>.json` next to the input. An existing file is **never overwritten** unless
  `--overwrite` is given (protects hand-edited files such as the example JSON).
* `--srt` also writes `out\pr20261115.srt` (Norwegian + Ukrainian lines) — handy for checking in a player
  like VLC.
* `audio.nb.url` = `--url-prefix` + file name (or exactly `--url`); `audio_key` = file stem (or `--audio-key`).
  The app ignores both when importing, but the JSON keeps them like the hand-made files.
* Progress is logged per Whisper segment with percentage of the audio.

### Re-runs are cheap

The raw recognition result is cached in `.audio_recognizer_work\<name>.transcript.json` (and silences in
`<name>.silences.json`). Running again with other **sentence/timing** or **translation** options reuses it
and takes seconds/minutes instead of the full recognition time. Use `--retranscribe` after changing
recognition options (`--whisper-model`, `--initial-prompt`, `--audio-filter`, `--beam-size`, VAD, ...).

### Only translate (e.g. after correcting the Norwegian text by hand)

```powershell
python norsk_audio_recognizer.py --translate-json pr20261115.json                 # replace sentences.uk (makes .bak)
python norsk_audio_recognizer.py --translate-json pr20261115.json --only-missing  # fill only empty uk lines
python norsk_audio_recognizer.py --translate-json x.json --target-langs uk,en      # several languages
```

### Useful options

| Option | Default | Meaning |
|---|---|---|
| `--whisper-model DIR` | `models/nb-whisper-large-ct2` | Whisper model folder |
| `--whisper-lang` | `no` | Whisper language (`no` Norwegian, `nn` Nynorsk) |
| `--initial-prompt TEXT` | – | priming text: names, domain words, punctuation style |
| `--audio-filter F` | – | ffmpeg `-af`, e.g. `highpass=f=80,loudnorm` or `afftdn` for noisy recordings |
| `--no-vad` | VAD on | disable Silero voice-activity detection (try if speech is being skipped) |
| `--beam-size N` | 5 | higher = slightly better, slower |
| `--max-sentence-ms` | 12000 | longer sentences are split at a comma / largest pause |
| `--min-sentence-ms` | 1200 | shorter unfinished fragments are merged |
| `--pause-split-ms` | 1500 | a pause this long always starts a new sentence |
| `--lead-pad-ms` / `--tail-pad-ms` | 150 / 250 | margin before/after speech |
| `--max-gap-fill-ms` | 1500 | pauses up to this are absorbed so that `end_ms[i] == start_ms[i+1]` |
| `--silence-db` / `--silence-min-ms` | -35 / 250 | ffmpeg `silencedetect` sensitivity (music in background → try -30) |
| `--no-silence-snap` | – | use only Whisper word timestamps |
| `--translator` | `nllb` | `nllb`, `argos` or `none` |
| `--nllb-model DIR` | `models/nllb-200-distilled-1.3B-ct2` | NLLB model folder |
| `--target-langs` | `uk` | comma-separated JSON keys (`uk,en,ru,pl,de,...`) |
| `--device` / `--compute-type` | auto / auto | `cpu`+`int8` here; `cuda`+`float16` on NVIDIA |
| `--threads N` | library default | CPU threads |
| `-v` | – | debug logging (shows ffmpeg commands, full tracebacks) |

Run `python norsk_audio_recognizer.py --help` for the complete list.

### Speed expectations (CPU, rough)

Whisper large in int8 on a modern 8-core CPU runs at roughly 0.5–1.5× real time
(a 20-minute recording ≈ 15–40 min). `medium` is ~2× faster, `small` ~5×. NLLB 1.3B translates a few
hundred sentences in a few minutes. A GPU makes recognition 10–30× faster.

---

## 4. Troubleshooting

| Symptom | What to do |
|---|---|
| `Whisper model directory not found` | run `setup_models.py`, or pass `--whisper-model` |
| `ModuleNotFoundError` | activate the venv; `pip install -r requirements.txt` |
| Output is nonsense / wrong language | check `preprocessor_config.json` exists in the Whisper folder; keep `--whisper-lang no` |
| Parts of speech missing | `--no-vad`, or `--vad-min-silence-ms 1500`; try `--audio-filter loudnorm` |
| Repeated or invented lines ("Teksting av NRK") | known Whisper hallucinations are dropped automatically; keep `--condition-on-previous-text` off |
| Sentences too long / too short | adjust `--max-sentence-ms`, `--pause-split-ms`, `--min-sentence-ms` (no re-recognition needed) |
| Boundaries cut words | increase `--lead-pad-ms` / `--tail-pad-ms`, or `--no-silence-snap` |
| Exit code 1 + "Validation:" warnings | the JSON is still written; the warnings tell what the app would reject |
| `cublas64_12.dll` / cuDNN errors | GPU libraries missing → install them (1.4) or use `--device cpu` |

## 5. Status

Written 2026-11-17. The code compiles, `--check` works and the sentence/timing logic was checked on synthetic
data. **It has not yet been run on real audio** (models not yet downloaded). See "Open points" in `DESIGN.md`.
