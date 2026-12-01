# ownLLM.md — Plan: own speech model for badly supported Norwegian dialects

Status: **plan only** (2026-11-17). Nothing here is implemented yet.

---

## 0. First, what "own LLM" means for this project

The tool has three model stages (see `README.md` / `DESIGN.md`):

| Stage | Current model | Where dialects hurt |
|---|---|---|
| Speech → Norwegian text (ASR) | `nb-whisper-large` (Whisper large-v3 fine-tuned by the National Library of Norway, NB AI-Lab) via faster-whisper | **Here.** Wrong words, invented words, dropped phrases on strong dialects |
| Norwegian text → Ukrainian | NLLB-200 (Meta) via CTranslate2 | Only indirectly: bad ASR text gives bad translation. If the ASR writes dialect forms (e.g. *eg/æ/i*, *ikkje/itj/ente*), NLLB also struggles |
| Sentence splitting, timing | own code | not model-related |

So the realistic and effective goal is **not to build a large language model from scratch**, but to:

1. **Fine-tune the speech model (Whisper / nb-whisper) on your dialect** — the main step, gives the biggest gain.
2. Optionally, **teach the system to write dialect speech as standard Bokmål** (or Nynorsk), so the translator receives normal Norwegian.
3. Optionally, **fine-tune a small text model** (dialect text → Bokmål normalizer, or NLLB on dialect text → Ukrainian).

Training a speech or language model from zero would need thousands of hours of audio / billions of words and large
GPU clusters; fine-tuning an existing Norwegian model needs **10–100 hours of transcribed audio** and a few
hours to days of a rented GPU. Everything below follows the fine-tuning route.

The trained model ends up in the same CTranslate2 format as now and is used with the existing option
`--whisper-model models/<your-model>-ct2` — no change in the main program is required.

---

## 1. Define the target precisely

Write the answers down before collecting any data; they decide how you transcribe.

1. **Which dialects?** Name them as specifically as possible (e.g. "Trøndersk — Innherred", "Nordnorsk — Senja",
   "Vestlandsk — Sunnmøre"). One focused dialect group gives far better results per hour of data than "all dialects".
2. **Output writing form** — the most important decision:
   - **A. Normalized Bokmål** ("*Æ veit itj*" → "*Jeg vet ikke*"). Best for this tool, because the Flutter app shows
     the Norwegian sentence to a learner and NLLB translates standard Bokmål well. NB AI-Lab's nb-whisper is trained
     mostly this way already.
   - **B. Normalized Nynorsk** — closer to many western dialects, but NLLB handles Nynorsk worse than Bokmål.
   - **C. Verbatim dialect** ("*Æ veit itj*"). Good for dialect research / learning to *understand* the dialect, but
     translation quality drops; would need stage 6 (normalizer) afterwards.
   - **D. Both** — transcribe verbatim *and* Bokmål for each segment. Most work, most valuable (allows training
     either variant later, and is the most useful form to share with researchers). **Recommended if you can afford
     the time;** otherwise choose A.
3. **Speech type**: radio/podcasts, conversations, old people, children, phone quality? Training data should look
   like the audio you will actually process.
4. **Success criterion**: e.g. "WER on my dialect test set drops from 45 % to below 20 %".

---

## 2. Step 0 — Measure the baseline and try cheap fixes (1–3 days, no training)

Without a measurement you cannot tell whether training helped.

1. Pick **1–2 hours of representative dialect audio** that will *never* be used for training (the **test set**).
   Use several speakers, different from future training speakers if possible.
2. Transcribe it carefully by hand (rules from section 4). This is your gold standard.
3. Run the current tool on it and compute **WER** (word error rate) and **CER** (character error rate)
   with the Python package `jiwer`, after the same text normalization on both sides (lower-case, no punctuation).
4. Try the existing knobs and note WER for each:
   - `nb-whisper-large` vs `-medium`; NB AI-Lab also publishes **"verbatim"** and **Nynorsk/semantic** variants
     of nb-whisper — check the current list on `huggingface.co/NbAiLab`; one of them may already be much better.
   - `--initial-prompt` with typical dialect words / place names / names of people.
   - `--whisper-lang nn` vs `no`.
   - `--audio-filter` (noise reduction), `--beam-size`.
5. Cheap post-correction: a replacement dictionary for systematic errors (dialect word → Bokmål word), applied
   after ASR. Sometimes this alone fixes a large part of the problem.

If the result is still bad → continue with training.

---

## 3. Collect audio data

### 3.1 How much

| Transcribed audio of the target dialect | Expected effect (fine-tuning nb-whisper) |
|---|---|
| 1–5 h | Noticeable gain on the specific speakers / vocabulary; risk of over-fitting |
| 10–30 h | Clear, general gain for the dialect — **good first target** |
| 50–100+ h | Strong dialect model |

Variety matters more than length: **many speakers** (≥ 20 if possible, both sexes, different ages), different
topics and recording conditions.

### 3.2 Sources (check licence/consent for each!)

1. **Existing Norwegian dialect corpora** (often free for research; some allow model training — read the licence):
   - **Språkbanken (National Library of Norway)** — e.g. *NB Tale* (read + spontaneous speech of speakers from many
     dialect areas), *NPSC – Norwegian Parliamentary Speech Corpus* (Storting debates with dialect speakers,
     transcribed in Bokmål and Nynorsk), *NST* speech data, *Rundkast*.
   - **The Text Laboratory, University of Oslo** — *Nordic Dialect Corpus* (Nordisk dialektkorpus) and *LIA*
     (Language Infrastructure made Accessible: digitized old dialect recordings, many transcribed both
     phonetically and in standard orthography). Very valuable for rare/old dialects.
   - **Mozilla Common Voice — Norwegian** (CC0; speakers can tag their accent/dialect).
   - Local archives: county museums, *bygdelag*, *Norsk Folkemuseum*, local radio, *NRK Distrikt* archives
     (NRK material is copyrighted — personal use for training needs permission; do **not** redistribute it).
2. **Own recordings** — often the only source for a truly rare dialect:
   - Interview native speakers: free conversation (best), stories, describing pictures, reading a short text
     (read speech is easy to transcribe but sounds unlike real speech — keep it < 20 % of the data).
   - Equipment: any decent USB/lavalier mic or a modern phone; 16 kHz+ mono WAV/FLAC, quiet room, one speaker
     per channel if possible.
   - **Written consent** from every speaker (see section 9): purpose, training an AI model, whether recordings /
     model may be shared publicly, right to withdraw.
3. **Audio you already process with this tool** (e.g. the recordings behind `pr20261115.json`): after you correct
   the output by hand it becomes training data (section 4.3).

### 3.3 Storage layout (proposal)

```
dialect_data/
  raw/<source>/<recording>.wav            original files, never modified
  meta/speakers.csv                       speaker_id, sex, birth year, place, dialect, consent_level
  meta/recordings.csv                     recording_id, speaker_ids, source, licence, date, quality
  annotations/<recording>.json            segments (see 4.2)
  splits/train.txt  dev.txt  test.txt     lists of recording ids (split by SPEAKER, see 5.3)
```

---

## 4. Transcribe (the largest part of the work)

### 4.1 Transcription guidelines — write them once, follow them always

- Writing form(s) chosen in 1.2 (Bokmål / Nynorsk / verbatim / both).
- Bokmål variant: conservative or radical forms? (*boken/boka*, *kastet/kasta*) — pick one and stay consistent.
- Numbers: digits or words ("*tjue fem*" vs "*25*")? Whisper outputs digits — choose digits for normalized text.
- Punctuation and capitalization: yes (the app shows sentences).
- Hesitations (*eh, ehm*), repetitions, false starts: drop in normalized text; keep in verbatim text.
- Unintelligible parts: mark `<uncertain>` and exclude those segments from training.
- Names / place names: correct official spelling; collect them in a lexicon file (useful for prompts too).
- Overlapping speech of two people: exclude from training.

Consistency is more important than any particular choice: inconsistent transcripts directly raise WER.

### 4.2 Segment format

Whisper is trained on chunks of **≤ 30 seconds** with their text. Segments should be one utterance/sentence,
ideally 2–20 s. This matches the start/end + sentence structure the tool already produces, e.g. one record:

```json
{"recording": "senja_017", "speaker": "S12", "start_ms": 13000, "end_ms": 17700,
 "text_nb": "Jeg vet ikke om vi rekker det.", "text_verbatim": "Æ veit itj om vi rekk det.",
 "quality": "ok"}
```

### 4.3 Efficient workflow: "model pre-transcribes, human corrects"

1. Run the existing `norsk_audio_recognizer.py` on new audio → JSON with sentences and timestamps (output to `out\`).
2. Correct the text and boundaries by hand. Tools: the existing Flutter app editor (if it allows editing),
   **Audacity** (label track), **ELAN** or **Praat** (linguist standard, good for verbatim + standard tiers),
   **Label Studio** (web, good for several helpers), or **aeneas / WhisperX** for re-aligning a corrected text.
3. A small script (to write later: `tools/export_training_data.py`) converts corrected JSON files into
   segments (4.2) and cuts audio pieces with ffmpeg.
4. **Iterate**: after the first fine-tuned model (≈ 5–10 h), use *it* to pre-transcribe the next batch — corrections
   become much faster (active learning). Correct first the files where the model is least confident
   (low average log-probability, available from faster-whisper).

Effort: correcting pre-transcribed audio takes about **4–10× real time** (1 h of audio ≈ 4–10 h of work),
transcribing from zero 10–20×; verbatim + normalized ≈ ×1.5.

---

## 5. Prepare the dataset

1. Convert audio to **16 kHz mono** (ffmpeg: `-ar 16000 -ac 1`).
2. Cut segments by `start_ms/end_ms` (add 100–200 ms margin), drop segments > 30 s, < 1 s, or marked uncertain.
3. **Split by speaker, not by segment**: train ≈ 85 %, dev ≈ 5 %, test ≈ 10 % (test = the set from step 0).
   The same speaker must never be in train and test, otherwise the measured result is too optimistic.
4. Mix in **20–50 % general Norwegian data** (e.g. NPSC / NB Tale / Common Voice Bokmål) during training to avoid
   *catastrophic forgetting* (the model becoming worse on standard Norwegian).
5. Save as a Hugging Face `datasets` dataset (`audio` + `text` columns) — the standard input for training scripts,
   and the easiest format to share (section 10).
6. Check: total hours per dialect / speaker, text length vs. audio length (finds misaligned segments),
   listen to 50 random samples.

---

## 6. Train (fine-tune) the speech model

### 6.1 Base model

| Base | Params | Fine-tuning GPU | Notes |
|---|---|---|---|
| `NbAiLab/nb-whisper-small` | 244 M | 1× 16 GB (T4 OK) | Fast experiments; good to test the whole pipeline first |
| `NbAiLab/nb-whisper-medium` | 769 M | 1× 24 GB | Good compromise |
| `NbAiLab/nb-whisper-large` | 1.55 B | 1× 40–80 GB (A100/H100) full, or 24 GB with LoRA | Best quality, same as current default |

Start from **nb-whisper**, not OpenAI Whisper: it already knows Norwegian well, so less dialect data is needed.

### 6.2 Hardware (this PC has no NVIDIA GPU)

Training on CPU is impractical (weeks). Options:

- **Kaggle Notebooks** — free GPU (T4/P100) ~30 h/week: enough for `small`/`medium` with LoRA.
- **Google Colab** (Pro for A100), **RunPod**, **vast.ai**, **Lambda**, **Paperspace**: rent an A100/H100 by the hour
  (roughly 1–4 USD/h). A `large` fine-tune on 20–30 h of audio, 3–5 epochs ≈ 3–10 GPU hours → **≈ 10–50 USD per run**.
- Norwegian research infrastructure (**Sigma2 / NRIS**) — only if you cooperate with a university/research project.

Data and the final model are copied back to this PC; **inference stays offline on CPU** as now.

### 6.3 Training recipe (Hugging Face Transformers, PyTorch)

- Libraries: `transformers`, `datasets`, `accelerate`, `evaluate`, `jiwer`, optionally `peft` (LoRA).
- Reference: the Hugging Face blog/tutorial *"Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers"*
  (`Seq2SeqTrainer`) and NB AI-Lab's own training code on GitHub (`NbAiLab`).
- Settings (starting point):
  - language `no` (or `nn`), task `transcribe`; keep Whisper's timestamp tokens if you want good timestamps
    (train some samples *with* timestamps, otherwise word timing may degrade).
  - learning rate 1e-5 (full) / 1e-4 to 1e-3 (LoRA), warm-up 500 steps, effective batch 32–64,
    3–5 epochs, fp16/bf16, gradient checkpointing.
  - evaluate on the dev set every N steps with WER; keep the best checkpoint; early stopping.
  - SpecAugment / speed perturbation (0.9–1.1) / noise addition help with little data.
- Option **LoRA/PEFT**: trains ~1 % of weights, fits smaller GPUs, less forgetting; merge the adapter into the
  model before conversion.
- Run 1: `small` on all data → verify pipeline end-to-end (convert + run in this tool). Then `large`.

### 6.4 Evaluate

- WER/CER on the **test set** (section 2) vs. baseline; also on a **general Norwegian** test set (forgetting check).
- Per-speaker and per-dialect WER; listen to the worst segments → feeds back into guidelines / more data.
- Check hallucinations on silence/music (Whisper fine-tunes can start inventing text).
- Run the full tool on whole recordings and look at the resulting JSON in the Flutter app.

### 6.5 Convert and use in this tool

```
ct2-transformers-converter --model <fine-tuned-hf-folder> --output_dir models/nb-whisper-<dialect>-ct2 ^
    --copy_files tokenizer.json preprocessor_config.json --quantization float16
python norsk_audio_recognizer.py input.mp3 --whisper-model models/nb-whisper-<dialect>-ct2 ...
```

(`preprocessor_config.json` is mandatory for large-v3 based models — 128 mel bins, see README.)
Later: `setup_models.py` could get a `--whisper-repo <your HF repo>` option to download your own model.

---

## 7. Optional: text stage for dialects

Only needed if the ASR outputs verbatim dialect (choice C) or NLLB still mistranslates.

1. **Dialect → Bokmål normalizer** (text-to-text):
   - Data: the parallel pairs `text_verbatim` / `text_nb` you created in section 4 (that is why choice D is valuable),
     plus dialect word lists.
   - Model: a small seq2seq model (e.g. a Norwegian T5 such as NB AI-Lab's `nb-t5` / `north-t5` family) or a small
     Norwegian LLM (e.g. **NorMistral / NorBLOOM** from the University of Oslo LTG group, or NorwAI models)
     fine-tuned with LoRA. A few thousand sentence pairs already work.
   - Insert between ASR and translation in the pipeline (new option, e.g. `--normalizer DIR`).
2. **Fine-tune NLLB** (nb/dialect → uk) on corrected Norwegian–Ukrainian sentence pairs from the app's JSON files.
   Note NLLB licence is **CC-BY-NC** (non-commercial); your fine-tuned model inherits that.
3. Simplest alternative: a word-replacement dictionary (section 2.5), grown during transcription.

---

## 8. Iterate

```
collect → pre-transcribe with current best model → correct → retrain → evaluate → (repeat)
```

Each round makes correction faster. Keep a log: data hours, settings, WER on test / general test, date, model name
(e.g. `nb-whisper-large-senja-v3`). Never change the test set between rounds.

---

## 9. Legal and ethical points (Norway / EU)

- **Voice recordings are personal data (GDPR / personopplysningsloven)**; voice can identify a person.
  Get **written informed consent** that explicitly covers: AI model training, storage period, publication of
  audio / transcripts / model, right to withdraw. Store consent forms. Separate consent levels
  (e.g. "train only" vs "may be published") in `speakers.csv`.
- Remove or anonymize personal names, addresses, health info etc. in transcripts you plan to publish.
- **Copyright**: NRK/radio/podcast audio belongs to its owner; private training may be tolerated, publishing
  the data is not. Models trained on it: check before publishing.
- **Licences of bases**: nb-whisper = Apache-2.0 (fine-tunes can be shared freely); NLLB = CC-BY-NC-4.0;
  datasets have their own licences (CC0, CC-BY, research-only…) — the strictest one applies to what you publish.
- If the speakers belong to a minority with its own language (Sámi, Kven) contact their institutions first —
  this plan targets Norwegian dialects.

---

## 10. Sharing: organizations that collect models / data for Norwegian dialects and rare languages

There is **no single worldwide registry of "rare dialect LLMs"**. In practice sharing happens through a
public hub plus national language institutions. For Norwegian dialects these are the relevant ones:

| Organization | What it does | How it helps you |
|---|---|---|
| **NB AI-Lab, National Library of Norway** (`huggingface.co/NbAiLab`, GitHub `NbAiLab`) | Makes nb-whisper, NB-BERT, Norwegian T5/LLMs | The authors of your base model; interested in dialect data and results. Contact them before training — they may have unpublished dialect data or tips, and may include your data in future nb-whisper versions |
| **Språkbanken (National Library of Norway)** | National repository for Norwegian language resources (NB Tale, NPSC, NST…) | **Main place to deposit** a Norwegian dialect speech dataset so others can use it; also the place to get data |
| **Text Laboratory & LTG, University of Oslo** | Nordic Dialect Corpus, LIA dialect recordings, NorBERT/NorMistral, NorDial | Dialect experts; potential research partners; access to old dialect recordings |
| **NorwAI (NTNU, Trondheim)** | Norwegian AI research centre, Norwegian LLMs | Partner for models / compute, especially for Trøndersk |
| **CLARINO** (Norwegian part of CLARIN, EU research infrastructure) | Long-term archiving of language resources with persistent IDs | Archive the dataset so it survives for decades |
| **Mozilla Common Voice** | Open (CC0) crowd-sourced speech for 100+ languages incl. Norwegian, with accent tags | Speakers of your dialect can record there; data is public for everyone |
| **Hugging Face Hub** | De-facto global hub for models and datasets | Publish model + dataset with a *model card / dataset card* (dialect, data hours, WER, licence); "gated" access if consent requires it. Others search it by tags like `no`, `nb`, `nn`, `dialect`, `asr` |
| **ELRA / European Language Grid**, **OpenSLR** | Catalogues of language resources and speech corpora | Additional visibility for a published dataset |

(For truly endangered *languages* there are also archives such as **ELAR** and **PARADISEC**, but they focus on
documentation of languages, not on Norwegian dialects.)

**Recommended sharing route**

1. Before you start collecting: write to **NB AI-Lab / Språkbanken** and **UiO Text Laboratory** — ask what
   already exists for your dialect, whether they want to cooperate, and which consent wording they need to accept
   the data later (consent cannot be extended afterwards!).
2. Publish the fine-tuned model on **Hugging Face** (Apache-2.0, like nb-whisper) with a model card, including
   the CTranslate2 version so others can use it with faster-whisper directly.
3. Deposit the dataset (only consented parts) in **Språkbanken** and/or Hugging Face (gated), archive via **CLARINO**.
4. Ask speakers of the dialect to contribute to **Common Voice** with the dialect in the accent field.

*Note: names, URLs and corpus licences above are from knowledge as of 2026 and should be verified on the
organizations' websites before relying on them.*

---

## 11. Timeline and effort (one person, part-time)

| Phase | Duration | Output |
|---|---|---|
| 1. Define target, contact institutions | 1–2 weeks | Decisions (section 1), answers about existing data |
| 2. Baseline + cheap fixes | 1 week | Test set (1–2 h), baseline WER |
| 3. Collect + consent | 1–3 months (parallel with 4) | Raw audio, speaker metadata |
| 4. Transcribe first 5–10 h | 1–2 months | Training segments |
| 5. First fine-tune (`small`, then `large`) | 1–2 weeks | Model v1, WER comparison |
| 6. Iterate to 20–30 h | 2–4 months | Model v2/v3 |
| 7. Optional text normalizer / NLLB fine-tune | 2–4 weeks | Normalizer model |
| 8. Publish | 1–2 weeks | HF model + dataset, Språkbanken deposit |

Costs: GPU rental ≈ 50–300 USD in total for all experiments; microphone ≈ 50–150 USD; the main cost is
transcription time.

---

## 12. Code changes needed in this repository (later, when implementing)

- `tools/export_training_data.py` — corrected tool JSON + audio → segment files / HF dataset (section 4.3, 5).
- `tools/evaluate_wer.py` — run a model on the test set, report WER/CER per speaker (section 2, 6.4).
- `training/finetune_whisper.py` (+ notebook for Kaggle/Colab) — section 6.3.
- `setup_models.py`: option to download/convert own model from a Hugging Face repo.
- Optional `--normalizer` stage in `norsk_audio_recognizer.py` (section 7.1).
- Update `DESIGN.md` / `README.md` accordingly.
