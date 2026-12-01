# CLAUDE.md

Offline Norwegian speech → text → Ukrainian translation tool producing the sentence JSON imported by the Flutter
app at `C:\Volodymyrvd\Dobryvechir\norsk_sprak\norsk_flutter_app` (parser: `lib/services/recording_texts.dart`,
`parseExportedJson`).

- Read `DESIGN.md` first (JSON contract, pipeline, code map, decisions, open points), then `README.md` (install, models, usage).
- Main program: `norsk_audio_recognizer.py`; one-time model download/conversion: `setup_models.py`.
- `pr20261115.mp3` / `pr20261115.json` are user examples (hand-made JSON) — never overwrite them; write test output to `out\`.
- Windows, Python 3.12, ffmpeg 6.1 in PATH, no NVIDIA GPU (CPU int8).
- `python norsk_audio_recognizer.py --check` verifies tools/packages/models without processing audio.
