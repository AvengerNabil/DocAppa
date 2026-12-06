# Contributing to AI Doctor Assistant

Contributions, bug reports, and documentation improvements are welcome!

## Guidelines

1. **Preserve Workflow Separation:** Keep local TFLite skin image inference (`skin_classifier/`) completely independent of Groq text/speech services (`brain_of_the_doctor.py`, `voice_of_the_patient.py`). Never introduce external vision API fallbacks.
2. **Do Not Commit Secrets or Large Binaries:** Never commit `.env`, API keys, raw datasets (`data/`, `datasets/`), virtual environments (`.venv/`, `.venv-ai/`), or `.keras`/`.tflite` weights.
3. **Preserve Frozen Research Artifacts:** Do not modify `models/skin_v1/model_config.json`, `labels.json`, or `phase3_evaluation_report.json` unless intentionally releasing a new evaluated model version.
4. **Verify Before Opening a PR:**
   ```powershell
   .\.venv-ai\Scripts\python.exe .\tests\test_skin_classifier.py
   .\.venv-ai\Scripts\python.exe .\tests\test_app_integration.py
   ```
