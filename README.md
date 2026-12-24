# Multimodal Parkinson's research prototype

The Flask backend combines experimental voice, handwriting and eye-tracking workflows. Start with the feature extractors under voice_engine, handwriting_engine and eye_tracking, then follow fusion_engine/fusion.py.

## Local development

For a local page and audio dependency check use Python 3.12. In PowerShell run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python serve.py
```

Open http://127.0.0.1:5000/ and check /assessment and /dashboard. The page check exercises Flask without deserializing prediction models. For live multimodal experiments use the full requirements.txt environment, including XGBoost and MediaPipe, and compatible weights. Verify provenance and availability of all required model files before loading them.  Use synthetic inputs only. Waitress binds to loopback by default.

## Validation still needed

Split by participant before training. Compare each modality alone to fusion on the same held-out participants. Report sensitivity, specificity and missing-modality failures. Do not use this prototype for diagnosis or screening.

## Troubleshooting

Use a clean Python environment. The audio path requires librosa, soundfile and praat-parselmouth. Eye tracking requires MediaPipe and OpenCV. Check that a CPU build of PyTorch is available for your Python and operating system before installation. Inspect model paths in backend/app.py and verify that each modality has its required files. Opening the landing page alone does not establish that inference works.

## Fusion checks

Run `python -m unittest test_fusion_bounds` with Python 3.12. Missing modalities are skipped and available weights renormalized. Invalid probabilities or zero remaining weight yield no score. These synthetic checks cover arithmetic only. Do not interpret outputs as diagnoses.
