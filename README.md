# Multimodal Parkinson's research prototype

The Flask backend combines experimental voice, handwriting and eye-tracking workflows. Start with the feature extractors under voice_engine, handwriting_engine and eye_tracking, then follow fusion_engine/fusion.py.

## Local development

Create a virtual environment and run `python -m pip install -r requirements.txt`. Verify provenance and availability of all required model files before loading them. From the repository root, run `python -m flask --app backend.app run --host 127.0.0.1 --port 5000`. Use synthetic inputs only. The alternative entry point is `python serve.py`. Check its host binding before use.

## Validation still needed

Split by participant before training. Compare each modality alone to fusion on the same held-out participants. Report sensitivity, specificity and missing-modality failures. Do not use this prototype for diagnosis or screening.

## Troubleshooting

Use a clean Python environment. The audio path requires librosa, soundfile and praat-parselmouth. Eye tracking requires MediaPipe and OpenCV. Check that a CPU build of PyTorch is available for your Python and operating system before installation. Inspect model paths in backend/app.py and verify that each modality has its required files. Opening the landing page alone does not establish that inference works.
