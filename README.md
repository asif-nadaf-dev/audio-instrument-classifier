# Audio Instrument Classifier (MFCC + CNN pipeline)

Recognise Indian musical instruments from audio using MFCC features and a CNN —
runnable anywhere in a synthetic demo mode, with the full CNN structure ready
for a real dataset.

![Architecture](docs/architecture.svg)
![Sample output](docs/sample-output.svg)

## Problem
Instrument timbre is hard to classify with hand-written rules. MFCCs capture
the spectral shape humans hear; a CNN learns the patterns per instrument class.

## Honest scope — read this first
- This is based on the author's college project **"Indian Musical Instruments
  Recognition"** (Python, TensorFlow, MFCC, CNN), which **reported 96% accuracy
  on its college dataset**. That number is the college project's reported
  result; it is **not re-measured here** and no dataset is bundled.
- Demo mode uses **synthetic tones**, not real instrument recordings, and a
  nearest-centroid classifier so it runs with zero installs. Synthetic
  accuracy says nothing about real-world accuracy.
- `cnn_model.py` contains the real CNN structure (Conv2D → pooling → dropout →
  dense softmax) for training on your own labelled recordings with
  `tensorflow` + `librosa` (optional, see `requirements.txt`).

## Features
- Synthetic tone generation per instrument-like class (veena/flute/tabla/harmonium-like)
- MFCC-style mel-band spectral features (Goertzel, standard library only)
- Train/test split, nearest-centroid classifier, JSON result
- Optional TensorFlow CNN definition for real MFCC matrices

## Run
```bash
python3 classifier.py
python3 classifier.py --per-class 40
python3 -m unittest discover -s tests -v
# Optional full version: pip install tensorflow librosa numpy
```

## Sample output (real synthetic demo run)
```json
{
  "mode": "synthetic demo (not real instrument recordings)",
  "classes": ["veena_like", "flute_like", "tabla_like", "harmonium_like"],
  "train": 60,
  "test": 20,
  "synthetic_accuracy_pct": 100.0
}
```
100% here only means the synthetic classes are easy to separate — it is not a
real-instrument accuracy claim.

## Architecture
Audio → framing → mel-band (MFCC-style) features → classifier (centroid demo /
CNN for real data) → predicted class. See `docs/architecture.svg`.

## Next steps with real data
Collect labelled recordings per instrument → `librosa.feature.mfcc` →
train `cnn_model.build_model()` → evaluate on a held-out set and report that
measured accuracy.

## License
MIT — see `LICENSE`.
