# Data

Nothing in this directory is committed: `data/` is in `.gitignore` and both
datasets keep their own licences. Download them yourself before running the
pipeline.

```bash
make data          # everything below
# or, selectively:
python scripts/download_data.py --dataset models   # MediaPipe Face Landmarker
python scripts/download_data.py --dataset ravdess
python scripts/download_data.py --dataset cremad
```

## Expected layout

```
data/
├── ravdess/
│   ├── Actor_01/01-01-01-01-01-01-01.mp4
│   └── ... Actor_24/
└── cremad/
    ├── VideoFlash/1001_DFA_ANG_XX.flv
    ├── VideoDemographics.csv
    └── processedResults/summaryTable.csv
models/
└── face_landmarker.task
```

The paths above are the defaults in `configs/ravdess.yaml` and
`configs/cremad.yaml`; change them there if you store the data elsewhere.

## RAVDESS

The Ryerson Audio-Visual Database of Emotional Speech and Song, 24 professional
actors (12 female, 12 male), 1,440 audio-visual speech clips, eight emotions at
two intensity levels. The download script fetches the audio-visual **speech**
archives from Zenodo, one per actor; the song subset is a different task and is
out of scope for v0.1.

- Source: <https://zenodo.org/records/1188976>
- Licence: CC BY-NC-SA 4.0 (non-commercial)
- Cite: Livingstone & Russo (2018), *PLoS ONE* 13(5): e0196391

## CREMA-D

Crowd-sourced Emotional Multimodal Actors Dataset, 91 actors aged 20 to 74 from
a range of ethnic backgrounds, 7,442 clips, six emotions, each clip rated by
roughly ten people in three conditions: audio only, video only and audio-visual.
Those ratings are what makes experiment E5 possible.

CREMA-D is distributed through a GitHub repository that uses Git LFS, so the
script clones it rather than unzipping a direct link. Install `git-lfs` first.

- Source: <https://github.com/CheyneyComputerScience/CREMA-D>
- Licence: check the terms in the dataset repository before use
- Cite: Cao et al. (2014), *IEEE Transactions on Affective Computing* 5(4): 377–390

## Feature cache

`make features` writes `data/features/<dataset>_<modality>.parquet`. Extraction
is the only slow step; once the cache exists every experiment runs in seconds.
Clips that fail extraction are listed in `data/features/extraction_failures.csv`
rather than aborting the run.

## Handling rules

- No face image from either dataset is published in this repository. Results are
  reported as tables and figures.
- RAVDESS is non-commercial. The code in this repository is MIT, the data is not.
- Both datasets are acted emotion by adult actors. They stand in for clinical
  data; they do not represent it.
