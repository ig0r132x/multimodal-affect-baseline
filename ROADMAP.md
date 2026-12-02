# Roadmap

Target: a public, reproducible v0.1 by 10 January 2027, with the application
deadline on 15 January 2027.

**Minimum viable rule:** if time runs short, drop E5, then E4, then E6. E1, E2
and E3 are what has to be in the README.

## Where the project stands

| Area | State |
|---|---|
| Repository, CI, tests | Done. 65 tests, ruff clean, GitHub Actions on every push |
| Actor-independent folds | Done and versioned in `splits/ravdess_folds.csv`, enforced by a test |
| Dataset indexing and labels | Done for both datasets, including the CREMA-D human ratings |
| Feature extraction | Code written, not yet run on real clips |
| Models and fusion | Done: four classifiers, early fusion, three late-fusion strategies |
| Evaluation | Done: UAR, macro-F1, accuracy, calibration, actor-level bootstrap, Wilcoxon, McNemar, Cohen's kappa |
| E1, E2, E3, E5 | Wired to configs, waiting on the feature cache |
| E4, E6 | Building blocks implemented, experiment loop not written |
| Results, report, notebooks | Empty placeholders |

## Milestones

| Milestone | Scope | Done when |
|---|---|---|
| M1 — repository | Structure, README, CI, tests, actor-independent folds | A clean clone passes `make test` with CI green |
| M2 — data and E0 | Download scripts, dataset indexing, EDA notebook | Clip counts per emotion, actor and intensity are reported and the split test passes |
| M3 — features | Face, eye and voice extraction cached as Parquet | `make features` completes and the feature tables have no unexpected `NaN` |
| M4 — E1 and E2 | Single modalities, early and late fusion, ablation | `results/tables/e1_unimodal.md` and `e2_fusion.md` are populated |
| M5 — E3 | Cross-dataset test on the six shared emotions | The drop between datasets is reported per modality |
| M6 — E4, E5, E6 | Robustness, human agreement, CPU cost | As far as time allows, in that priority order |
| v0.1 tag | E1 to E3 complete, README results filled in, technical report written | Tagged release |

## Next steps, in order

1. **Download the data and run E0.** `make data`, then `mab index` for each
   dataset, then the EDA notebook: clips per emotion, actor and intensity, and
   how often MediaPipe actually finds a face. This is also the first real test
   of the download script and the two indexers.
2. **Run the extraction on a handful of clips before the full sweep.** The face
   and voice extractors have only been exercised on synthetic input so far.
   Check the feature counts (52 blendshapes plus 12 descriptors times 7
   functionals for the face, 88 for the voice) and the `NaN` behaviour on a clip
   where the face is partly out of frame.
3. **E1 and E2**, then write the key findings into the README from the generated
   tables.
4. **E3**, and report the drop per modality rather than only the headline number.
5. **E4**: wire the perturbations in `mab.evaluation.robustness` into an
   extraction sweep. The honest version re-extracts features from the degraded
   signal, which means one extraction pass per degradation level, so plan the
   compute.
6. **E6**: time each stage over a sample of clips with
   `mab.evaluation.efficiency`, and record the CPU model next to the numbers.
7. **Write the technical report** from the tables, then tag v0.1.

## Open design questions to resolve while building

- **Actor-nested inner folds for late fusion.** The combiner is currently fitted
  on an inner split stratified by label, not by actor, so the learned weights
  see the same people as the base models. It is listed as a limitation; fixing
  it is a contained change in `LateFusion.fit`.
- **Which CREMA-D media to use.** The repository ships `VideoFlash` (.flv) and
  separate audio; decide once and record it in the config rather than
  discovering it mid-experiment.
- **Clips where no face is detected.** They currently produce an all-zero
  vector. Consider reporting results both with and without them, since dropping
  them silently would flatter the face modality.
- **Class imbalance across datasets.** RAVDESS is balanced, CREMA-D is not. UAR
  handles it, but the confusion matrices need reading with that in mind.

## Ideas for v0.2, if there is time

- **Pre-trained speech embeddings** (wav2vec 2.0 or WavLM) alongside eGeMAPS, to
  see how far hand-crafted acoustic features are from learned ones on CPU.
- **Facial action units** via py-feat, which map more directly onto the clinical
  observation vocabulary than blendshapes do.
- **Frame-level temporal modelling** instead of clip-level functionals: the
  dynamics of an expression may matter more than its average.
- **Per-emotion permutation importance or SHAP**, to show which cues separate
  fear from surprise and disgust from anger. This is the part that speaks most
  directly to "fine-grained cues".
- **A leakage experiment**: measure how much the scores inflate under clip-level
  rather than actor-level splitting. One number, run once, that justifies the
  whole protocol.
- **Per-group breakdown on CREMA-D**, which has actors from 20 to 74 and from a
  range of ethnic backgrounds. Where a model works less well is as informative
  as its average.

## Questions to be ready for in an interview

- How much do the scores inflate under clip-level rather than actor-level
  splitting?
- Why UAR rather than accuracy?
- What does the cross-dataset result say about deploying such a model?
- What would change with children, with clinical data, and with long recordings
  instead of 3-second clips?
- Where does the model fail most, and why?

## Out of scope for v0.1

Training deep networks end to end on video, fine-tuning large models, collecting
new data, and anything resembling a clinical claim.
