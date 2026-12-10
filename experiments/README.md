# Supporting experiments

The original three experiment scripts below are safe to run in default `report` mode: no GPU or weights are loaded. `--mode plan` enumerates original frozen checkpoints. `--mode evaluate` performs inference using those original weights, and requires exact ROI data, a compatible runtime and `--trust-checkpoints`.

| Script | Profile for complete model collection | Scope |
|---|---|---|
| `encoder_ablation.py` | `encoder` | Eight archived selection candidates (six principal comparisons plus two exploratory candidates); `--phase validation` or `test` |
| `external_baselines.py` | `external` | Four reported ResNet configurations, with original FishEncoder references, PST and replay regimes |
| `checkpoint_sensitivity.py` | `plateau` | 709 frozen snapshots, reconstruct using original lossless anchor/delta logic |

Example from the repository root:

```bash
python experiments/encoder_ablation.py --mode plan --phase validation
python experiments/external_baselines.py --mode report
python experiments/checkpoint_sensitivity.py --mode plan
```

These public scripts do not train or select checkpoints. `--help` describes the options. For exact original full training provenance see `_research/`. For computational costs, fusion, and provisional margin diagnostics use `reproduce_results.py` and the organized `results/` directories; no additional training is required to rebuild the archived summaries.

## Separate automatic frame-selection control

`python automatic_frame_control.py --help` exposes the optional OBB + eye +
FishEncoder continuous-video control. Unlike the preceding report entry points,
it requires explicit input paths and trusted existing weights for inference.
Use `--preflight-only` for read-only checks. See [frame control](frame_control/README.md).
