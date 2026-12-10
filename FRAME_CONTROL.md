# Automatic frame-selection control (publication addendum)

The optional continuous-video control is installed by the new
`automatic_frame_control.py` entry point. Start with
[experiments/frame_control/README.md](experiments/frame_control/README.md).
The supplied original code is preserved under `experiments/frame_control/original/`.

This addition does not change PST, CST, any reported numerical result, the
existing checkpoint catalogue, or the original scientific implementations.
No training or model collection is triggered. All three original model paths,
the original videos and the original gallery must be supplied explicitly
(the gallery defaults to the repository's `data/`). Use the exact control
run settings, not newly tuned thresholds or newly selected checkpoints.

## Existing installations

Extract the addendum into the root of your existing `FishEncoder_HF` directory
using `unzip -n` (no overwrite). The addendum only contains new paths; the
original main README and experiment README are not overwritten. The full
updated repository ZIP has the corresponding documentation links added.
Do not extract the full archive on top of a working repository containing
collected checkpoints; use the addendum instead.

Verify the installed addition:

```bash
sha256sum -c experiments/frame_control/SHA256SUMS.txt
python automatic_frame_control.py --help
python -m unittest discover -s tests -v
```

The optional control model and video assets and the actual scored output
archive are not bundled. The original numerical reports still work without
those assets. The control is not a matched PST/CST accuracy evaluation;
known-set membership does not establish exact individual identity accuracy.
