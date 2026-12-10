# Optional video-control detector weights

Use the exact original trained dorsal-flank OBB and eye detector checkpoints,
if redistribution is permitted. These files are not included in the supplied
control ZIP, and are not part of `prepare_models.py` or its frozen catalogue.
Suggested filenames: `flank_obb.pt` and `eye.pt`. Preserve the original bytes
and record SHA-256 for both. Do not retrain or substitute a detector merely to
complete the folder. The FishEncoder checkpoint is referenced directly from
its existing catalogue path or the original research location; do not duplicate
it here. No trained weight bytes are created by this integration.
