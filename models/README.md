# Existing trained models

Run `python prepare_models.py --profile cst` for the original-file inventory plan.
`--source-root /path/to/original --copy` copies original checkpoint bytes into their canonical locations; `--check` verifies them after collection/download. The starter repository includes the catalogue, not the weight files.

Paths are organized as `PST/<encoder>/seed_XXXX/fold_XX/<session>/best_checkpoint.pt`, `CST/<policy>/...`, `controls/<method>/...`, `encoder_ablation/<encoder>/...`, `external_baselines/<regime>/<variant>/...`, and `checkpoint_sensitivity/...`. Some logical entries reuse another method's checkpoint. Do not create duplicates or substitute a new model: follow `manifest.csv`. Each physical destination appears in `checkpoint_files.csv`. Hashes absent in the CSV are resolved from the original hash-locked completion marker during collection. Keep the copied marker files alongside the weights. Plateau snapshots require their original anchor and the official selected checkpoint; they are not standalone inference models.

Never download or unpickle unknown `.pt` files just because their name matches. The evaluation interface requires both original hash verification and explicit trust.
