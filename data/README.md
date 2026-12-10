# Dataset directory

Place the longitudinal dataset directly in this folder.

Expected structure:

```text
data/
├── S03/
│   ├── pool/<identity>/*
│   └── support/<identity>/*
├── S04/
│   ├── pool/<identity>/*
│   └── support/<identity>/*
├── S05/
│   ├── pool/<identity>/*
│   └── support/<identity>/*
├── S06/
│   ├── pool/<identity>/*
│   └── support/<identity>/*
└── S07/
    ├── pool/<identity>/*
    └── support/<identity>/*
```

The public evaluation scripts use this directory by default, or accept `--data-root /path/to/exact/ROI/data`. The starter archive includes the frozen manifest and identity roles, not the images. Copy the original dataset with `prepare_models.py --copy --copy-data` if authorized, or obtain it from the designated dataset distribution. All 15,550 file entries must match the archived paths, sizes and hashes; do not deduplicate or change the split. Original training drivers are under `_research/` and use their own documented data-root settings.
