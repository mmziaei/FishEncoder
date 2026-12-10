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

The training scripts resolve this directory automatically relative to the repository root.
