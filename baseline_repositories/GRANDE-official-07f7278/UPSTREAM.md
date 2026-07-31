# GRANDE upstream provenance

- Official repository: https://github.com/s-marton/GRANDE
- Commit: `07f7278b30ab9ebbbdc544e5f9a91f1b5df7fecb`
- License: MIT (`LICENSE`)
- Retrieved: 2026-07-21

Local compatibility changes are limited to:

1. a small categorical label-encoder fallback when AutoGluon is unavailable;
2. disabling `torch.compile` by default on native Windows CUDA.

The GRANDE architecture, objectives, optimization, preprocessing, and prediction
logic remain upstream code.
