"""Backend preprocessing contracts and measured GPU admission requirements."""

DEFAULT_MODEL_MIN_FREE_MIB = 28000
# Step1X uses a different DiT/VAE from CraftsMan. Do not reuse the old measured
# CraftsMan requirement; reserve the conservative budget until Step1X is profiled.
STEP1X_MIN_FREE_MIB = DEFAULT_MODEL_MIN_FREE_MIB
# Full loading/warmup and 1024-voxel, 2048-texture inference: 15026 MiB
# process-memory peak. Round up with at least 2048 MiB of headroom.
TEXTURE_MIN_FREE_MIB = 17408

MULTIVIEW_PREPROCESSING = {
    'step1x': 'step1x_approved_alpha_processor',
}
