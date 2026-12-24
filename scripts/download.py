#!/usr/bin/env python3
"""Download DuetCrafter checkpoints and configure geometry and texture inference."""
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError

from configure_models import configure
from prepare_texture import prepare


def main():
    root = Path(__file__).resolve().parents[1]
    ckpts = root / 'ckpts'
    geometry = ckpts / 'step1x'
    texture = ckpts / 'texture'
    encoder = 'facebook/dinov3-vitl16-pretrain-lvd1689m'
    try:
        snapshot_download(encoder, local_dir=ckpts / 'dinov3', allow_patterns=[
            'config.json', 'preprocessor_config.json', 'model.safetensors', 'LICENSE*', 'README.md',
        ])
    except GatedRepoError:
        raise SystemExit(
            f'Request DINOv3 access at https://huggingface.co/{encoder}, '
            'then run "hf auth login" with an authorized account and retry.'
        ) from None

    snapshot_download('JerryJerryLiu/Duetcrafter', local_dir=ckpts, allow_patterns=[
        'step1x/**', 'checkpoints.json', 'LICENSE', 'LICENSES/**', 'NOTICE',
        'THIRD_PARTY_LICENSES.md', 'PROVENANCE.json',
    ])
    snapshot_download('microsoft/TRELLIS.2-4B', local_dir=ckpts / 'trellis2', allow_patterns=[
        'texturing_pipeline.json', 'ckpts/shape_enc_next_dc_f16c32_fp16.*',
        'ckpts/tex_dec_next_dc_f16c32_fp16.*',
        'ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.*', 'LICENSE*', 'README.md',
    ])

    if not texture.exists():
        with TemporaryDirectory(dir=ckpts) as tmp:
            prepared = prepare(ckpts / 'trellis2', ckpts / 'dinov3',
                               geometry / 'visual_background_remover', Path(tmp) / 'texture')
            prepared.rename(texture)
    configure(geometry, texture, root / 'configs')
    print('Geometry and texture models are configured.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f'Checkpoint setup failed: {exc}') from None
