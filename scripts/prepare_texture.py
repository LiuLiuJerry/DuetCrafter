#!/usr/bin/env python3
"""Prepare local metadata and symlinks for the official TRELLIS.2 texture weights."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def prepare(trellis_model, image_model, background_model, output):
    source = Path(trellis_model).resolve(strict=True)
    image = Path(image_model).resolve(strict=True)
    background = Path(background_model).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists():
        raise ValueError('Choose a new output directory for the local texture checkpoint.')
    pipeline = read(source / 'texturing_pipeline.json')
    if pipeline.get('name') != 'Trellis2TexturingPipeline':
        raise ValueError('Expected the official TRELLIS.2 texturing pipeline.')
    args = pipeline['args']
    components = {}
    weights = {}
    for target, key, prefix, expected in (
        ('shape_encoder', 'shape_slat_encoder', 'encoder_', 'FlexiDualGridVaeEncoder'),
        ('vae', 'tex_slat_decoder', 'decoder_', 'SparseUnetVaeDecoder'),
        ('transformer', 'tex_slat_flow_model_1024', '', 'SLatFlowModel'),
    ):
        stem = args['models'][key]
        if Path(stem).is_absolute() or '..' in Path(stem).parts:
            raise ValueError('TRELLIS.2 model entries must use relative paths inside the download.')
        definition = (source / (stem + '.json')).resolve(strict=True)
        weight = (source / (stem + '.safetensors')).resolve(strict=True)
        config = read(definition)
        if config['name'] != expected:
            raise ValueError(f'Unsupported official model class: {config["name"]}')
        values = config['args']
        if prefix:
            if any(x != 'SparseConvNeXtBlock3d' for x in values['block_type']):
                raise ValueError('Unsupported TRELLIS.2 VAE block type.')
            direction = 'down_block_type' if target == 'shape_encoder' else 'up_block_type'
            block = 'SparseResBlockS2C3d' if target == 'shape_encoder' else 'SparseResBlockC2S3d'
            if any(x != block for x in values[direction]) or values.get('pred_subdiv', False):
                raise ValueError('Unsupported TRELLIS.2 VAE resampling configuration.')
        components[target] = {prefix + k: v for k, v in values.items()}
        weights[target] = weight
    components['shape_encoder'].update(encoder_in_type='unsigned_intersected', encoder_in_channels=6,
                                       **args['shape_slat_normalization'])
    components['vae'].update(decoder_resolution=1024, **args['tex_slat_normalization'])
    components['transformer'].update(use_lrca=False, use_checkpoint=False)
    dino = read(image / 'config.json')
    if dino.get('model_type') != 'dinov3_vit':
        raise ValueError('Expected the official DINOv3 ViT encoder checkpoint.')
    components['visual_condition'] = dict(
        n_views=1, encode_camera=False, use_layer_norm=True, image_size=1024,
        dino_model_config=dino, image_preprocess_dino_config=read(image / 'preprocessor_config.json'))
    weights['visual_condition'] = (image / 'model.safetensors').resolve(strict=True)
    for name in ('config.json', 'model.safetensors', 'BiRefNet_config.py', 'birefnet.py'):
        if not (background / name).is_file():
            raise FileNotFoundError(background / name)
    output.mkdir(parents=True)
    for target, config in components.items():
        directory = output / target
        directory.mkdir()
        (directory / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        (directory / 'diffusion_pytorch_model.safetensors').symlink_to(weights[target])
    (output / 'visual_background_remover').symlink_to(background, target_is_directory=True)
    (output / 'model_index.json').write_text(json.dumps(dict(_class_name='TexturePipeline'), indent=2) + '\n')
    for origin, target in ((source, output), (image, output / 'visual_condition')):
        for item in origin.iterdir():
            if item.name.lower().startswith(('license', 'notice', 'readme', 'third_party')):
                destination = target / item.name
                if not destination.exists():
                    destination.symlink_to(item, target_is_directory=item.is_dir())
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trellis-model', required=True, type=Path)
    parser.add_argument('--image-model', required=True, type=Path)
    parser.add_argument('--background-model', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = prepare(args.trellis_model, args.image_model, args.background_model, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(result)


if __name__ == '__main__':
    main()
