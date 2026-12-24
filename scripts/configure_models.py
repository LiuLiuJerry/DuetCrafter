#!/usr/bin/env python3
"""Create machine-local configurations for DuetCrafter's model workers."""
import argparse
from pathlib import Path

from duetcrafter.backends.step1x_worker import geometry_config, validate_settings
from duetcrafter.harness.storage import read, write


def configure(geometry_model, texture_model, output):
    geometry = geometry_config(geometry_model)
    validate_settings(geometry)
    models = {'step1x.local.json': geometry}
    if texture_model:
        texture_root = texture_model.resolve(strict=True)
        index = texture_root / 'model_index.json'
        if not index.is_file():
            raise FileNotFoundError(f'Missing texture pipeline component {index}')
        models['texture.local.json'] = dict(
            model_path=str(texture_root),
            voxel_resolution=1024,
            texture_size=2048,
            num_faces=100000,
            seed=666,
        )

    for name, config in models.items():
        path = output / name
        if path.is_symlink() or (path.exists() and read(path) != config):
            raise ValueError(f'Refusing to overwrite existing configuration: {path}')
    for name, config in models.items():
        if not (output / name).exists():
            write(output / name, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry-model', required=True, type=Path)
    parser.add_argument('--texture-model', type=Path)
    parser.add_argument('--output', default=Path('configs'), type=Path)
    args = parser.parse_args()
    try:
        configure(args.geometry_model, args.texture_model, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
