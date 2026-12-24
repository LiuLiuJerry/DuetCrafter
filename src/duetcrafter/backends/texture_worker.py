#!/usr/bin/env python3
"""Texture explicit image/mesh pairs and restore their original geometry coordinates."""
import argparse
from functools import partial
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import traceback
from datetime import datetime, timezone

from duetcrafter.backends.worker_utils import ROOT, choose_gpu, now, sha, write_json
from duetcrafter.backends.contracts import DEFAULT_MODEL_MIN_FREE_MIB, TEXTURE_MIN_FREE_MIB


def minimum_free_mib(config):
    """Keep unmeasured texture configurations on the conservative requirement."""
    if (config['voxel_resolution'] <= 1024 and config['texture_size'] <= 2048
            and config['num_faces'] <= 100000 and config.get('steps', 12) <= 12
            and config.get('guidance_scale', 1.0) == 1.0):
        return TEXTURE_MIN_FREE_MIB
    return DEFAULT_MODEL_MIN_FREE_MIB


def load_dinov3_weights(module, path, prefix):
    """Map checkpoint model.layer.* to transformers 4.57 layer.* without changing tensors."""
    import torch
    from safetensors import safe_open
    slots = dict(module.named_parameters())
    slots.update(module.named_buffers())
    expected = set(module.state_dict())
    with safe_open(path, framework='pt', device='cpu') as handle:
        keys = set(handle.keys())
        if not any(key.startswith(prefix) for key in keys):
            prefix = ''
        mapping = {}
        renamed = 0
        for key in handle.keys():
            if not key.startswith(prefix):
                raise ValueError(f'Unexpected DINO checkpoint prefix: {key}')
            name = key[len(prefix):]
            if name not in expected and name.startswith('model.') and name[6:] in expected:
                name=name[6:]; renamed+=1
            if name not in expected or name in mapping:
                raise ValueError(f'Unexpected or duplicate DINO weight: {key}')
            if tuple(handle.get_slice(key).get_shape()) != tuple(slots[name].shape):
                raise ValueError(f'DINO weight shape mismatch: {key}')
            mapping[name]=key
        if set(mapping)!=expected:
            raise ValueError(f'Missing DINO weights: {expected-set(mapping)}')
        for name,key in mapping.items():
            value=handle.get_tensor(key)
            with torch.no_grad(): slots[name].copy_(value)
            if not torch.equal(slots[name],value.to(dtype=slots[name].dtype)):
                raise ValueError(f'DINO value mismatch after copy: {key}')
    return dict(tensors=len(mapping),renamed_model_prefix=renamed,all_values_equal=True,
                checkpoint_sha256=sha(Path(path)))


def restore_coordinates(textured, source):
    """Restore center/scale normalization after texturing's internal axis swap."""
    import numpy as np
    vertices = np.asarray(source.vertices, dtype=np.float32)
    lo, hi = vertices.min(0), vertices.max(0)
    center = (lo + hi) / 2
    scale = 0.99999 / float((hi - lo).max())
    textured.vertices = np.asarray(textured.vertices) / scale + center
    return dict(center=center.tolist(), normalization_scale=scale)


def check_texture(textured):
    """Validate texture data without requiring geometry to match its input."""
    import numpy as np
    result = dict(vertices=len(textured.vertices), faces=len(textured.faces))
    if not np.isfinite(textured.vertices).all() or not np.isfinite(textured.visual.uv).all():
        raise ValueError('Nonfinite vertices or UVs')
    for name in ('baseColorTexture', 'metallicRoughnessTexture'):
        texture = getattr(textured.visual.material, name, None)
        if texture is None:
            raise ValueError(f'Missing PBR texture: {name}')
        result[name] = list(texture.size)
    return result


def load_texture_pipeline(model, steps, guidance, record_loading=None):
    """Initialize once inside the isolated texture worker."""
    module = importlib.import_module('duetcrafter.backends.texture_pipeline')
    original_copy = module._copy_safetensors
    def copy_compatible(target, path, prefix):
        if prefix != 'dino_model.':
            return original_copy(target, path, prefix)
        report = load_dinov3_weights(target, path, prefix)
        if record_loading:
            record_loading(report)
    from unittest.mock import patch
    print(f'Texture Euler sampling steps: {steps}; image guidance scale: {guidance}', flush=True)
    module.sample_tex_slat = partial(module.sample_tex_slat, steps=steps, guidance_scale=guidance)
    with patch.object(module, '_copy_safetensors', copy_compatible):
        return module.TexturePipeline.from_pretrained(str(model))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'texture_config.json')
    p.add_argument('--input-dir', type=Path, default=ROOT/'assets/images/decompose/parts')
    p.add_argument('--mesh-dir', type=Path, required=True)
    p.add_argument('--image', type=Path, action='append')
    p.add_argument('--output-dir', type=Path, default=ROOT/'outputs/texture')
    p.add_argument('--run-name')
    p.add_argument('--gpu', default='auto')
    p.add_argument('--steps', type=int, help='Texture Euler sampling steps (default: config steps or 12)')
    p.add_argument('--guidance-scale', type=float, help='Image guidance scale (default: config or 1.0)')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--delivery-config', type=Path)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    steps = a.steps if a.steps is not None else cfg.get('steps', 12)
    if type(steps) is not int or not 1 <= steps <= 1000:
        raise ValueError('Texture steps must be an integer between 1 and 1000')
    cfg['steps'] = steps
    guidance = a.guidance_scale if a.guidance_scale is not None else cfg.get('guidance_scale', 1.0)
    if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not math.isfinite(guidance) or not 0 <= guidance <= 20:
        raise ValueError('Texture guidance scale must be finite and between 0 and 20')
    cfg['guidance_scale'] = float(guidance)
    model = Path(cfg['model_path']).resolve()
    if not model.is_dir():
        raise FileNotFoundError('Local texture model missing')
    blender = shutil.which('blender')
    if not blender:
        raise FileNotFoundError('Blender required for UV unwrap')
    images = [x.resolve() for x in (a.image or sorted(a.input_dir.glob('*.png')))]
    if not images or len({x.stem.casefold() for x in images}) != len(images):
        raise ValueError('Empty or duplicate image stems')
    from PIL import Image
    pairs = []
    for image in images:
        mesh = (a.mesh_dir / (image.stem+'.glb')).resolve()
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        with Image.open(image) as im:
            if im.mode != 'RGBA' or im.getchannel('A').getbbox() is None:
                raise ValueError(f'Expected approved nonempty RGBA: {image}')
        pairs.append(dict(image=str(image), mesh=str(mesh), image_sha256=sha(image), mesh_sha256=sha(mesh)))
    required_free_mib = minimum_free_mib(cfg)
    plan = dict(config=cfg, blender=blender, count=len(pairs), pairs=pairs,
                gpu_min_free_mib=required_free_mib)
    if a.dry_run:
        print(json.dumps(plan, indent=2)); return
    gpu = choose_gpu(a.gpu, min_free_mib=required_free_mib)
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    run_name = a.run_name or datetime.now(timezone.utc).strftime('parts_%Y%m%dT%H%M%SZ')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', run_name):
        raise ValueError('Invalid run-name')
    run = a.output_dir.resolve()/run_name
    run.mkdir(parents=True, exist_ok=False)
    for directory in ('metadata', 'conditioning', 'textures'):
        (run/directory).mkdir()
    shutil.copy2(__file__, run/'metadata/generate_textures.py')
    pipeline_file = Path(__file__).with_name('texture_pipeline.py')
    shutil.copy2(pipeline_file, run/'metadata/texture_pipeline.py')
    state = dict(plan, status='initializing', created_at=now(), pid=os.getpid(), gpu=gpu,
                 run_dir=str(run), pipeline_sha256=sha(pipeline_file), completed=[],initialization_count=1)
    write_json(run/'metadata/run.json', state)
    print(f'Run output: {run}', flush=True)
    os.environ.setdefault('TEXTURE_NATIVE_CACHE', str(run/'native_build'))
    try:
        import torch
        import trimesh
        def record_loading(report):
            state['dinov3_weight_loading'] = report
            write_json(run/'metadata/run.json', state)
        start = time.perf_counter()
        pipeline = load_texture_pipeline(model, steps, guidance, record_loading)
        torch.cuda.synchronize()
        state.update(initialization_seconds=time.perf_counter()-start, status='running')
        write_json(run/'metadata/run.json', state)
        for i, pair in enumerate(pairs, 1):
            stem = Path(pair['image']).stem
            state.update(current=stem, current_started_at=now())
            write_json(run/'metadata/run.json', state)
            print(f'PART {i}/{len(pairs)} START {stem}', flush=True)
            original = trimesh.load(pair['mesh'], force='mesh', process=False)
            start = time.perf_counter()
            from .mesh_delivery import finish_mesh, options_for, generate_checked
            actual = dict(cfg)
            def produce(attempt):
                actual['seed'] = (cfg['seed'] + attempt) % (2**32)
                return pipeline(pair['image'], pair['mesh'], blender_path=blender,
                                **{k:actual[k] for k in ('voxel_resolution','texture_size','num_faces','seed')})
            normalization = {}
            def finalize(output, source_mesh=original):
                normalization.update(restore_coordinates(output.mesh, source_mesh))
                return finish_mesh(output.mesh, run/f'{stem}.glb', 'texture', options_for(a.delivery_config, stem))
            output, (loaded, delivery) = generate_checked(produce, finalize, run/f'{stem}.glb')
            validation = export_validation = delivery['validation']
            if sha(Path(pair['mesh'])) != pair['mesh_sha256'] or sha(Path(pair['image'])) != pair['image_sha256']:
                raise ValueError('Source input changed during texturing')
            output.image.save(run/'conditioning'/f'{stem}.png')
            for key, suffix in [('baseColorTexture','basecolor'),('metallicRoughnessTexture','metallic_roughness')]:
                getattr(loaded.visual.material,key).save(run/'textures'/f'{stem}_{suffix}.png')
            record = dict(pair, output=str(run/f'{stem}.glb'), model=str(model), parameters=actual,
                          normalization=normalization, texture_validation=validation,
                          export_validation=export_validation, timings=output.timings,
                          wall_seconds=time.perf_counter()-start, completed_at=now(),
                          delivery=str((run/f'{stem}.glb').with_suffix('.delivery.json')))
            write_json(run/f'{stem}.json', record)
            state['completed'].append(stem)
            write_json(run/'metadata/run.json', state)
            print(f'PART {i}/{len(pairs)} DONE {stem} {record["wall_seconds"]:.2f}s', flush=True)
            del output, loaded, finalize, original
        state.update(status='complete', finished_at=now(), current=None)
        write_json(run/'metadata/run.json', state)
    except BaseException:
        state.update(status='failed', error=traceback.format_exc(), failed_at=now())
        write_json(run/'metadata/run.json', state)
        raise


if __name__ == '__main__':
    main()
