"""Offline Step1X-3D four-view inference using the bundled implementation.

Use approved input alpha with the upstream crop/white-composite/pad geometry.
The pipeline's actual returned conditioning images are saved per named view.
"""
import argparse
import importlib
import os
from pathlib import Path
import time
import traceback

import numpy as np
from PIL import Image

from .contracts import STEP1X_MIN_FREE_MIB, MULTIVIEW_PREPROCESSING
from .local import ModelIntegrityError,resource_failure
from .worker_utils import choose_gpu
from ..harness.storage import read, write, sha
from ..multiview import four_keys
from ..part_view_images import prepare_part_sheet, save_native_views

MODEL_ORDER = ('front', 'right', 'back', 'left')
BACKEND = 'step1x'
PIPELINE_MODULE = 'duetcrafter.backends.step1x_pipeline'
PIPELINE_CLASS = 'Step1X3DMVSMDPipeline'
SAMPLING_OVERRIDES = {'num_inference_steps', 'guidance_scale', 'guidance_interval'}


def geometry_config(model_path):
    """Geometry runs use the bundled implementation and local checkpoint only."""
    return dict(model_path=str(Path(model_path).expanduser().resolve(strict=True)), smooth=True)


def sampling_options(cfg):
    stale = SAMPLING_OVERRIDES & cfg.keys()
    if stale:
        raise ValueError(f'Four-step SMD does not accept teacher sampling settings: {sorted(stale)}')
    return {}


def load_pipeline(model):
    from .step1x_pipeline import Step1X3DMVSMDPipeline
    return Step1X3DMVSMDPipeline.from_pretrained(str(model))


def minimum_free_mib(num_tokens, mesh_resolution, *, with_cage=False):
    """Keep the conservative budget until this Step1X profile is measured."""
    return STEP1X_MIN_FREE_MIB


def load_native_views(job, directory):
    """Reproduce stored 518px views from the original sheet and verify exact pixels."""
    four_keys(job['views']);images={}
    for view,row in job['views'].items():
        if sha(row['path'])!=row['sha256']:raise ValueError('Model input changed: '+view)
        with Image.open(row['path']) as image:
            if image.mode!='RGBA' or image.getchannel('A').getbbox() is None:
                raise ValueError('Actual approved alpha is required: '+view)
            images[view]=image.copy()
    record=dict(source='legacy_individual_views',native_sizes={v:list(im.size) for v,im in images.items()})
    if job.get('sheet'):
        row=job['sheet']
        if sha(row['path'])!=row['sha256']:raise ValueError('Model input sheet changed')
        crops,processing=prepare_part_sheet(row['path'])
        for v in images:
            if not np.array_equal(np.asarray(images[v]),np.asarray(crops[v])):
                raise ValueError('Prepared sheet quadrant differs from reviewed stored view: '+v)
        images=crops
        record.update(source='generated_2x2_sheet',sheet=row,**processing,
                      native_views=save_native_views(crops,directory))
    return images,record


def validate_config(config):
    return validate_settings(read(config))


def validate_settings(cfg):
    allowed = {'model_path', 'smooth', 'view_mapping', 'mesh_to_harness'}
    sampling_options(cfg)
    if set(cfg) - allowed:
        raise ValueError(f'Unsupported Step1X geometry settings: {sorted(set(cfg) - allowed)}')
    root = Path(__file__).resolve().parent
    model = Path(cfg['model_path']).expanduser().resolve(strict=True)
    index_config = read(model / 'model_index.json')
    if (index_config.get('_class_name') != 'Image2VecsetSMDPipeline'
            or index_config.get('transformer', [None, None])[1] != 'Step1X3DDiT1D'
            or index_config.get('vae', [None, None])[1] != 'Step1X3DAutoencoder'):
        raise ValueError('Expected a Step1X-3D SMD checkpoint with Step1X DiT and VAE')
    info = read(model / 'model_info.json')
    if info.get('student_sample_steps') != 4 or info.get('pipeline_type') != 'Image2VecsetSMDPipeline':
        raise ValueError('Expected a four-step Step1X SMD checkpoint')
    for rel in ('transformer/config.json', 'scheduler/scheduler_config.json', 'vae/config.json'):
        if not (model / rel).is_file():
            raise FileNotFoundError(model / rel)
    module = root / 'step1x_pipeline.py'
    definition = model / 'visual_condition/config.json'
    index = model / 'transformer/diffusion_pytorch_model.safetensors.index.json'
    required = [module, definition, model / 'model_index.json',
                model / 'vae/diffusion_pytorch_model.safetensors',
                model / 'visual_condition/diffusion_pytorch_model.safetensors']
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if index.is_file():
        weight_map = read(index).get('weight_map', {})
        if not weight_map or 'dit_model.sobol_ot_xyz' not in weight_map:
            raise ValueError('Missing Step1X transformer shard map / Sobol positions')
        for filename in set(weight_map.values()):
            if not (model / 'transformer' / filename).is_file():
                raise FileNotFoundError(model / 'transformer' / filename)
    else:
        from safetensors import safe_open
        weights = model / 'transformer/diffusion_pytorch_model.safetensors'
        if not weights.is_file():
            raise FileNotFoundError(weights)
        with safe_open(weights, framework='np') as handle:
            if 'dit_model.sobol_ot_xyz' not in handle.keys():
                raise ValueError('Missing Step1X transformer Sobol positions')
    condition = read(definition)
    if not isinstance(condition.get('image_size'),int) or condition['image_size']<=0 or condition['image_size']%14:
        raise ValueError('Expected a valid DINO image_size divisible by14 in model config')
    if (condition.get('n_views') != 4 or not condition.get('encode_camera')
            or condition.get('camera_embeds_type') != 'index_sincos'
            or any(condition.get(k, False) for k in ('encode_ccm', 'encode_normal', 'require_mask'))):
        raise ValueError('Expected four-view index_sincos conditioning without CCM, normals or required masks')
    mapping = cfg.get('view_mapping', {v: v for v in MODEL_ORDER})
    four_keys(mapping)
    if set(mapping.values()) != set(MODEL_ORDER):
        raise ValueError('View mapping must be an explicit four-view permutation')
    matrix = np.asarray(cfg.get('mesh_to_harness', np.eye(4)), float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3))
            or np.linalg.det(matrix[:3, :3]) < 0):
        raise ValueError('mesh_to_harness must be a rigid orientation transform')
    return cfg, root, model, mapping, matrix


def call_pipeline(pipeline, images, mapping, parameters):
    """Use explicit camera names in the Step1X front/right/back/left order."""
    four_keys(images)
    return pipeline(**{'image_' + view: images[mapping[view]] for view in MODEL_ORDER}, **parameters)


def save_conditioning(images, directory, mapping):
    if not isinstance(images, (list, tuple)) or len(images) != 4:
        raise ValueError('Step1X-3D must return four actual conditioning images')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    rows = {}
    for view, image in zip(MODEL_ORDER, images):
        if not isinstance(image, Image.Image) or image.mode != 'RGBA' or image.getchannel('A').getbbox() is None:
            raise ValueError('Missing actual RGBA conditioning image: ' + view)
        path = directory / (mapping[view] + '.png')
        image.save(path)
        rows[mapping[view]] = dict(path=str(path), sha256=sha(path))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--run-name', default='result')
    parser.add_argument('--gpu', default='auto')
    parser.add_argument('--num-tokens', type=int, choices=[4096, 8192, 16384, 32768], default=4096)
    parser.add_argument('--mesh-resolution', type=int, choices=[256, 512, 768, 1024, 1280, 1536], default=1024)
    parser.add_argument('--num-faces', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--delivery-config', type=Path)
    parser.add_argument('--continue-on-error', action='store_true', help='Keep one loaded pipeline after individual inference failures')
    parser.add_argument('--with-cage', action='store_true', help='Extract a cage from the same decoded latents')
    parser.add_argument('--cage-resolution', type=int, default=64, help='Cage grid cells per axis')
    parser.add_argument('--cage-level', type=float, default=0.1)
    args = parser.parse_args()
    cfg, root, model, mapping, matrix = validate_config(args.config)
    cage_hook = None
    if args.with_cage:
        from .step1x_geometry import DualGeometryExtractor
        cage_hook = DualGeometryExtractor(None, args.cage_resolution, args.cage_level)
    if args.num_faces < 1:
        raise ValueError('Invalid Step1X face count')
    parameters = dict(num_tokens=args.num_tokens, mesh_resolution=args.mesh_resolution,
                      num_faces=args.num_faces, seed=args.seed, smooth=bool(cfg.get('smooth', True)),
                      **sampling_options(cfg))
    required_free_mib = minimum_free_mib(args.num_tokens, args.mesh_resolution, with_cage=args.with_cage)
    directory = args.output_dir.resolve()
    jobs = read(directory / 'multiview_jobs.json')
    if not jobs or len({job['id'] for job in jobs}) != len(jobs):
        raise ValueError('Expected nonempty jobs with unique part IDs')
    inputs = {};input_records={};image_size=read(model/'visual_condition/config.json')['image_size']
    for job in jobs:
        inputs[job['id']],input_records[job['id']]=load_native_views(job,directory/'native_split'/job['id'])
    out = directory / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    module_file = root / 'step1x_pipeline.py'
    metadata = dict(backend=BACKEND, source_root=str(root), model_path=str(model),
                    pipeline=PIPELINE_CLASS, source_sha256=sha(module_file),
                    config_sha256=sha(args.config), condition_config_sha256=sha(model / 'visual_condition/config.json'),
                    jobs=jobs, model_view_order=list(MODEL_ORDER), view_mapping=mapping,
                    mesh_to_harness=matrix.tolist(), parameters=parameters,
                    input_preprocessing=MULTIVIEW_PREPROCESSING[BACKEND],
                    encoder_image_size=[image_size,image_size],native_inputs=input_records,
                    has_generated_texture=False, dry_run=args.dry_run, status='validated', completed=[],failed={},
                    initialization_count=0,continue_on_error=args.continue_on_error,
                    gpu_min_free_mib=required_free_mib)
    metadata['student_sample_steps'] = 4
    if cage_hook is not None:
        metadata['cage'] = dict(resolution=cage_hook.resolution, level=cage_hook.level)
    metadata_path = directory / 'metadata/run.json'
    write(metadata_path, metadata)
    if args.dry_run:
        return
    try:
        gpu = choose_gpu(args.gpu, min_free_mib=required_free_mib)
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import torch
        start = time.monotonic()
        metadata.update(status='loading', gpu=gpu,initialization_count=1)
        write(metadata_path, metadata)
        print('Loading Step1X-3D', model, flush=True)
        pipeline = load_pipeline(model)
        if cage_hook is not None:
            cage_hook.upstream = importlib.import_module(PIPELINE_MODULE)
            cage_hook.install(pipeline.vae)
        if len(pipeline.smd_segments) != metadata['student_sample_steps']:
            raise ModelIntegrityError('Loaded sampling schedule disagrees with the SMD checkpoint')
        if pipeline.visual_condition.n_views != 4:
            raise ValueError('Loaded pipeline is not a four-view model')
        torch.cuda.synchronize()
        metadata.update(initialization_seconds=time.monotonic() - start, status='running')
        write(metadata_path, metadata)
        for job in jobs:
            pid = job['id']
            try:
                start = time.monotonic()
                job_parameters=dict(parameters,seed=job.get('seed',parameters['seed']))
                target = out / (pid + '.glb')
                from .mesh_delivery import finish_mesh, options_for, generate_checked
                from ..harness.hair_orientation import HAIR, conditioning_mapping, restore_matrix
                options = options_for(args.delivery_config, pid)
                orientation = options['generation_orientation']
                part_mapping = conditioning_mapping(mapping, orientation)
                def produce(attempt):
                    job_parameters['seed'] = (job.get('seed', parameters['seed']) + attempt) % (2**32)
                    with torch.inference_mode():
                        output = call_pipeline(pipeline, inputs[pid], part_mapping, job_parameters)
                    torch.cuda.synchronize()
                    return output
                def finalize(output):
                    mesh = output.mesh
                    if mesh is None or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
                        raise ValueError('Step1X-3D returned invalid geometry')
                    mesh.apply_transform(matrix)
                    return finish_mesh(mesh, target, 'geometry', options)
                output, (mesh, delivery) = generate_checked(produce, finalize, target)
                processed = save_conditioning(output.image, directory / 'conditioning' / pid, part_mapping)
                for row in processed.values():
                    with Image.open(row['path']) as prepared:
                        if prepared.size!=(image_size,image_size):raise ValueError('Conditioning canvas does not match encoder image_size')
                if (sha(module_file) != metadata['source_sha256']
                        or any(sha(row['path']) != row['sha256'] for row in job['views'].values())
                        or (job.get('sheet') and sha(job['sheet']['path'])!=job['sheet']['sha256'])):
                    raise ModelIntegrityError('Bundled inference source or input changed during inference')
                record = dict(mesh=str(target), mesh_sha256=sha(target), backend=BACKEND, pipeline=PIPELINE_CLASS,
                              model_path=str(model), source_sha256=metadata['source_sha256'],
                              views=job['views'], preprocessed_views=processed,
                              input_preprocessing=metadata['input_preprocessing'],
                              native_input=input_records[pid],encoder_image_size=[image_size,image_size],
                              model_view_order=list(MODEL_ORDER), view_mapping=part_mapping,
                              mesh_to_harness=matrix.tolist(), parameters=job_parameters,
                              faces=len(mesh.faces), vertices=len(mesh.vertices), timings=output.timings,
                              wall_seconds=time.monotonic() - start, has_generated_texture=False, gpu=gpu)
                record['delivery'] = str(target.with_suffix('.delivery.json'))
                if cage_hook is not None:
                    cage_matrix = restore_matrix() @ matrix if orientation == HAIR else matrix
                    record['cage'] = cage_hook.export(directory / 'cages', pid, cage_matrix)
                    record['wall_seconds'] = time.monotonic() - start
                write(out / (pid + '.json'), record)
                metadata['completed'].append(pid)
                write(metadata_path, metadata)
                print('STEP1X DONE', pid, flush=True)
            except Exception as exc:
                failure=dict(part_id=pid,error=repr(exc),traceback=traceback.format_exc(),
                             wall_seconds=time.monotonic()-start,parameters=job_parameters)
                metadata['failed'][pid]=failure
                write(out/(pid+'.error.json'),failure)
                write(metadata_path,metadata)
                if not args.continue_on_error or isinstance(exc,(OSError,ModelIntegrityError)) or resource_failure(failure['traceback']):
                    raise
                print('STEP1X FAILED',pid,repr(exc),flush=True)
        metadata['status'] = 'complete_with_errors' if metadata['failed'] else 'complete'
        write(metadata_path, metadata)
    except BaseException as exc:
        metadata.update(status='failed', error=repr(exc),traceback=traceback.format_exc())
        write(metadata_path, metadata)
        raise


if __name__ == '__main__':
    main()
