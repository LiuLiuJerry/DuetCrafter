"""One isolated process per model, kept alive for every build in a session."""
import multiprocessing
import os
from pathlib import Path
import shutil
import time
import traceback

from ..backends.mesh_delivery import finish_mesh, options_for
from ..harness.hair_orientation import conditioning_mapping
from ..harness.storage import read, write


def _geometry(cfg, settings):
    from ..backends import step1x_worker as mv
    from ..part_view_images import split_part_sheet
    import torch
    cfg, root, model, mapping, matrix = mv.validate_settings(cfg)
    pipeline = mv.load_pipeline(model)
    if pipeline.visual_condition.n_views != 4:
        raise ValueError('Expected four-view conditioning')
    params = dict(settings, smooth=cfg.get('smooth', True), **mv.sampling_options(cfg))

    def generate(folder):
        orientation = read(folder/'views.json')['generation_orientation']
        options = dict(options_for(None, 'geometry'), generation_orientation=orientation)
        part_mapping = conditioning_mapping(mapping, orientation)
        with torch.inference_mode():
            output = mv.call_pipeline(pipeline, split_part_sheet(folder/'views.png'), part_mapping, params)
        output.mesh.apply_transform(matrix)
        finish_mesh(output.mesh, folder/'geometry.glb', 'geometry', options)
    return generate


def _texture(cfg, settings):
    import trimesh
    from ..backends.texture_worker import load_texture_pipeline, restore_coordinates, check_texture
    blender = shutil.which('blender')
    if not blender:
        raise FileNotFoundError('Blender required for UV unwrap')
    pipeline = load_texture_pipeline(Path(cfg['model_path']).resolve(), cfg.get('steps', 12),
                                     cfg.get('guidance_scale', 1.0))
    params = {k: cfg[k] for k in ('voxel_resolution', 'texture_size', 'num_faces', 'seed')}

    def generate(folder):
        mesh = folder/'geometry.glb'
        output = pipeline(str(folder/'front.png'), str(mesh), blender_path=blender, **params)
        restore_coordinates(output.mesh, trimesh.load(mesh, force='mesh', process=False))
        check_texture(output.mesh)
        finish_mesh(output.mesh, folder/'textured.glb', 'texture', options_for(None, 'texture'))
    return generate


def _worker(pipe, stage, gpu, config, settings, log):
    # Native CUDA extensions may also write to fd 1. Keep the agent channel clean.
    with log.open('a', buffering=1) as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        os.environ.update(CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        if stage == 'texture':
            os.environ.setdefault('TEXTURE_NATIVE_CACHE', str(log.parent/'texture_native'))
        try:
            started = time.monotonic()
            import torch
            generate = (_geometry if stage == 'geometry' else _texture)(config, settings)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            pipe.send(dict(pid=os.getpid(), gpu=gpu, initialization_seconds=time.monotonic()-started))
        except Exception:
            pipe.send(dict(error=traceback.format_exc()))
            return
        while True:
            try:
                folder = pipe.recv()
            except EOFError:
                return
            if folder is None:
                return
            try:
                started = time.monotonic()
                generate(folder)
                torch.cuda.synchronize()
                pipe.send(dict(seconds=time.monotonic()-started, pid=os.getpid()))
            except Exception:
                pipe.send(dict(error=traceback.format_exc()))
            torch.cuda.empty_cache()


class ResidentModels:
    def __init__(self, directory, models, gpu='auto', texture_gpu=None):
        from ..backends.worker_utils import choose_gpu
        from ..backends.step1x_worker import minimum_free_mib
        from ..backends.texture_worker import minimum_free_mib as texture_minimum
        settings = models['settings']
        geometry_min = minimum_free_mib(settings['num_tokens'], settings['mesh_resolution'])
        texture_min = texture_minimum(models['texture'])
        first = choose_gpu(gpu, min_free_mib=geometry_min)
        second = choose_gpu(texture_gpu or first['uuid'], min_free_mib=texture_min)
        if first['uuid'] == second['uuid'] and first['free_mib'] < geometry_min + texture_min:
            raise RuntimeError('Insufficient room for both resident models. Specify a second --texture-gpu.')
        directory.mkdir(parents=True, exist_ok=True)
        self.workers = {}
        self.initialization = {}
        self.gpu = first['uuid']
        context = multiprocessing.get_context('spawn')
        try:
            for stage, device in [('geometry', first), ('texture', second)]:
                pipe, child = context.Pipe()
                process = context.Process(target=_worker, args=(child, stage, device['uuid'],
                    models[stage], settings, directory/(stage+'.log')))
                process.start()
                child.close()
                self.workers[stage] = (pipe, process)
            for stage in self.workers:
                self.initialization[stage] = self._receive(stage)
            write(directory/'initialization.json', self.initialization)
        except BaseException:
            self.close()
            raise

    def _receive(self, stage):
        try:
            response = self.workers[stage][0].recv()
        except EOFError as error:
            raise RuntimeError(f'{stage} worker exited. Check {stage}.log') from error
        if 'error' in response:
            raise RuntimeError(response['error'])
        return response

    def generate(self, stage, folder):
        self.workers[stage][0].send(folder)
        return self._receive(stage)

    def close(self):
        for pipe, process in self.workers.values():
            try:
                pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
            pipe.close()
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        self.workers.clear()
