"""Project-owned dual isosurface extraction; shared Step1X decoded latents.

The pipeline still denoises and decodes once. An instance-local extraction hook
consumes those decoded latents for both surfaces. Resolution counts cells,
not samples: a 64-cell cage has 65 samples on each axis. The model field is
negative-SDF-like logits, not a calibrated metric signed distance.
"""
from itertools import product
from types import MethodType
import time

import numpy as np


def bounds_array(bounds):
    if np.isscalar(bounds):
        bounds = [-float(bounds)] * 3 + [float(bounds)] * 3
    box = np.asarray(bounds, dtype=np.float64)
    if box.shape != (6,) or not np.isfinite(box).all() or np.any(box[3:] <= box[:3]):
        raise ValueError('Expected finite, increasing 3D bounds')
    return box


def dense_cage_field(latents, geo_decoder, processor, bounds, resolution):
    """Sample exact grid in spatial blocks using upstream attention semantics.

Each block resets top-k selection, just as the upstream coarse-grid decoder
does. This is a new field query, not another diffusion or VAE decode pass.
"""
    import torch
    if latents.shape[0] != 1:
        raise ValueError('Dual extraction currently requires one object per call')
    box = bounds_array(bounds)
    axes = [torch.linspace(float(lo), float(hi), resolution + 1, device=latents.device,
                           dtype=torch.float32) for lo, hi in zip(box[:3], box[3:])]
    chunks = np.array_split(np.arange(resolution + 1), min(4, resolution + 1))
    field = torch.empty((resolution + 1,) * 3, device=latents.device, dtype=torch.float32)
    geo_decoder.set_cross_attention_processor(processor)
    for ix, iy, iz in product(chunks, repeat=3):
        slices = tuple(slice(int(a[0]), int(a[-1]) + 1) for a in (ix, iy, iz))
        queries = torch.stack(torch.meshgrid(*(a[s] for a, s in zip(axes, slices)),
                                            indexing='ij'), dim=-1).reshape(1, -1, 3)
        processor.topk = True
        logits = geo_decoder(queries=queries, latents=latents)
        field[slices] = -logits.reshape(len(ix), len(iy), len(iz)).float()
    if not bool(torch.isfinite(field).all()):
        raise ValueError('Nonfinite values in dense cage field')
    return field.cpu().numpy()


def cage_from_field(field, bounds, level):
    """Dense Lewiner marching cubes; preserve all components and original shape."""
    from skimage.measure import marching_cubes
    import trimesh
    field = np.asarray(field, dtype=np.float32)
    box = bounds_array(bounds)
    if field.ndim != 3 or min(field.shape) < 2 or not np.isfinite(field).all():
        raise ValueError('Expected a finite 3D cage field')
    if not np.isfinite(level) or not float(field.min()) < level < float(field.max()):
        raise ValueError('Cage level does not cross the sampled field')
    vertices, faces, _, _ = marching_cubes(field, level=float(level), allow_degenerate=False,
                                         gradient_direction='descent')
    vertices = vertices / (np.asarray(field.shape) - 1) * (box[3:] - box[:3]) + box[:3]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    boundary = np.concatenate([field[0].ravel(), field[-1].ravel(), field[:, 0].ravel(),
                               field[:, -1].ravel(), field[:, :, 0].ravel(), field[:, :, -1].ravel()])
    return mesh, dict(field_min=float(field.min()), field_max=float(field.max()),
                      boundary_min=float(boundary.min()),
                      boundary_all_outside=bool(np.all(boundary > level)),
                      watertight=bool(mesh.is_watertight), winding_consistent=bool(mesh.is_winding_consistent))


class DualGeometryExtractor:
    def __init__(self, upstream, resolution=64, level=0.1):
        if isinstance(resolution, bool) or int(resolution) != resolution or not 4 <= resolution <= 256:
            raise ValueError('Cage resolution must be an integer in [4, 256]')
        if not np.isfinite(level):
            raise ValueError('Cage level must be finite')
        self.upstream = upstream
        self.resolution, self.level = int(resolution), float(level)
        self.cage = self.field = self.record = None

    def install(self, vae):
        hook = self
        def extract(instance, latents, bounds=1.05, mc_level=0.0, octree_resolution=1024):
            return hook.extract(instance, latents, bounds, mc_level, octree_resolution)
        vae.extract_geometry = MethodType(extract, vae)
        return self

    def extract(self, vae, latents, bounds, mc_level, octree_resolution):
        import torch
        def sync():
            if latents.is_cuda:
                torch.cuda.synchronize(latents.device)
        self.cage = self.field = self.record = None
        sync()
        start = time.perf_counter()
        grid, _, _, _ = vae.volume_decoder(latents, vae.geo_decoder, bounds=bounds,
                                           mc_level=mc_level, octree_resolution=octree_resolution,
                                           enable_pbar=True)
        grid.neg_()
        sync()
        volume_done = time.perf_counter()
        actual = int(grid.shape[-1]) - 1
        if tuple(grid.shape[-3:]) != (actual + 1,) * 3:
            raise ValueError('Expected cubic main extraction grid')
        # Upstream rounds octree sizes (1024 -> 1008). Both surfaces must use
        # actual cell counts to occupy the same model coordinate frame.
        meshes = self.upstream.CubvhExtractor()(grid, mc_level=mc_level, bounds=bounds,
                                                octree_resolution=actual)
        if not meshes or any(m is None or not len(m.faces) for m in meshes):
            raise ValueError('Empty main mesh from extraction')
        del grid
        sync()
        mesh_done = time.perf_counter()
        self.field = dense_cage_field(latents, vae.geo_decoder, vae.volume_decoder.processor,
                                      bounds, self.resolution)
        sync()
        field_done = time.perf_counter()
        self.cage, checks = cage_from_field(self.field, bounds, self.level)
        end = time.perf_counter()
        vae.extract_stages = dict(volume_decoder=volume_done - start, extractor=mesh_done - volume_done,
                                 cage_field=field_done - mesh_done, cage_extractor=end - field_done)
        self.record = dict(resolution=self.resolution, grid_shape=list(self.field.shape), level=self.level,
                           bounds=bounds_array(bounds).tolist(), field_convention='negative model logits',
                           level_is_metric_distance=False, main_requested_resolution=octree_resolution,
                           main_actual_resolution=actual, coordinates='actual grid cells, shared model bounds',
                           shared_decoded_latents=True, additional_denoise_calls=0, additional_vae_decode_calls=0,
                           timings=dict(vae.extract_stages), **checks)
        return meshes

    def export(self, directory, part_id, matrix):
        from pathlib import Path
        from ..harness.storage import sha, write
        if self.cage is None or self.record is None:
            raise RuntimeError('No cage extracted for this inference')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        cage = self.cage.copy()
        cage.apply_transform(matrix)
        files = {}
        for suffix in ('ply', 'obj'):
            path = directory / (part_id + '_cage.' + suffix)
            cage.export(path)
            files[suffix] = dict(path=str(path), sha256=sha(path))
        field_path = directory / (part_id + '_field.npz')
        np.savez_compressed(field_path, field=self.field, bounds=self.record['bounds'],
                            mesh_to_harness=np.asarray(matrix), level=self.level)
        files['field'] = dict(path=str(field_path), sha256=sha(field_path))
        record = dict(self.record, files=files, vertices=len(cage.vertices), faces=len(cage.faces),
                      mesh_to_harness=np.asarray(matrix).tolist(), status='candidate_not_assembly_validated')
        write(directory / (part_id + '_cage.json'), record)
        return record
