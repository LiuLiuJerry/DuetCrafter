"""Tools visible to a whole-scene script. Cache only canonical neural meshes."""
from copy import deepcopy
from pathlib import Path
import re
import shutil

import numpy as np
import trimesh

from ..assembly.arap_deform import ArapBinding
from ..assembly.vertex_arap import prepare_vertices
from .arap_views import render_arap_views
from ..harness.artifact_sequence import next_directory
from ..harness.hair_orientation import HAIR, is_hair_label
from ..harness.storage import digest, read, sha, write
from ..part_view_images import generation_contract, prepare_part_sheet, save_native_views


NEURAL_SOURCE = 'duetcrafter_neural_source'


def modeling_routes(parts):
    """Track returned mesh ownership even for copies with different output IDs."""
    return {name: 'neural' if mesh.metadata.get(NEURAL_SOURCE) else 'procedural'
            for name, mesh in parts.items()}


def part_id(name):
    if not isinstance(name, str) or not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}', name):
        raise ValueError(f'Invalid part ID {name!r}')
    return name


def arap(mesh, targets=None, fixed=(), iterations=50, *, moving=None, direction=None, magnitude=None,
         views=None, annotations=None):
    """Apply either image annotations or vertex constraints to a copy of the current mesh."""
    if type(iterations) is not int or iterations < 1:
        raise ValueError('ARAP iterations must be a positive integer')
    binding = ArapBinding(mesh)
    if views is not None or annotations is not None:
        from .arap_views import prepare_annotations
        if any(v is not None for v in (targets, moving, direction, magnitude)) or len(fixed):
            raise ValueError('Choose either render annotations or vertex constraints')
        prepared = prepare_annotations(binding, mesh, views, annotations)
    else:
        prepared = prepare_vertices(binding, mesh, targets, fixed, moving=moving,
                                    direction=direction, magnitude=magnitude)
    return binding.solve_prepared(mesh, prepared, iterations)[0]


arap.render = render_arap_views


def arap_for_mode(mode):
    """Bind the configured interface for a script without changing the shared solver."""
    if mode == 'all':
        return arap
    if mode not in ('image_annotation','3d_annotation'):
        raise ValueError(f'Unsupported ARAP mode: {mode}')

    def constrained(mesh, *args, **kwargs):
        if mode == 'image_annotation':
            if (args or set(kwargs)-{'views','annotations','iterations'} or
                    kwargs.get('views') is None or kwargs.get('annotations') is None):
                raise ValueError('ARAP requires arap.render views and pixel annotations only. '
                                 'Use arap(mesh, views=views, annotations=points, iterations=50).')
        elif 'views' in kwargs or 'annotations' in kwargs:
            raise ValueError('ARAP 3d_annotation mode requires vertex constraints')
        return arap(mesh, *args, **kwargs)

    constrained.render = arap.render
    return constrained


class NeuralModeling:
    def __init__(self, root, state, models, image_generator):
        self.root = root
        self.state = state
        self.reference = root/state['reference']
        self.models = models
        self.image_generator = image_generator
        self.identity = digest(dict(reference=state['reference_sha256'], models=state['models']))
        self.memory = {}
        self.begin([])

    def begin(self, regenerate):
        if not isinstance(regenerate, list):
            raise ValueError('regenerate must be a list of neural IDs')
        self.replace = {part_id(k) for k in regenerate}
        self.calls = []
        self.specs = {}

    def __call__(self, name, description, *, is_hair=False):
        part_id(name)
        if not isinstance(description, str) or not description.strip():
            raise ValueError('Describe the neural part and its boundaries')
        if type(is_hair) is not bool:
            raise ValueError('is_hair must be a boolean')
        orientation = HAIR if is_hair or is_hair_label(name) else 'standard'
        # Preserve existing non-hair keys. Old hair caches were conditioned in normal order.
        identity = [self.identity, name, description]
        if orientation == HAIR:
            identity.append(orientation)
        key = digest(identity)
        if self.specs.setdefault(name, key) != key:
            raise ValueError(f'Conflicting descriptions for {name} in one script')
        slot = self.root/'cache'/name/key
        current = slot/'current.json'
        forced = name in self.replace
        record = dict(id=name, key=key, generation_orientation=orientation, stages={})
        if not forced and key in self.memory:
            record['source'] = 'memory'
        elif not forced and current.exists():
            info = read(current)
            path = slot/info['version']/'textured.glb'
            if not path.is_file() or sha(path) != info['sha256']:
                raise ValueError(f'Damaged cache for {name}. Request explicit regeneration.')
            self.memory[key] = (self._load(path), info)
            record['source'] = 'disk'
        else:
            pending = slot/'pending.json'
            if not forced and pending.exists():
                # A texture failure must not discard approved views and completed geometry.
                partial = read(pending)
                folder = slot/partial['version']
                if any(sha(folder/f) != h for f,h in partial['files'].items()):
                    raise ValueError(f'Damaged intermediate cache for {name}. Request regeneration.')
                record['resumed'] = 'texture'
            else:
                folder = next_directory(slot)
                self._request_views(folder, name, description, orientation)
                record['stages']['geometry'] = self.models.generate('geometry', folder)
                files = {f:sha(folder/f) for f in ('views.png','front.png','geometry.glb')}
                write(pending, dict(version=folder.name, files=files))
            record['stages']['texture'] = self.models.generate('texture', folder)
            path = folder/'textured.glb'
            mesh = self._load(path)
            info = dict(version=folder.name, sha256=sha(path))
            write(current, info)
            pending.unlink(missing_ok=True)
            self.memory[key] = (mesh, info)
            self.replace.discard(name)
            record['source'] = 'regenerated' if forced else 'generated'
        mesh, info = self.memory[key]
        self.calls.append(dict(record, **info))
        if record['source'] != 'memory':
            from .artifacts import export_source
            export_source(self.root, self.state, self.calls[-1])
        instance = deepcopy(mesh)
        instance.metadata[NEURAL_SOURCE] = name
        return instance

    @staticmethod
    def _load(path):
        mesh = trimesh.load(path, force='mesh', process=False)
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError('Invalid neural mesh')
        return mesh

    def _request_views(self, folder, name, description, orientation):
        contract = generation_contract()
        contract.pop('submission')
        request = dict(event='four_views', scope='part', id=name, reference=str(self.reference), contract=contract,
            prompt=f'Isolate this single part of the supplied reference: {description}. '
                   'Create one transparent RGBA PNG 2x2 sheet. Top row front (+Z), back (-Z). '
                   'Bottom row seen from -X (front points right), seen from +X (front points left). '
                   'Keep the same geometry, pose, scale, colors and materials. Complete hidden surfaces. '
                   'Center each entire silhouette inside its quadrant. No neighbors, shadows, lines or text.')
        write(folder/'request.json', request)
        sheet = Path(self.image_generator(request))
        shutil.copyfile(sheet, folder/'views.png')
        views, audit = prepare_part_sheet(folder/'views.png')
        save_native_views(views, folder)
        audit['generation_orientation'] = orientation
        write(folder/'views.json', audit)
