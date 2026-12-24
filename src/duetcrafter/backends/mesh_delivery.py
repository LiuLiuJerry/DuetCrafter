"""Finish each native part in its worker; consumers verify receipts, not meshes."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import time
import traceback

import numpy as np

from ..harness.storage import read, write, sha

CONTRACT = 'worker_mesh_delivery_v1'


class DeliveryError(ValueError):
    """Missing, failed or stale part delivery; regenerate only this part."""


def options_for(config, part_id):
    return read(config)[part_id] if config else dict(
        renderer='cuda', render_size=640, floater_area_ratio=.01,
        face_limit=None, generation_orientation='standard', fingerprint=None,
        reference=None)


def generate_checked(produce, finalize, target):
    """A content/check failure gets one retry with the already loaded pipeline.

    Resource and I/O errors escape to the harness's existing recovery policy.
    Each failed attempt keeps its traceback; no successful sibling is replayed.
    """
    from ..harness.artifact_sequence import next_directory
    for attempt in range(2):
        output = produce(attempt)
        try:
            return output, finalize(output)
        except ValueError as exc:
            evidence = next_directory(Path(target).parent / (Path(target).stem + '_failures'))
            write(evidence/'failure.json', dict(attempt=attempt+1, error=str(exc),
                                               traceback=traceback.format_exc()))
            if attempt:
                raise DeliveryError('Part validation/render delivery failed after two attempts: '+str(exc)) from exc


def reduce_geometry(mesh, face_limit):
    """The same conservative pre-UV reduction used by imported geometry."""
    import trimesh
    from ..geometry.postprocess import MIN_FACE_AREA
    before = len(mesh.faces)
    attempts = []
    if face_limit is not None and before > face_limit:
        geometry = trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)
        geometry.merge_vertices()
        was_closed = bool(geometry.is_watertight)
        for aggression in (7, 5):
            reduced = geometry.simplify_quadric_decimation(face_count=face_limit, aggression=aggression)
            valid = (0 < len(reduced.faces) <= face_limit and np.isfinite(reduced.vertices).all()
                     and np.all(reduced.area_faces >= MIN_FACE_AREA)
                     and (not was_closed or reduced.is_watertight))
            attempts.append(dict(aggression=aggression, faces=len(reduced.faces),
                                 watertight=bool(reduced.is_watertight), passed=bool(valid)))
            if valid:
                mesh = reduced
                break
        else:
            raise ValueError('Simplification failed triangle-count/degeneracy/closure checks after conservative retry')
    return mesh, dict(target_faces=face_limit, before_faces=before, after_faces=len(mesh.faces),
                      simplified=bool(attempts), texture_regeneration_required=bool(attempts),
                      method='trimesh.simplify_quadric_decimation', attempts=attempts)


def finish_mesh(mesh, target, kind, options, *, renderer=None):
    """Publish the receipt last, after final geometry, checks and actual previews.

    Texture export is reloaded once to establish embedded UV/material integrity.
    Geometry and previews share the final in-memory, float32 vertex positions.
    """
    from ..evaluation import mesh_check
    from ..geometry.postprocess import clean_mesh
    from ..render.views import part_previews
    from ..render.cache import model_descriptor
    import trimesh

    started = time.perf_counter()
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = target.with_suffix('.delivery.json')
    receipt_path.unlink(missing_ok=True)
    from ..harness.artifact_sequence import next_directory
    folder = next_directory(target.parent / (target.stem + '_delivery'))
    files = {}
    if mesh is None or not len(mesh.vertices) or not len(mesh.faces):
        raise ValueError('Empty generated mesh')
    if kind == 'geometry':
        raw = folder / 'raw_mesh.glb'
        mesh.export(raw)
        files['raw_mesh'] = raw
    mesh, cleanup = clean_mesh(mesh, options['floater_area_ratio'])
    write(folder / 'postprocess.json', cleanup)
    files['postprocess'] = folder / 'postprocess.json'
    if kind == 'geometry':
        if options.get('generation_orientation') == 'hair_reverse_xz':
            from ..harness.hair_orientation import OPPOSITE, restore_matrix
            matrix = restore_matrix()
            mesh.apply_transform(matrix)
            write(folder / 'generation_orientation.json', dict(
                contract='hair_reverse_xz', matrix=matrix.tolist(), view_mapping=OPPOSITE))
            files['generation_orientation'] = folder / 'generation_orientation.json'
        mesh, simplification = reduce_geometry(mesh, options.get('face_limit'))
        write(folder / 'simplification.json', simplification)
        files['simplification'] = folder / 'simplification.json'
    # GLB serializes positions as float32. Validate and render these exact values.
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32)
    temporary = target.with_name('.' + target.stem + '.tmp.glb')
    mesh.export(temporary)
    if kind == 'texture':
        mesh = trimesh.load(temporary, force='mesh', process=False)
    validation = mesh_check(temporary, textured=kind == 'texture', loaded=mesh)
    if options.get('face_limit') is not None and validation['faces'] > options['face_limit']:
        raise ValueError('Texture output exceeds the triangle limit; preserve its UVs')
    validation['postprocess'] = cleanup
    write(folder / 'validation.json', validation)
    files['validation'] = folder / 'validation.json'
    temporary.replace(target)
    policy = SimpleNamespace(renderer=options['renderer'], render_size=options['render_size'],
                             texture=kind == 'texture')
    spec = SimpleNamespace(policy=policy, decomposition_order=[target.stem])
    previews = folder / 'previews'
    reference = options.get('reference')
    if renderer is None:
        from ..render.raster import configure_gpu
        configure_gpu('0')  # Workers expose only their admitted GPU.
    result = part_previews(spec, {target.stem: target}, previews,
                           {target.stem: reference} if reference else {}, renderer=renderer,
                           loaded={target.stem: mesh}, validations={target.stem: validation},
                           aggregate=False)['parts'][target.stem]
    files.update({'preview:' + p.name: p for p in previews.iterdir() if p.is_file()})
    files['mesh'] = target
    payload = dict(contract=CONTRACT, status='passed', kind=kind, part_id=target.stem,
                   mesh_sha256=sha(target), options=options, validation=validation,
                   preview=result, preview_directory=str(previews.relative_to(target.parent)),
                   render_descriptor=model_descriptor(target, options['renderer'], options['render_size']),
                   visual_acceptance='not_evaluated', seconds=time.perf_counter() - started,
                   files={k: dict(path=str(p.relative_to(target.parent)), sha256=sha(p))
                          for k, p in files.items()})
    write(receipt_path, payload)
    return mesh, payload


def verify_delivery(target, kind, part_id, options=None):
    """No mesh parsing or rendering: bind the receipt to bytes and requested work."""
    from ..render.cache import model_descriptor, MODEL_FILES
    target = Path(target)
    try:
        payload = read(target.with_suffix('.delivery.json'))
        if not isinstance(payload, dict):raise ValueError('Invalid delivery record')
        if (payload.get('contract') != CONTRACT or payload.get('status') != 'passed'
                or payload.get('kind') != kind or payload.get('part_id') != part_id
                or payload.get('mesh_sha256') != sha(target)):
            raise ValueError('Receipt does not match this mesh/part/stage')
        if options is not None and payload['options'] != options:
            raise ValueError('Receipt does not match the requested generation settings')
        settings = payload['options']
        if payload['render_descriptor'] != model_descriptor(target, settings['renderer'], settings['render_size']):
            raise ValueError('Preview implementation or settings changed')
        required = {'mesh', 'validation', 'postprocess', 'preview:part_previews.json'}
        required |= {'preview:' + part_id + '_' + name for name in MODEL_FILES}
        if kind == 'geometry':required |= {'raw_mesh', 'simplification'}
        if not required <= payload['files'].keys():raise ValueError('Incomplete delivery')
        for row in payload['files'].values():
            path = target.parent / row['path']
            if not path.resolve().is_relative_to(target.parent.resolve()) or sha(path) != row['sha256']:
                raise ValueError('Delivered file missing or changed')
        if payload['files']['mesh']['path'] != target.name:
            raise ValueError('Delivery names a different final mesh')
        from ..harness.asset_integrity import image_paths
        root=target.parent/payload['preview_directory']
        if not root.resolve().is_relative_to(target.parent.resolve()):
            raise ValueError('Preview directory must be local')
        for name in image_paths(payload['preview']):
            if Path(name).name!=name:raise ValueError('Preview filenames must be local')
            row=payload['files']['preview:'+name]
            if target.parent/row['path'] != root/name:raise ValueError('Preview record does not match delivered files')
        saved = read(target.parent / payload['files']['validation']['path'])
        if saved != payload['validation'] or payload['preview']['validation'] != saved:
            raise ValueError('Conflicting validation records')
        if kind == 'texture' and not {'baseColorTexture', 'metallicRoughnessTexture'} <= saved.keys():
            raise ValueError('Texture validation is missing')
        if settings.get('face_limit') is not None and saved['faces'] > settings['face_limit']:
            raise ValueError('Mesh exceeds the triangle limit')
        return payload
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DeliveryError(f'Invalid worker delivery for {part_id}: {exc}') from exc


def preview_record(target, payload):
    """Resolve stored preview names without loading a mesh or an image."""
    from ..harness.asset_integrity import IMAGE_KEYS
    record = deepcopy(payload['preview'])
    root = Path(target).parent / payload['preview_directory']
    for key in IMAGE_KEYS:
        if key in record:record[key] = str(root / record[key])
    record['views'] = {v: {k: str(root / p) for k, p in row.items()}
                       for v, row in record['views'].items()}
    return record
