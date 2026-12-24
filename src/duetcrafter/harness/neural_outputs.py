"""Keep completed neural assets outside process caches, without changing review state."""
import os
from pathlib import Path
import shutil
import tempfile
import uuid

from .storage import lock, read, sha, write


def copy_bundle(destination, files, metadata):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, source in files.items():
        shutil.copyfile(source, destination / name)
        hashes[name] = sha(destination / name)
    manifest = dict(metadata, files={name: name for name in files}, file_sha256=hashes)
    write(destination / 'generation.json', manifest)
    return manifest


def publish_bundle(work, output, source_id, files, metadata):
    """Atomically replace one completed source; other sources and tmp stay intact."""
    work, output = Path(work), Path(output)
    if output.resolve() / 'tmp' != work.resolve():
        raise ValueError('Neural outputs require a managed run directory')
    target = output / 'neural_parts' / source_id
    with lock(work / '.neural-publication.lock'):
        previous = target / 'generation.json'
        if previous.is_file():
            saved = read(previous)
            if (all(saved.get(k) == v for k, v in metadata.items())
                    and set(saved.get('files', {})) == set(files)
                    and all((target / name).is_file() for name in files)
                    and all(saved.get('file_sha256', {}).get(name) == sha(path) for name, path in files.items())):
                return target
        with tempfile.TemporaryDirectory(prefix='neural-output-', dir=work) as temporary:
            stage = Path(temporary) / source_id
            copy_bundle(stage, files, metadata)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                backup = work / 'publication_previous' / uuid.uuid4().hex / source_id
                backup.parent.mkdir(parents=True)
                os.replace(target, backup)
            os.replace(stage, target)
    return target


def classic_files(root, part, geometry, textured):
    files = {'textured.glb': Path(root) / textured}
    if geometry:
        files['geometry.glb'] = Path(root) / geometry
    views = getattr(part, 'model_views', {}) or {
        view: row.image for view, row in getattr(part, 'views', {}).items() if row.image}
    for view, image in views.items():
        files[view + '.png'] = Path(root) / image
    sheet = (getattr(part, 'model_view_sheet', None) or getattr(part, 'image_view_sheet', None)
             or getattr(part, 'image_four_views', None))
    if sheet:
        files['views.png'] = Path(root) / sheet
    return files


def publish_classic_sources(store, parts, geometry, sources):
    output = store.state().get('output_directory')
    if not output:
        return
    for part in parts:
        if part.backend not in ('step1x', 'asset'):
            continue
        publish_bundle(store.root, output, part.id,
                       classic_files(store.root, part, geometry[part.id], sources[part.id]),
                       dict(id=part.id, generation_orientation=part.generation_orientation))
