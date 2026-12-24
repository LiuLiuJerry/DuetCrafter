"""Canonical neural meshes and conditioning images selected by a lightweight build."""
from pathlib import Path

from ..harness.neural_outputs import copy_bundle, publish_bundle
from ..harness.storage import sha

FILES = ('views.png', 'front.png', 'back.png', 'left.png', 'right.png',
         'geometry.glb', 'textured.glb')


def source_files(root, record):
    folder = Path(root) / 'cache' / record['id'] / record['key'] / record['version']
    if sha(folder / 'textured.glb') != record['sha256']:
        raise ValueError('Neural source changed before export: ' + record['id'])
    return {name: folder / name for name in FILES}


def source_metadata(record):
    return {key: record[key] for key in ('id', 'key', 'version', 'sha256', 'generation_orientation')}


def export_source(root, state, record):
    return publish_bundle(root, state['output_directory'], record['id'],
                          source_files(root, record), source_metadata(record))


def stage_sources(root, records, stage):
    (Path(stage) / 'neural_parts').mkdir()
    sources = {}
    for record in records:
        name = record['id']
        if name in sources:
            continue
        folder = Path('neural_parts') / name
        copy_bundle(Path(stage) / folder, source_files(root, record), source_metadata(record))
        sources[name] = dict(directory=str(folder), geometry=str(folder / 'geometry.glb'),
                             mesh=str(folder / 'textured.glb'), views=str(folder / 'views.png'),
                             generation=str(folder / 'generation.json'),
                             single_views={view: str(folder / (view + '.png'))
                                           for view in ('front', 'back', 'left', 'right')})
    return sources
