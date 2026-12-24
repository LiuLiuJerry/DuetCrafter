"""Mechanical validation and worker render caches for the current run."""
from copy import deepcopy
from pathlib import Path
from .storage import sha

IMAGE_KEYS = ('geo', 'textured', 'reference', 'comparison', 'geo_four_views', 'textured_four_views')


def image_paths(record):
    return [*(record[k] for k in IMAGE_KEYS if k in record),
            *(p for row in record.get('views', {}).values() for p in row.values())]

def remember_validation(store, source, validation, *, textured):
    if Path(source).suffix.lower() != '.glb':return validation
    checksum = sha(source)
    with store.transaction() as state:
        state.setdefault('asset_integrity', {}).setdefault(checksum, {})[str(bool(textured))] = validation
    return validation


def stored_validation(store, checksum, *, textured):
    records = store.state().get('asset_integrity', {}).get(checksum, {})
    validation = records.get('True') or (None if textured else records.get('False'))
    return deepcopy(validation) if validation and 'faces' in validation else None


def remember_worker_delivery(store, pid, source, delivery):
    """Install already verified worker evidence, without parsing or rendering."""
    from ..backends.mesh_delivery import preview_record
    from ..render.cache import publish, MODEL_FILES, model_descriptor
    record = preview_record(source, delivery)
    origin = Path(source).parent / delivery['preview_directory']
    cached = publish(source, model_descriptor(source, delivery['options']['renderer'], delivery['options']['render_size']),
                     {name: origin/(pid+'_'+name) for name in MODEL_FILES})
    if cached['status'] != 'saved':raise ValueError('Cannot persist delivered preview cache: '+str(cached))
    record.update(worker_delivery=True, worker_preview_directory=str(origin.relative_to(store.root)),
                  integrity_reused=True)
    return record
