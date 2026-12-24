"""Vendor-neutral image attachments selected from the public task projection."""
import base64
from collections import OrderedDict
from copy import deepcopy
import hashlib
import io
from pathlib import Path
from PIL import Image
from .agent_context import image_path, resolve_image_reference

# Only structured image-bearing fields, never prose or internal audit records.
IMAGE_FIELDS = (
    'original', 'references', 'reference_views', 'whole_reference_views', 'whole_scene_views',
    'pose_views', 'local_mesh_views', 'views', 'model_views', 'prefix_views',
    'part_views', 'part_images', 'canonical_images', 'part_image', 'failed_image',
    'previous_image', 'alignment', 'extraction', 'box_reference', 'images',
    'previous_views', 'remaining', 'check_images',
    'scene_views', 'part_colored_views', 'control_plan_views', 'scene_overview',
)
PROSE_FIELDS = {'instructions', 'observations', 'view_observations', 'description',
                'requirements', 'relation', 'name', 'notes', 'reason'}
DELIVERY_INSTRUCTIONS = (
    'The task images are attached directly, each labeled with its context references '
    'and original pixel dimensions. Use the attached images by default; do not call '
    'read_image to load them again. Use read_image only to recover missing/unreadable '
    'attachments or reread permitted additional evidence. It accepts multiple paths. '
    'Attachments preserve the original pixel grid; annotation coordinates refer to '
    'the supplied individual image, never an attachment index or a collage. Explicit '
    'reference crops use their displayed pixel grid and recorded inverse transform. '
    'During assembly, request supplementary camera views through inspect_deformation; '
    'their images are also attached directly.'
)


def _pointer(key):
    return str(key).replace('~', '~0').replace('/', '~1')


def _path(store, value):
    p = Path(value)
    p = (p if p.is_absolute() else store.root/p).resolve()
    if not image_path(str(p)):
        raise ValueError('Image is outside the permitted run image scope')
    if not p.is_relative_to(store.root.resolve()):
        raise ValueError('Image is outside the permitted run image scope')
    return p


def image_catalog(store, context):
    """Map resolved paths to every public semantic role, including image aliases."""
    entries = OrderedDict()
    def visit(value, ref):
        if isinstance(value, dict):
            for key, child in value.items():
                if key not in PROSE_FIELDS:
                    visit(child, ref+'/'+_pointer(key))
        elif isinstance(value, list):
            for i, child in enumerate(value):visit(child, ref+'/'+str(i))
        elif isinstance(value, str) and (value.startswith('@image:') or image_path(value)):
            selected = resolve_image_reference(context, value) if value.startswith('@image:') else value
            p = _path(store, selected)
            entries.setdefault(p, []).append(ref)
    for key in IMAGE_FIELDS:
        if key in context:visit(context[key], '/'+key)
    # Group-check part images are nested beside part identity/prose.
    parts = context.get('parts', [])
    for key, part in (parts.items() if isinstance(parts, dict) else enumerate(parts)):
        if isinstance(part, dict):
            for field in ('image', 'images'):
                if field in part:visit(part[field], '/parts/'+_pointer(key)+'/'+field)
    return entries


def _encode(store, path):
    # Share the run's version-checked content cache with task validation. Recent
    # writes are still read every time to cover coarse filesystem timestamps.
    from .storage import sha
    with store.operation():checksum=sha(path)
    if not hasattr(store, '_image_payload_cache'):
        store._image_payload_cache = OrderedDict()
    cache = store._image_payload_cache
    if checksum in cache:
        cache.move_to_end(checksum)
        return checksum, cache[checksum]
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=checksum:raise ValueError('Image changed during attachment encoding')
    with Image.open(io.BytesIO(raw)) as source:
        source.load()
        size = list(source.size)
        image = source.convert('RGBA' if source.mode in ('RGBA', 'LA') or 'transparency' in source.info else 'RGB')
        image.info.clear()
        buffer = io.BytesIO(); image.save(buffer, format='PNG')
    payload = dict(mime_type='image/png', encoding='base64',
                   original_size=size, delivered_size=size,
                   data=base64.b64encode(buffer.getvalue()).decode('ascii'))
    cache[checksum] = payload
    while len(cache)>1 and sum(len(x['data']) for x in cache.values())>64*1024**2:
        cache.popitem(last=False)
    if len(payload['data'])>64*1024**2:cache.pop(checksum, None)
    return checksum, payload


def encode_images(store, catalog):
    """Attach identical files once while retaining all role/path mappings."""
    images = []; seen = {}
    for path, refs in catalog.items():
        checksum, payload = _encode(store, path)
        if checksum in seen:
            entry = seen[checksum]
            entry['context_refs'].extend(r for r in refs if r not in entry['context_refs'])
            entry['paths'].append(str(path))
        else:
            entry = dict(deepcopy(payload), image_id='image_'+str(len(images)+1),
                         context_refs=list(refs), paths=[str(path)])
            images.append(entry);seen[checksum] = entry
    return images


def attach_request_images(store, request):
    if request is None:return None
    result = deepcopy(request)
    context = result.setdefault('context', {})
    result['images'] = encode_images(store, image_catalog(store, context))
    if result['images']:
        note = DELIVERY_INSTRUCTIONS
        context['instructions'] = context.get('instructions', '')+'\n'+note
    return result


def read_images(store, request, paths):
    """Backup reads only: current task images and its checked inspection outputs."""
    if request is None:raise ValueError('Image reads require a pending request')
    if not isinstance(paths, list) or not 1 <= len(paths) <= 64 or any(not isinstance(p, str) for p in paths):
        raise ValueError('Supply between one and 64 image paths or aliases')
    context = request.get('context', {}); allowed = image_catalog(store, context)
    prefixes = []
    if request['kind'] == 'assembly_contact_regions':
        prefixes.append('contact_inspection:'+request['id']+':')
        prefixes.append('assembly_contact_check:'+request['id']+':')
    if request['kind'] == 'assembly_deform_step':
        prefixes.append('deformation_arap:'+request['id']+':')
    if request['kind'] in {'assembly_fit_adjust', 'assembly_deform_step'}:
        prefixes.append('deformation_inspection:'+request['id']+':')
    if prefixes:
        tasks = store.state().get('tasks', {})
        for key in tasks:
            if not any(key.startswith(prefix) for prefix in prefixes):continue
            task = tasks[key]
            if task.get('status') != 'complete':continue
            if not store.cached(key, task['fingerprint']):raise ValueError('Inspection evidence changed')
            result = task['result']
            if result.get('request_id') != request['id']:continue
            for path, refs in image_catalog(store, {'views':result['views']}).items():
                allowed.setdefault(path, []).extend('/inspection'+r for r in refs)
    selected = OrderedDict()
    for value in paths:
        path = _path(store, resolve_image_reference(context, value) if value.startswith('@image:') else value)
        if path not in allowed:raise ValueError('Image is not supplied by the current request or its permitted closeups')
        selected[path] = allowed[path]
    return dict(request_id=request['id'], images=encode_images(store, selected))
