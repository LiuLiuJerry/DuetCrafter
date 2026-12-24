"""Verified mesh-adjacent render evidence. Cached pixels never imply approval."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def checksum(path):
    from ..harness.storage import sha
    return sha(path)


def descriptor(source, profile, settings):
    # GLB is self-contained; external glTF/OBJ textures need their own dependency audit.
    source=Path(source)
    if source.suffix.lower()!='.glb':return None
    root=Path(__file__).resolve().parents[1]
    files=[Path(__file__),root/'render/views.py',root/'render/raster.py']
    if profile=='landmarks':files.extend([root/'assembly/landmark_pose.py',root/'assembly/geometry.py',root/'harness/node_context.py'])
    basis=dict(schema=1,mesh_sha256=checksum(source),profile=profile,settings=settings,
               implementation={p.name:checksum(p) for p in files})
    key=hashlib.sha256(json.dumps(basis,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(basis=basis,key=key)


def model_descriptor(source, backend, size):
    return descriptor(source,'model_checks',dict(backend=backend,size=size,span=2.,normalized_extent=1.75,
                      yaws=dict(front=0,back=180,left=90,right=-90),modes=['clay','textured']))


def index_path(key):
    root=Path(os.environ.get('DUETCRAFTER_RENDER_CACHE_DIR','~/.cache/duetcrafter/render-evidence')).expanduser()
    return root/(key+'.json')


def manifest_path(source, desc):
    p=Path(source).resolve()
    return p.with_name(f'{p.stem}_views_{desc["basis"]["profile"]}_{desc["key"][:16]}.json')


def _atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(value,f,ensure_ascii=False,indent=2)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def _copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+target.name,dir=target.parent);os.close(fd)
    try:
        shutil.copyfile(source,tmp);os.replace(tmp,target)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def lookup(source,desc,expected,*,partial=False):
    if desc is None:return None
    paths=[manifest_path(source,desc)]
    try:paths.append(Path(json.loads(index_path(desc['key']).read_text())['manifest']))
    except (OSError,ValueError,KeyError,TypeError):pass
    for path in paths:
        try:
            record=json.loads(path.read_text())
            if record['descriptor']!=desc or not set(expected)<=set(record['files']):continue
            if checksum(record['source'])!=desc['basis']['mesh_sha256']:continue
            files={}
            for key,row in record['files'].items():
                if key not in expected:continue
                name=row['name']
                if Path(name).name!=name:raise ValueError('Cache filename must be local')
                asset=path.parent/name
                try: valid=checksum(asset)==row['sha256']
                except OSError: valid=False
                if not valid:
                    if partial:continue
                    raise ValueError('Cache file changed')
                files[key]=asset
            return dict(manifest=str(path),files=files,complete=len(files)==len(expected))
        except (OSError,ValueError,KeyError,TypeError):continue
    return None


def restore(record,destinations):
    for key,target in destinations.items():
        if key in record['files']:_copy(record['files'][key],Path(target))


def publish(source,desc,files):
    if desc is None:return dict(status='unsupported_external_dependencies')
    path=manifest_path(source,desc)
    try:
        if checksum(source)!=desc['basis']['mesh_sha256']:raise ValueError('Mesh changed during rendering')
        entries={}
        for key,file in files.items():
            if Path(key).name!=key:raise ValueError('Cache keys must be filenames')
            target=path.with_name(path.stem+'.'+key)
            expected=checksum(file)
            if not target.is_file() or checksum(target)!=expected:_copy(file,target)
            entries[key]=dict(name=target.name,sha256=expected)
        _atomic_json(path,dict(descriptor=desc,source=str(Path(source).resolve()),files=entries,
                              visual_acceptance='not_evaluated'))
        try:_atomic_json(index_path(desc['key']),dict(manifest=str(path)))
        except OSError:pass  # Adjacent cache is still usable on read-only/shared index setups.
        return dict(status='saved',manifest=str(path))
    except OSError as exc:
        return dict(status='unavailable',reason=str(exc))


MODEL_FILES=[f'{mode}_{view}.png' for mode in ('clay','textured')
             for view in ('front','back','left','right','four_views')]
LANDMARK_FILES=MODEL_FILES+[f'{v}_surface.npz' for v in ('front','back','left','right')]+[f'{v}_raster.json' for v in ('front','back','left','right')]
