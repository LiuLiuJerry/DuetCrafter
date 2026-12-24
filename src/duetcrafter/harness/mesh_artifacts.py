"""Geometry-only recovery checkpoints and session-scoped texture encoding.

Checkpoints bind unchanged topology/visuals to an immutable source GLB. They are
internal artifacts, never GLB files in disguise or external delivery assets.
"""
import copy
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import trimesh
from .storage import sha

SUFFIX = '.mesh.npz'


def checkpoint_base(path):
    path=Path(path).resolve()
    if str(path).endswith(SUFFIX):
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata']))
        if meta.get('contract')!='source_bound_geometry_v1':raise ValueError('Unsupported geometry checkpoint')
        base=Path(meta['source'])
        if sha(base)!=meta['source_sha256']:raise ValueError('Checkpoint source changed')
        return base
    return path


def save_checkpoint(mesh, path, source, *, resident=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    base=checkpoint_base(source)
    original=(resident.source('checkpoint_base:'+str(base),base) if resident is not None
              else trimesh.load(base,force='mesh',process=False))
    if len(mesh.vertices)!=len(original.vertices) or not np.array_equal(mesh.faces,original.faces):
        raise ValueError('Geometry checkpoint requires unchanged source topology')
    if mesh.visual.kind!=original.visual.kind or (mesh.visual.kind=='texture' and
            not np.allclose(mesh.visual.uv,original.visual.uv,rtol=0,atol=1e-7)):
        raise ValueError('Geometry checkpoint requires unchanged source visuals/UVs')
    verify_visuals(mesh,original)
    meta=dict(contract='source_bound_geometry_v1',source=str(base),source_sha256=sha(base))
    exact_uv=({'uv':np.asarray(mesh.visual.uv)} if mesh.visual.kind=='texture' and
              not np.array_equal(mesh.visual.uv,original.visual.uv) else {})
    with path.open('wb') as f:
        np.savez(f,vertices=np.asarray(mesh.vertices),metadata=json.dumps(meta,sort_keys=True),**exact_uv)
    if resident is not None:resident.remember(path,mesh)
    return path


def load_mesh(path, *, resident=None):
    path=Path(path)
    if not str(path).endswith(SUFFIX):return trimesh.load(path,force='mesh',process=False)
    base=checkpoint_base(path)
    mesh=(resident.source('checkpoint_base:'+str(base),base) if resident is not None
          else trimesh.load(base,force='mesh',process=False)).copy()
    with np.load(path,allow_pickle=False) as data:
        vertices=data['vertices']
        if 'uv' in data:mesh.visual.uv=data['uv']
    if vertices.shape!=mesh.vertices.shape or not np.isfinite(vertices).all():
        raise ValueError('Invalid checkpoint vertices')
    mesh.vertices=vertices
    return mesh


class _EncodedImage:
    # Recovery/delivery must preserve source pixels, including JPEG imports.
    # A lossless export also makes material verification deterministic.
    format='PNG'
    def __init__(self,image,cache):
        self.image=image;self.cache=cache
        identity=hashlib.sha256()
        parts=[image.mode,image.size,image.tobytes()]
        if image.palette is not None:parts += [image.palette.mode,image.palette.tobytes()]
        parts += [(key,image.info.get(key)) for key in ('transparency','icc_profile')]
        for value in parts:
            raw=value if isinstance(value,bytes) else repr(value).encode()
            identity.update(len(raw).to_bytes(8,'big'));identity.update(raw)
        self.identity=identity.digest()
        # trimesh hashes material images via NumPy. Indexed pixels alone omit
        # palette colors and transparency, so expose our content digest there.
        # This retained buffer is used only by the export-copy material wrapper.
        self._hash_array=np.frombuffer(self.identity,dtype=np.uint8)
    @property
    def __array_interface__(self):return self._hash_array.__array_interface__
    def __getattr__(self,name):return getattr(self.image,name)
    def save(self,fp,format=None,**kwargs):
        key=(self.identity,format,json.dumps(kwargs,sort_keys=True))
        if key not in self.cache:
            stream=io.BytesIO();self.image.save(stream,format=format,**kwargs)
            self.cache[key]=stream.getvalue()
        fp.write(self.cache[key])


def verify_visuals(before,after):
    if before.visual.kind!=after.visual.kind:raise ValueError('Final serialization changed visual kind')
    if before.visual.kind=='texture':
        if not np.allclose(before.visual.uv,after.visual.uv,rtol=0,atol=1e-6):
            raise ValueError('Final serialization changed accepted UVs')
        first=before.visual.material;second=after.visual.material
        originals=getattr(first,'materials',[first]);restored=getattr(second,'materials',[second])
        if len(originals)!=len(restored):raise ValueError('Final serialization changed material count')
        first_faces=getattr(before.visual,'face_materials',None)
        second_faces=getattr(after.visual,'face_materials',None)
        if first_faces is not None and len(originals)>1 and not np.array_equal(first_faces,second_faces):
            raise ValueError('Final serialization changed face material assignments')
        for a,b in zip(originals,restored):
            a=a.to_pbr() if hasattr(a,'to_pbr') else a
            b=b.to_pbr() if hasattr(b,'to_pbr') else b
            for key in ('baseColorTexture','emissiveTexture','normalTexture','occlusionTexture','metallicRoughnessTexture'):
                x=getattr(a,key,None);y=getattr(b,key,None)
                if (x is None)!=(y is None) or (x is not None and not np.array_equal(x.convert('RGBA'),y.convert('RGBA'))):
                    raise ValueError('Final serialization changed material texture: '+key)
            for key in ('baseColorFactor','emissiveFactor','metallicFactor','roughnessFactor','alphaMode','alphaCutoff','doubleSided'):
                x=getattr(a,key,None);y=getattr(b,key,None)
                if x is None:continue
                if y is None or (not np.allclose(x,y,rtol=0,atol=1e-6) if not isinstance(x,str) else x!=y):
                    raise ValueError('Final serialization changed material property: '+key)
    elif before.visual.kind in ('vertex','face'):
        attr=before.visual.kind+'_colors'
        if not np.array_equal(getattr(before.visual,attr),getattr(after.visual,attr)):
            raise ValueError('Final serialization changed accepted colors')


class TextureEncoder:
    """No global PIL/trimesh patch; wrappers exist only in an export copy."""
    def __init__(self):self.encoded={}
    def encode(self,mesh):
        scene=mesh.copy() if isinstance(mesh,trimesh.Scene) else trimesh.Scene(mesh.copy())
        for geometry in scene.geometry.values():
            visual=geometry.visual
            material=getattr(visual,'material',None)
            if material is None:continue
            def prepare(mat):
                pbr=copy.copy(mat.to_pbr() if hasattr(mat,'to_pbr') else mat)
                pbr._data=pbr._data.copy()
                for key,value in list(pbr._data.items()):
                    if hasattr(value,'save') and hasattr(value,'tobytes'):
                        pbr._data[key]=_EncodedImage(value,self.encoded)
                return pbr
            if hasattr(material,'materials'):
                from trimesh.visual.material import MultiMaterial
                visual.material=MultiMaterial([prepare(m) for m in material.materials])
            else:visual.material=prepare(material)
        return trimesh.exchange.gltf.export_glb(scene)

    def export(self,mesh,path,*,verify=False):
        Path(path).write_bytes(self.encode(mesh))
        if verify:
            restored=trimesh.load(path,force='mesh',process=False)
            if (not np.array_equal(restored.faces,mesh.faces) or
                    not np.allclose(restored.vertices,mesh.vertices,rtol=0,atol=1e-6)):
                raise ValueError('Final serialization changed accepted geometry')
            verify_visuals(mesh,restored)
            return restored
