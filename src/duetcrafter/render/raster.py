"""One nvdiffrast pass per complete scene/view, with exact surface identity.

The CPU owns immutable meshes; this process retains CUDA geometry/material buffers.
Rasterization, depth, normals, RGB and annotation maps share the same pixel grid.
No renderer subprocess, ray query or per-part image compositing is used.
"""
from collections import OrderedDict
import hashlib
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from ..assembly.camera import perspective, focal_length, resized_camera

_RENDERERS = {}
_REQUESTED = 'auto'


def configure_gpu(requested='auto'):
    global _REQUESTED
    _REQUESTED = str(requested)


def _gpu_uuid(value):
    # nvidia-smi prefixes GPU UUIDs; PyTorch may expose the same UUID without it.
    # Compare the entire identity, never a partial UUID or a physical ordinal.
    return str(value).lower().removeprefix('gpu-')


def renderer():
    if _REQUESTED not in _RENDERERS:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('nvdiffrast rendering requires a CUDA GPU; no implicit CPU rendering fallback')
        if _REQUESTED == 'auto':
            # Respect the caller's visible-device namespace; never rewrite it.
            free={i:torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())}
            eligible=[i for i,n in free.items() if n >= 4096*1024**2]
            if not eligible:raise RuntimeError('No visible GPU has 4 GiB free for rendering')
            device = max(eligible,key=free.get)
        elif _REQUESTED.isdigit():
            device = int(_REQUESTED)
        else:
            device = next((i for i in range(torch.cuda.device_count())
                           if _gpu_uuid(torch.cuda.get_device_properties(i).uuid) == _gpu_uuid(_REQUESTED)), None)
            if device is None:
                raise ValueError('Requested render GPU is not visible: ' + _REQUESTED)
        if torch.cuda.mem_get_info(device)[0] < 4096*1024**2:
            raise RuntimeError('Requested GPU needs 4 GiB free for rendering')
        _RENDERERS[_REQUESTED] = SceneRasterizer(device)
    return _RENDERERS[_REQUESTED]


class SceneRasterizer:
    def __init__(self, device=0):
        import torch
        import nvdiffrast.torch as dr
        self.torch, self.dr = torch, dr
        self.device = torch.device('cuda', device)
        with torch.cuda.device(self.device):
            self.context = dr.RasterizeCudaContext(device=self.device)
        self.parts = OrderedDict()
        self.scene = None
        self.uploads = 0
        self.rasterizations = 0

    def tensor(self, value, dtype=None):
        array=np.ascontiguousarray(value)
        if not array.flags.writeable:array=array.copy()
        return self.torch.as_tensor(array, device=self.device,
                                    dtype=dtype or self.torch.float32)

    def _part(self, key, mesh):
        # Arrays may be edited in place by cage/pose callers. Check content until
        # those callers expose immutable geometry versions, not just object IDs.
        h = hashlib.sha256()
        for a in (mesh.vertices, mesh.faces):
            h.update(np.ascontiguousarray(a).view(np.uint8))
        visual = mesh.visual
        uv = getattr(visual, 'uv', None)
        material = getattr(visual, 'material', None)
        texture = getattr(material, 'baseColorTexture', None)
        if texture is None:
            texture = getattr(material, 'image', None)
        if uv is not None:
            h.update(np.ascontiguousarray(uv).view(np.uint8))
        factor = getattr(material, 'baseColorFactor', None)
        h.update(str(factor).encode())
        if texture is not None:
            h.update(texture.tobytes())
            h.update(str((texture.mode, texture.size)).encode())
        colors = None
        if visual.kind in ('vertex', 'face'):
            colors = np.asarray(visual.face_colors[:, :3])
            h.update(colors.tobytes())
        fingerprint = h.digest()
        old = self.parts.get(key)
        if old is not None and old['fingerprint'] == fingerprint:
            self.parts.move_to_end(key)
            return old
        t = self.torch
        if colors is None:
            color = np.asarray(factor[:3], float) if factor is not None else np.array([182.,190.,199.])
            colors = np.broadcast_to(color, (len(mesh.faces), 3)).copy()
        entry = dict(fingerprint=fingerprint, vertices=self.tensor(mesh.vertices),
            faces=self.tensor(mesh.faces, t.int32), normals=self.tensor(mesh.face_normals),
            uv=self.tensor(uv if uv is not None else np.zeros((len(mesh.vertices),2))),
            colors=self.tensor(colors), texture=None,
            factor=self.tensor(np.asarray(factor[:3])/255. if factor is not None else np.ones(3)))
        if texture is not None and uv is not None:
            entry['texture'] = self.tensor(np.asarray(texture.convert('RGB')), t.uint8)
        self.parts[key] = entry
        self.parts.move_to_end(key)
        while len(self.parts) > 96:
            self.parts.popitem(last=False)
        self.uploads += 1
        return entry

    def prepare(self, meshes, namespace='scene'):
        if not meshes:
            raise ValueError('Cannot render an empty scene')
        entries = [(name, self._part((namespace, name), mesh)) for name, mesh in meshes.items()]
        key = tuple((name, e['fingerprint']) for name, e in entries)
        if self.scene is not None and self.scene['key'] == key:
            return self.scene
        t = self.torch
        faces, owners, local_faces = [], [], []
        offset = 0
        for owner, (_, entry) in enumerate(entries):
            f = entry['faces']
            faces.append(f + offset)
            owners.append(t.full((len(f),), owner, device=self.device, dtype=t.int64))
            local_faces.append(t.arange(len(f), device=self.device))
            offset += len(entry['vertices'])
        self.scene = dict(key=key, entries=entries,
            vertices=t.cat([e['vertices'] for _,e in entries]), faces=t.cat(faces).contiguous(),
            uv=t.cat([e['uv'] for _,e in entries]), normals=t.cat([e['normals'] for _,e in entries]),
            colors=t.cat([e['colors'] for _,e in entries]), owners=t.cat(owners), local_faces=t.cat(local_faces))
        return self.scene

    def render(self, scene, camera, size=None, *, identity_only=False):
        t, dr = self.torch, self.dr
        c = dict(camera); w,h = c['size']
        if size:
            c=resized_camera(c,size);w,h=c['size']
        with t.cuda.device(self.device), t.inference_mode():
            r = self.tensor(Rotation.from_euler('xyz',c['rotation_xyz_degrees'],degrees=True).as_matrix())
            center_world = self.tensor(np.asarray(c.get('center', [0., 0., 0.])))
            v = (scene['vertices'] - center_world) @ r.T
            # OpenGL NDC, bottom-up output. The final flip matches source_pixel
            # top-left image coordinates and the existing pixel-center contract.
            low, high = v[:,2].min(), v[:,2].max()
            span = (high-low).clamp_min(1.)
            center = (low+high)*.5; near = high+span
            if perspective(c):
                near=t.tensor(c['distance'],device=self.device);z=c['distance']-v[:,2]
                n,f=c.get('near',.01),c.get('far',1000.);focal=focal_length(c)
                clip=t.stack((2*focal*v[:,0]/w+(2*c['cx']/w-1)*z,
                              2*focal*v[:,1]/h+(1-2*c['cy']/h)*z,
                              (f+n)/(f-n)*z-2*f*n/(f-n),z),dim=-1)
            else:
                clip = t.stack((2*(v[:,0]*c['scale']+c['cx'])/w-1,
                                1-2*(-v[:,1]*c['scale']+c['cy'])/h,
                                -(v[:,2]-center)/(span*1.5), t.ones_like(v[:,0])),dim=-1)
            rast,_ = dr.rasterize(self.context,clip[None].contiguous(),scene['faces'],resolution=[h,w],grad_db=False)
            self.rasterizations += 1
            rast = rast[0]
            valid = rast[...,3] > 0
            fid = (rast[...,3].long()-1).clamp_min(0)
            owner = scene['owners'][fid]
            if identity_only:
                # No texture sampling, interpolation, lighting, RGB, normal or depth output.
                ids = t.where(valid,scene['local_faces'][fid],-1).to(t.int32)
                owners = t.where(valid,owner,-1).to(t.int32)
                return dict(face_ids=ids.flip(0).cpu().numpy(),owners=owners.flip(0).cpu().numpy(),
                    camera=c,backend='nvdiffrast',device=str(self.device))
            weights = t.stack((rast[...,0],rast[...,1],1-rast[...,0]-rast[...,1]),-1)
            # Match face order exactly; never weld or reorder annotation geometry.
            tri = scene['faces'][fid].long()
            uv = (scene['uv'][tri]*weights[...,None]).sum(-2)
            position = (scene['vertices'][tri]*weights[...,None]).sum(-2)
            normals = scene['normals'][fid]
            normal_camera = normals @ r.T
            color = scene['colors'][fid].clone()
            for i,(_,entry) in enumerate(scene['entries']):
                tex = entry['texture']
                if tex is None:
                    continue
                use = valid & (owner == i)
                coords = uv[use]
                x = (coords[:,0]*(tex.shape[1]-1)).round().long().clamp(0,tex.shape[1]-1)
                y = ((1-coords[:,1])*(tex.shape[0]-1)).round().long().clamp(0,tex.shape[0]-1)
                color[use] = tex[y,x].float()*entry['factor']
            light = self.tensor(np.array([-.3,.5,1.])); light /= t.linalg.vector_norm(light)
            shade = .55+.45*(normal_camera @ light).clamp_min(0)
            rgb = (color*shade[...,None]).clamp(0,255).to(t.uint8)
            clay = (self.tensor(np.array([182.,190.,199.]))*shade[...,None]).clamp(0,255).to(t.uint8)
            rgb[~valid] = 242; clay[~valid] = 242
            alpha = valid.to(t.uint8)*255
            rgba = t.cat((rgb,alpha[...,None]),-1)
            clay = t.cat((clay,alpha[...,None]),-1)
            depth = near-((position-center_world) @ r[2]); depth[~valid] = t.inf
            normal_camera = t.where(valid[...,None],normal_camera,0)
            normals = t.where(valid[...,None],normals,0)
            weights[~valid] = 0
            ids = t.where(valid,scene['local_faces'][fid],-1).to(t.int32)
            owners = t.where(valid,owner,-1).to(t.int32)
            def cpu(a):return a.flip(0).cpu().numpy()
            return dict(textured=Image.fromarray(cpu(rgba)),clay=Image.fromarray(cpu(clay)),
                depth=cpu(depth),normal=cpu(normals),normal_camera=cpu(normal_camera),
                face_ids=cpu(ids),owners=cpu(owners),barycentric=cpu(weights),camera=c,
                depth_origin=float(near),part_ids=[p for p,_ in scene['entries']],backend='nvdiffrast',device=str(self.device))
