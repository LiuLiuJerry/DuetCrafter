"""Shared multiview cameras and exact mesh-pixel render evidence.

Shared perspective/orthographic cameras are estimates. Their
world gauge is shared by every part. No connection input exists in this module.
"""
from pathlib import Path
from typing import Literal
import numpy as np
from PIL import Image
from pydantic import Field, model_validator
from scipy.spatial.transform import Rotation
from ..schemas import Model
from ..multiview import View, VIEWS
from ..render.views import sheet

from .camera import rotation, project as project, focal_length, perspective, resized_camera

YAW = dict(front=0., back=180., left=90., right=-90.)


class Camera(Model):
    projection: Literal['orthographic','perspective'] = 'orthographic'
    fov_degrees: float = Field(default=30.,gt=1,lt=150)
    distance: float | None = Field(default=None,gt=0)
    focal_pixels: float | None = Field(default=None,gt=0)
    near: float = Field(default=.01,gt=0)
    far: float = Field(default=1000.,gt=0)
    size: list[int] = Field(min_length=2, max_length=2)
    scale: float = Field(gt=0)
    cx: float
    cy: float
    rotation_xyz_degrees: list[float] = Field(min_length=3, max_length=3)

    @model_validator(mode='after')
    def valid(self):
        if min(self.size) <= 0 or not np.isfinite([self.scale,self.cx,self.cy,*self.rotation_xyz_degrees]).all():
            raise ValueError('Finite positive camera dimensions/scale required')
        if self.far<=self.near:raise ValueError('Invalid camera clipping interval')
        if self.projection=='perspective':
            if self.distance is None:raise ValueError('Perspective camera requires distance')
            f=self.focal_pixels or self.size[1]/(2*np.tan(np.radians(self.fov_degrees)/2))
            if not np.isfinite([f,self.distance]).all():raise ValueError('Finite perspective camera required')
            self.scale=f/self.distance
        return self


def observations(views):
    if set(views)!=set(VIEWS) or any(not x.strip() for x in views.values()):
        raise ValueError('Independent observations of all four views required')


class CameraEstimate(Model):
    basis_fingerprint: str
    camera_model: Literal['orthographic','perspective'] = 'orthographic'
    cameras: dict[View,Camera]
    view_observations: dict[View,str]
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        observations(self.view_observations)
        if set(self.cameras)!=set(VIEWS):raise ValueError('Four shared cameras required')
        if any(c.projection!=self.camera_model for c in self.cameras.values()):
            raise ValueError('All camera projections must match camera_model')
        # Fix the otherwise unobservable global rotation gauge.
        if not np.allclose(rotation(self.cameras['front'].model_dump()),np.eye(3),atol=1e-7):
            raise ValueError('Front camera fixes the world rotation gauge to identity')
        for view,c in self.cameras.items():
            nominal=Rotation.from_euler('y',YAW[view],degrees=True).as_matrix()
            if Rotation.from_matrix(rotation(c.model_dump())@nominal.T).magnitude()>np.radians(35):
                raise ValueError('Camera estimate contradicts the named four-view directions')
        return self








def source_cameras(mesh,size=512):
    center=mesh.bounds.mean(0);scale=size*.82/max(mesh.extents)
    result={}
    for v,yaw in YAW.items():
        r=Rotation.from_euler('y',yaw,degrees=True).as_matrix();p=r@center
        result[v]=dict(size=[size,size],scale=float(scale),cx=float(size/2-scale*p[0]),
                       cy=float(size/2+scale*p[1]),rotation_xyz_degrees=[0.,yaw,0.])
    return result


def _render_resources(meshes, query_cache=None, prefix=None):
    from ..render.raster import renderer
    rasterizer = renderer()
    return rasterizer, rasterizer.prepare(meshes, namespace=prefix or 'scene')


def render(meshes,camera,size=None,*,resources=None):
    """One complete-scene GPU rasterization, shared by every output channel."""
    rasterizer, scene = resources if resources is not None else _render_resources(meshes)
    return rasterizer.render(scene,camera,size)


def render_four(meshes,cameras,out,size=512,save_maps=False,*,query_cache=None,query_prefix=None,repair=False,part_colors=None,save_depth=False,save_normals=False,modes=None):
    from .query_cache import GeometryQueryCache
    if query_cache is None:query_cache=GeometryQueryCache()
    resources=None
    out=Path(out);out.mkdir(parents=True,exist_ok=True);records={}
    modes=tuple(modes) if modes is not None else (('clay','textured','part_colored') if part_colors is not None else ('clay','textured'))
    def needed(name):return not repair or not (out/name).is_file()
    from concurrent.futures import ThreadPoolExecutor
    # A row owns independent CPU images. GPU state and the journal stay on this thread.
    jobs=[]
    with ThreadPoolExecutor(max_workers=3,thread_name_prefix='assembly-png') as pool:
        for view in VIEWS:
            names=[f'{mode}_{view}.png' for mode in modes]+[f'{view}_raster.json']
            if save_depth:names.append(f'depth_{view}.npy')
            if save_normals:names += [f'normal_{view}.png',f'normal_{view}.npy']
            if save_maps:names.append(f'{view}_surface.npz')
            if not any(needed(name) for name in names):
                from ..harness.storage import read
                records[view]=read(out/f'{view}_raster.json')['camera']
                continue
            if resources is None:resources=_render_resources(meshes,query_cache,query_prefix)
            row=render(meshes,cameras[view],size,resources=resources)
            if part_colors is not None:
                from ..render.part_colors import colored_clay
                row['part_colored']=colored_clay(row,part_colors)
            for mode in modes:
                if needed(f'{mode}_{view}.png'):
                    jobs.append(pool.submit(row[mode].save,out/f'{mode}_{view}.png'))
            for mode in (['depth'] if save_depth else [])+(['normal'] if save_normals else []):
                if needed(f'{mode}_{view}.npy'):np.save(out/f'{mode}_{view}.npy',row[mode])
            if save_normals and needed(f'normal_{view}.png'):
                normal_rgb=np.clip((row['normal_camera']*.5+.5)*255,0,255).astype(np.uint8)
                normal_rgb[row['owners']<0]=0
                Image.fromarray(normal_rgb).save(out/f'normal_{view}.png')
            if save_maps and needed(f'{view}_surface.npz'):np.savez_compressed(out/f'{view}_surface.npz',face_ids=row['face_ids'],
                barycentric=row['barycentric'],owners=row['owners'])
            from ..harness.storage import write
            if needed(f'{view}_raster.json'):
                metadata=dict(backend=row['backend'],device=row['device'],camera=row['camera'],
                    part_ids=row['part_ids'],depth_origin=row['depth_origin'],
                    depth_convention='positive distance from camera plane; background +inf',
                    normal_convention='npy world-space; png camera-space mapped [-1,1] to [0,255]')
                if part_colors is not None:
                    from .front_boxes import visible_boxes
                    metadata['visible_boxes']=visible_boxes(row['owners'],row['part_ids'])
                write(out/f'{view}_raster.json',metadata)
            records[view]=row['camera']
        for future in jobs:
            future.result()
    for mode in modes:
        if needed(f'{mode}_four_views.png'):
            sheet([out/f'{mode}_{v}.png' for v in VIEWS],list(VIEWS),out/f'{mode}_four_views.png',tile=size,columns=2)
    result=dict(directory=str(out),parts=list(meshes),cameras=records,
                **{mode+'_four_views':str(out/f'{mode}_four_views.png') for mode in modes})
    if part_colors is not None:
        from ..render.part_colors import MORANDI_PALETTE
        from ..harness.storage import write
        if needed('part_colors.json'):write(out/'part_colors.json',dict(palette=list(MORANDI_PALETTE),parts=part_colors))
        result.update(part_colored_four_views=str(out/'part_colored_four_views.png'),part_colors=part_colors)
    return result








def final_previews(meshes,cameras,references,directory,size,*,query_cache=None,prepared=None,parts_directory=None,part_colors=None):
    """Publish valid scene pixels and supplement only missing delivery modes."""
    import shutil
    from ..harness.storage import read,write
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    parts={}
    if parts_directory is not None:
        parts_directory=Path(parts_directory)
        parts=read(parts_directory/'part_previews.json')['parts']
        for path in parts_directory.iterdir():
            if path.suffix=='.png' or path.name=='part_previews.json':shutil.copy2(path,directory/path.name)
    target=directory/'estimated_camera'
    if prepared is None:
        if part_colors is None:
            from ..render.part_colors import part_color_manifest
            part_colors={p:r['rgb'] for p,r in part_color_manifest(meshes)['parts'].items()}
        result=render_four(meshes,cameras,target,size,query_cache=query_cache,part_colors=part_colors)
    else:
        prepared=Path(prepared)
        # Only reuse when cameras and pixel grids are exactly those requested.
        expected={}
        for view,camera in cameras.items():
            c=resized_camera(camera,size)
            metadata=read(prepared/f'{view}_raster.json')
            if metadata['camera']!=c or metadata['part_ids']!=list(meshes):
                raise ValueError('Final raster does not match the complete candidate/cameras')
            expected[view]=c
        shutil.copytree(prepared,target)
        if part_colors is None and (target/'part_colors.json').is_file():
            part_colors={p:r['rgb'] if isinstance(r,dict) else r for p,r in read(target/'part_colors.json')['parts'].items()}
        # A fit preview may intentionally contain only part colors. Complete
        # final delivery modes without rewriting valid supplied pixels.
        result=render_four(meshes,cameras,target,size,repair=True,query_cache=query_cache,part_colors=part_colors)
        result['reused']=True
    modes=('clay','part_colored','textured') if (target/'part_colored_four_views.png').is_file() else ('clay','textured')
    if (target/'part_colors.json').is_file():shutil.copy2(target/'part_colors.json',directory/'part_colors.json')
    for mode in modes:
        for v in VIEWS:shutil.copy2(target/f'{mode}_{v}.png',directory/f'assembly_{mode}_{v}.png')
        shutil.copy2(target/f'{mode}_four_views.png',directory/f'assembly_{mode}_four_views.png')
        shutil.copy2(directory/f'assembly_{mode}_left.png',directory/f'assembly_{mode}_side.png')
    for v in VIEWS:
        for filename in (f'normal_{v}.png',f'normal_{v}.npy',f'depth_{v}.npy',f'{v}_raster.json'):
            if (target/filename).is_file():shutil.copy2(target/filename,directory/('assembly_'+filename))
    paths=[];labels=[]
    for v in VIEWS:
        target=Image.open(references[v]).convert('RGBA');camera=cameras[v];ratio=size/max(camera['size'])
        target=target.resize((max(1,round(camera['size'][0]*ratio)),max(1,round(camera['size'][1]*ratio))))
        path=directory/f'reference_{v}.png';target.save(path);paths.append(path);labels.append('Reference '+v)
    for mode in modes:
        paths.extend(directory/f'assembly_{mode}_{v}.png' for v in VIEWS);labels.extend(mode+' '+v for v in VIEWS)
    sheet(paths,labels,directory/'assembly_four_view_comparison.png',tile=size)
    shutil.copy2(directory/'reference_front.png',directory/'reference.png')
    Image.blend(Image.open(directory/'reference.png'),Image.open(directory/'assembly_textured_front.png'),.5).save(directory/'overlay.png')
    sheet([directory/'reference.png',*[directory/f'assembly_{mode}_front.png' for mode in modes]],
          ['Reference',*['Part colors' if mode=='part_colored' else mode for mode in modes]],directory/'assembly_comparison.png',tile=size)
    manifest=dict(parts=parts,cameras=cameras,camera_model='estimated_'+cameras['front'].get('projection','orthographic'),
        raster_backend='nvdiffrast',reused_step_raster=prepared is not None,
        original_mask_gate_evidence='original_mask_diagnostic',four_view_comparison='assembly_four_view_comparison.png',
        views={v:dict(geo=f'assembly_clay_{v}.png',textured=f'assembly_textured_{v}.png') for v in VIEWS},
        assembly=dict(geo='assembly_clay_front.png',textured='assembly_textured_front.png',
            reference='reference.png',comparison='assembly_comparison.png',overlay='overlay.png',
            geo_four_views='assembly_clay_four_views.png',textured_four_views='assembly_textured_four_views.png'))
    if 'part_colored' in modes:
        for v in VIEWS:manifest['views'][v]['part_colored']=f'assembly_part_colored_{v}.png'
        manifest['assembly'].update(part_colored='assembly_part_colored_front.png',
            part_colored_four_views='assembly_part_colored_four_views.png',part_color_manifest='part_colors.json')
    for v in VIEWS:
        for mode,suffix in [('normal','png'),('depth','npy')]:
            name=f'assembly_{mode}_{v}.{suffix}'
            if (directory/name).is_file():manifest['views'][v][mode]=name
    write(directory/'preview_manifest.json',manifest)
    return result


def original_mask_metrics(meshes,camera,original,normalized,frame,out,size,*,query_cache=None):
    """Evaluate the unchanged original mask with the estimated front camera.

    Undo only the harness's recorded crop/pad, then map original/reference canvas
    sizes by one fixed aspect-preserving letterbox transform. No target refitting.
    """
    from ..harness.storage import write,sha
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    original_size=Image.open(original).size;w,h=original_size
    x0,y0,x1,y1=frame['original_bbox'];px,py=frame['padding']
    alpha=Image.open(normalized).convert('RGBA').getchannel('A')
    crop=alpha.crop((px,py,px+x1-x0,py+y1-y0));mask=Image.new('L',original_size,0);mask.paste(crop,(x0,y0))
    rw,rh=camera['size'];ratio=min(rw/w,rh/h);pad=[(rw-w*ratio)/2,(rh-h*ratio)/2]
    mapped=dict(camera,size=[w,h],scale=camera['scale']/ratio,
                cx=(camera['cx']-pad[0])/ratio,cy=(camera['cy']-pad[1])/ratio)
    if perspective(camera):mapped['focal_pixels']=focal_length(camera)/ratio
    resources=_render_resources(meshes,query_cache) if query_cache is not None else None
    rendered=render(meshes,mapped,size,resources=resources);target=mask.resize(rendered['textured'].size,Image.Resampling.NEAREST)
    a=np.array(target)>127;b=np.array(rendered['textured'].getchannel('A'))>127
    iou=float((a&b).sum()/max(1,(a|b).sum()))
    target.save(out/'fixed_original_mask.png');rendered['textured'].save(out/'render.png')
    evidence=dict(original=str(original),original_sha256=sha(original),frozen_normalized_mask=str(normalized),
        frozen_normalized_mask_sha256=sha(normalized),original_frame=frame,original_canvas=list(original_size),
        original_to_reference_canvas=dict(scale=ratio,padding=pad),camera_in_original_canvas=mapped,
        reference_pixels_refitted=False,front_silhouette_iou=iou)
    write(out/'metrics.json',evidence)
    return dict(front_silhouette_iou=iou,front_silhouette_iou_evidence=str(out/'metrics.json'),
                note='Unchanged original mask, estimated front camera, fixed canvas conversion; no per-part or connection IoU objective')
