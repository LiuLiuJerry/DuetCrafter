"""Matched clay/base-color rendering with the shared GPU rasterizer."""
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import trimesh


class Renderer:
    """Compatibility camera adapter; all rendering uses the common GPU rasterizer.

    The historical backend value is accepted for frozen scene schema compatibility;
    it no longer selects the old Python triangle loop in current code.
    """
    def __init__(self, backend='cuda'):
        from .raster import renderer
        self.backend = 'nvdiffrast'
        self.rasterizer = renderer()

    def channels(self, meshes, size=640, span=2., yaw=0):
        camera=dict(size=[size,size],scale=size/span,cx=size/2,cy=size/2,
                    rotation_xyz_degrees=[0,yaw,0])
        scene=self.rasterizer.prepare({str(i):m for i,m in enumerate(meshes)},namespace='preview')
        return self.rasterizer.render(scene,camera)

    def layer(self, mesh, size, span, yaw, clay):
        row=self.channels([mesh],size,span,yaw)
        rgba=np.asarray(row['clay' if clay else 'textured'],dtype=np.float32)/255.
        depth=row['depth_origin']-row['depth']
        return rgba,depth

    def render(self, meshes, size=640, span=2., yaw=0, clay=False):
        return self.channels(meshes,size,span,yaw)['clay' if clay else 'textured']


def sheet(images, labels, output, tile=320, *, columns=4):
    cols=min(columns,len(images)); rows=(len(images)+cols-1)//cols
    result=Image.new('RGB',(cols*(tile+16)+16,rows*(tile+46)+16),'#edf0f2')
    draw=ImageDraw.Draw(result)
    for i,(path,label) in enumerate(zip(images,labels)):
        image=Image.open(path).convert('RGBA'); image.thumbnail((tile,tile))
        x=16+(i%cols)*(tile+16);y=16+(i//cols)*(tile+46)
        draw.text((x,y),label,fill='black')
        result.paste(image,(x,y+24),image)
    result.save(output)


def four_view_sheet(images, labels, output):
    """Human preview: 2x2, retaining every source pixel at its original size."""
    if len(images)!=4 or len(labels)!=4:
        raise ValueError('Four-view preview requires exactly four images and labels')
    sizes=[]
    for path in images:
        with Image.open(path) as im:sizes.extend(im.size)
    sheet(images,labels,output,tile=max(sizes),columns=2)


def part_previews(spec, sources, directory, references=None, renderer=None, *, loaded=None, validations=None, aggregate=True):
    """Model-check evidence, generated before assembly, including mirrored assets."""
    from ..evaluation import image_check, mesh_check
    from ..harness.storage import write
    from .cache import model_descriptor,lookup,restore,publish,MODEL_FILES
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    references=references or {}
    parts={}
    for part_id in spec.decomposition_order:
        validation=validations[part_id] if validations is not None else mesh_check(sources[part_id],textured=spec.policy.texture)
        mesh=(loaded[part_id].copy() if loaded is not None else trimesh.load(sources[part_id],force='mesh',process=False))
        has_texture=getattr(getattr(mesh.visual,'material',None),'baseColorTexture',None) is not None
        extent=np.ptp(mesh.vertices,axis=0).max()
        if extent < 1e-9:raise ValueError(f'{part_id}: zero projected extent')
        mesh.vertices=(mesh.vertices-mesh.bounds.mean(0))/extent*1.75
        record=dict(mesh=str(sources[part_id]),validation=validation,
                    has_texture=has_texture,visual_acceptance='not_evaluated',views={})
        cache_basis=model_descriptor(sources[part_id],spec.policy.renderer,spec.policy.render_size)
        cached=lookup(sources[part_id],cache_basis,MODEL_FILES,partial=True)
        cache_files={name:directory/f'{part_id}_{name}' for name in MODEL_FILES}
        if cached:restore(cached,cache_files)
        missing={name for name,path in cache_files.items() if not path.is_file()}
        if missing:
            for view,yaw in [('front',0),('back',180),('left',90),('right',-90)]:
                if not any(name.endswith('_'+view+'.png') or name.endswith('_'+view+'.npy') for name in missing):continue
                if renderer is None:renderer=Renderer(spec.policy.renderer)
                row=renderer.channels([mesh],size=spec.policy.render_size,yaw=yaw)
                for mode in ('clay','textured'):
                    if f'{mode}_{view}.png' in missing:row[mode].save(cache_files[f'{mode}_{view}.png'])
                for mode in ('depth','normal'):
                    if f'{mode}_{view}.npy' in missing:np.save(cache_files[f'{mode}_{view}.npy'],row[mode])
                normal=np.clip((row['normal_camera']*.5+.5)*255,0,255).astype(np.uint8)
                normal[row['owners']<0]=0
                if f'normal_{view}.png' in missing:Image.fromarray(normal).save(cache_files[f'normal_{view}.png'])
        for key,mode,clay in [('geo','clay',True),('textured','textured',False)]:
            for view,yaw in [('front',0),('back',180),('left',90),('right',-90)]:
                name=f'{part_id}_{mode}_{view}.png'
                record['views'].setdefault(view,{})[key]=name
            name=f'{part_id}_{mode}.png'
            shutil.copy2(directory/record['views']['front'][key],directory/name)
            image_check(directory/name,spec.policy.render_size);record[key]=name
            preview=f'{part_id}_{mode}_four_views.png'
            if f'{mode}_four_views.png' in missing:
                four_view_sheet([directory/record['views'][v][key] for v in ('front','back','left','right')],
                      ['Front (+Z)','Back (-Z)','Left (-X)','Right (+X)'],directory/preview)
            record[key+'_four_views']=preview
        # A content-identical source may hit the cross-run index. Materialize
        # the verified cache beside THIS mesh too, without rasterizing again.
        record['render_cache']=publish(sources[part_id],cache_basis,cache_files)
        if cached and not missing:record['render_cache']['reused_pixels']=True
        images=[];labels=[]
        if references.get(part_id):
            record['reference']=f'{part_id}_reference.png'
            shutil.copy2(references[part_id],directory/record['reference'])
            images.append(directory/record['reference']);labels.append('Part input (group canonical view)')
        images.extend([directory/record['geo'],directory/record['textured']])
        labels.extend(['Geometry / clay','Textured' if has_texture else 'Material color (no texture map)'])
        record['comparison']=f'{part_id}_comparison.png'
        sheet(images,labels,directory/record['comparison'],tile=spec.policy.render_size)
        parts[part_id]=record
    for key,mode in ([('geo','clay'),('textured','textured')] if aggregate else []):
        sheet([directory/parts[p][key] for p in spec.decomposition_order],
              spec.decomposition_order,directory/f'parts_{mode}.png')
        sheet([directory/parts[p][key+'_four_views'] for p in spec.decomposition_order],
              spec.decomposition_order,directory/f'parts_{mode}_four_views.png',tile=640)
    result=dict(parts=parts,note='Matched four-view cameras and common per-part scale; clay disables textures. Images are evidence, not semantic approval.')
    write(directory/'part_previews.json',result)
    return result


def previews(spec, sources, visible, reference, directory, parts_directory=None,*,color_manifest=None):
    from ..harness.storage import read,write
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    renderer=Renderer(spec.policy.renderer)
    from .part_colors import part_color_manifest,colored_clay
    colors=color_manifest or part_color_manifest(spec.decomposition_order)
    def original_part_id(pid):
        if pid in colors['parts']:return pid
        if pid.endswith('_visible') and pid[:-8] in colors['parts']:return pid[:-8]
        raise ValueError('Rendered part has no color assignment: '+pid)
    raster_colors={str(i):colors['parts'][original_part_id(pid)]['rgb'] for i,(pid,_) in enumerate(visible)}
    if parts_directory is None:
        parts=part_previews(spec,sources,directory,renderer=renderer)
    else:
        parts_directory=Path(parts_directory)
        parts=read(parts_directory/'part_previews.json')
        for path in parts_directory.iterdir():
            if path.suffix=='.png' or path.name=='part_previews.json':
                shutil.copy2(path,directory/path.name)
    for view,yaw in [('front',0),('back',180),('left',90),('right',-90),('quarter',30)]:
        row=renderer.channels([m for _,m in visible],size=spec.policy.render_size,yaw=yaw)
        row['part_colored']=colored_clay(row,raster_colors)
        for mode in ('clay','part_colored','textured'):row[mode].save(directory/f'assembly_{mode}_{view}.png')
        np.save(directory/f'assembly_depth_{view}.npy',row['depth'])
        np.save(directory/f'assembly_normal_{view}.npy',row['normal'])
    for mode in ('clay','part_colored','textured'):
        # Preserve the existing side preview filename for old consumers.
        shutil.copy2(directory/f'assembly_{mode}_left.png',directory/f'assembly_{mode}_side.png')
        sheet([directory/f'assembly_{mode}_{v}.png' for v in ('front','back','left','right')],
              ['Front (+Z)','Back (-Z)','Left (-X)','Right (+X)'],
              directory/f'assembly_{mode}_four_views.png',tile=spec.policy.render_size,columns=2)
    # Original reference padded to match the normalized orthographic scene camera.
    original=Image.open(reference).convert('RGBA')
    size=max(original.size); padded=Image.new('RGBA',(size,size))
    padded.paste(original,((size-original.width)//2,(size-original.height)//2))
    padded=padded.resize((spec.policy.render_size,)*2)
    padded.save(directory/'reference.png')
    rendered=Image.open(directory/'assembly_textured_front.png')
    a=np.asarray(padded)[...,3]>127;b=np.asarray(rendered)[...,3]>127
    iou=float((a&b).sum()/max(1,(a|b).sum()))
    Image.blend(padded,rendered,.5).save(directory/'overlay.png')
    sheet([directory/'reference.png',directory/'assembly_clay_front.png',directory/'assembly_part_colored_front.png',directory/'assembly_textured_front.png'],
          ['Original reference','Geometry / clay','Part colors','Textured / material'],
          directory/'assembly_comparison.png',tile=spec.policy.render_size)
    views={v:dict(geo=f'assembly_clay_{v}.png',part_colored=f'assembly_part_colored_{v}.png',textured=f'assembly_textured_{v}.png')
           for v in ('front','back','left','right')}
    write(directory/'part_colors.json',colors)
    write(directory/'preview_manifest.json',dict(parts=parts['parts'],views=views,assembly=dict(
        geo='assembly_clay_front.png',textured='assembly_textured_front.png',
        part_colored='assembly_part_colored_front.png',part_colored_four_views='assembly_part_colored_four_views.png',part_color_manifest='part_colors.json',
        reference='reference.png',comparison='assembly_comparison.png',overlay='overlay.png',
        geo_four_views='assembly_clay_four_views.png',textured_four_views='assembly_textured_four_views.png')))
    return dict(front_silhouette_iou=iou, note='Projection silhouette only; not texture/hidden-geometry correctness')
