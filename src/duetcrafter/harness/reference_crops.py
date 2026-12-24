"""Reversible reference display crops; never change cameras or frozen part boxes."""
from pathlib import Path
import numpy as np
from PIL import Image
from .storage import digest, sha, write


def create_reference_crops(references, boxes, out, size=512, padding=.2):
    """Use fixed original-canvas boxes, with context padding and a neutral alpha background.

    Coordinates are continuous pixel-edge coordinates (pixel centers are i+.5).
    Missing boxes explicitly fall back to the full reference, never a fitted pose.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=True);result={}
    for view,path in references.items():
        with Image.open(path) as source:
            rgba=source.convert('RGBA');w,h=rgba.size
        box=boxes.get(view)
        if box is None:
            left,top,right,bottom=0,0,w,h
        else:
            b=np.asarray(box,float)
            if b.shape!=(4,) or not np.isfinite(b).all() or np.any(b[2:]<=b[:2]):
                raise ValueError('Invalid original-reference crop box')
            margin=np.maximum(8,(b[2:]-b[:2])*padding)
            left,top=np.maximum(0,np.floor(b[:2]-margin)).astype(int)
            right,bottom=np.minimum([w,h],np.ceil(b[2:]+margin)).astype(int)
            if right<=left or bottom<=top:raise ValueError('Reference crop does not intersect image')
        cw,ch=int(right-left),int(bottom-top);scale=max(1.,size/max(cw,ch))
        dw,dh=max(1,round(cw*scale)),max(1,round(ch*scale))
        background=Image.new('RGBA',(w,h),(245,245,245,255))
        display=Image.alpha_composite(background,rgba).convert('RGB').crop((left,top,right,bottom))
        display=display.resize((dw,dh),Image.Resampling.LANCZOS)
        image=out/f'{view}.png';display.save(image)
        result[view]=dict(image=str(image),crop_box=[int(left),int(top),int(right),int(bottom)],
            original_size=[w,h],display_size=[dw,dh],
            crop_to_reference=[[cw/dw,0,float(left)],[0,ch/dh,float(top)],[0,0,1]],
            box_source='fixed_part_view_image_box' if box is not None else 'full_reference_fallback')
    write(out/'manifest.json',result)
    return result


def prepare_reference_crops(store,node,references):
    from .engine import run_task
    boxes={v:r.image_box for v,r in getattr(node,'views',{}).items() if v in references}
    fingerprint=digest(dict(contract='reference_crop_v1',references={v:sha(p) for v,p in references.items()},
                            boxes=boxes,size=512,padding=.2))
    key='assembly_reference_crops:'+node.id
    def build(out):
        result={}
        for view,path in references.items():
            view_fp=digest(dict(contract='reference_crop_v1',reference=sha(path),box=boxes.get(view),size=512,padding=.2))
            def crop(directory):
                value=create_reference_crops({view:path},boxes,directory)
                return sorted(directory.glob('*')),value[view]
            result[view]=run_task(store,key+':'+view,view_fp,crop)
        write(out/'manifest.json',result)
        # Include actual crop dependencies so a lost image invalidates just this
        # part's manifest and the affected per-view task, not its other images.
        return [out/'manifest.json',*[Path(v['image']) for v in result.values()]],result
    return run_task(store,key,fingerprint,build),dict(task_key=key,task_fingerprint=fingerprint)
