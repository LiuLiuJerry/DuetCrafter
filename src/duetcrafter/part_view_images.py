"""Preserve generated sheets at any resolution; store four normalized 518px views."""
from pathlib import Path
from PIL import Image

VIEW_SIZE = 518
SHEET_SIZE = 2 * VIEW_SIZE  # Preferred generation size, never an acceptance gate.
VIEWS = ('front', 'back', 'left', 'right')


def crop_boxes(size=SHEET_SIZE):
    """Partition every source pixel once, including odd and rectangular canvases."""
    width,height=(size,size) if isinstance(size,int) else size
    if width<2 or height<2:
        raise ValueError('Part sheet needs four nonempty quadrants')
    x,y=width//2,height//2
    return dict(front=(0,0,x,y),back=(x,0,width,y),left=(0,y,x,height),right=(x,y,width,height))


CROP_BOXES = crop_boxes()
GENERATION_CONTRACT = dict(format='RGBA PNG',layout=[['front','back'],['left','right']],
    sheet_size=[SHEET_SIZE,SHEET_SIZE],view_size=[VIEW_SIZE,VIEW_SIZE],
    size_mismatch='accept actual PNG dimensions; preserve original sheet unchanged',
    split='crop actual quadrants, then resize each to 518x518 with LANCZOS',
    source_coordinates='stored 518x518 view pixels, not original sheet pixels',
    submission='part_view_attempt generated: sheet=<actual image path>',
    background='transparent; no labels, borders or grid lines')


def generation_contract():
    return dict(GENERATION_CONTRACT)


def prepare_part_sheet(path):
    """Return stored views and reversible pixel-coordinate preprocessing metadata."""
    with Image.open(path) as image:
        image.load()
        if image.format!='PNG' or image.mode!='RGBA':
            raise ValueError('Generated part sheet must be a PNG with actual RGBA transparency')
        boxes=crop_boxes(image.size)
        audit=dict(source_size=list(image.size),stored_view_size=[VIEW_SIZE,VIEW_SIZE],
                   crop_boxes={v:list(b) for v,b in boxes.items()},resize_filter='LANCZOS',views={})
        views={}
        for view,box in boxes.items():
            raw=image.crop(box)
            lo,hi=raw.getchannel('A').getextrema()
            if lo!=0 or hi==0:
                raise ValueError('Each sheet quadrant needs a nonempty object and transparent background: '+view)
            resized=raw.size!=(VIEW_SIZE,VIEW_SIZE)
            result=raw.resize((VIEW_SIZE,VIEW_SIZE),Image.Resampling.LANCZOS) if resized else raw
            if result.getchannel('A').getbbox() is None:
                raise ValueError('Part disappears after resizing: '+view)
            views[view]=result
            sx,sy=VIEW_SIZE/raw.width,VIEW_SIZE/raw.height
            audit['views'][view]=dict(source_crop_size=list(raw.size),resize_applied=resized,
                sheet_to_view=[[sx,0,sx*(.5-box[0])-.5],[0,sy,sy*(.5-box[1])-.5],[0,0,1]],
                view_to_sheet=[[1/sx,0,box[0]+.5/sx-.5],[0,1/sy,box[1]+.5/sy-.5],[0,0,1]])
    audit['split_resized']=any(row['resize_applied'] for row in audit['views'].values())
    return views,audit


def split_part_sheet(path):
    return prepare_part_sheet(path)[0]


def save_native_views(views, directory):
    """Save the prepared views without any further transformation."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    paths={}
    for view,image in views.items():
        path=directory/(view+'.png');image.save(path);paths[view]=str(path)
    return paths
