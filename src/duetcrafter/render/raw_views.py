"""Pixel-preserving RGBA layouts for original image evidence."""
from pathlib import Path
from PIL import Image


def rgba_grid(images, output, *, columns=2):
    """Paste complete source images without resizing, labels or alpha blending."""
    if not images or columns < 1:
        raise ValueError('A nonempty image list and positive columns are required')
    sizes=[]
    for path in images:
        if path:
            with Image.open(path) as im:sizes.append(im.size)
    if not sizes:raise ValueError('At least one source image is required')
    width=max(s[0] for s in sizes);height=max(s[1] for s in sizes)
    cols=min(columns,len(images));rows=(len(images)+cols-1)//cols
    canvas=Image.new('RGBA',(cols*width,rows*height),(0,0,0,0))
    for i,path in enumerate(images):
        if path:
            with Image.open(path) as im:
                # No mask: preserve even the RGB bytes under zero/partial alpha.
                canvas.paste(im.convert('RGBA'),((i%cols)*width,(i//cols)*height))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(output)
    return output
