"""Stable Morandi part colors, shaded from an existing scene raster."""
import numpy as np
from PIL import Image

# Keep this 20-entry table ordered: new independent parts wrap back to index 0.
MORANDI_PALETTE = (
    '#A8B5A2', '#B6A5A1', '#A4B0BE', '#C4B49F', '#A8A0B5',
    '#9EB4AE', '#C1A3A0', '#B6B7A4', '#9FA6B2', '#C6B8B4',
    '#B5A9BC', '#A6B7BC', '#B7A58E', '#ADB7C3', '#C3AFB9',
    '#B5BDA5', '#A3AAA0', '#C0B69E', '#AAB2AA', '#B0A4A0',
)


def part_color_manifest(part_ids, groups=()):
    """Assign one palette slot per independent part or mirror/repetition group."""
    canonical={}
    for group in groups:
        row=group.model_dump() if hasattr(group,'model_dump') else group
        for member in row['members']:canonical[member]=row['canonical']
    indices={};parts={}
    for pid in part_ids:
        key=canonical.get(pid,pid)
        if key not in indices:indices[key]=len(indices)%len(MORANDI_PALETTE)
        index=indices[key];color=MORANDI_PALETTE[index]
        parts[pid]=dict(color=color,rgb=[int(color[i:i+2],16) for i in (1,3,5)],
            palette_index=index,shared_with=key)
    return dict(palette=list(MORANDI_PALETTE),parts=parts)


def colored_clay(row, colors):
    """Reuse owners/normals/alpha; no material edits or extra rasterization."""
    owners=np.asarray(row['owners']);part_ids=row['part_ids'];valid=owners>=0
    if set(part_ids)-set(colors):raise ValueError('Missing part color in current scene')
    table=np.asarray([colors[p] for p in part_ids],dtype=np.float32)
    if table.shape!=(len(part_ids),3) or not np.isfinite(table).all() or np.any((table<0)|(table>255)):
        raise ValueError('Part colors must be finite RGB triples in [0,255]')
    light=np.array([-.3,.5,1.],dtype=np.float32);light/=np.linalg.norm(light)
    shade=.55+.45*np.maximum(np.asarray(row['normal_camera'])@light,0)
    rgba=np.empty((*owners.shape,4),dtype=np.uint8)
    rgba[:,:,:3]=np.clip(table[np.maximum(owners,0)]*shade[...,None],0,255).astype(np.uint8)
    rgba[~valid,:3]=242;rgba[:,:,3]=valid.astype(np.uint8)*255
    return Image.fromarray(rgba)
