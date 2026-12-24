"""Child-centered observation cameras; bounds frame pixels, never solve a pose."""
from copy import deepcopy
import numpy as np
from PIL import Image
from ..assembly.camera import project, focal_length, perspective
from ..multiview import VIEWS
from .assembly_runtime import runtime
from .assembly_render import cached_four
from .reference_crops import prepare_reference_crops
from .storage import read, sha

CONTRACT = 'assembly_local_four_views_v2'


def enabled(graph, owner):
    node=next(n for n in graph.nodes if n.id==owner)
    return (set(graph.reference_views)==set(VIEWS) and set(node.views)==set(VIEWS)
            and all(node.views[v].image_box is not None for v in VIEWS))


def related_paths(graph, owner, paths):
    """Current part plus already placed direct endpoints, for fit observation only."""
    related={owner}
    for edge in graph.edges:
        if owner in (edge.parent,edge.child):related.update((edge.parent,edge.child))
    for edge in graph.neighbor_edges:
        if owner in (edge.a,edge.b):related.update((edge.a,edge.b))
    return {pid:path for pid,path in paths.items() if pid in related}


def interface_points(store, owner, paths):
    """Frame existing bound contact anchors on the actual placed parent surface.

    This only changes observation windows. Fit does not require contact marking.
    """
    record=store.state().get('node_contact_regions',{}).get(owner)
    if not record or record.get('status')!='annotated':return []
    path=store.root/record['resolved']
    if sha(path)!=record['resolved_sha256']:raise ValueError('Local view contact evidence changed')
    points=[]
    for connection in read(path)['connections']:
        parent=connection['parent']
        if connection['child']!=owner or parent not in paths:continue
        mesh=runtime(store).source('local_interface:'+parent,paths[parent])
        for contact in connection['contacts']:
            anchor=contact['parent']['anchor']
            points.append(np.asarray(anchor['barycentric'])@mesh.triangles[anchor['face']])
    return points


def zoom_camera(camera, box, size):
    """Rerasterize a square full-camera window at native local resolution.

    Keeping the original eye/extrinsics preserves actual perspective and relative
    positions. This changes raster sampling; it is not an enlargement of old RGB.
    """
    box=np.asarray(box,float);span=box[2:]-box[:2]
    if box.shape!=(4,) or not np.isfinite(box).all() or np.any(span<=0) or not np.isclose(*span):
        raise ValueError('Finite square local camera window required')
    ratio=size/span[0];result=deepcopy(camera)
    result.update(size=[size,size],scale=camera['scale']*ratio,
        cx=(camera['cx']-box[0])*ratio,cy=(camera['cy']-box[1])*ratio)
    if perspective(camera):result['focal_pixels']=focal_length(camera)*ratio
    return result


def prepare(store, graph, owner, paths, cameras, size, *, previous=None, include_reference=True, modes=None):
    node=next(n for n in graph.nodes if n.id==owner)
    refs={v:str(store.root/p) for v,p in graph.reference_views.items()}
    crops=prepare_reference_crops(store,node,refs)[0] if include_reference else {}
    meshes=[runtime(store).source('local:'+owner,paths[owner])]
    if previous:meshes.append(runtime(store).source('local_previous:'+owner,previous[owner]))
    anchors=interface_points(store,owner,paths)
    local={};frames={}
    for view in VIEWS:
        camera=cameras[view]
        boxes=[]
        if include_reference:
            with Image.open(refs[view]) as image:reference_size=np.asarray(image.size)
            box=np.asarray(node.views[view].image_box)*np.tile(np.asarray(camera['size'])/reference_size,2)
            boxes.append(box)
        interface_xy=project(np.asarray(anchors),camera) if anchors else np.empty((0,2))
        if len(interface_xy):
            if not np.isfinite(interface_xy).all():raise ValueError('Nonfinite interface projection in local camera')
            boxes.append(np.r_[interface_xy.min(0),interface_xy.max(0)])
        for mesh in meshes:
            xy=project(mesh.vertices,camera)
            if not np.isfinite(xy).all():raise ValueError('Nonfinite child projection in local camera')
            boxes.append(np.r_[xy.min(0),xy.max(0)])
        boxes=np.asarray(boxes);lo=boxes[:,:2].min(0);hi=boxes[:,2:].max(0)
        center=(lo+hi)/2;span=max(32.,float((hi-lo).max())*1.4)
        window=np.r_[center-span/2,center+span/2]
        local[view]=zoom_camera(camera,window,size)
        frames[view]=dict(window_in_global_pixels=window.tolist(),global_size=camera['size'],
            interface_points_in_global_pixels=interface_xy.tolist(),
            local_size=[size,size],local_to_global=[[span/size,0,float(window[0])],
                [0,span/size,float(window[1])],[0,0,1]])
        if include_reference:
            frames[view].update(reference_crop=crops[view],reference_independently_cropped=True)
    scene=cached_four(store,paths,local,size,modes=modes)
    before=cached_four(store,previous,local,size,modes=modes) if previous else None
    result=dict(contract=CONTRACT,scene=scene,previous_scene=before,frames=frames,
        note='All supplied parts are rendered with true occlusion. Only observation intrinsics change; '
             'no pose is inferred from boxes. '
             'Windows contain the current child, its accepted predecessor and existing parent contact anchors when available. '
             'Current and previous candidates share exactly the same local cameras. ARAP annotations use '
             'the native local control_plan_views pixel grid and its bound camera, never the overview.')
    if include_reference:
        result.update(reference_views={v:crops[v]['image'] for v in VIEWS},reference_crops=crops)
        result['note']+=' Reference crops are independent display windows, not pixel registration.'
    return result
