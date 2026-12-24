"""Shared image/geometry templates with independent placement for every member."""
import numpy as np
import trimesh
from .storage import digest,sha


def share_templates(data):
    """Share generation inputs without changing any member's bounds or pose."""
    nodes={n['id']:n for n in data['nodes']}
    for group in data.get('groups',[]):
        canonical=nodes[group['canonical']]
        for pid in group['members']:
            node=nodes[pid]
            # Reuse bytes rather than redraw two nominally identical parts independently.
            # Mirror groups use the canonical conditioning view; mirror the mesh later.
            node['image']=canonical['image']
            node['image_placement']=canonical.get('image_placement','alpha_fit')
            if pid!=group['canonical']:
                node['backend']=canonical['backend'];node['recipe']=canonical['recipe']
                node['shape_class']=canonical.get('shape_class','irregular');node['shape_reason']=canonical.get('shape_reason','')
                node['mesh']=canonical['mesh'] if canonical['backend']=='asset' else None
                node['textured_mesh']=None
    return data


def canonical_id(graph,pid):
    return next((g.canonical for g in graph.groups if pid in g.members),pid)


def aliases(graph):
    return {pid:g.canonical for g in graph.groups for pid in g.members if pid!=g.canonical}


def materialize(store,graph,sources,task_prefix='symmetry'):
    from .engine import run_task
    sources=dict(sources)
    rows=[]
    for group in graph.groups:
        source=sources[group.canonical]
        for pid in group.members:
            if pid==group.canonical:continue
            if group.kind=='identical':sources[pid]=source
            else:
                def mirror(out):
                    mesh=trimesh.load(store.root/source,force='mesh',process=False)
                    matrix=np.eye(4);matrix['xyz'.index(group.axis),'xyz'.index(group.axis)]=-1
                    # apply_transform also reverses face winding for a reflection.
                    mesh.apply_transform(matrix);target=out/'mesh.glb';mesh.export(target)
                    check=trimesh.load(target,force='mesh',process=False)
                    if len(check.faces)!=len(mesh.faces) or not np.allclose(check.vertices,mesh.vertices,atol=2e-6):
                        raise ValueError('Mirror export changed shared geometry')
                    return [target],dict(mesh=str(target.relative_to(store.root)),source_mesh=source,
                        source_sha256=sha(store.root/source),axis=group.axis,transform=matrix.tolist())
                from .part_availability import call
                result=call(store,pid,task_prefix,run_task,store,task_prefix+':'+pid,digest(dict(source_sha=sha(store.root/source),axis=group.axis)),mirror)
                sources[pid]=result['mesh']
        rows.append(dict(group=group.id,canonical=group.canonical,members=group.members,kind=group.kind,
                         shared_geometry=True,axis=group.axis,canonical_image=next(n.image for n in graph.nodes if n.id==group.canonical),
                         member_meshes={pid:sources[pid] for pid in group.members},pose_policy='independent_similarity',passed=True))
    return sources,dict(passed=all(x['passed'] for x in rows),groups=rows)
