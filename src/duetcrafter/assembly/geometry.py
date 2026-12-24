"""Actual surface and conservative occupancy queries shared by contact diagnostics."""
import numpy as np
import trimesh

VIEWS = {'front': (0,0,1), 'back': (0,0,-1), 'left': (-1,0,0), 'right': (1,0,0)}


def ray_scene(mesh):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene(nthreads=8)
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return scene


def signed(scene, points):
    import open3d as o3d
    return scene.compute_signed_distance(o3d.core.Tensor(np.asarray(points, np.float32)), nthreads=8, nsamples=3).numpy()


def query_watertight(mesh):
    """Ignore duplicated UV seam vertices for geometric closure checks only."""
    query = trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)
    query.merge_vertices()
    return bool(query.is_watertight)


def collision_query(mesh, *, scene_factory=None):
    """Closed occupancy proxy for tiny sliver holes only; original face IDs remain.

    Caps never enter rendering, landmark maps, exported assets or deformation.
    Larger/multiple/nonmanifold openings remain unverified, never silently filled.
    Limits are relative to mesh span and invariant under uniform pose scale.
    """
    scene_factory = scene_factory or ray_scene
    query=trimesh.Trimesh(mesh.vertices.copy(),mesh.faces.copy(),process=False)
    query.merge_vertices()
    evidence=dict(source_closed=bool(query.is_watertight),proxy_closed=bool(query.is_watertight),
        added_query_faces=0,original_faces_preserved=True,render_mesh_modified=False)
    if query.is_watertight:return scene_factory(mesh),True,evidence
    count=len(query.faces);candidate=query.copy();candidate.fill_holes()
    caps=candidate.triangles[count:];span=float(max(query.extents))
    if len(caps) and len(caps)<=8 and candidate.is_watertight and candidate.is_winding_consistent:
        area=trimesh.triangles.area(caps)
        longest=np.linalg.norm(caps-np.roll(caps,1,axis=1),axis=2).max(axis=1)
        width=2*area/np.maximum(longest,1e-30)
        acceptable=(area.sum()<=1e-6*span**2 and np.all(width<=1e-4*span)
                    and np.all(longest<=.025*span))
        evidence.update(candidate_caps=len(caps),relative_cap_area=float(area.sum()/span**2),
            maximum_relative_width=float(width.max()/span),maximum_relative_edge=float(longest.max()/span))
        if acceptable:
            # Append caps after the exact original faces, preserving annotation indices.
            vertices=np.concatenate([mesh.vertices,caps.reshape(-1,3)])
            faces=np.concatenate([mesh.faces,np.arange(len(mesh.vertices),len(vertices)).reshape(-1,3)])
            proxy=trimesh.Trimesh(vertices,faces,process=False)
            evidence.update(proxy_closed=True,added_query_faces=len(caps),method='bounded_sliver_caps_for_occupancy_only')
            return ray_scene(proxy),True,evidence
    evidence['reason']='Open/nonmanifold surface exceeds conservative query-only sliver repair bounds'
    return scene_factory(mesh),False,evidence
