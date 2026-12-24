"""Persist canonical geometry reduction before review, UVs and texture inference."""
import shutil
import time
import numpy as np
import trimesh
from ..geometry.postprocess import MIN_FACE_AREA
from .storage import digest, sha, write


def prepare_geometry(store, part_id, source, face_limit):
    from .engine import run_task
    source_hash=sha(store.root/source)
    fingerprint=digest(dict(source_sha256=source_hash,face_limit=face_limit,
                            method='trimesh_quadric_welded_v2_checked_fallback'))
    def build(out):
        started=time.perf_counter()
        from .assembly_runtime import runtime
        original=runtime(store).source('asset:'+source_hash,store.root/source)
        before=len(original.faces);target=out/'mesh.glb';attempts=[]
        if before>face_limit:
            # Simplification changes topology and intentionally has no UV data.
            # Never send this geometry to assembly as if it had real textures.
            geometry=trimesh.Trimesh(original.vertices.copy(),original.faces.copy(),process=False)
            geometry.merge_vertices()
            was_closed=bool(geometry.is_watertight)
            for aggression in (7,5):
                reduced=geometry.simplify_quadric_decimation(face_count=face_limit,aggression=aggression)
                valid=(0<len(reduced.faces)<=face_limit and np.isfinite(reduced.vertices).all()
                       and np.all(reduced.area_faces>=MIN_FACE_AREA)
                       and (not was_closed or reduced.is_watertight))
                attempts.append(dict(aggression=aggression,faces=len(reduced.faces),
                                     watertight=bool(reduced.is_watertight),passed=bool(valid)))
                if valid:break
            else:
                raise ValueError('Simplification failed triangle-count/degeneracy/closure checks after conservative retry')
            reduced.export(target)
        else:
            # No upsampling and no needless loss of imported UV/material data.
            shutil.copy2(store.root/source,target)
        from .assembly_runtime import checked_mesh
        validation=checked_mesh(store,target)
        if sha(store.root/source)!=source_hash:raise ValueError('Source changed during simplification')
        report=dict(source_sha256=source_hash,target_faces=face_limit,before_faces=before,
            after_faces=validation['faces'],simplified=before>face_limit,
            texture_regeneration_required=before>face_limit,
            method='trimesh.simplify_quadric_decimation',attempts=attempts,seconds=time.perf_counter()-started)
        write(out/'simplification.json',report);write(out/'validation.json',validation)
        return [target,out/'simplification.json',out/'validation.json'],dict(
            mesh=str(target.relative_to(store.root)),validation=validation,simplification=report)
    return run_task(store,'simplify_geometry:'+part_id,fingerprint,build)
