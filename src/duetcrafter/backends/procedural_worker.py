"""Run an agent-authored Python builder in a separate, resource-limited process.

This is process/resource isolation, not a hostile-code filesystem sandbox.
No harness state, credentials or model weights are passed to the program.
"""
import json
from pathlib import Path
import resource
import runpy
import sys


def main():
    program,parameters,seconds=sys.argv[1:]
    resource.setrlimit(resource.RLIMIT_CPU,(int(seconds),int(seconds)+1))
    resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(256*1024**2,256*1024**2))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))
    import numpy as np
    import trimesh
    namespace=runpy.run_path(program,run_name='procedural_builder')
    builder=namespace.get('build_mesh')
    if not callable(builder):raise ValueError('Define build_mesh(parameters) returning a trimesh.Trimesh or trimesh.Scene')
    result=builder(json.loads(Path(parameters).read_text()))
    if isinstance(result,trimesh.Scene):result=result.to_mesh()
    if not isinstance(result,trimesh.Trimesh):raise ValueError('build_mesh must return actual triangle geometry')
    if not len(result.vertices) or not len(result.faces) or not np.isfinite(result.vertices).all():
        raise ValueError('Empty or nonfinite procedural geometry')
    if len(result.faces)>2_000_000:raise ValueError('Procedural output exceeds 2 million triangles')
    if result.faces.min()<0 or result.faces.max()>=len(result.vertices):raise ValueError('Invalid face indices')
    result.export('raw_mesh.glb')


if __name__=='__main__':main()
