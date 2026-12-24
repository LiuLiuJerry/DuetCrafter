"""Short-lived rendering worker: release CUDA memory while awaiting agent review."""
import argparse
from pathlib import Path
import os
import subprocess
import trimesh
from ..harness.storage import read,write,lock
from ..schemas import SceneSpec
from .views import previews,part_previews


def choose_render_gpu(requested,minimum_free_mib=4096):
    """Rendering may share a card with sufficient memory; model policy is separate."""
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free',
                                  '--format=csv,noheader,nounits'],text=True).splitlines()
    cards=[]
    for row in rows:
        index,uid,used,free=[v.strip() for v in row.split(',')]
        if requested=='auto' or requested in (index,uid):
            cards.append(dict(index=index,uuid=uid,used_mib=int(used),free_mib=int(free)))
    eligible=[c for c in cards if c['free_mib']>=minimum_free_mib]
    if not eligible:raise RuntimeError(f'No requested GPU has {minimum_free_mib} MiB free for rendering')
    return dict(max(eligible,key=lambda c:c['free_mib']),allocation='shared_render',minimum_free_mib=minimum_free_mib)


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',default='auto')
    a=p.parse_args();job=read(a.job);spec=SceneSpec.model_validate(read(job['scene']))
    resource=Path(os.environ.get('DUETCRAFTER_RESOURCE_DIR','~/.cache/duetcrafter')).expanduser()
    with lock(resource/'gpu-model.lock'):
        gpu=choose_render_gpu(a.gpu);os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
        if job.get('kind')=='parts':
            part_previews(spec,job['sources'],job['output'],job.get('references'))
            write(Path(job['output'])/'render_metadata.json',dict(gpu=gpu,stage='model_checks'))
            return
        scene=trimesh.load(job['assembly'],force='scene',process=False)
        visible=[]
        for name in scene.graph.nodes_geometry:
            matrix,geom=scene.graph[name];mesh=scene.geometry[geom].copy()
            if name.endswith('_covered'):continue
            mesh.apply_transform(matrix);visible.append((name,mesh))
        result=previews(spec,job['sources'],visible,job['reference'],job['output'],job.get('parts_directory'),
                        color_manifest=job.get('part_colors'))
        write(Path(job['output'])/'render_metadata.json',dict(gpu=gpu,metrics=result))


if __name__=='__main__':main()
