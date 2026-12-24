"""Visible reference crops -> bounded Python-program task -> existing mesh pipeline."""
from pathlib import Path
import math
import json
import os
import shutil
import signal
import subprocess
import sys
import uuid

from PIL import Image
from pydantic import Field
from ..schemas import Model
from ..multiview import VIEWS, PartView
from ..render.views import sheet
from .storage import digest,sha,read,write,now


def needs_classification(node):
    return not node.shape_reason and node.backend in ('step1x','procedural_python')


class Program(Model):
    source_fingerprint: str
    python_code: str = Field(min_length=1,max_length=200000)
    parameters: dict = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    observations: list[str] = Field(min_length=1)


def crop_basis(store,graph,node):
    return digest(dict(contract='visible_reference_crops_v1',
        references={v:sha(store.root/p) for v,p in graph.reference_views.items()},
        boxes={v:r.image_box for v,r in node.views.items()},visibility={v:r.visibility for v,r in node.views.items()}))


def reference_evidence(store,graph,node):
    record=node.procedural_reference
    if not record or record['basis']!=crop_basis(store,graph,node):raise ValueError('Stale procedural reference crops')
    for path,h in record['artifact_sha256'].items():
        if sha(store.root/path)!=h:raise ValueError('Procedural reference crop changed')
    return dict(status='reference_crops',placement_mode='none',views={},part_preview=node.image_four_views,
        reference_crops=record['views'],image_review='not_applicable_procedural',overlap_coverage='excluded_unregistered')


def prepare_references(store,graph,node):
    from .engine import run_task
    from .graph_flow import install_graph,current_graph
    basis=crop_basis(store,graph,node)
    if (node.procedural_reference and node.procedural_reference['basis']==basis
            and all((store.root/p).is_file() for p in node.procedural_reference['artifact_sha256'])):
        reference_evidence(store,graph,node);return graph
    if set(node.views)!=set(VIEWS) or any(r.visibility is None for r in node.views.values()):
        raise ValueError('Regular parts require explicit visibility for all four views')
    visible=[v for v in VIEWS if node.views[v].visibility!='hidden']
    if not visible:raise ValueError('Regular part has no visible reference crop')
    def crop(out):
        records={};paths=[]
        for v in visible:
            row=node.views[v];b=row.image_box
            box=[math.floor(b[0]),math.floor(b[1]),math.ceil(b[2]),math.ceil(b[3])]
            with Image.open(store.root/graph.reference_views[v]) as im:
                if not (0<=box[0]<box[2]<=im.width and 0<=box[1]<box[3]<=im.height):raise ValueError('Crop exceeds reference bounds')
                image=im.convert('RGBA').crop(box)
            path=out/(v+'.png');image.save(path);paths.append(path)
            records[v]=dict(image=str(path.relative_to(store.root)),reference=graph.reference_views[v],
                visibility=row.visibility,crop_box=box,size=list(image.size),
                crop_to_reference=[[1,0,box[0]],[0,1,box[1]],[0,0,1]],
                segmented=False,observations='Unscaled reference crop; background and occluders may remain.')
        preview=out/'visible_views.png';sheet(paths,visible,preview,tile=512);paths.append(preview)
        result=dict(basis=basis,views=records,preview=str(preview.relative_to(store.root)),
            texture_view=visible[0],artifact_sha256={str(p.relative_to(store.root)):sha(p) for p in paths})
        write(out/'manifest.json',result)
        return [*paths,out/'manifest.json'],result
    record=run_task(store,'part_reference_crops:'+node.id,basis,crop)
    node.backend='procedural_python'
    node.procedural_reference=record
    node.views={v:PartView(image=record['views'].get(v,{}).get('image',''),image_box=r.image_box,visibility=r.visibility) for v,r in node.views.items()}
    node.image=record['views'][record['texture_view']]['image'];node.image_four_views=record['preview'];node.image_view_sheet=None
    install_graph(store,graph.model_dump())
    return current_graph(store)


def program_basis(store,node):
    from .graph_flow import current_graph
    reference_evidence(store,current_graph(store),node)
    return digest(dict(reference=node.procedural_reference['basis'],part=node.id,
        name=node.name,description=node.description,requirements=node.requirements,shape_reason=node.shape_reason))


def attempts(store,pid):
    return store.state().get('procedural_attempts',{}).get(pid,[])


def remaining(store,pid):
    from .graph_flow import policy
    return max(0,1+policy(store).max_mesh_regenerations-len(attempts(store,pid)))


def ready(store,node):
    value=node.procedural
    if not value or value['basis']!=program_basis(store,node) or not node.mesh:return False
    for key in ('script','parameters'):
        if sha(store.root/value[key])!=value[key+'_sha256']:raise ValueError('Procedural program inputs changed')
    if sha(store.root/node.mesh)!=value['mesh_sha256']:raise ValueError('Procedural output changed')
    return True


def advance(store,graph):
    """Request programs only for canonical regular parts; failed scripts consume budget."""
    from .graph_flow import _request,policy,stop
    from .symmetry import canonical_id
    missing=[]
    for node in graph.nodes:
        if node.id in store.state().get('skipped_parts',{}):continue
        if node.shape_class!='regular' or canonical_id(graph,node.id)!=node.id:continue
        if ready(store,node):continue
        if not remaining(store,node.id):
            missing.append(node.id);continue
        history=attempts(store,node.id)
        basis=program_basis(store,node)
        context=dict(part=node.model_dump(),source_fingerprint=basis,
            reference_views={v:str(store.root/r['image']) for v,r in node.procedural_reference['views'].items()},
            reference_crops=node.procedural_reference['views'],
            remaining_attempts=remaining(store,node.id),max_attempts=1+policy(store).max_mesh_regenerations,
            timeout_seconds=policy(store).procedural_timeout_seconds,
            previous_program=None,previous_error=None,previous_views={},
            coordinate_contract='Build complete local geometry, Y up, front +Z. Preserve observed proportions; assembly solves pose and uniform scale. Crops are unscaled pixels, may contain occluders; infer and record hidden geometry. Return build_mesh(parameters), not output paths.')
        if history:
            last=history[-1]
            context.update(previous_program=dict(python_code=(store.root/last['script']).read_text(),parameters_json=json.dumps(read(store.root/last['parameters']),ensure_ascii=False)),
                previous_error=last.get('error') or ('Previous execution was interrupted' if last['status']=='running' else None))
        fp=digest(dict(basis=basis,attempts=len(history)))
        return _request(store,'procedural_mesh:'+node.id,'procedural_mesh',context,Program.model_json_schema(),fp=fp)
    if missing:
        from .part_availability import enabled,skip,PartSkipped
        if enabled(store):
            for pid in missing:skip(store,pid,'procedural_mesh','No mechanically valid mesh after bounded script attempts',evidence=attempts(store,pid))
            raise PartSkipped('procedural_mesh')
        return stop(store,'procedural_generation_unavailable',dict(parts=missing,reason='No mechanically valid mesh after bounded script attempts'))
    return None


def execute(script,parameters,out,timeout):
    """Only the child process evaluates generated Python; limit its resources and log."""
    from ..backends import procedural_worker
    shutil.copy2(script,out/'build.py');shutil.copy2(parameters,out/'parameters.json')
    env=dict(PATH=os.defpath,LANG='C.UTF-8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    command=[sys.executable,'-I',str(Path(procedural_worker.__file__).resolve()),str(out/'build.py'),str(out/'parameters.json'),str(timeout)]
    with (out/'execution.log').open('wb') as log:
        process=subprocess.Popen(command,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);process.wait()
            raise ValueError(f'Procedural program exceeded {timeout}s') from None
        finally:
            # Reap descendants even when the program exits before its children.
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
    if process.returncode:
        tail=(out/'execution.log').read_text(errors='replace')[-6000:]
        raise ValueError('Procedural program failed:\n'+tail)
    if not (out/'raw_mesh.glb').is_file():raise ValueError('Program produced no mesh')


def submit(store,record,response):
    from .graph_flow import current_graph,install_graph,policy
    from .symmetry import canonical_id
    from .engine import run_task
    from ..evaluation import mesh_check
    from ..geometry.postprocess import postprocess_mesh
    value=Program.model_validate(response);digest(value.parameters)
    graph=current_graph(store);node=next(n for n in graph.nodes if n.id==record['context']['part']['id'])
    basis=program_basis(store,node)
    if node.shape_class!='regular' or canonical_id(graph,node.id)!=node.id:raise ValueError('Only canonical regular parts accept programs')
    if value.source_fingerprint!=basis or record['context']['source_fingerprint']!=basis:raise ValueError('Stale procedural reference')
    if not remaining(store,node.id):raise ValueError('Procedural generation budget exhausted')
    directory=store.path('generate/data/procedural_programs')/node.id/uuid.uuid4().hex
    directory.mkdir(parents=True)
    (directory/'build.py').write_text(value.python_code);write(directory/'parameters.json',value.parameters)
    write(directory/'submission.json',value.model_dump())
    program=dict(id=directory.name,basis=basis,script=store.freeze(directory/'build.py','procedural_script'),
        parameters=store.freeze(directory/'parameters.json','procedural_parameters'),status='running',created_at=now(),
        observations=value.observations,assumptions=value.assumptions)
    with store.transaction() as state:state.setdefault('procedural_attempts',{}).setdefault(node.id,[]).append(program)
    cfg=policy(store)
    def build(out):
        execute(store.root/program['script'],store.root/program['parameters'],out,cfg.procedural_timeout_seconds)
        cleanup=postprocess_mesh(out/'raw_mesh.glb',out/'mesh.glb',cfg.model.floater_area_ratio)
        validation=mesh_check(out/'mesh.glb');write(out/'postprocess.json',cleanup);write(out/'validation.json',validation)
        return list(out.iterdir()),dict(mesh=str((out/'mesh.glb').relative_to(store.root)),validation=validation)
    try:
        result=run_task(store,'procedural_build:'+node.id,digest(program),build)
    except (ValueError,RuntimeError,OSError) as error:
        with store.transaction() as state:
            state['procedural_attempts'][node.id][-1].update(status='failed',error=str(error))
        store.event('procedural_failed',part=node.id,attempt=program['id'],error=str(error))
        return dict(status='generation_failed',remaining_attempts=remaining(store,node.id))
    node.mesh=result['mesh'];node.textured_mesh=None
    node.procedural=dict(basis=basis,attempt_id=program['id'],script=program['script'],parameters=program['parameters'],
        script_sha256=sha(store.root/program['script']),parameters_sha256=sha(store.root/program['parameters']),
        mesh_sha256=sha(store.root/result['mesh']),observations=value.observations,assumptions=value.assumptions)
    install_graph(store,graph.model_dump())
    with store.transaction() as state:
        state['procedural_attempts'][node.id][-1].update(status='complete',mesh=result['mesh'],mesh_sha256=node.procedural['mesh_sha256'])
    store.event('procedural_generated',part=node.id,attempt=program['id'])
    return dict(status='geometry_generated',remaining_attempts=remaining(store,node.id),
                review_required=False)
