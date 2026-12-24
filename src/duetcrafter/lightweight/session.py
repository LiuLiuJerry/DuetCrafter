"""Long-lived host for trusted agent scripts, with whole-scene review and refinement."""
from contextlib import chdir, redirect_stdout
import json
import os
from pathlib import Path
import shutil
import sys
import time
import tempfile
import uuid

import numpy as np
from PIL import Image
import trimesh

from ..harness.artifact_sequence import next_directory
from ..harness.engine import prompt
from ..harness.release import working_path, commit_publication
from ..harness.export_programs import write_assembly_script
from ..harness.storage import lock, now, read, sha, write
from ..part_view_images import generation_contract, prepare_part_sheet, save_native_views
from ..pipeline import ReviewerConfig, resolve_policy
from ..schemas import Policy
from . import reviewer
from .resident import ResidentModels
from .tools import NEURAL_SOURCE, NeuralModeling, arap_for_mode, modeling_routes, part_id


def work_root(output):
    path = Path(output).resolve()
    return path if path.name == 'tmp' and (path / 'lightweight.json').is_file() else working_path(path)


def create(root, image, *, config_dir=None, brief='', graph_policy=None, agent_model=None, reference_views=None):
    output, image = Path(root).resolve(), Path(image).resolve()
    policy = resolve_policy(graph_policy, pipeline='lightweight', agent_model=agent_model)
    review = ReviewerConfig.model_validate(policy.get('reviewer', {}))
    cfg = Policy.model_validate(policy.get('model', {}))
    config_dir = Path(config_dir or 'configs')
    models = dict(geometry=read(config_dir/'step1x.local.json'),
                  texture=read(config_dir/'texture.local.json'),
                  settings=cfg.model_dump(include={'num_tokens', 'seed', 'mesh_resolution', 'num_faces'}))
    with Image.open(image) as im:
        im.verify()
    if reference_views is not None:
        reference_views = Path(reference_views)
        for view in reviewer.VIEWS:
            with Image.open(reference_views/f'{view}.png') as im:
                if im.format != 'PNG' or not im.convert('RGBA').getbbox():
                    raise ValueError(f'Expected a nonempty PNG reference for {view}')
                im.load()
    instructions = prompt('lightweight', decomposition_level=policy['decomposition_level'], arap_mode=policy['arap_mode'])
    output.mkdir(exist_ok=False, parents=True)
    root = working_path(output)
    root.mkdir()
    ref = root/('reference'+image.suffix.lower())
    shutil.copyfile(image, ref)
    (root/'instructions.md').write_text(instructions)
    (root/'reviewer.md').write_text(prompt('lightweight_reviewer', decomposition_level=policy['decomposition_level']))
    state = dict(output_directory=str(output), run_id=uuid.uuid4().hex, status='awaiting_script', pipeline_mode='lightweight', pipeline=policy['pipeline'],
                 arap_mode=policy['arap_mode'],
                 reviewer_max_rounds=review.max_rounds, reviewer_rounds=0,
                 decomposition_level=policy['decomposition_level'],
                 agent_model=policy['agent_model'], brief=brief, reference=ref.name,
                 reference_sha256=sha(ref), models=models, size=cfg.render_size, created_at=now())
    if reference_views is not None:
        folder = root/'reference_views'
        folder.mkdir()
        for view in reviewer.VIEWS:
            shutil.copyfile(reference_views/f'{view}.png', folder/f'{view}.png')
        state['reference_view_hashes'] = _view_hashes(folder)
    write(root/'lightweight.json', state)
    return status(root)


def _view_hashes(folder):
    return {v: sha(folder/f'{v}.png') for v in reviewer.VIEWS}


def _review_progress(root, state):
    used = state['reviewer_rounds']
    limit = state['reviewer_max_rounds']
    return dict(used=used, max_rounds=limit, remaining=max(0, limit-used))


def status(root):
    root = work_root(root)
    state = read(root/'lightweight.json')
    return dict(run=state['output_directory'], status=state['status'], pipeline='lightweight',
                decomposition_level=state.get('decomposition_level', 1), arap_mode=state.get('arap_mode','all'),
                review_progress=_review_progress(root, state),
                whole_reference_views=reviewer.whole_views(root, state) if state.get('reference_view_hashes') else None,
                reference=str(root/state['reference']), brief=state['brief'], script=str(root/'model.py'),
                instructions=str(root/'instructions.md'), latest=state.get('latest'),
                reviewer=state.get('reviewer'))


def render_scene(parts, directory, size):
    from ..assembly.landmark_pose import source_cameras, render_four
    from ..render.part_colors import part_color_manifest
    scene = trimesh.Scene()
    for name, mesh in parts.items():
        part_id(name)
        if (not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or
                not np.isfinite(mesh.vertices).all() or mesh.extents.max() <= 0):
            raise ValueError(f'Invalid mesh for {name}')
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.export(directory/'assembled.glb')
    cameras = source_cameras(scene, size)
    colors = {k:v['rgb'] for k,v in part_color_manifest(parts)['parts'].items()}
    render_four(parts, cameras, directory, size=size, part_colors=colors)
    return {mode: str(directory/(mode+'_four_views.png')) for mode in reviewer.MODES}


class Session:
    def __init__(self, root, models, image_generator, review_agent=None):
        self.root = work_root(root)
        os.environ['DUETCRAFTER_RENDER_CACHE_DIR'] = str(self.root / '.render-cache')
        self.state = read(self.root/'lightweight.json')
        self.neural = NeuralModeling(self.root, self.state, models, image_generator)
        self.review_agent = review_agent

    def _ensure_reference_views(self):
        if not self.state.get('reference_view_hashes'):
            folder = self.root/'reference_views'
            folder.mkdir(exist_ok=True)
            contract = generation_contract()
            contract.pop('submission')
            request = dict(event='four_views', scope='whole', id='whole_reference',
                           reference=str(self.neural.reference), brief=self.state['brief'], contract=contract,
                           prompt='Generate a transparent RGBA PNG 2x2 sheet of the complete object in the '
                                  'original reference. Preserve every part, attachment, pose, proportion, '
                                  'material and spatial relationship. Top row front (+Z), back (-Z). '
                                  'Bottom row from -X (front points right), from +X (front points left). '
                                  'Keep uniform scale, consistent geometry and complete silhouettes. '
                                  'Infer hidden surfaces. No text, borders, shadows or grid lines.')
            write(folder/'request.json', request)
            sheet = Path(self.neural.image_generator(request))
            views, audit = prepare_part_sheet(sheet)
            if sheet.resolve() != folder/'views.png':
                shutil.copyfile(sheet, folder/'views.png')
            save_native_views(views, folder)
            write(folder/'views.json', audit)
            self.state['reference_view_hashes'] = _view_hashes(folder)
            write(self.root/'lightweight.json', self.state)
        return reviewer.whole_views(self.root, self.state)

    def build(self, *, regenerate=None, refine=False):
        started = time.monotonic()
        if not _review_progress(self.root, self.state)['remaining']:
            raise ValueError('Reviewer round limit reached. The last decision is preserved.')
        if refine and not self.state.get('latest'):
            raise ValueError('Compile a first version before refining')
        if sha(self.neural.reference) != self.state['reference_sha256']:
            raise ValueError('Reference changed. Create a new run for this image.')
        references = self._ensure_reference_views()
        self.neural.begin([] if regenerate is None else regenerate)
        path = self.root/'model.py'
        source = path.read_text()
        scope = dict(__file__=str(path), __name__='lightweight_model')
        with chdir(self.root):
            exec(compile(source, str(path), 'exec'), scope)
            if not callable(scope.get('build')):
                raise ValueError('Define build(neural_modeling, arap) in model.py')
            parts = scope['build'](self.neural, arap_for_mode(self.state.get('arap_mode','all')))
        if self.neural.replace:
            raise ValueError('Unused regeneration IDs: '+str(sorted(self.neural.replace)))
        if not isinstance(parts, dict) or not parts:
            raise ValueError('build must return a nonempty dict of meshes')
        directory = next_directory(self.root/'revisions')
        (directory/'model.py').write_text(source)
        images = render_scene(parts, directory, self.state['size'])
        report = dict(event='review', revision=directory.name, operation='refine' if refine else 'compile',
                      parts=list(parts), part_routes=modeling_routes(parts),
                      neural_sources={name: mesh.metadata[NEURAL_SOURCE] for name, mesh in parts.items()
                                      if mesh.metadata.get(NEURAL_SOURCE)},
                      mesh=str(directory/'assembled.glb'), views=images,
                      evidence_id=reviewer.evidence_id(directory),
                      reference=str(self.neural.reference), whole_reference_views=references, neural=self.neural.calls,
                      seconds=time.monotonic()-started)
        write(directory/'review.json', report)
        self.state.update(status='review', latest=report)
        self.state.pop('notes', None)
        self.state.pop('reviewer', None)
        write(self.root/'lightweight.json', self.state)
        return report

    def _verify_revision(self):
        latest = self.state['latest']
        revision = self.root/'revisions'/latest['revision']
        if sha(revision/'model.py') != sha(self.root/'model.py'):
            raise ValueError('Script changed since review. Compile again before finishing.')
        if sha(self.neural.reference) != self.state['reference_sha256']:
            raise ValueError('Reference changed. Create a new run for this image.')
        if latest.get('evidence_id') != reviewer.evidence_id(revision):
            raise ValueError('Review evidence changed or predates independent review. Compile again.')
        return revision

    def finish(self, notes):
        if not self.state.get('latest') or not isinstance(notes, str) or not notes.strip():
            raise ValueError('Review the assembled views and record findings before finishing')
        revision = self._verify_revision()
        if self.state.get('reviewer'):
            if (self.state['status'] == 'publishing' or
                    (self.state['status'] == 'review_limit_reached'
                     and self.state.get('exported_revision') != revision.name)):
                self._publish(revision)
            return status(self.root)
        progress = _review_progress(self.root, self.state)
        if not progress['remaining']:
            raise ValueError('Reviewer round limit reached')
        if self.review_agent is None:
            raise ValueError('An independent reviewer is required before finishing')
        packet = reviewer.request(self.root, self.state)
        verdict = reviewer.validate(packet, self.review_agent(packet))
        self._verify_revision()
        reviewer.whole_views(self.root, self.state)
        write(revision/'reviewer.json', verdict)
        rejected = 'review_limit_reached' if progress['remaining'] == 1 else 'needs_refinement'
        self.state.update(status='publishing' if verdict['pass'] else rejected,
                          reviewer_rounds=progress['used']+1,
                          notes=notes, reviewer=verdict)
        write(self.root/'lightweight.json', self.state)
        if verdict['pass'] or rejected == 'review_limit_reached':
            self._publish(revision)
        return status(self.root)

    def _publish(self, revision):
        publish(self.root, self.state, revision)
        self.state['status'] = 'complete' if self.state['reviewer']['pass'] else 'review_limit_reached'
        self.state['exported_revision'] = revision.name
        write(self.root/'lightweight.json', self.state)


def publish(root, state, revision):
    """Export final assets independently of their recorded visual review outcome."""
    from .artifacts import stage_sources
    root, revision = Path(root), Path(revision)
    output = Path(state['output_directory'])
    with lock(root / '.publish.lock'):
        with tempfile.TemporaryDirectory(prefix='publication-', dir=root) as temporary:
            stage = Path(temporary)
            shutil.copyfile(revision / 'model.py', stage / 'model.py')
            shutil.copyfile(root / state['reference'], stage / state['reference'])
            refs = stage / 'reference_views'
            refs.mkdir()
            for view in reviewer.VIEWS:
                shutil.copyfile(root / 'reference_views' / (view + '.png'), refs / (view + '.png'))
            if (root / 'reference_views' / 'views.png').is_file():
                shutil.copyfile(root / 'reference_views' / 'views.png', refs / 'views.png')
            neural_parts = stage_sources(root, state['latest'].get('neural', []), stage)
            scene = trimesh.load(revision / 'assembled.glb', force='scene', process=False)
            parts = {}
            for pid in state['latest']['parts']:
                matrix, geometry = scene.graph[pid]
                folder = Path('parts') / pid
                (stage / folder).mkdir(parents=True)
                mesh_path = folder / 'mesh.glb'
                scene.geometry[geometry].export(stage / mesh_path)
                parts[pid] = dict(mesh=str(mesh_path), source_mesh=str(mesh_path),
                                 transform=np.asarray(matrix).tolist(),
                                 modeling_route=state['latest']['part_routes'][pid])
                source = (state['latest'].get('neural_sources', {}).get(pid)
                          or scene.geometry[geometry].metadata.get(NEURAL_SOURCE))
                if source in neural_parts:
                    parts[pid]['neural_source'] = source
            write_assembly_script(stage, parts)
            assembly = stage / 'assembly'
            assembly.mkdir()
            shutil.copyfile(revision / 'assembled.glb', assembly / 'assembled.glb')
            for mode in reviewer.MODES:
                shutil.copyfile(revision / (mode + '_four_views.png'),
                                assembly / ('assembly_' + mode + '_four_views.png'))
                for view in reviewer.VIEWS:
                    shutil.copyfile(revision / f'{mode}_{view}.png', assembly / f'{mode}_{view}.png')
            for name in ('part_colors.json',):
                shutil.copyfile(revision / name, assembly / name)
            write(stage / 'plan.json', dict(format='duetcrafter_result_v1', pipeline='lightweight',
                status='complete' if state['reviewer']['pass'] else 'review_limit_reached',
                run_id=state['run_id'], revision=revision.name, model='model.py',
                assembly_script='assemble.py', parts=parts, neural_parts=neural_parts,
                review=state['reviewer'], reference=state['reference'], finished_at=now()))
            commit_publication(stage, output, root)


def export_result(output):
    """Recover final deliverables from an existing run without inference or re-review."""
    root = work_root(output)
    state = read(root / 'lightweight.json')
    if state['status'] not in ('complete', 'publishing', 'review_limit_reached') or not state.get('reviewer'):
        raise ValueError('Export requires a final reviewed revision')
    revision = root / 'revisions' / state['latest']['revision']
    if state['latest']['evidence_id'] != reviewer.evidence_id(revision):
        raise ValueError('Final review evidence changed before export')
    publish(root, state, revision)
    if state['status'] == 'publishing':
        state.update(status='complete', exported_revision=revision.name)
        write(root / 'lightweight.json', state)
    return dict(output=state['output_directory'], status=state['status'], revision=revision.name,
                review_passed=state['reviewer']['pass'], plan=str(Path(state['output_directory']) / 'plan.json'))


def interact(root, models, incoming, outgoing, *, review_agent=None):
    def send(event):
        print(json.dumps(event, ensure_ascii=False), file=outgoing, flush=True)

    def receive():
        line = incoming.readline()
        if not line:
            raise EOFError
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError('Expected a JSON object')
        return row

    def generate(request):
        send(request)
        reply = receive()
        if reply.get('id') != request['id'] or not reply.get('sheet'):
            raise ValueError('Provide the reviewed four-view PNG for '+request['id'])
        return reply['sheet']

    def host_review(packet):
        send(packet)
        return receive()

    session = Session(root, models, generate, review_agent or host_review)
    send(dict(event='ready', **status(root), prompt=(root/'instructions.md').read_text(),
              initialization=models.initialization))
    while True:
        try:
            row = receive()
            op = row.get('op')
            if op in ('compile', 'refine'):
                send(session.build(regenerate=row.get('regenerate'), refine=op=='refine'))
            elif op == 'finish':
                decision = session.finish(row.get('notes'))
                send(dict(event='reviewer_result', **decision))
                if decision['status'] in ('complete', 'review_limit_reached'):
                    return
            elif op == 'quit':
                return
            else:
                raise ValueError('Expected compile, refine, finish or quit')
        except EOFError:
            return
        except Exception as error:
            send(dict(event='error', message=str(error), error=type(error).__name__))


def serve(root, gpu='auto', texture_gpu=None, *, review_agent=None):
    root = work_root(root)
    os.environ['DUETCRAFTER_RENDER_CACHE_DIR'] = str(root / '.render-cache')
    with lock(root/'.session.lock', blocking=False):
        state = read(root/'lightweight.json')
        logs = next_directory(root/'sessions')
        models = ResidentModels(logs, state['models'], gpu, texture_gpu)
        try:
            os.environ['CUDA_VISIBLE_DEVICES'] = models.gpu
            outgoing = sys.stdout
            with redirect_stdout(sys.stderr):
                interact(root, models, sys.stdin, outgoing, review_agent=review_agent)
        finally:
            models.close()
