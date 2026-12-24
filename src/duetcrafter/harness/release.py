"""Run-local intermediate files and self-contained public outputs."""
import os
import shutil
import tempfile
from pathlib import Path

from .storage import Store, lock, read, write

FORMAT = 'duetcrafter_result_v1'
MODES = ('clay', 'textured', 'part_colored')


def working_path(output):
    return Path(output).resolve() / 'tmp'


def commit_publication(stage, output, work):
    """Publish assets first and the completion manifest last; retain retry backups."""
    import uuid
    stage, output, work = Path(stage), Path(output), Path(work)
    for source in sorted(stage.iterdir(), key=lambda p: (p.name == 'plan.json', p.name)):
        target = output / source.name
        if target.exists() or target.is_symlink():
            previous = work / 'publication_previous' / uuid.uuid4().hex / source.name
            previous.parent.mkdir(parents=True)
            os.replace(target, previous)
        os.replace(source, target)


def result(output):
    path = Path(output) / 'plan.json'
    if not path.is_file():
        return None
    plan = read(path)
    if plan.get('format') != FORMAT:
        raise ValueError('Unsupported DuetCrafter result format')
    return plan


def start(output, image, **options):
    from .engine import create_run
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output directory already exists: {output}')
    work = working_path(output)
    output.mkdir(mode=0o700, parents=True)
    store = create_run(work, image, **options)
    with store.transaction() as state:
        state['output_directory'] = str(output)
    os.environ['DUETCRAFTER_RENDER_CACHE_DIR'] = str(work / '.render-cache')
    return store


def open_run(output):
    output = Path(output).resolve()
    work = working_path(output)
    if not work.is_dir():
        raise ValueError(f'No unfinished run at {output}')
    store = Store(work)
    if store.state().get('output_directory') != str(output):
        raise ValueError('Temporary run does not match the requested output')
    os.environ['DUETCRAFTER_RENDER_CACHE_DIR'] = str(work / '.render-cache')
    return store


def _portable_graph(graph):
    data = graph.model_dump()
    data['reference_views'] = {view: f'reference_views/{view}.png' for view in graph.reference_views}
    for node in data['nodes']:
        if node['backend']=='asset':
            node['backend']='step1x'
        node.update(cage=None, image=None, image_four_views=None, image_view_sheet=None, visible_mask=None,
                    mesh=None, textured_mesh=None, procedural=None, procedural_reference=None,
                    shared_image_source=None, assembly_visible_masks={})
        node['views'] = {view: dict(image='', image_box=row['image_box'], visibility=row['visibility'])
                         for view, row in node['views'].items()}
    return data


def publish_finished(store, *, force=False):
    """Commit complete deliverables and retain process records in the run's tmp."""
    previous = getattr(store, '_published', None)
    if previous is not None and not force:
        return previous
    state = store.state()
    destination = state.get('output_directory')
    if not destination or state['status'] not in ('complete', 'complete_with_issues'):
        return None
    completion = read(store.path('completion.json'))
    if completion['artifact_level'] != 'full_assembly':
        return None
    output = Path(destination)
    if working_path(output) != store.root:
        raise ValueError('Run is outside the managed temporary directory')

    from .graph_flow import current_graph
    graph = current_graph(store)
    session = state['assembly_session']
    assembly = store.root / completion['result']
    output.parent.mkdir(parents=True, exist_ok=True)
    with lock(store.root / '.publish.lock'):
        if state['graph_policy'].get('assembly_batch_size', 1) > 1:
            checks = completion['checks']
            sequence = checks.get('sequential_assembly', {})
            write(store.root / 'timing.json', dict(run_id=state['statistics']['run_id'],
                created_at=state['created_at'], finished_at=completion['finished_at'],
                status=completion['status'], engine=state['engine_sha256'],
                front_silhouette_iou=checks.get('iou'), mechanical_passed=checks.get('mechanical_passed'),
                **{k: checks[k] for k in ('front_visible_box_iou', 'front_projection') if k in checks},
                steps=[{k: row[k] for k in ('part', 'status', 'geometry_status') if k in row}
                       for row in sequence.get('steps', [])], stage_feedback=checks.get('stage_feedback', [])))
        published = result(output)
        if published is not None:
            if published['run_id'] != state['statistics']['run_id']:
                raise FileExistsError(f'Output directory already exists: {output}')
        if published is None or force:
            with tempfile.TemporaryDirectory(prefix='publication-', dir=store.root) as stage:
                stage = Path(stage)

                def copy(source, relative):
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = store.root / source
                    if target.suffix=='.png' and source.suffix.lower()!='.png':
                        from PIL import Image
                        with Image.open(source) as image:
                            image.save(target, format='PNG')
                    else:
                        shutil.copyfile(source,target)

                for view, path in graph.reference_views.items():
                    copy(path, f'reference_views/{view}.png')
                parts = {}
                neural_parts = {}
                (stage / 'neural_parts').mkdir()
                for node in graph.nodes:
                    part = node.id
                    if part not in session['sources']:
                        continue
                    preview = session['model_checks']['parts'][part]
                    folder = Path('parts') / part
                    saved = state['tasks']['assembly_part:'+part]['result']
                    copy(session['sources'][part], folder / 'mesh.glb')
                    copy(preview['geo_four_views'], folder / 'clay_four_views.png')
                    copy(preview['textured_four_views'], folder / 'textured_four_views.png')
                    parts[part] = dict(mesh=str(folder / 'mesh.glb'), node=part, transform=saved['global_matrix'])
                    from .symmetry import canonical_id
                    owner = canonical_id(graph, part)
                    source_node = next(n for n in graph.nodes if n.id == owner)
                    if source_node.backend in ('step1x', 'asset'):
                        if owner not in neural_parts:
                            from .neural_outputs import classic_files, copy_bundle
                            bundle = Path('neural_parts') / owner
                            geometry = state['tasks'].get('geometry:' + owner, {}).get('result', {}).get('mesh')
                            files = classic_files(store.root, source_node, geometry, session['sources'][owner])
                            copy_bundle(stage / bundle, files,
                                        dict(id=owner, generation_orientation=source_node.generation_orientation))
                            neural_parts[owner] = dict(directory=str(bundle),
                                generation=str(bundle / 'generation.json'),
                                files={name: str(bundle / name) for name in files})
                        parts[part]['neural_source'] = owner
                from .export_programs import export_programs
                export_programs(store, graph, stage, parts)
                copy(assembly / 'assembly/assembled_full.glb', 'assembly/assembled.glb')
                for mode in MODES:
                    name = f'assembly_{mode}_four_views.png'
                    copy(assembly / 'previews' / name, Path('assembly') / name)
                published = dict(format=FORMAT, status=completion['status'], run_id=state['statistics']['run_id'],
                                 graph=_portable_graph(graph), parts=parts, neural_parts=neural_parts,
                                 assembly_script='assemble.py',
                                 policy=state['graph_policy'], finished_at=completion['finished_at'])
                box_metrics={k:completion['checks'][k] for k in ('front_visible_box_iou','front_projection')
                             if k in completion['checks']}
                published.update(box_metrics)
                write(stage / 'plan.json', published)
                (stage / 'plan.json').chmod(0o644)
                stage.chmod(0o755)
                commit_publication(stage, output, store.root)
    store._published = dict(status=published['status'], output=str(output))
    return store._published
