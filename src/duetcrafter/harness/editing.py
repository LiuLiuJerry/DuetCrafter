"""Regenerate one part from a published result and keep other parts in place."""
from copy import deepcopy
from pathlib import Path

import trimesh
from pydantic import Field

from ..schemas import Model
from .storage import digest, sha


class PartEdit(Model):
    part_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1, pattern=r'\S')
    description: str | None = Field(default=None, min_length=1, pattern=r'\S')
    mounting_relation: str | None = Field(default=None, min_length=1, pattern=r'\S')
    requirements: list[str] = Field(default_factory=list)


def start_edit(source, output, spec, *, config_dir):
    from .release import result, start
    from ..graph import PartGraph
    source = Path(source).resolve()
    spec = PartEdit.model_validate(spec)
    plan = result(source)
    if plan is None:
        raise ValueError('Part editing requires a published result directory')
    if plan.get('pipeline') == 'lightweight':
        raise ValueError('Refine a lightweight run through its script session')
    graph = PartGraph.model_validate(plan['graph'])
    if any(path!=f'reference_views/{view}.png' for view,path in graph.reference_views.items()):
        raise ValueError('Published reference paths must be relative to the result')
    node = next((part for part in graph.nodes if part.id==spec.part_id), None)
    if node is None:
        raise ValueError('Unknown edit part: '+spec.part_id)
    if spec.mounting_relation and graph.root==node.id:
        raise ValueError('The root has no mounting parent')
    target = node.model_dump()
    target.update(group=None, description=spec.description or node.description, shape_class='irregular',
                  shape_reason='Generate new geometry from the edited part views.', backend='step1x',
                  requirements=[*node.requirements, *spec.requirements, spec.instruction],
                  views={}, image_box=None, bbox=None, size=None, recipe=[])
    isolated = graph.model_dump()
    isolated.update(nodes=[target], root=node.id, root_reason='largest', edges=[], neighbor_edges=[],
                    groups=[], build_order=[node.id], assembly_precedence=[])
    config = deepcopy(plan['policy'])
    config['model']['texture'] = True
    store = start(output, source / graph.reference_views['front'], graph=isolated, base=source,
                  config_dir=config_dir, brief=spec.instruction, graph_policy=config)
    source_preview = store.freeze(source / 'parts' / node.id / 'textured_four_views.png', 'edit_reference')
    assembled = trimesh.load(source / 'assembly/assembled.glb', force='scene', process=False)
    fixed = {}
    from .assembly_runtime import runtime
    encoder = runtime(store).texture_encoder
    directory = store.path('assemble/intermediate/edit_parts')
    directory.mkdir(parents=True, exist_ok=True)
    for part in graph.nodes:
        if part.id == node.id:
            continue
        saved = plan['parts'][part.id]
        if saved.get('model') and saved.get('parameters'):
            part.procedural = {}
            for key, published in (('script', 'model'), ('parameters', 'parameters')):
                path = source / saved[published]
                part.procedural[key] = store.freeze(path, 'procedural_' + key)
                part.procedural[key + '_sha256'] = sha(path)
        transform, geometry = assembled.graph[part.id]
        mesh = assembled.geometry[geometry].copy()
        mesh.apply_transform(transform)
        path = directory / (part.id+'.glb')
        encoder.export(mesh,path)
        part_directory = source / 'parts' / part.id
        fixed[part.id] = dict(mesh=str(path.relative_to(store.root)), global_matrix=saved['transform'],
                              source=store.freeze(part_directory / 'mesh.glb', 'mesh'),
                              previews={
                                  'geo_four_views':store.freeze(part_directory / 'clay_four_views.png','edit_reference'),
                                  'textured_four_views':store.freeze(part_directory / 'textured_four_views.png','edit_reference'),
                              })
    with store.transaction() as state:
        state['part_edit'] = dict(spec=spec.model_dump(), graph=graph.model_dump(), fixed=fixed,
                                  reference=source_preview)
    return store


def use_edit_reference(store, prompt, images):
    edit = store.state().get('part_edit')
    if not edit:
        return prompt, images
    instruction = edit['spec']['instruction']
    prompt += ('\nApply this edit only to the selected part. The last input is its previous textured four-view render. '
               'Preserve its mounting interface and overall pose where compatible with the edit.\n'
               f'Edit instruction: {instruction}')
    return prompt, [*images, str(store.root / edit['reference'])]


def prepare_assembly(store, gpu):
    from .engine import build_model_checks, current_spec, install_scene
    from .graph_flow import current_graph, derived_scene, install_graph
    from .assembly_runtime import begin

    edit = store.state()['part_edit']
    pid = edit['spec']['part_id']
    data = deepcopy(edit['graph'])
    data['reference_views'] = current_graph(store).reference_views
    data['nodes'] = [edit['generated']['node'] if node['id']==pid else node for node in data['nodes']]
    for edge in data['edges']:
        if edge['child']==pid and edit['spec']['mounting_relation']:
            edge['relation'] = edit['spec']['mounting_relation']
    for group in data['groups']:
        group['members'] = [part for part in group['members'] if part!=pid]
        if group['members'] and group['canonical']==pid:
            group['canonical'] = group['members'][0]
    data['groups'] = [group for group in data['groups'] if len(group['members'])>=2]
    membership = {part:group['id'] for group in data['groups'] for part in group['members']}
    for node in data['nodes']:
        node['group'] = membership.get(node['id'])
    install_graph(store,data)
    graph = current_graph(store)
    scene = derived_scene(store,graph)
    install_scene(store,scene.model_dump(),revision=True)
    sources = {part:row['source'] for part,row in edit['fixed'].items()}
    sources[pid] = edit['generated']['mesh']
    for part,row in edit['fixed'].items():
        mesh = str(store.root / row['mesh'])
        saved = dict(part=part, status='complete', mesh=mesh, global_matrix=row['global_matrix'],
                     checks=dict(passed=True,connections=[]))
        store.task('assembly_part:'+part,status='complete',fingerprint=digest(saved),
                   outputs=[store.artifact(mesh)],result=saved)
    spec = current_spec(store)
    target_spec = spec.model_copy(update=dict(parts=[part for part in spec.parts if part.id==pid],
                                              decomposition_order=[pid], relations=[]))
    rendered = build_model_checks(store,target_spec,{pid:sources[pid]},gpu)
    previews = dict(rendered,parts={**rendered['parts'], **{p:r['previews'] for p,r in edit['fixed'].items()}})
    return begin(store,sources,dict(passed=True),edit['generated']['acceptance'],previews,generated_parts=(pid,))
