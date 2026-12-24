"""Independent visual review of one immutable lightweight revision."""
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from ..harness.engine import prompt
from ..harness.storage import digest, sha, write

View = Literal['front', 'back', 'left', 'right']
VIEWS = get_args(View)
MODES = ('textured', 'clay', 'part_colored')


class Finding(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)
    parts: list[str] = Field(min_length=1)
    view: View
    location: str = Field(min_length=1)
    description: str = Field(min_length=1)


class Issue(Finding):
    category: Literal['proportion', 'pose', 'relationship', 'penetration', 'floating', 'occlusion', 'continuity',
                      'insufficient_evidence']


class DetailIssue(Finding):
    category: Literal['detail_fidelity']
    recommendation: Literal['neural_modeling', 'refine_current']
    rationale: str = Field(min_length=1)


Observation = Annotated[str, Field(min_length=1)]


class ViewObservations(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)
    front: Observation
    back: Observation
    left: Observation
    right: Observation


class Verdict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, str_strip_whitespace=True)
    review_id: str
    passed: bool = Field(alias='pass')
    checked_views: list[View]
    view_observations: ViewObservations
    geometry_observation: Observation
    detail_observation: Observation
    issues: list[Issue | DetailIssue]


def evidence_id(directory):
    files = ['model.py', 'assembled.glb', 'part_colors.json']
    files.extend(f'{view}_raster.json' for view in VIEWS)
    files.extend(f'{mode}_{view}.png' for mode in MODES for view in (*VIEWS, 'four_views'))
    return digest({name: sha(directory/name) for name in files})


def whole_views(root, state):
    views = {v: str(root/'reference_views'/f'{v}.png') for v in VIEWS}
    expected = state.get('reference_view_hashes')
    if not expected or any(not Path(p).is_file() or sha(Path(p)) != expected.get(v)
                           for v, p in views.items()):
        raise ValueError('Missing or changed whole reference views. Restore the originals or compile a new run.')
    return views


def request(root, state):
    latest = state['latest']
    directory = root/'revisions'/latest['revision']
    guide = root/'reviewer.md'
    instructions = guide.read_text() if guide.exists() else ''
    if 'geometry_observation' not in instructions:
        instructions = prompt('lightweight_reviewer', decomposition_level=state.get('decomposition_level'))
    references = whole_views(root, state)
    # render_scene already rendered the complete scene from each camera for this revision.
    single_views = {}
    for view in VIEWS:
        single_views[view] = {}
        for mode in MODES:
            path = directory/f'{mode}_{view}.png'
            if not path.is_file():
                raise ValueError(f'Missing {mode} render for {view}. Compile again.')
            single_views[view][mode] = str(path)
    # Older runs lack source provenance. Never infer the method from the part name.
    routes = latest.get('part_routes') or dict.fromkeys(latest['parts'], 'unknown')
    key = [str(root), latest['revision'], state['reference_sha256'], latest['evidence_id'], routes,
           state['reference_view_hashes'], instructions]
    return dict(event='reviewer_request', review_id=digest(key)[:16], revision=latest['revision'],
                prompt=instructions, brief=state['brief'], reference=str(root/state['reference']),
                mesh=latest['mesh'], views=dict(latest['views']), parts=list(latest['parts']),
                whole_reference_views=references, single_views=single_views, part_routes=routes,
                part_colors=str(directory/'part_colors.json'),
                rasters={view: str(directory/f'{view}_raster.json') for view in VIEWS},
                response_schema=Verdict.model_json_schema())


def validate(request, response):
    result = Verdict.model_validate(response)
    if result.review_id != request['review_id']:
        raise ValueError('Reviewer response belongs to a different revision')
    if result.passed != (len(result.issues) == 0):
        raise ValueError('Reviewer pass must be true exactly when issues is empty')
    if len(set(result.checked_views)) != len(result.checked_views):
        raise ValueError('Duplicate checked views')
    unavailable = {i.view for i in result.issues if i.category == 'insufficient_evidence'}
    if set(VIEWS) - set(result.checked_views) - unavailable:
        raise ValueError('Reviewer must inspect all four views or identify each missing view')
    observations = result.view_observations.model_dump()
    distinct = {' '.join(observations[v].casefold().split()) for v in result.checked_views}
    if len(distinct) != len(result.checked_views):
        raise ValueError('Provide a distinct observation for each inspected view')
    for issue in result.issues:
        if not set(issue.parts).issubset(request['parts']):
            raise ValueError('Unknown reviewer part IDs: '+str(issue.parts))
        if isinstance(issue, DetailIssue) and issue.recommendation == 'neural_modeling':
            if any(request['part_routes'].get(k) != 'procedural' for k in issue.parts):
                raise ValueError('Recommend switching to neural_modeling only for procedural parts')
    return result.model_dump(by_alias=True)


def codex_review(packet):
    """Run a fresh read-only vision agent without a modeling conversation."""
    directory = Path(packet['mesh']).parent
    with tempfile.TemporaryDirectory(prefix='review-worker-', dir=directory) as tmp:
        schema, result = Path(tmp)/'schema.json', Path(tmp)/'verdict.json'
        write(schema, packet['response_schema'])
        args = ['codex', 'exec', '--ephemeral', '--skip-git-repo-check', '--sandbox', 'read-only']
        images = [packet['reference']]
        for view in VIEWS:
            images.append(packet['whole_reference_views'][view])
            images.extend(packet['single_views'][view][mode] for mode in MODES)
        for local in packet.get('local_mesh_views',{}).values():
            images.extend(local.values())
        for image in images:
            args.extend(['--image', image])
        args.extend(['--output-schema', str(schema), '--output-last-message', str(result), '-'])
        process = subprocess.run(args, cwd=tmp, input=json.dumps(packet, ensure_ascii=False),
                                 text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=900)
        if process.returncode or not result.exists():
            raise RuntimeError('Independent reviewer failed: '+process.stderr[-800:])
        return json.loads(result.read_text())
