"""Direct placement with optional root-only canonical axis scaling."""
from typing import Annotated
import numpy as np
from scipy.spatial.transform import Rotation
from pydantic import Field, model_validator
from ..schemas import Model
from ..assembly.landmark_pose import observations
from .storage import digest, sha, write, read


def enabled(policy):
    return True


class InitialPlacement(Model):
    basis_fingerprint: str
    status: str = Field(default='estimated', pattern=r'^(estimated|unresolved)$')
    center: list[float] = Field(default_factory=lambda: [0., 0., 0.], min_length=3, max_length=3)
    rotation_degrees: list[float] = Field(default_factory=lambda: [0., 0., 0.], min_length=3, max_length=3)
    uniform_scale: float = Field(default=1., gt=0)
    canonical_scale: list[Annotated[float, Field(gt=0)]] = Field(
        default_factory=lambda: [1., 1., 1.], min_length=3, max_length=3)
    view_observations: dict[str, str]
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        observations(self.view_observations)
        if not np.isfinite([*self.center, *self.rotation_degrees, self.uniform_scale, *self.canonical_scale]).all():
            raise ValueError('Initial placement requires finite coordinates and positive scales')
        return self


def response_schema(is_root):
    schema = InitialPlacement.model_json_schema()
    field = schema['properties']['canonical_scale']
    field['description'] = ('Root only: positive XYZ scale in original canonical mesh axes, about its source bbox center, before rotation and uniform_scale.'
        if is_root else 'Non-root parts must keep canonical_scale=[1,1,1].')
    if not is_root:field['items']['const'] = 1
    return schema


def _validate_scale(value, allowed):
    if not allowed and value.canonical_scale != [1., 1., 1.]:
        raise ValueError('Canonical axis scaling is allowed only for the root initial placement')


def placement_matrix(mesh, value):
    matrix = np.eye(4)
    matrix[:3, :3] = (value.uniform_scale * Rotation.from_euler(
        'xyz', value.rotation_degrees, degrees=True).as_matrix()) @ np.diag(value.canonical_scale)
    matrix[:3, 3] = np.asarray(value.center) - matrix[:3, :3] @ mesh.bounds.mean(0)
    return matrix


def ensure_pose(store, graph, node, source, cameras, camera_record, policy, scope):
    from .engine import run_task
    from .graph_flow import _request
    from .assembly_runtime import runtime
    from .assembly_render import cached_four
    mesh = runtime(store).source(node.id, source)
    from .connection_policy import requires_contact
    contact_required = any(e.child==node.id and requires_contact(policy,e.connection_type) for e in graph.edges)
    is_root = node.id == graph.root
    contract = 'agent_direct_root_canonical_scale_v1' if is_root else 'agent_direct_visual_v1'
    basis = digest(dict(contract=contract, part=node.id, source=sha(source),
        cameras=camera_record['audit_sha256'], evidence=scope['input_hashes'],contact_regions=contact_required))
    from .projection_rework import feedback
    repair = feedback(store, node.id)
    if repair:
        basis = digest(dict(basis=basis, projection_rework=repair))
    receipt = store.state().get('direct_poses', {}).get(node.id)
    if not receipt or receipt['fingerprint'] != basis:
        context = dict(scope, basis_fingerprint=basis, cameras=cameras, canonical_scale_allowed=is_root,
            source_cameras=scope['local_mesh_views'][node.id]['cameras'],
            source_geometry=dict(bounds=mesh.bounds.tolist(), center=mesh.bounds.mean(0).tolist(), extents=mesh.extents.tolist()),
            graph_sha256=store.state()['graph_sha256'],
            coordinate_contract='Direct visual estimate; no landmarks or numerical pose solve. '
                'center is the world position of the source bounding-box center; rotate XYZ Euler degrees '
                'about that center and apply positive uniform_scale. '
                + ('Root: canonical_scale is positive XYZ axis scaling about the ORIGINAL source bbox center, applied BEFORE rotation and uniform_scale; never scale world axes after rotation. '
                   if is_root else 'Non-root: canonical_scale must stay [1,1,1]; no initial axis stretching. ')
                + 'X right, Y up, Z toward front. '
                'Use all four reference and actual source mesh views; '
                + ('contact placement follows separately.' if contact_required else
                   'contact-region adjustment is disabled: retain this agent placement and proceed to the existing subsequent stages.'))
        if repair:
            context['projection_rework'] = repair
        if scope.get('reference_crops'):
            context['observation_scope']=dict(scope['observation_scope'],allowed_images=[
                *[r['image'] for r in scope['reference_crops'].values()],
                *scope['local_mesh_views'][node.id]['annotation_views'].values()])
        _request(store, 'assembly_initial_pose:'+node.id, 'assembly_initial_pose', context,
            response_schema(is_root), fp=basis)
        return None
    if sha(store.root/receipt['audit']) != receipt['audit_sha256']:
        raise ValueError('Direct initial placement audit changed')
    value = InitialPlacement.model_validate(read(store.root/receipt['audit'])['response'])
    _validate_scale(value, is_root)
    if value.status != 'estimated':
        raise ValueError('Direct initial placement is unresolved')
    fp = digest(dict(basis=basis, audit=receipt['audit_sha256']))
    def build(out):
        matrix = placement_matrix(mesh, value)
        placed = mesh.copy(); placed.apply_transform(matrix)
        runtime(store).checkpoint(placed,out/'part.mesh.npz',source)
        np.savez_compressed(out/'pose_mesh.npz', vertices=placed.vertices, faces=placed.faces)
        preview = cached_four(store, {node.id:str(out/'part.mesh.npz')}, cameras, policy.assembly_landmark_size)
        result = dict(part=node.id, matrix=matrix.tolist(), uniform_scale=value.uniform_scale,
            canonical_scale=value.canonical_scale, canonical_center=mesh.bounds.mean(0).tolist(),
            placement_contract=contract,
            mesh=str(out/'part.mesh.npz'), pose_mesh_npz=str(out/'pose_mesh.npz'), previews=preview,
            success=True, observable=False, method='agent_direct_visual_v1',
            visual_acceptance='not_evaluated', observations=value.observations)
        write(out/'result.json', result)
        return sorted(out.rglob('*.*')), result
    return run_task(store, 'assembly_initial_pose:'+node.id, fp, build)


def submit(store, record, response):
    from .landmark_assembly import _verify, _receipt
    from .graph_flow import current_graph
    _verify(store, record['context'])
    value = InitialPlacement.model_validate(response)
    _validate_scale(value, record['context'].get('canonical_scale_allowed', False)
        and record['context']['part_id'] == current_graph(store).root)
    if value.basis_fingerprint != record['context']['basis_fingerprint']:
        raise ValueError('Stale direct initial placement')
    receipt = dict(_receipt(store, record, value), fingerprint=value.basis_fingerprint)
    with store.transaction() as state:
        state.setdefault('direct_poses', {})[record['context']['part_id']] = receipt
    return receipt
