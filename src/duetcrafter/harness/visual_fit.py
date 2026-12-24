"""Agent-led placement and canonical fit proportions, before visible-only ARAP."""
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Literal
import numpy as np
from scipy.spatial.transform import Rotation
from pydantic import BeforeValidator, Field, ValidationInfo, model_validator
from ..pipeline import FIT_SCALE_RANGE, FIT_MAX_AXIS_RATIO
from ..schemas import Model
from ..multiview import VIEWS
from ..assembly.landmark_pose import observations
from .assembly_render import cached_four
from .storage import digest, read, sha, write
from .assembly_runtime import runtime
from .connection_policy import fit_edges, requires_contact

KIND = 'assembly_fit_adjust'
FIT_CONTRACT = 'visual_fit_related_parts_three_adjustments_v10'
CONTRACTS = dict(fit=FIT_CONTRACT, slot='slot_visual_three_adjustments_v9', hang='hang_visual_three_adjustments_v10')
CONTRACTS['contact_fallback']='agent_visual_contact_fallback_three_adjustments_v8'


def _clip_adjustment_scale(value, info: ValidationInfo):
    try:
        scale = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('Finite adjustment scale required') from exc
    if not np.isfinite(scale):raise ValueError('Finite adjustment scale required')
    lo,hi = (info.context or {}).get('fit_scale_range', FIT_SCALE_RANGE)
    return min(hi, max(lo, scale))


AdjustmentScale = Annotated[float, BeforeValidator(_clip_adjustment_scale)]


class ParentLocalOrientation(Model):
    """Agent observations of the actual mounting site, not a numerical pose solve."""
    parent_id: str = Field(min_length=1)
    interface_region: str = Field(min_length=1, description='Identify the actual local mounting area on the parent.')
    view_observations: dict[str, str] = Field(description='front/back/left/right observations; explicitly describe occlusion or unavailable directional evidence.')
    local_orientation: str = Field(min_length=1, description='Observed local facing, principal direction, tilt and twist; do not substitute the parent global pose matrix or one surface normal.')
    child_alignment: str = Field(min_length=1, description='How the child should follow the mounting area, and which relative rotations or translations need correction.')
    uncertainty: str = Field(min_length=1, description='Describe ambiguity/occlusion, or state that no material ambiguity is visible. Do not invent hidden directions or exact angles.')

    @model_validator(mode='after')
    def valid(self):
        observations(self.view_observations)
        if any(not getattr(self,k).strip() for k in ('parent_id','interface_region','local_orientation','child_alignment','uncertainty')):
            raise ValueError('Nonempty parent local orientation observations required')
        return self


class FitResponse(Model):
    candidate_fingerprint: str
    previous_candidate: Literal['none', 'retain', 'reject'] = 'none'
    action: Literal['adjust', 'done', 'retry', 'unresolved']
    translation: list[float] = Field(default_factory=lambda: [0., 0., 0.], min_length=3, max_length=3)
    rotation_degrees: list[float] = Field(default_factory=lambda: [0., 0., 0.], min_length=3, max_length=3)
    uniform_scale: AdjustmentScale = Field(default=1., description='Single-step scale; finite out-of-range values are clipped to fit_scale_range before applying the adjustment.')
    canonical_scale: list[AdjustmentScale] = Field(
        default_factory=lambda: [1., 1., 1.], min_length=3, max_length=3,
        description='Incremental XYZ multipliers in ORIGINAL source axes, about the original source bbox center, before the current visual pose. Each finite multiplier is clipped to fit_scale_range. Available only for fit; slot/hang including contact fallback require [1,1,1].')
    view_observations: dict[str, str]
    observations: list[str] = Field(min_length=1)
    occlusion_explanation: str | None = Field(default=None, min_length=1,
        description='Only for done with measurable front deviations. Identify the occluding geometry, affected boundaries and corroborating global views.')
    parent_local_orientation: ParentLocalOrientation | None = None

    @model_validator(mode='after')
    def valid(self):
        observations(self.view_observations)
        if not np.isfinite([*self.translation, *self.rotation_degrees, self.uniform_scale, *self.canonical_scale]).all():
            raise ValueError('Finite placement and canonical scale adjustment required')
        changed = any(self.translation) or any(self.rotation_degrees) or self.uniform_scale != 1 or self.canonical_scale != [1., 1., 1.]
        if self.action != 'adjust' and changed:raise ValueError('Only adjust can transform the child')
        if self.action == 'adjust' and not changed:raise ValueError('Provide a nonzero visual adjustment or done')
        if self.previous_candidate == 'reject' and self.action not in ('retry', 'unresolved'):
            raise ValueError('Rollback requires fresh views: retry or unresolved')
        return self

    def cumulative_adjustment(self, current, center, max_axis_ratio=FIT_MAX_AXIS_RATIO):
        """Check source-axis proportions after single-step clipping, before moving a mesh."""
        step = canonical_adjustment(center, self.canonical_scale)
        cumulative = np.asarray(current, float) @ step
        scales = np.diag(cumulative)[:3]
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError('Finite positive cumulative canonical scales required')
        ratio = float(scales.max() / scales.min())
        return step, cumulative, dict(
            passed=ratio <= max_axis_ratio + 1e-12,
            cumulative_canonical_scale=scales.tolist(), axis_ratio=ratio,
            maximum_axis_ratio=max_axis_ratio)


SCHEMA = FitResponse.model_json_schema()


def adjustment_mode(graph, owner, policy):
    if fit_edges(graph, owner):return 'fit'
    if not any(e.child==owner and requires_contact(policy,e.connection_type) for e in graph.edges):return None
    from .direct_assembly import enabled as direct_mode
    if direct_mode(policy) and any(e.child==owner and e.connection_type=='slot' for e in graph.edges):return 'slot'
    if (direct_mode(policy)) and any(
            e.child == owner and e.connection_type == 'hang' for e in graph.edges):return 'hang'
    return None


def adjustment_budget(mode, policy):
    return policy.post_contact_max_adjustments if mode in ('slot', 'hang') else policy.fit_max_adjustments


def response_schema(mode, *, require_parent_orientation=False, scale_range=FIT_SCALE_RANGE):
    schema = deepcopy(SCHEMA)
    bounds = dict(minimum=scale_range[0], maximum=scale_range[1])
    schema['properties']['uniform_scale'].update(bounds)
    schema['properties']['canonical_scale']['items'].update(bounds)
    if mode != 'fit':
        schema['properties'].pop('parent_local_orientation', None)
    if mode in ('slot','hang','contact_fallback'):
        schema['properties']['canonical_scale']['items'] = dict(type='number', const=1)
    if mode in ('slot','hang'):
        schema['properties']['rotation_degrees']['items'] = dict(type='number', const=0)
    if mode=='fit' and require_parent_orientation:
        schema['required'].append('parent_local_orientation')
        schema['properties']['parent_local_orientation']={'$ref':'#/$defs/ParentLocalOrientation'}
    return schema


def canonical_adjustment(center, scale):
    center, scale = np.asarray(center, float), np.asarray(scale, float)
    if (center.shape != (3,) or scale.shape != (3,) or not np.isfinite([*center, *scale]).all()
            or np.any(scale <= 0)):
        raise ValueError('Finite original source center and positive canonical XYZ scales required')
    adjustment = np.eye(4)
    adjustment[:3, :3] = np.diag(scale)
    adjustment[:3, 3] = center - scale * center
    return adjustment


def transform(mesh, matrix, value, *, canonical_center=None):
    """Canonical source-axis scale first; world similarity about the resulting bbox."""
    matrix = np.asarray(matrix, float)
    canonical = np.eye(4)
    if value.canonical_scale != [1., 1., 1.]:
        if canonical_center is None:
            raise ValueError('Canonical scaling requires the original source bbox center')
        canonical = canonical_adjustment(canonical_center, value.canonical_scale)
    canonical_world = matrix @ canonical @ np.linalg.inv(matrix)
    result = mesh.copy()
    if value.canonical_scale != [1., 1., 1.]:result.apply_transform(canonical_world)
    pivot = result.bounds.mean(0)
    delta = np.eye(4)
    delta[:3, :3] = value.uniform_scale * Rotation.from_euler('xyz', value.rotation_degrees, degrees=True).as_matrix()
    delta[:3, 3] = pivot - delta[:3, :3] @ pivot + value.translation
    result.apply_transform(delta)
    if not np.array_equal(result.faces, mesh.faces):raise ValueError('Fit pose changed topology')
    if mesh.visual.kind == 'texture' and not np.array_equal(result.visual.uv, mesh.visual.uv):
        raise ValueError('Fit pose changed UV')
    return result, delta @ matrix @ canonical, delta @ canonical_world


def _save(store, owner, state):
    with store.transaction() as s:s.setdefault('visual_fits', {})[owner] = state


def advance(store, graph, owner, initial, fixed, cameras, policy, size, *, source=None):
    from .graph_flow import _request
    fallback=initial.get('contact_fallback')
    mode = 'contact_fallback' if fallback else adjustment_mode(graph, owner, policy)
    if mode is None:raise ValueError('Visual placement requires fit, slot or enabled hang child')
    edges = [e for e in graph.edges if e.child == owner and (fallback or e.connection_type == mode)]
    budget = adjustment_budget(mode, policy)
    if mode in ('slot','hang') and not (initial.get('contact_based_adjustment') and initial.get('connection_initialization', {}).get('required')):
        raise ValueError('Slot/hang visual correction requires completed contact-based placement')
    if source is None:raise ValueError('Canonical proportions require the original source mesh')
    original = runtime(store).source('visual_source:'+owner, source)
    source_geometry = dict(center=original.bounds.mean(0).tolist(), bounds=original.bounds.tolist(), extents=original.extents.tolist())
    front = next(n for n in graph.nodes if n.id==owner).views.get('front')
    basis = digest(dict(initial=sha(initial['mesh']), matrix=initial['global_matrix'], fixed={p:sha(f) for p,f in fixed.items()},
                        front=front.model_dump() if front else None,
                        tolerances=[policy.front_size_tolerance, policy.front_center_tolerance],
                        scale_range=policy.fit_scale_range, max_axis_ratio=policy.fit_max_axis_ratio,
                        cameras=cameras, contract=CONTRACTS[mode], budget=budget,
                        canonical_source=sha(source), source_geometry=source_geometry))
    state = deepcopy(store.state().get('visual_fits', {}).get(owner))
    if not state or state['basis'] != basis:
        state = dict(basis=basis, paths={**fixed, owner:initial['mesh']}, matrix=initial['global_matrix'],
                     candidate=None, rounds=0, revision=0, status='active', history=[], preview=initial['previews'],
                     adjustment_mode=mode, max_adjustments=budget, source_geometry=source_geometry,
                     canonical_adjustment_matrix=deepcopy(initial.get('canonical_adjustment_matrix',np.eye(4).tolist())))
        _save(store, owner, state)
    if state['status'] != 'active':return state
    token = digest(state); candidate = state.get('candidate')
    paths = dict(state['paths'])
    if candidate:paths[owner] = candidate['path']
    from .local_assembly_views import related_paths
    render_paths=related_paths(graph,owner,paths) if mode=='fit' else paths
    previous_paths=related_paths(graph,owner,state['paths']) if mode=='fit' else state['paths']
    scene = cached_four(store, render_paths, cameras, size, modes=('part_colored',))
    # Keep the local interface review separate from the complete current assembly.
    # paths already includes any pending candidate in place of its predecessor.
    whole_scene = (scene if render_paths == paths else
                   cached_four(store, paths, cameras, size, modes=('part_colored',)))
    whole_scene_views = {v:str(Path(whole_scene['directory'])/f'part_colored_{v}.png') for v in VIEWS}
    def views(directory):
        modes=tuple(m for m in ('part_colored',) if (Path(directory)/f'{m}_four_views.png').is_file())
        return {v:{mode:str(Path(directory)/f'{mode}_{v}.png') for mode in modes} for v in VIEWS}
    whole_refs = {v:str(store.root/p) for v,p in graph.reference_views.items()}
    refs = whole_refs
    images = views(scene['directory'])
    from .local_assembly_views import enabled as local_enabled, prepare as prepare_local
    use_local=local_enabled(graph,owner)
    previous_scene=(cached_four(store,previous_paths,cameras,size,modes=('part_colored',))
        if candidate and mode=='fit' and not use_local else None)
    previous = views(previous_scene['directory'] if previous_scene else state['preview']) if candidate and not use_local else {}
    local=prepare_local(store,graph,owner,render_paths,cameras,size,previous=previous_paths if candidate else None,modes=('part_colored',)) if use_local else None
    if local:
        images=views(local['scene']['directory'])
        previous=views(local['previous_scene']['directory']) if candidate else {}
        refs=local['reference_views']
    original=str(store.root/store.state()['reference'])
    hashes = {f:sha(f) for f in [*paths.values(), original, *refs.values(), *whole_refs.values(), *whole_scene_views.values(),
              *[f for r in images.values() for f in r.values()], *[f for r in previous.values() for f in r.values()]]}
    hashes[str(source)]=sha(source)
    if local:
        hashes.update({local['scene']['part_colored_four_views']:sha(local['scene']['part_colored_four_views'])})
        hashes[scene['part_colored_four_views']]=sha(scene['part_colored_four_views'])
    displayed = candidate or state
    context = dict(owner=owner, part_id=owner, parts=[n.model_dump() for n in graph.nodes if n.id in render_paths],
        relations=[e.model_dump() for e in edges], paths=paths, cameras=scene['cameras'], scene_revision=state['revision'],
        whole_reference_views=whole_refs, whole_scene_views=whole_scene_views,
        views=images, previous_views=previous, part_color_legend={p:dict(rgb=rgb,name=next(n.name for n in graph.nodes if n.id==p)) for p,rgb in whole_scene['part_colors'].items()}, original=original, reference_views=refs, input_hashes=hashes, scene=scene,
        candidate_fingerprint=token, stage_token=token, graph_sha256=store.state()['graph_sha256'],
        previous_candidate='pending' if candidate else 'none', remaining_rounds=max(0,budget-state['rounds']),
        adjustment_mode=mode, max_adjustments=budget,
        contact_fallback=(dict(contract=fallback['contract'],contact_status='unverified',
            annotation_status=fallback['annotation_status'],observations=fallback['observations']) if fallback else None),
        canonical_scale_allowed=mode=='fit', source_geometry=source_geometry,
        current_canonical_scale=np.diag(np.asarray(displayed['canonical_adjustment_matrix'])[:3,:3]).tolist(),
        fit_scale_range=list(policy.fit_scale_range), slot_scale_range=list(policy.slot_scale_range),
        cumulative_axis_ratio_limit=policy.fit_max_axis_ratio,
        scale_limit_feedback=state.get('scale_limit_feedback'),
        current_canonical_to_world=displayed['matrix'],
        coordinate_contract=(
            ('Slot/hang: mandatory contact-based placement has completed. Use up to max_adjustments optional changes combining uniform_scale in fit_scale_range and world XYZ translation, within remaining_rounds. canonical_scale must be [1,1,1]; nonuniform scaling is forbidden. rotation_degrees must be [0,0,0]; visual orientation remains locked. Review each fresh four-view candidate and explicitly retain or reject it before continuing; rejection does not replenish the adjustment budget. Preserve the contact annotations; every actual contact is rechecked after adjustment. Every deformable child subsequently enters independent visible-penetration review and ARAP when warranted. '
             if mode in ('slot','hang') else
             'Contact annotation failed. KEEP this component and place it visually from all four scene/reference views. Original slot/hang classification is unchanged; contact remains unverified. World XYZ translation/rotation and uniform scale are available within the stated remaining rounds. canonical_scale must be [1,1,1]; nonuniform scaling is forbidden also in fallback. Explicitly retain/reject every candidate; use unresolved and retain the best real placement if visual evidence or budget is insufficient. Never discard this component or claim contact passed. Independent deformable-component penetration review follows. '
             if fallback else 'Only the current fit child changes; world XYZ Euler rotation is also available. ') +
            ('Only for fit, canonical_scale=[sx,sy,sz] gives incremental source-axis multipliers in fit_scale_range, about source_geometry.center in ORIGINAL canonical coordinates, before the current visual pose. Matrix composition: M_new = delta_similarity @ M_current @ C_source. Never stretch world axes after rotation. ' if mode=='fit' else 'Preserve existing source-axis proportions. Automatic contact-region scale is bounded to slot_scale_range per supported axis. ') +
            'Apply uniform_scale in fit_scale_range and permitted rotation about the current bbox center, followed by world translation. Finite out-of-range uniform_scale and canonical_scale multipliers are automatically clipped before the adjustment, without rejecting the submission or rolling back a candidate for exceeding the single-step range. If the proposed cumulative canonical maximum/minimum axis ratio exceeds cumulative_axis_ratio_limit, the whole new adjustment is rolled back and consumes one adjustment round; the retained mesh, pose and cumulative proportions remain unchanged. Inspect scale_limit_feedback and do not repeat an over-limit adjustment. X right/Y up/Z front. current_canonical_scale is cumulative, including automatic slot scaling; [1,1,1] preserves the retained proportions. current_canonical_to_world maps original source points into the displayed candidate. Explain changes from all four reference/render views. Parent and all other parts fixed; hidden intersections are not a pose objective.'))
    from .projection_rework import feedback
    repair = feedback(store, owner)
    if repair:
        context['projection_rework'] = repair
    from ..assembly.front_boxes import fit_projection
    raster_path=Path(whole_scene['directory'])/'front_raster.json'
    hashes[str(raster_path)]=sha(raster_path)
    context['front_projection']=fit_projection(read(raster_path),cameras['front'],owner,front,policy)
    if local:
        context.update(local_view_contract=local['contract'],local_view_frames=local['frames'],
            reference_crops=local['reference_crops'],scene_overview=scene['part_colored_four_views'],
            observation_note=local['note'])
        context.pop('original',None)
    if mode=='fit':
        context['neighbor_edges'] = [edge.model_dump() for edge in graph.neighbor_edges
            if owner in (edge.a, edge.b) and edge.a in render_paths and edge.b in render_paths]
        context.update(render_scope=dict(shown_parts=list(render_paths),
            hidden_parts=[p for p in paths if p not in render_paths],selection='direct_graph_neighbors'),
            observation_note='render_scope applies to views, previous_views, scene_overview and supplementary inspections. '
                'whole_scene_views shows every assembled part with the current candidate and actual occlusion. '
                +(local['note'] if local else ''))
    require_orientation=mode=='fit' and policy.image_pipeline=='multiview' and not state.get('parent_local_orientation')
    if mode=='fit':
        context.update(parent_part_id=edges[0].parent,
            parent_local_orientation_required=require_orientation,
            parent_local_orientation=state.get('parent_local_orientation'),
            parent_orientation_instruction='In this same first fit response, inspect the existing four local scene views and return parent_local_orientation. '
                'Identify the mounting area on the actual parent mesh, its local facing/principal direction, tilt/twist and how the child should follow it. '
                'Use multiple visible geometric/semantic cues; the parent global pose matrix and a single normal do not determine local orientation. '
                'Record each view and uncertainty; no extra annotation task, contact regions or numerical orientation solve is required.')
    schema=response_schema(mode,require_parent_orientation=require_orientation,scale_range=policy.fit_scale_range)
    _request(store, KIND+':'+owner, KIND, context, schema, fp=token)
    return None


def submit(store, record, response):
    from .graph_flow import current_graph, policy
    from .connection_policy import enabled
    c=record['context']; owner=c['owner']; graph=current_graph(store); cfg=policy(store)
    state=deepcopy(store.state()['visual_fits'][owner])
    mode=state['adjustment_mode']
    if mode=='contact_fallback':
        from .contact_fallback import verified_record
        edges=[e for e in graph.edges if e.child==owner]
        if verified_record(store,owner,edges) is None:
            raise ValueError('Visual contact fallback requires a bound annotation failure')
    elif mode!=adjustment_mode(graph,owner,cfg):raise ValueError('Visual placement mode changed')
    if not enabled(cfg, graph) or mode is None:raise ValueError('Only current fit, slot or enabled hang children permit visual placement')
    value=FitResponse.model_validate(response,context={'fit_scale_range':cfg.fit_scale_range})
    if mode in ('slot','hang') and any(value.rotation_degrees):
        raise ValueError('Slot/hang visual correction permits translation and uniform scale; orientation is locked')
    if mode in ('slot','hang','contact_fallback') and value.canonical_scale != [1.,1.,1.]:
        raise ValueError('Slot/hang nonuniform scaling is forbidden, including contact fallback; canonical_scale must be [1,1,1]')
    if digest(state)!=c['stage_token'] or value.candidate_fingerprint!=c['candidate_fingerprint']:
        raise ValueError('Stale visual fit candidate')
    if any(sha(p)!=h for p,h in c['input_hashes'].items()):raise ValueError('Visual fit evidence changed')
    orientation=value.parent_local_orientation
    if c.get('parent_local_orientation_required') and orientation is None:
        raise ValueError('First fit response requires parent_local_orientation from the supplied four views')
    if orientation is not None:
        if mode!='fit' or orientation.parent_id!=c['parent_part_id']:
            raise ValueError('Parent local orientation must describe the current fit mounting parent')
        state['parent_local_orientation']=orientation.model_dump()
    candidate=state['candidate']
    if bool(candidate)!=(value.previous_candidate!='none'):raise ValueError('Explicit retain/reject required')
    from ..assembly.front_boxes import validate_projection_review
    projection=c.get('front_projection')
    validate_projection_review(projection, value.action, value.occlusion_explanation)
    if candidate:
        if value.previous_candidate=='retain':
            state['paths'][owner]=candidate['path']; state['matrix']=candidate['matrix']; state['preview']=c['scene']['directory']
            state['canonical_adjustment_matrix']=candidate['canonical_adjustment_matrix']
        state['candidate']=None
    elif value.action=='retry':raise ValueError('Retry requires a rejected candidate')
    folder=store.path('checks/visual_fit')/owner/record['id'];folder.mkdir(parents=True,exist_ok=True)
    write(folder/'response.json',value.model_dump())
    feedback=None
    if value.action=='adjust':
        if state['rounds'] >= adjustment_budget(mode, cfg):raise ValueError('Visual pose adjustment budget exhausted')
        center=state['source_geometry']['center']
        step,cumulative,guard=value.cumulative_adjustment(state['canonical_adjustment_matrix'],center,cfg.fit_max_axis_ratio)
        if not guard['passed']:
            feedback=dict(status='rolled_back',reason='cumulative_canonical_axis_ratio_exceeded',**guard,
                retained_canonical_scale=np.diag(np.asarray(state['canonical_adjustment_matrix']))[:3].tolist(),
                applied_transform=False)
            state['scale_limit_feedback']=feedback
            write(folder/'scale_limit.json',feedback)
        else:
            mesh=runtime(store).restore(owner,state['paths'][owner])
            result,matrix,delta=transform(mesh,state['matrix'],value,canonical_center=center)
            runtime(store).checkpoint(result,folder/'part.mesh.npz',state['paths'][owner])
            audit=dict(contract=CONTRACTS[mode],
                source_geometry=state['source_geometry'], canonical_scale=value.canonical_scale,
                canonical_adjustment_step=step.tolist(), canonical_adjustment_matrix=cumulative.tolist(),
                cumulative_canonical_scale=np.diag(cumulative[:3,:3]).tolist(),
                cumulative_scale_guard=guard,
                matrix_before=state['matrix'], matrix=matrix.tolist(),delta=delta.tolist(),
                composition='delta_similarity @ matrix_before @ canonical_adjustment_step')
            write(folder/'transform.json',audit)
            state['candidate']=dict(path=str(folder/'part.mesh.npz'),matrix=matrix.tolist(),delta=delta.tolist(),
                canonical_adjustment_matrix=cumulative.tolist())
            state.pop('scale_limit_feedback',None)
        state['rounds']+=1
    elif value.action in ('done','unresolved'):
        state['status']='visually_done' if value.action=='done' else 'unresolved'
        if not candidate:state['preview']=c['scene']['directory']
    review=value.model_dump()
    if projection is not None:review['front_projection']=projection
    if feedback:review['scale_limit_feedback']=feedback
    state['history'].append(review)
    state['revision']+=1
    _save(store,owner,state)
    return dict(status='submitted',rounds=state['rounds'],**({'adjustment_status':'rolled_back','scale_limit_feedback':feedback} if feedback else {}))
