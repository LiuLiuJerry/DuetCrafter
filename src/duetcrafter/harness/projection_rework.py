"""Bounded targeted reassembly after the full-scene projection check."""
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from ..schemas import Model
from ..multiview import VIEWS
from .storage import digest, sha

KIND = 'assembly_projection_rework'


class Rework(Model):
    candidate_fingerprint: str
    action: Literal['reassemble', 'unresolved']
    corrections: dict[str, str] = Field(default_factory=dict)
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def validate_plan(self):
        if (self.action == 'reassemble') != bool(self.corrections):
            raise ValueError('Only reassemble requires corrections keyed by part ID')
        if any(not s.strip() for s in [*self.observations, *self.corrections.values()]):
            raise ValueError('Explain the measured error and the correction or unresolved constraint')
        return self


def feedback(store, part):
    session = store.state().get('assembly_session') or {}
    return session.get('projection_rework', {}).get('feedback', {}).get(part)


def request_rework(store, graph, projection, fixed, cameras, size):
    """Pause before export. The receipt lives in the revision-bound assembly session."""
    from .assembly_render import cached_four
    from .graph_flow import _request, policy
    state = store.state()
    session = state.get('assembly_session')
    if not session:
        return False
    prior = session.get('projection_rework')
    if prior:
        projection['rework'] = prior['receipt']
        if prior['receipt']['action']=='unresolved':
            return False
    remaining = policy(store).projection_max_reworks - len(session.get('projection_rework_history', []))
    if remaining <= 0:
        return False
    if projection['passed'] is not False:
        return False

    failures = [dict(part_id=p, **projection['parts'][p]) for p in projection['failed_parts']]
    groups = [dict(group_id=k, **projection['groups'][k]) for k in projection['failed_groups']]
    candidates = set(projection['failed_parts'])
    for group in groups:
        candidates.update(group['members'])
        if any(v.startswith('relative_') for v in group['violations']):
            candidates.add(group['relative_to_parent']['part_id'])
    locked = state.get('part_edit', {}).get('fixed', {})
    eligible = [p for p in fixed if p in candidates and p not in locked]
    if not eligible:
        projection['rework'] = dict(action='no_editable_target', affected_parts=[])
        return False
    scene = cached_four(store, fixed, cameras, size, modes=['part_colored'])
    refs = {v: str(store.root / graph.reference_views[v]) for v in VIEWS}
    views = {v: str(Path(scene['directory']) / f'part_colored_{v}.png') for v in VIEWS}
    hashes = {path: sha(path) for path in [*refs.values(), *views.values(), *fixed.values()]}
    token = digest(dict(inputs=hashes, parts=failures, groups=groups, eligible=eligible, remaining=remaining))
    context = dict(candidate_fingerprint=token, graph_sha256=state['graph_sha256'], remaining_reworks=remaining,
                   input_hashes=hashes, reference_views=refs, views=views,
                   part_color_legend=[dict(part_id=n.id, name=n.name, rgb=scene['part_colors'][n.id])
                                      for n in graph.nodes if n.id in fixed],
                   failed_parts=failures, failed_groups=groups, repairable_parts=eligible)
    _request(store, KIND, KIND, context, Rework.model_json_schema(), fp=token)
    return True


def submit(store, record, response):
    from .assembly_runtime import restart_parts
    from .graph_flow import current_graph, policy
    from .landmark_assembly import _verify
    context = record['context']
    value = Rework.model_validate(response)
    _verify(store, context)
    if value.candidate_fingerprint != context['candidate_fingerprint']:
        raise ValueError('Stale projection rework candidate')
    if not set(value.corrections) <= set(context['repairable_parts']):
        raise ValueError('Select only editable parts implicated in a failed projection')
    graph = current_graph(store)
    limit = policy(store).projection_max_reworks
    parents = {e.child:e.parent for e in graph.edges}
    failed = {r['part_id']: r for r in context['failed_parts']}
    with store.transaction() as state:
        session = state['assembly_session']
        history = session.setdefault('projection_rework_history', [])
        if len(history) >= limit or (history and history[-1]['action']=='unresolved'):
            raise ValueError('Projection rework budget exhausted')
        if context['remaining_reworks'] != limit - len(history):
            raise ValueError('Stale projection rework round')
        # Moving a parent invalidates its mounted descendants, not unrelated siblings.
        affected = {}
        for part in graph.assembly_order():
            if part in value.corrections:
                affected[part] = part
            elif parents.get(part) in affected:
                affected[part] = affected[parents[part]]
        locked = state.get('part_edit', {}).get('fixed', {})
        if set(affected).intersection(locked):
            raise ValueError('Cannot remount a fixed part in an edit')
        corrections = {}
        for part, root in affected.items():
            if part in state.get('skipped_parts', {}):
                continue
            corrections[part] = dict(target=root, instruction=value.corrections[root],
                previous_projection=failed.get(part),
                failed_groups=[g for g in context['failed_groups'] if root in g['members']
                               or root == g.get('relative_to_parent', {}).get('part_id')])
            corrections[part]['previous_transform'] = state['tasks']['assembly_part:'+part]['result']['global_matrix']
        receipt = dict(action=value.action, observations=value.observations,
                       corrections=value.corrections, affected_parts=list(corrections),
                       previous_failed_parts=list(failed),
                       previous_failed_groups=[g['group_id'] for g in context['failed_groups']])
        history.append(receipt)
        session['projection_rework'] = dict(receipt=receipt, feedback=corrections)
        restart_parts(store, state, set(corrections))
        state['status'] = 'ready'
    store.event('projection_rework', **receipt)
    return receipt
