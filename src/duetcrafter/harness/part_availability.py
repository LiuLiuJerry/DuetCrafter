"""Part-local failure isolation without changing the authoritative PartGraph."""
from contextlib import contextmanager
from .storage import now, write


class PartSkipped(Exception):
    """Reschedule after a durable change to the available assembly subset."""


PART_TASKS = {'part_view_plan', 'part_views_session', 'procedural_mesh',
              'assembly_initial_pose', 'assembly_contact_regions',
              'assembly_deform_step', 'assembly_fit_adjust'}


def enabled(store):
    if store.state().get('workflow') != 'graph':
        return False
    from .graph_flow import policy
    cfg = policy(store)
    return cfg.quality_failure == 'continue'


def skipped(store):
    return store.state().get('skipped_parts', {})


def skip(store, pid, stage, reason, *, evidence=None):
    if not enabled(store):
        raise ValueError('Part skipping requires continue mode with landmark_regions')
    from .graph_flow import current_graph, policy
    from .quality import record_issue
    policy(store)
    graph = current_graph(store)
    if pid not in {n.id for n in graph.nodes}:
        raise ValueError('Unknown unavailable part: ' + pid)
    affected = {pid: None}
    for group in graph.groups:
        if group.canonical == pid and not stage.startswith('assembly'):
            affected.update({p: pid for p in group.members if p != pid})
    with store.transaction() as state:
        rows = state.setdefault('skipped_parts', {})
        for part, source in affected.items():
            rows.setdefault(part, dict(part_id=part, status='skipped_unavailable', stage=stage,
                reason=reason, source_part=source, evidence=evidence, recorded_at=now(), passed=False))
        state['status'] = 'ready'
        state.pop('error', None)
        for request in state['requests'].values():
            if request['status'] == 'pending':
                if request['kind']=='part_views_session' and request['context']['part']['id'] not in affected:continue
                request['status'] = 'superseded'
    for part in affected:
        record_issue(store, 'part_unavailable', part=part, evidence=skipped(store)[part])
    write(store.path('assemble/checks/skipped_parts.json'), skipped(store))
    store.event('parts_skipped', parts=list(affected), stage=stage, reason=reason)
    return skipped(store)[pid]


@contextmanager
def scope(store, pid, stage):
    try:
        yield
    except PartSkipped:
        raise
    except Exception as exc:
        if not enabled(store):
            raise
        skip(store, pid, stage, str(exc), evidence={'exception_type': type(exc).__name__})
        raise PartSkipped(pid) from exc


def call(store, pid, stage, fn, *args, **kwargs):
    with scope(store, pid, stage):
        return fn(*args, **kwargs)


def execution_graph(store, graph):
    """Ephemeral forest: remove unavailable endpoints, never invent parent edges.

    This projection must never be installed as graph.json. The original connected
    PartGraph remains the planning and missing-evidence authority.
    """
    missing = skipped(store)
    if not missing:
        return graph
    ids = {n.id for n in graph.nodes} - missing.keys()
    groups = [g.model_copy(update={'members': [p for p in g.members if p in ids]})
              for g in graph.groups if g.canonical in ids and len(set(g.members) & ids) > 1]
    group_ids = {g.id for g in groups}
    nodes = [n.model_copy(update={'group': n.group if n.group in group_ids else None})
             for n in graph.nodes if n.id in ids]
    order = [p for p in graph.assembly_order() if p in ids]
    return graph.model_copy(update=dict(nodes=nodes, groups=groups, build_order=order,
        assembly_precedence=[p for p in graph.assembly_precedence if p.before in ids and p.after in ids],
        root=order[0] if order else graph.root,
        edges=[e for e in graph.edges if e.parent in ids and e.child in ids],
        neighbor_edges=[e for e in graph.neighbor_edges if e.a in ids and e.b in ids]))


def manifest(store, graph):
    missing = skipped(store)
    return dict(planned_parts=[n.id for n in graph.nodes],
        available_parts=[n.id for n in graph.nodes if n.id not in missing],
        missing_parts=list(missing.values()),
        missing_connections=[dict(e.model_dump(), status='missing_evidence', passed=False)
            for e in graph.edges if e.parent in missing or e.child in missing])


def empty_result(store, graph, acceptance):
    result = dict(status='complete_with_issues', acceptance='failed', artifact_level='no_assembly',
        finished_at=now(), parts=0, image_acceptance=acceptance, **manifest(store, graph))
    directory = store.path('assemble/intermediate/partial_results')
    write(directory/'result.json', result)
    write(directory/'graph.json', graph.model_dump())
    write(store.path('result.json'), result); write(store.path('completion.json'), result)
    store.publish_link('results', str(directory.relative_to(store.root)))
    with store.transaction() as state:
        state['status'] = result['status']
    return result['status']


def request_part(kind, context):
    if kind not in PART_TASKS:
        return None
    return context.get('part_id') or context.get('part', {}).get('id')


def submit_unavailable(store, record, response):
    from pydantic import Field
    from ..schemas import Model
    from typing import Literal
    class Unavailable(Model):
        status: Literal['unavailable']
        reason: str = Field(min_length=1)
        observations: list[str] = Field(min_length=1)
    value = Unavailable.model_validate(response)
    if record['kind']=='assembly_contact_regions':
        from .graph_flow import policy
        from .contact_fallback import enabled
        if enabled(policy(store)):
            # Keep normal context/source/pose checks before admitting fallback.
            from .contact_regions import submit_regions
            result=submit_regions(store,record,dict(status='unresolved',
                basis_fingerprint=record['context']['basis_fingerprint'],connections=[],
                observations=[value.reason,*value.observations]),failure_response=response)
            return dict(result,reported_unavailable=response)
    if record['kind']=='assembly_fit_adjust' and record['context'].get('adjustment_mode')=='contact_fallback':
        raise ValueError('Contact annotation fallback must retain the component; submit unresolved with an explicit candidate decision')
    if record['kind']=='part_views_session':
        session=store.state()['part_view_sessions'][record['context']['part']['id']]
        if any(a['status']=='generating' for a in session['attempts']):
            raise ValueError('Resolve the pending generation before declaring the part unavailable')
        if any(a.get('images') for a in session['attempts']):
            raise ValueError('Retained images must be reviewed, retried as required by the harness, and selected; unavailable cannot bypass image review or generation budget')
    pid = request_part(record['kind'], record['context'])
    if not pid:
        raise ValueError('Unavailable response requires a part-local task')
    return skip(store, pid, record['kind'], value.reason,
                evidence=dict(request_id=record['id'], observations=value.observations))


def unavailable_schema():
    return dict(type='object', required=['status','reason','observations'], additionalProperties=False,
        properties=dict(status=dict(type='string', const='unavailable'), reason=dict(type='string',minLength=1),
                        observations=dict(type='array',minItems=1,items=dict(type='string'))))
