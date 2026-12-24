"""Nonblocking quality findings; technical validity and immutable inputs still apply."""
from .storage import digest, write, now


def continuing(store):
    from .graph_flow import policy
    return policy(store).quality_failure == 'continue'


def record_issue(store, reason, *, part=None, evidence=None):
    value=dict(reason=reason,part=part,evidence=evidence,passed=False)
    key=digest(value)
    with store.transaction() as state:
        state.setdefault('quality_issues',{}).setdefault(key,dict(value,recorded_at=now()))
    write(store.path('quality_issues.json'),list(store.state()['quality_issues'].values()))
    return value


def export_result(store, graph, assembly, acceptance, checks):
    """Export completed assembly; final review is not required."""
    from pathlib import Path
    from .graph_flow import current_graph
    from .part_availability import manifest, skipped
    planned=current_graph(store);destination=store.root/assembly['directory']
    # Front projection checks already combine visual and mechanical acceptance.
    if 'front_projection' not in checks:
        checks=dict(checks,passed=checks.get('mechanical_passed',checks.get('passed',False)))
    checks=dict(checks,acceptance='not_required',agent_review=dict(required=False,status='not_required'))
    if 'assembly_reviews' in checks:
        checks['agent_review']=dict(required=True,scope='assembly_step',
            status='passed' if checks['regional_checks']['passed'] else 'unresolved')
    issues=list(store.state().get('quality_issues',{}).values())
    has_issues=bool(skipped(store) or issues or not checks.get('passed') or checks.get('stage_feedback'))
    completion=dict(status='complete_with_issues' if has_issues else 'complete',acceptance='not_required',
        artifact_level='partial_assembly' if skipped(store) else 'full_assembly',
        **manifest(store,planned),finished_at=now(),graph=store.state()['graph'],parts=len(graph.nodes),
        result=assembly['directory'],checks=checks,image_acceptance=acceptance,
        quality_issues=list(store.state().get('quality_issues',{}).values()),
        previews={k:str(Path(assembly['directory'])/'previews'/v)
                  for k,v in assembly['report']['previews']['assembly'].items()})
    write(destination/'graph.json',planned.model_dump())
    write(destination/'assembly_checks.json',checks)
    write(store.path('assembly_checks.json'),checks)
    write(destination/'result.json',completion)
    write(store.path('result.json'),completion);write(store.path('completion.json'),completion)
    store.publish_link('results',assembly['directory'])
    with store.transaction() as state:
        state.update(status=completion['status'],assembly_checks=checks)
        state.pop('error',None)
    store.event('assembly_exported',status=completion['status'],review_required=False)
    return completion['status']
