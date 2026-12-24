"""Audited visual placement after failed contact annotation; never discard the part."""
from .storage import read, write, sha

CONTRACT = 'agent_visual_contact_fallback_v1'


def enabled(policy):
    from .direct_assembly import enabled as direct
    return direct(policy)


def record_failure(store, record, context, response, *, error=None):
    """Keep the actual response/error and admit only explicit visual placement."""
    part=context['part_id']
    observations=list(response.get('observations') or [])
    if response.get('reason'):observations.insert(0,response['reason'])
    if error is not None:observations.insert(0,str(error))
    failure_kind='validation_error' if error is not None else response.get('status','unresolved')
    path=store.path('checks/node_contact_regions')/context['basis_fingerprint']/('failure_'+record['id']+'.json')
    write(path,dict(context=context,response=response,request_id=record['id'],
        failure_kind=failure_kind,validation_error=str(error) if error is not None else None,
        fallback_contract=CONTRACT))
    audit=store.freeze(path,'node_contact_regions')
    prior=store.state().get('node_contact_regions',{}).get(part,{})
    result=dict(status='unresolved',annotation_status='failed' if error is not None else 'unresolved',
        fingerprint=context['basis_fingerprint'],audit=audit,audit_sha256=sha(store.root/audit),
        fallback_contract=CONTRACT,required_edges=context['required_edges'],observations=observations,
        assembly_admission='agent_visual_placement_required',next_action='agent_visual_placement',
        attempt_history=[*prior.get('attempt_history',[]),dict(request_id=record['id'],
            status='failed' if error is not None else failure_kind,audit=audit,audit_sha256=sha(store.root/audit))])
    with store.transaction() as state:state.setdefault('node_contact_regions',{})[part]=result
    store.event('contact_annotation_visual_fallback',part=part,request_id=record['id'],failure_kind=failure_kind)
    return result


def verified_record(store, part, edges):
    row=store.state().get('node_contact_regions',{}).get(part,{})
    if row.get('fallback_contract')!=CONTRACT:return None
    path=store.root/row['audit']
    if sha(path)!=row['audit_sha256']:raise ValueError('Contact fallback audit changed')
    audit=read(path)
    expected=[e.model_dump() for e in edges if e.connection_type!='fit']
    if (audit.get('fallback_contract')!=CONTRACT or audit['context']['part_id']!=part
            or audit['context']['required_edges']!=expected or row['required_edges']!=expected
            or audit.get('failure_kind') not in ('unresolved','unavailable','validation_error')):
        raise ValueError('Contact fallback does not match the failed mounting annotation')
    return dict(contract=CONTRACT,part_id=part,required_edges=expected,
        contact_status='unverified',annotation_status=row['annotation_status'],
        observations=row['observations'],audit=str(path),audit_sha256=row['audit_sha256'])


def permits(edges, connections, fallback, placement=None):
    if not fallback or fallback.get('contract')!=CONTRACT or connections:return False
    expected={(e.parent,e.child,e.connection_type) for e in edges if e.connection_type!='fit'}
    recorded={(e['parent'],e['child'],e['connection_type']) for e in fallback.get('required_edges',[])}
    if not expected or recorded!=expected or fallback.get('contact_status')!='unverified':return False
    if sha(fallback['audit'])!=fallback['audit_sha256']:raise ValueError('Contact fallback audit changed')
    audit=read(fallback['audit'])
    if (audit.get('fallback_contract')!=CONTRACT
            or audit.get('failure_kind') not in ('unresolved','unavailable','validation_error')
            or audit['context']['part_id']!=fallback['part_id']
            or audit['context']['required_edges']!=fallback['required_edges']):return False
    return placement is None or (placement.get('strategy')=='agent_visual_fallback' and not placement.get('required'))


def mark_unverified(checks, fallbacks):
    rows=[dict(parent=e['parent'],child=e['child'],kind=e['connection_type'],
        passed=False,verified=False,status='unverified_visual_fallback',
        annotation_status=f['annotation_status'],observations=f['observations'])
        for f in fallbacks if f for e in f['required_edges']]
    if rows:checks.update(passed=False,unverified_connections=rows)
    return checks
