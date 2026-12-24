"""Current mounting policy; retired saved configurations require an explicit new branch."""
CONTRACT = 'visual_fit_soft_arap_v1'


def require_current_policy(raw):
    if (raw.get('assembly_pipeline') != 'landmark_regions'
            or raw.get('connection_workflow') != CONTRACT):
        raise ValueError('Unsupported assembly policy: only landmark_regions + '
                         'visual_fit_soft_arap_v1 is supported. Use the saved runtime_snapshot '
                         'for an old run, or start a new run.')


def enabled(policy, graph=None):
    """The contract is selected by policy, never by the surviving graph edges."""
    require_current_policy(dict(assembly_pipeline=policy.assembly_pipeline,
                                connection_workflow=policy.connection_workflow))
    return True


def requires_contact(policy, kind):
    if kind not in ('slot','hang') or not policy.assembly_contact_regions:
        return False
    return getattr(policy.require_contact_region, kind)


def contact_edges(edges):
    return [e for e in edges if e.connection_type != 'fit']


def fit_edges(graph, child):
    return [e for e in graph.edges if e.child == child and e.connection_type == 'fit']


def validate_visible_evidence(evidence, cameras, *, store=None, request_id=None):
    """Evidence is an agent judgment on current renders, never a distance score."""
    import numpy as np
    if not isinstance(evidence, dict) or not evidence:
        raise ValueError('ARAP requires visible penetration evidence from current rendered views')
    for view, row in evidence.items():
        camera=cameras.get(view)
        if camera is None and store is not None and request_id:
            key='deformation_inspection:'+request_id+':'+view
            task=store.state().get('tasks',{}).get(key)
            if task and store.cached(key,task['fingerprint']):
                result=task['result']
                if result.get('request_id')==request_id and result.get('context')=='full_scene' and not result.get('hidden_parts'):
                    camera=result['camera']
        if camera is None or not isinstance(row, dict) or not isinstance(row.get('description'),str) or not row['description'].strip():
            raise ValueError('Visible penetration evidence needs a valid view and description')
        box=np.asarray(row.get('box', []),float)
        if (box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[:2]<0)
                or np.any(box[2:]<=box[:2]) or np.any(box[2:]>camera['size'])):
            raise ValueError('Visible penetration box must use the original current scene render pixels')


def resource_retry_solve(solve, attempt):
    """Retry transient allocation failures without spending visual solve attempts."""
    import time
    from .storage import read, write
    for index in range(3):
        try:
            return solve()
        except Exception as exc:
            message=str(exc).lower()
            resource=(isinstance(exc, MemoryError) or 'cuda out of memory' in message
                      or 'cuda error: out of memory' in message or 'gpu busy' in message)
            if not resource:raise
            record=read(attempt)
            record.setdefault('resource_failures',[]).append(dict(attempt=index+1,error=str(exc)))
            write(attempt,record)
            if index==2:
                # Keep the audit but remove this failed allocation from solve accounting.
                attempt.replace(attempt.with_name('resource_failure.json'))
                raise
            time.sleep(30*(index+1))
