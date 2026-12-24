"""Durable, independent generation/content-review loop per graph part."""
from pathlib import Path
import uuid

from pydantic import Field

from ..schemas import Model
from ..multiview import VIEWS
from ..part_view_images import generation_contract, prepare_part_sheet, VIEW_SIZE, save_native_views
from .storage import read, write, sha, digest, now, lock
from . import part_image_review as content_review


class SessionResult(Model):
    selected_check_id: str
    early_stop_reason: str | None = Field(default=None, min_length=1)
    observations: list[str] = Field(min_length=1)


def basis(store, node, graph=None):
    from .graph_flow import current_graph
    graph=graph or current_graph(store)
    # Sibling image selections do not change semantic review inputs. Planning,
    # references, groups and part boundaries do invalidate pending sessions.
    return digest(dict(part=node.id,review_rule=content_review.RULE,
        parts=[dict(id=n.id,name=n.name,description=n.description,requirements=n.requirements,
                    shape_class=n.shape_class,shape_reason=n.shape_reason,group=n.group,generation_orientation=n.generation_orientation,
                    boxes={v:dict(image_box=r.image_box,visibility=r.visibility) for v,r in n.views.items()})
               for n in graph.nodes],
        groups=[g.model_dump() for g in graph.groups],
        frames={v:f.model_dump() for v,f in graph.view_frames.items()},
        references={v:sha(store.root/p) for v,p in graph.reference_views.items()},
        relations=[e.model_dump() for e in graph.edges]))


def fingerprint(store, node):
    return digest(dict(basis=basis(store,node),images={v:sha(store.root/r.image) if r.image else None for v,r in node.views.items()},
        placements={v:r.placement.model_dump() if r.placement else None for v,r in node.views.items()}))


def ensure(store,node):
    from .graph_flow import current_graph
    from .symmetry import canonical_id
    graph=current_graph(store);canonical=canonical_id(graph,node.id)
    if node.shape_class=='regular':raise ValueError('Regular parts use reference crops and procedural_mesh, not part_views_session')
    if canonical!=node.id:raise ValueError('Shared members skip part_views_session; reuse canonical image provenance')
    existing=store.state().get('part_view_sessions',{}).get(node.id)
    if existing and existing['basis']==basis(store,node):return existing
    session=dict(part_id=node.id,canonical=canonical,basis=basis(store,node),status='active',attempts=[],checks=[],created_at=now())
    initial={v:r.image for v,r in node.views.items() if r.image}
    if len(initial)==4:
        session['attempts'].append(dict(id=uuid.uuid4().hex,status='images_ready',kind='imported',
            images=initial,image_hashes={v:sha(store.root/p) for v,p in initial.items()},created_at=now()))
        initial_sheet = node.image_view_sheet
        if initial_sheet:
            _,processing=prepare_part_sheet(store.root/initial_sheet)
            session['attempts'][-1].update(sheet=initial_sheet,sheet_sha256=sha(store.root/initial_sheet),
                                          crop_boxes=processing['crop_boxes'],sheet_processing=processing)
    with store.transaction() as state:
        state.setdefault('part_view_sessions',{})[node.id]=session
        if len(initial)==4 and canonical==node.id:
            counts=state.setdefault('part_view_generation_counts',{});counts[canonical]=max(1,counts.get(canonical,0))
    return session


def status(store,pid):
    from .graph_flow import policy
    session=store.state()['part_view_sessions'][pid]
    used=store.state().get('part_view_generation_counts',{}).get(session['canonical'],0)
    cfg=policy(store)
    remaining=max(0,cfg.max_view_generations-used)
    return dict(part_id=pid,canonical=session['canonical'],generation_allowed=session['canonical']==pid,
        max_concurrent_parts=cfg.part_image_max_concurrency,max_generations=cfg.max_view_generations,
        generations_used=used,remaining_generations=remaining if session['canonical']==pid else 0,
        attempts=[{k:a[k] for k in ('id','status','kind','images','error','check_ids') if k in a} for a in latest_attempts(session)],
        checks=[{k:c[k] for k in ('check_id','attempt_id','verdict') if k in c} for c in session['checks'][-1:]],status=session['status'],early_stop_allowed=False,
        **retry_decision(session,remaining))


def latest_attempts(session):
    """Expose the latest received candidate and any unresolved/new failed call only."""
    latest=next((a for a in reversed(session['attempts']) if a.get('images')),None)
    return [a for a in session['attempts'] if a is latest or a is session['attempts'][-1]]


def retry_decision(session,remaining):
    """The harness owns retries; agent assessments only describe image quality."""
    latest=next((a for a in reversed(session['attempts']) if a.get('images')),None)
    if any(a['status']=='generating' for a in session['attempts']):
        action='await_generation'
    elif latest and latest['status']!='reviewed':
        action='review'
    elif latest:
        checked=next(c for c in reversed(session['checks']) if c['attempt_id']==latest['id'] and c.get('review'))
        action='generate' if checked['verdict']=='failed' and remaining else 'select'
    else:
        action='generate' if remaining else 'unavailable'
    return dict(retry_required=bool(latest and action=='generate'),next_action=action,
                selection_allowed=action=='select',retry_policy='review_pass_or_budget_exhausted_v1')


def failed_review_feedback(store,pid):
    """Return immutable failure prose for both native and explicit image hosts."""
    session=store.state()['part_view_sessions'][pid]
    latest=next((c for c in reversed(session['checks']) if c.get('review')),None)
    if not latest or latest['verdict']!='failed':return None
    if sha(store.root/latest['review'])!=latest['review_sha256']:raise ValueError('Saved review changed')
    return read(store.root/latest['review'])


def live_context(store,pid):
    session=store.state()['part_view_sessions'][pid]
    latest=next((a for a in reversed(session['attempts']) if a.get('images')),None)
    images=({'native_sheet':latest['sheet']} if latest and latest.get('sheet') else latest.get('images',{}) if latest else {})
    value=dict(session=status(store,pid),part_images=images,
               context_policy='latest_candidate_only',latest_feedback=None,latest_check=None,
               canonical_images={})
    reviewed=next((c for c in reversed(session['checks']) if c.get('review')),None)
    if reviewed:
        if sha(store.root/reviewed['review'])!=reviewed['review_sha256']:raise ValueError('Saved review changed')
        value['latest_feedback']=read(store.root/reviewed['review'])
    checked=next((c for c in reversed(session['checks']) if latest and c['attempt_id']==latest['id']),None)
    if checked:
        verify_evidence(store,checked)
        value['latest_check']=dict(check_id=checked['check_id'],attempt_id=checked['attempt_id'],review_rule=content_review.RULE)
    from .part_description import public_context
    value.update(public_context(store,pid))
    return value


def request_context(store,node):
    from .multiview_flow import context
    from .graph_flow import current_graph
    session=ensure(store,node);value=context(store,node);graph=current_graph(store)
    for candidate in session['attempts']:
        if candidate.get('images') and not candidate.get('check_ids'):
            capture_images(store,node.id,candidate['id'],candidate['images'])
            prepare_check(store,node,candidate['id'])
    value.update(session_basis=session['basis'],image_generation=generation_contract(),part_image_size=VIEW_SIZE,
        all_parts=[dict(id=n.id,name=n.name,description=n.description,views={v:dict(image_box=r.image_box) for v,r in n.views.items()}) for n in graph.nodes],
        review_rule=content_review.RULE,review_contract=content_review.contract(),
        tool_contract=dict(attempt='part_view_attempt: describe, begin, generated (returns check_id), generation_failed, review, status. Review raw images directly against the full references; no annotation or overlay step.'))
    value.update(live_context(store,node.id))
    if value.get('description_required'):value.pop('original',None)
    return value


def _active(store,request_id):
    from .graph_flow import current_graph
    state=store.state();record=state['requests'].get(request_id)
    if not record or record['kind']!='part_views_session' or record['status']!='pending':
        raise ValueError('Current pending part_views_session required')
    if sha(store.request_path(request_id)/'request.json')!=record['request_sha256']:
        raise ValueError('Session request checksum changed')
    pid=record['context']['part']['id'];node=next(n for n in current_graph(store).nodes if n.id==pid)
    session=state['part_view_sessions'][pid]
    if session['basis']!=basis(store,node) or record['context'].get('session_basis')!=session['basis']:raise ValueError('Stale part session basis')
    return record,node,session


def capture_images(store,pid,attempt_id,images):
    from .multiview_flow import rgba
    session=store.state()['part_view_sessions'][pid]
    candidate=next(a for a in session['attempts'] if a['id']==attempt_id)
    if candidate['status']=='generation_failed':raise ValueError('Generation attempt was already closed as failed')
    if candidate['kind']=='generated' and not candidate.get('sheet'):
        raise ValueError('Submit the actual configured native sheet with action=generated before checking its native crops')
    if set(images)!=set(VIEWS):raise ValueError('All four generated views required')
    paths={v:Path(p) if Path(p).is_absolute() else store.root/p for v,p in images.items()}
    if len({rgba(p).size for p in paths.values()})!=1:raise ValueError('Four generated views must share the same square canvas')
    hashes={v:sha(p) for v,p in paths.items()}
    if candidate.get('image_hashes') and hashes!=candidate['image_hashes']:
        raise ValueError('Attempt images are immutable; reserve a new generation to change them')
    frozen={v:store.freeze(p,'part_views') for v,p in paths.items()}
    directory=store.path('decompose/data/part_view_sessions')/pid/attempt_id
    directory.mkdir(parents=True,exist_ok=True)
    if candidate.get('sheet'):
        preview=store.root/candidate['sheet']
    else:
        preview=directory/'four_views_2x2.png'
        if not preview.exists():
            from ..render.raw_views import rgba_grid
            rgba_grid([store.root/frozen[v] for v in VIEWS],preview)
    preview_reference=str(preview.relative_to(store.root)) if preview.is_relative_to(store.root) else str(preview)
    with store.transaction() as state:
        a=next(a for a in state['part_view_sessions'][pid]['attempts'] if a['id']==attempt_id)
        a.update(images=frozen,image_hashes=hashes,preview=preview_reference)
        if a['status']=='generating':a['status']='images_ready'
    store.publish_views('decompose/mv_images/'+pid,{'four_views':preview_reference})
    return frozen


def capture_sheet(store,pid,attempt_id,path):
    if not path:raise ValueError('Generated part requires sheet: actual native RGBA image path')
    candidate=next(a for a in store.state()['part_view_sessions'][pid]['attempts'] if a['id']==attempt_id)
    if candidate['status']=='generation_failed':raise ValueError('Generation attempt was already closed as failed')
    path=Path(path);path=path if path.is_absolute() else store.root/path
    views,processing=prepare_part_sheet(path);checksum=sha(path)
    if candidate.get('sheet_sha256') and candidate['sheet_sha256']!=checksum:
        raise ValueError('Attempt sheet is immutable; reserve a new generation to change it')
    frozen=store.freeze(path,'part_view_sheets')
    if sha(store.root/frozen)!=checksum:raise ValueError('Input sheet changed during capture')
    views,processing=prepare_part_sheet(store.root/frozen)
    directory=store.path('decompose/data/part_view_sessions')/pid/attempt_id
    paths=save_native_views(views,directory/'views')
    write(directory/'sheet_processing.json',processing)
    with store.transaction() as state:
        a=next(a for a in state['part_view_sessions'][pid]['attempts'] if a['id']==attempt_id)
        a.update(sheet=frozen,sheet_sha256=checksum,crop_boxes=processing['crop_boxes'],sheet_processing=processing)
    return capture_images(store,pid,attempt_id,paths)


def attempt(store,request_id,action,attempt_id=None,check_id=None,review=None,error=None,call_id=None,images=None,sheet=None,description=None,generation_feedback=None):
    with lock(store.path('.submission.lock')), store.operation():
        _,node,session=_active(store,request_id)
        if action=='status':return status(store,node.id)
        if action=='describe':
            from .part_description import save
            value=save(store,node,session,description)
            return dict(description_fingerprint=value['fingerprint'],session=status(store,node.id))
        if action=='begin':
            if node.id!=session['canonical']:raise ValueError('Mirror members reuse their canonical; no independent image generation')
            if call_id:
                old=next((a for a in session['attempts'] if a.get('call_id')==call_id),None)
                if old:
                    result=dict(attempt_id=old['id'],session=status(store,node.id),reused=True)
                    if old.get('generation_input'):result['generation_input']=old['generation_input']
                    return result
            if any(a['status']=='generating' for a in session['attempts']):raise ValueError('Resolve the pending generation before reserving another attempt')
            budget=status(store,node.id)
            used=budget['generations_used']
            if not budget['remaining_generations']:
                raise ValueError(f"Generation budget exhausted after {budget['max_generations']} attempts")
            if session['attempts'] and session['attempts'][-1]['status'] not in ('generation_failed','reviewed'):
                raise ValueError('Inspect raw images and record the current candidate review before retrying')
            from .part_description import enabled,generation_input
            payload=generation_input(store,node.id,generation_feedback) if enabled(store) else None
            aid=uuid.uuid4().hex
            if payload:
                directory=store.path('decompose/data/part_view_sessions')/node.id/aid
                write(directory/'generation_input.json',payload)
                (directory/'generation_prompt.txt').write_text(payload['prompt'],encoding='utf-8')
            with store.transaction() as state:
                state.setdefault('part_view_generation_counts',{})[session['canonical']]=used+1
                state['part_view_sessions'][node.id]['attempts'].append(dict(id=aid,kind='generated',status='generating',call_id=call_id,created_at=now(),
                    **({'generation_input':payload} if payload else {})))
            return dict(attempt_id=aid,session=status(store,node.id),**({'generation_input':payload} if payload else {}))
        candidate=next((a for a in session['attempts'] if a['id']==attempt_id),None)
        if candidate is None:raise ValueError('Attempt does not belong to this session')
        if action=='generated':
            if images is not None:raise ValueError('Submit one configured native sheet, not independently generated views')
            capture_sheet(store,node.id,attempt_id,sheet)
            checked=prepare_check(store,node,attempt_id)
            return dict(check_id=checked['check_id'],attempt_id=attempt_id,session=status(store,node.id))
        elif action=='generation_failed':
            if candidate['status'] not in ('generating','generation_failed') or not error:raise ValueError('Pending generation and actual error required')
            with store.transaction() as state:
                a=next(a for a in state['part_view_sessions'][node.id]['attempts'] if a['id']==attempt_id)
                a.update(status='generation_failed',error=str(error))
        elif action=='review':
            if check_id not in candidate.get('check_ids',[]):raise ValueError('Review must reference a checked candidate of this attempt')
            selected=next(c for c in session['checks'] if c['check_id']==check_id)
            evidence=verify_evidence(store,selected)
            review=content_review.validate(review,evidence)
            if selected.get('review'):
                if sha(store.root/selected['review'])!=selected['review_sha256']:raise ValueError('Saved review changed')
                if read(store.root/selected['review'])!=review:raise ValueError('Review already recorded differently')
                return dict(check_id=check_id,session=status(store,node.id))
            assessment=review.get('retry_assessment')
            if assessment:
                previous=next((c for c in reversed(session['checks']) if c.get('review') and c['attempt_id']!=attempt_id),None)
                if not previous or assessment.get('compared_check_id')!=previous['check_id']:
                    raise ValueError('Retry assessment must reference the latest reviewed DIFFERENT candidate')
            path=str(Path(selected['manifest']).with_name('agent_review.json'))
            write(store.root/path,review)
            with store.transaction() as state:
                s=state['part_view_sessions'][node.id]
                next(a for a in s['attempts'] if a['id']==attempt_id)['status']='reviewed'
                next(c for c in s['checks'] if c['check_id']==check_id).update(review=path,review_sha256=sha(store.root/path),verdict=review['verdict'],retry_assessment=(review.get('retry_assessment') or {}))
        else:raise ValueError('Unknown part_view_attempt action')
        return dict(session=status(store,node.id))


def prepare_check(store,node,attempt_id):
    """Capture immutable raw evidence once; never depend on other selections."""
    from .graph_flow import current_graph
    session=store.state()['part_view_sessions'][node.id]
    candidate=next(a for a in session['attempts'] if a['id']==attempt_id)
    previous=next((c for c in session['checks'] if c['attempt_id']==attempt_id),None)
    if previous:
        verify_evidence(store,previous)
        return previous
    graph=current_graph(store);cid=uuid.uuid4().hex
    artifacts={p:candidate['image_hashes'][v] for v,p in candidate['images'].items()}
    artifacts.update({p:sha(store.root/p) for p in graph.reference_views.values()})
    if candidate.get('sheet'):artifacts[candidate['sheet']]=candidate['sheet_sha256']
    evidence=dict(check_id=cid,attempt_id=attempt_id,part_id=node.id,review_rule=content_review.RULE,
        basis=session['basis'],views={v:dict(raw_image=candidate['images'][v],source_sha256=candidate['image_hashes'][v],
            reference=graph.reference_views[v]) for v in VIEWS},artifact_sha256=artifacts)
    path=store.path('decompose/data/part_view_sessions')/node.id/attempt_id/'content_check.json'
    write(path,evidence)
    checked=dict(check_id=cid,attempt_id=attempt_id,manifest=str(path.relative_to(store.root)),sha256=sha(path))
    with store.transaction() as state:
        s=state['part_view_sessions'][node.id]
        next(a for a in s['attempts'] if a['id']==attempt_id).update(check_ids=[cid],status='checked')
        s['checks'].append(checked)
    return checked


def verify_evidence(store,checked):
    if sha(store.root/checked['manifest'])!=checked['sha256']:raise ValueError('Content check evidence changed')
    evidence=read(store.root/checked['manifest'])
    if evidence['review_rule']!=content_review.RULE:raise ValueError('Fresh content review required')
    origin=Path(checked.get('source_run',str(store.root)))
    for path,h in evidence['artifact_sha256'].items():
        if sha(origin/path)!=h:raise ValueError('Content review image changed')
    return evidence


def submit_session(store,record,response):
    from .graph_flow import current_graph,install_graph
    result=SessionResult.model_validate(response);_,node,session=_active(store,record['id'])
    if any(a['status']=='generating' for a in session['attempts']):
        raise ValueError('Resolve the pending generation before finishing the session')
    decision=status(store,node.id)
    if decision['next_action']=='review':
        raise ValueError('Review the latest received candidate before finishing the session')
    if decision['retry_required']:
        raise ValueError('Harness requires regeneration after a failed review while generation budget remains')
    selected=next((c for c in session['checks'] if c['check_id']==result.selected_check_id),None)
    if selected is None or not selected.get('review'):
        raise ValueError('Select an actual check with a recorded visual review')
    if selected['verdict']=='failed' and decision['remaining_generations']:
        raise ValueError('Harness requires regeneration: a failed candidate can only be selected after generation budget exhausted')
    e=read(store.root/selected['manifest']);review=read(store.root/selected['review'])
    if sha(store.root/selected['manifest'])!=selected['sha256'] or sha(store.root/selected['review'])!=selected['review_sha256']:
        raise ValueError('Selected visual evidence changed')
    verify_evidence(store,selected)
    if e['basis']!=session['basis']:raise ValueError('Stale content review basis')
    graph=current_graph(store);data=graph.model_dump();item=next(n for n in data['nodes'] if n['id']==node.id)
    candidate=next(a for a in session['attempts'] if a['id']==selected['attempt_id'])
    if candidate.get('sheet') and sha(store.root/candidate['sheet'])!=candidate['sheet_sha256']:
        raise ValueError('Selected native sheet changed')
    item.update(image=e['views']['front']['raw_image'],image_four_views=candidate['preview'],image_view_sheet=candidate.get('sheet'))
    for v,r in e['views'].items():
        item['views'][v].update(image=r['raw_image'],placement=None,placed_image=None,
            overlay=None,comparison=None,registration=None,reference_keypoints={})
    selection=dict(check_id=selected['check_id'],part_id=node.id,manifest=selected['manifest'],sha256=selected['sha256'],
        review=selected['review'],review_sha256=selected['review_sha256'],verdict=selected['verdict'])
    install_graph(store,data)
    installed=next(n for n in current_graph(store).nodes if n.id==node.id)
    value=dict(passed=selected['verdict']=='accepted',admission='accepted',
        admission_rule='review_pass_or_budget_exhausted_v1',review_verdict=selected['verdict'],fingerprint=fingerprint(store,installed),image=installed.image,
        review_rule=content_review.RULE,review=review,evidence=selection,observations=result.observations,early_stop_reason=result.early_stop_reason)
    with store.transaction() as state:
        state.setdefault('part_view_selected',{})[node.id]=selection
        state['part_checks'][node.id]=value
        state['part_view_sessions'][node.id].update(status='complete',selected_check_id=selected['check_id'],early_stop_reason=result.early_stop_reason)
    write(store.path('decompose/checks/part_view_sessions')/(node.id+'.json'),value)
    return dict(admission='accepted',review_verdict=selected['verdict'],observations=result.observations)


def alignment(store,node):
    from .graph_flow import current_graph
    from .symmetry import canonical_id
    graph=current_graph(store)
    if canonical_id(graph,node.id)!=node.id:
        from .part_view_sharing import evidence
        return evidence(store,graph,node)
    if node.shape_class=='regular':
        from .procedural import reference_evidence
        return reference_evidence(store,graph,node)
    selected=store.state().get('part_view_selected',{}).get(node.id)
    if selected is None:raise ValueError('Part session has no selected evidence')
    verify_evidence(store,selected)
    if sha(store.root/selected['review'])!=selected['review_sha256']:raise ValueError('Saved review changed')
    return dict(fingerprint=fingerprint(store,node),placement_mode='none',status='content_reviewed',
        views={v:dict(image=r.image) for v,r in node.views.items()},
        part_preview=node.image_four_views,overview=node.image_four_views,review_rule=content_review.RULE)
