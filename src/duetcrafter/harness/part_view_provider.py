"""Tool loop for an explicitly supplied provider; no vendor/API fallback."""
from copy import deepcopy
import uuid

from .storage import write
from .image_delivery import attach_request_images


def run_session(channel,provider,request):
    """generate() returns final response or {tool_calls:[{id,name,arguments}]}.

    Each request is a complete latest-candidate snapshot, not an append-only
    conversation. Providers must not prepend earlier candidate turns. Native
    images are attached once in current["images"], never replayed in tool_results.
    A provider must map those attachments to image inputs. Optional
    generate_images() is an explicit image adapter; the session host instead uses
    its own image tool after part_view_attempt(begin). Budget is reserved first.
    """
    from .part_view_session import status
    from ..interfaces.mcp import TOOLS
    store=channel.store;pid=request['context']['part']['id'];rid=request['id']
    latest_result=None; audit=[];turns=0
    while True:
        if turns>=80:
            return finish_best(channel,rid,'Agent tool-turn budget exhausted')
        turns+=1
        current=channel.next_request(request_id=rid)
        if current is None or current['id']!=rid:raise ValueError('Session request superseded during provider execution')
        current['tools']=[t for t in TOOLS if t['name'] in ('part_view_attempt',)]
        if callable(getattr(provider,'generate_images',None)):
            current['tools'].append(dict(name='generate_part_views',description='Budgeted image generation via the explicitly configured image adapter; returns actual images and attempt_id.',inputSchema=dict(type='object',properties=dict(prompt=dict(type='string')),required=['prompt'],additionalProperties=False)))
        current['tool_results']=[deepcopy(latest_result)] if latest_result else []
        current['context_policy']='replace_with_latest_candidate_snapshot'
        from .generation import invoke_provider
        decision=status(store,pid)
        if decision['retry_required'] and callable(getattr(provider,'generate_images',None)):
            # A failed review is sufficient: no agent retry/stop choice is needed.
            response=dict(tool_calls=[dict(id='harness-retry-'+uuid.uuid4().hex,
                name='generate_part_views',arguments=dict(prompt='Correct the latest failed review without changing reference pose or part boundaries.'))])
        else:
            with store.transaction() as state:
                s=state['part_view_sessions'][pid];s['provider_turns']=s.get('provider_turns',0)+1
            response=invoke_provider(channel,provider,'generate',current)
        if not isinstance(response,dict):raise ValueError('Provider must return a response object')
        if 'tool_calls' not in response:
            try:return channel.submit_artifact(rid,response,request['request_sha256'])
            except ValueError as exc:
                latest_result=dict(name='submit_artifact',error=str(exc));audit.append(latest_result);continue
        calls=response['tool_calls']
        if not isinstance(calls,list) or not 1<=len(calls)<=8:raise ValueError('Supply 1..8 sequential tool calls')
        for call in calls:
            name=call['name'];args=call.get('arguments',{});call_id=call.get('id')
            try:
                if name=='generate_part_views':
                    if not callable(getattr(provider,'generate_images',None)):raise ValueError('No explicit image adapter configured')
                    feedback=args['prompt']
                    from .part_description import enabled
                    if not enabled(store):
                        from .part_view_session import failed_review_feedback
                        import json
                        failed_review=failed_review_feedback(store,pid)
                        if failed_review:feedback+='\nLatest failed review to correct:\n'+json.dumps(failed_review,ensure_ascii=False)
                    reserved=channel.part_view_attempt(rid,'begin',call_id=call_id,generation_feedback=feedback)
                    aid=reserved['attempt_id']
                    if reserved.get('reused'):
                        raise ValueError('Generation call already reserved; recover its existing output or record failure, do not replay the image call')
                    try:
                        image_request=generation_request(channel,rid)
                        payload=reserved.get('generation_input')
                        result=invoke_provider(channel,provider,'generate_images',dict(request=image_request,attempt_id=aid,
                            prompt=payload['prompt'] if payload else feedback,
                            **({k:v for k,v in payload.items() if k!='prompt'} if payload else {})))
                        captured=channel.part_view_attempt(rid,'generated',attempt_id=aid,sheet=result['sheet'])
                        paths=next(a['images'] for a in captured['session']['attempts'] if a['id']==aid)
                    except Exception as exc:
                        channel.part_view_attempt(rid,'generation_failed',attempt_id=aid,error=str(exc))
                        raise
                    result=dict(attempt_id=aid,check_id=captured['check_id'],views=paths,session=status(store,pid))
                elif name=='part_view_attempt':
                    if args.get('request_id',rid)!=rid:raise ValueError('Cross-session tool call')
                    result=channel.part_view_attempt(**dict(args,request_id=rid))
                else:raise ValueError('Tool is not available in part_views_session')
                latest_result=dict(id=call_id,name=name,result=result)
                audit.append(dict(id=call_id,name=name))
            except (ValueError,RuntimeError,OSError,KeyError) as exc:
                latest_result=dict(id=call_id,name=name,error=str(exc))
                audit.append(latest_result)
            # Audit has metadata only. Image bytes remain on disk and are restored
            # by current request attachments on resume, not dumped into JSON prose.
            write(store.path('decompose/checks/provider_sessions')/(rid+'.json'),dict(turns=store.state()['part_view_sessions'][pid].get('provider_turns',0),
                calls=audit))


def generation_request(channel,request_id=None):
    """Image adapter sees the latest received images and feedback, never old overlays."""
    request=channel.next_request(include_images=False,request_id=request_id)
    request=deepcopy(request)
    for key in ('check_images','latest_check'):
        request['context'].pop(key,None)
    if request['context'].get('description_required'):
        # The image model gets full references and saved prose only. Candidate
        # pictures, original single view and review overlays stay with the agent.
        allowed=('references','part_description','view_directions','image_generation','pose_requirement')
        request['context']={k:v for k,v in request['context'].items() if k in allowed}
        from .agent_context import resolve_image_reference
        # Resolve aliases before projecting away the source fields.
        original=channel.next_request(include_images=False,request_id=request_id)['context']
        request['context']['references']={v:resolve_image_reference(original,p) if p.startswith('@image:') else p
            for v,p in original['references'].items()}
    request['context_policy']='replace_with_latest_candidate_snapshot'
    return attach_request_images(channel.store,request)


def finish_best(channel,request_id,reason):
    from .part_view_session import _active
    _,node,session=_active(channel.store,request_id)
    reviewed=[c for c in session['checks'] if c.get('review')]
    if not reviewed:
        from .part_availability import enabled
        if enabled(channel.store):
            return channel.submit_artifact(request_id,dict(status='unavailable',reason=reason,observations=['No reviewed usable candidate after the bounded tool loop.']))
        raise ValueError('No reviewed candidate available; resume the session to review retained images')
    best=next((c for c in reversed(reviewed) if c['verdict']=='accepted'),reviewed[-1])
    with channel.store.transaction() as state:state['part_view_sessions'][node.id]['tool_loop_exhausted']=reason
    return channel.submit_artifact(request_id,dict(selected_check_id=best['check_id'],observations=[reason]))
