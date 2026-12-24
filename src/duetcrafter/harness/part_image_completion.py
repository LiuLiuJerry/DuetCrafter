"""Per-image handoffs for native tool hosts; no provider, batch barrier or API."""
from .agent_context import redact_text
from .storage import lock


def _current(session):
    from .engine import engine_hash
    if session.store.state()['engine_sha256']!=engine_hash():
        raise ValueError('Harness code changed; use the saved runtime_snapshot or create a new run')


def complete_image(session, request_id, attempt_id, *, sheet=None, error=None, include_images=True):
    """Ingest one completed native call and immediately return its review/retry task.

    Other tool calls remain in flight. Completion does not select an image or
    release its part slot; the ordinary content review and selection still apply.
    """
    _current(session)
    if bool(sheet)==bool(error):raise ValueError('Supply exactly one of sheet or error')
    channel=session.channel
    receipt=channel.part_view_attempt(request_id,'generation_failed' if error else 'generated',
        attempt_id=attempt_id,**({'error':error} if error else {'sheet':sheet}))
    request=channel.next_request(request_id=request_id,include_images=include_images)
    return dict(receipt=receipt,requests=[request],event='image_failed' if error else 'image_ready',
                request_id=request_id,attempt_id=attempt_id)


def select_image(session, request_id, response, request_sha256=None, *, include_images=True):
    """Select one reviewed candidate and expose replacements without waiting for siblings.

    Only newly admitted parts carry images. Stop at the image boundary instead
    of accidentally starting geometry while other native calls are outstanding.
    """
    _current(session)
    channel=session.channel
    request=channel.next_request(request_id=request_id,include_images=False)
    if request['kind']!='part_views_session':raise ValueError('Expected a part_views_session')
    before={r['id'] for r in channel.pending()}
    receipt=channel.submit_artifact(request_id,response,request_sha256)
    try:
        from .multiview_flow import schedule_parts
        from .part_availability import PartSkipped
        with lock(session.store.path('.submission.lock')),session.store.operation():
            while True:
                try:
                    waiting=schedule_parts(session.store)
                    break
                except PartSkipped:continue
        pending=channel.pending()
        replacements=[channel.next_request(request_id=r['id'],include_images=include_images)
                      for r in pending if r['id'] not in before]
        return dict(receipt=receipt,requests=replacements,event='part_selected',
                    pending_request_ids=[r['id'] for r in pending],image_phase_complete=not waiting)
    except Exception as exc:
        # The selection was committed. Report refill failure separately so the
        # host retries scheduling, never the image generation or review.
        return dict(receipt=receipt,requests=[],event='part_selected',advance_error=redact_text(str(exc)))
