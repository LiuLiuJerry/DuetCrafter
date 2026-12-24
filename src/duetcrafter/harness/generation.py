# Session-bridge design reference: Procedura (MIT).
# https://github.com/SpatiaOS/Procedura/blob/main/mcp/bridge.py
# Upstream copyright: Copyright (c) 2026 The Procedura Authors.
# This reference credits the bridge design; DuetCrafter's task contracts and
# adapters retain their own license. See LICENSE and THIRD_PARTY_LICENSES.md.
#
"""Shared task boundary for session tools and future direct model providers.

This module contains no API credentials, network clients or implicit fallback.
Only the engine validates and commits generated artifacts.
"""
from __future__ import annotations
from copy import deepcopy
from typing import Any, AbstractSet, Protocol
from dataclasses import dataclass
from .storage import Store, lock
from .engine import pending, submit
from ..pipeline import CONTACT_MAX_ATTEMPTS
from .run_statistics import measured, model_call


@dataclass
class GenerationResult:
    """Provider response plus actual transport metadata, outside task schemas.

    telemetry may contain model, model_version, reasoning_effort, usage and
    evidence. If the adapter retries internally, telemetry['attempts'] contains
    one ModelCall receipt per actual attempt, including the final one; the
    invocation wrapper is then timed without counting it as another model call.
    """
    response: dict
    telemetry: dict


def invoke_provider(channel, provider, method, request):
    """Time every invocation, including exceptions and session tool turns."""
    kind = 'image' if method == 'generate_images' else 'agent'
    binding = request.get('request', request)
    configured = dict(getattr(provider, 'image_model_metadata' if method == 'generate_images' else 'model_metadata', {}) or {})
    # Configuration describes a request, never proof of the resolved model.
    allowed = ('provider', 'requested_model', 'requested_model_version', 'requested_reasoning_effort')
    metadata = {k:configured[k] for k in allowed if k in configured}
    with model_call(channel.store, kind=kind, request_id=binding['id'], **metadata) as receipt:
        value = getattr(provider, method)(deepcopy(request))
        if isinstance(value, GenerationResult):
            payload, telemetry = value.response, value.telemetry
        elif isinstance(value, dict):
            payload = dict(value); telemetry = payload.pop('_telemetry', {})
        else:raise ValueError('Provider must return a response object or GenerationResult')
        if not isinstance(telemetry, dict):raise ValueError('Provider telemetry must be an object')
        telemetry = dict(telemetry)
        attempts = telemetry.pop('attempts', None)
        fields = ('provider', 'model', 'model_version', 'reasoning_effort', 'parameter_count',
                  'usage', 'tokens_applicable', 'evidence', 'status')
        unknown = set(telemetry)-set(fields)
        if unknown:raise ValueError('Unknown provider telemetry fields: '+', '.join(sorted(unknown)))
        from .run_statistics import ModelCall
        ModelCall.model_validate({**receipt, **telemetry})
        if attempts is not None:
            if not isinstance(attempts,list) or not attempts:raise ValueError('Supply a nonempty actual model attempts list')
            checked=[]
            for attempt in attempts:
                attempt=ModelCall.model_validate({'kind':kind,**attempt}).model_dump()
                if attempt.get('request_id') not in (None,binding['id']):raise ValueError('Cross-task model-call receipt')
                attempt['request_id']=binding['id'];checked.append(attempt)
            if len({a['call_id'] for a in checked})!=len(checked):raise ValueError('Duplicate model attempt ID')
            receipt['_attempts']=checked
        receipt.update(telemetry)
        if not isinstance(payload, dict):raise ValueError('Provider response must be an object')
        return payload


class GenerationProvider(Protocol):
    """Implemented later by configured API clients (including image editing and separate semantic checks).

    Return the response object described by request['response_schema']; image
    responses must reference downloaded local artifacts, not remote URLs.
    Providers own model transport, timeouts and bounded transport retries.
    Requests include vendor-neutral images with base64 data, mime_type, context_refs
    and original/delivered pixel dimensions. Map these to the provider's native image
    inputs, never to plain text. Image values @image:/... identify shared context roles;
    their actual image bytes are already attached. Do not reread task images by default.
    Default multiview runs first request reference_description: inspect the original
    and submit detailed visible appearance, pose, grip/attachment and occlusion observations,
    distinguishing hidden/inferred details. Only then does reference_views supply the
    original image plus the full saved description in generation_prompt. Use that prompt
    without adding camera/projection parameters; return its description_fingerprint.
    The harness records the requested prompt, not proof of a provider's actual tool call.
    Existing imported references and frozen runs retain their contracts.
    The sequence continues with organization_plan, graph_neighbors for non-mounting
    spatial relations, part_view_plan and one
    part_views_session per irregular canonical. Regular canonical parts use visible reference crops
    and procedural_mesh: return Python build_mesh(parameters), parameters, assumptions and observations.
    The harness executes the program in a separate process, checks mesh integrity
    and caches real four-view renders before texture; no new-run visual mesh gate.
    Irregular part_views_session tool loop reserves generation attempts before
    image calls, captures immutable raw candidate/reference evidence,
    records direct four-view content reviews and requires retries after each failed review
    while the canonical generation budget remains (session.max_generations includes the initial image).
    Hidden geometry carries explicit semantic inference. Final agent judgments assess visible
    consistency, hidden plausibility and duplicate decomposition and are retained unchanged.
    Passing images may finish early; failed candidates can only be admitted after budget
    exhaustion, retaining their real verdict. Non-improvement cannot waive a retry.
    A part-local unavailable response without retained images records a skip
    in continue mode and lets the remaining parts assemble with explicit missing evidence.
    Providers may return tool_calls during this task; see part_view_provider.
    Use actual session image tools, or an explicitly configured generate_images adapter.
    New part sessions save detailed prose and four per-view descriptions before
    begin returns the exact built-in image prompt and complete reference paths.
    The final generated mesh for each part receives one integrity audit. Save its clay and textured renders.
    assembly_camera estimates and freezes shared perspective four-view cameras (initial vertical FOV 30 degrees).
    assembly_initial_pose uses the actual textured mesh individual-view renders to
    annotate at least 16 distinct actual mesh surface points across two or more views;
    cropped references use explicit display-to-original transforms before fitting;
    image-only 2D/3D fitting has no connection inputs. Successful observable poses
    proceed to connection-specific placement without per-part assembly_pose_review.
    Each node completes pose, required contact or visual fit placement, geometric checks
    and prefix renders before the next node pose is requested. Failed geometry is
    recorded without blocking the next node; assemblies remain provisional. Local landmark annotation requests
    expose only current-part images and whole-object reference views. Only contact
    annotation adds required assembled-neighbor renders, with an explicit observation_scope.
    Internal hashes, mesh/map paths and collages are omitted at this boundary. Providers must not add
    unrelated image history. The request allowlist is not a conversation or file
    sandbox; callers needing strict isolation must provide it explicitly.
    In visual_fit_soft_arap_v1, slot/hang require assembly_contact_regions and automatic
    contact placement. Slot permits evidence-supported canonical transverse scaling;
    hang automatically preserves size/orientation. Slot/hang placement review permits the configured number of
    agent adjustments combining translation and positive uniform scale, with canonical proportions fixed,
    with rotation locked, fresh candidate views and explicit retain/reject;
    successful contacts are rechecked. Failed contact annotation retains the actual component and transfers it to an explicit agent visual-placement loop, preserving unverified contact and the original connection type. Fit skips mandatory contacts and uses the
    transactional assembly_fit_adjust canonical-proportion and visual placement loop. Soft deformable children
    of any type may then use ARAP only with localized visible-penetration evidence;
    the configured solve budget is shared across connections and tool/response calls.
    New deformation requests require visual_region_controls_v2: review global alignment,
    mark visible penetration polygons on complete scenes and matching actual part patches,
    then assign moving/free/protected fixed controls to those regions. Control-plan pixel offsets
    use original part-view pixels. Coverage and shared-vertex conflicts are checked before
    reserving a solve; invalid annotations consume no solve budget.
    Parent/global pose stay fixed during ARAP. Invisible internal intersections are
    not acceptance gates. Initial landmark picks can serve as optional ARAP controls.
    Contact measurements and visual observations are recorded once a part is assembled.
    Model inputs are centered RGBA part views; the selected backend owns audited model preprocessing.
    Image reviews compare raw candidates with full references. Assembly independently solves
    landmark-based similarity placements. Anatomical joint angles and gripping poses
    must match the original across views. Image/mesh collages remain separate evidence.

    """
    supported_kinds: AbstractSet[str]

    def generate(self, request: dict[str, Any]) -> dict[str, Any]: ...


class TaskChannel:
    """The same durable request/submit channel regardless of generation source."""
    def __init__(self, store: Store, workflow=None):
        self.store = store
        # Explicit artifact workflows may supply their own checked engine.
        # Session and provider execution still use this request/submit boundary.
        self._pending = workflow.pending if workflow is not None else pending
        self._submit = workflow.submit if workflow is not None else submit

    def pending(self, *, include_images=False) -> list[dict[str, Any]]:
        from .image_delivery import attach_request_images
        with lock(self.store.path('.submission.lock')):
            requests = [self._public_request(r) for r in self._pending(self.store)]
        return [attach_request_images(self.store, r) for r in requests] if include_images else requests

    def next_request(self, *, include_images=True, request_id=None) -> dict[str, Any] | None:
        from .image_delivery import attach_request_images
        # A sibling selection writes graph.json and its state checksum together.
        # Capture the public snapshot at that same boundary; encode images after
        # releasing the lock so generation and attachment delivery stay parallel.
        with lock(self.store.path('.submission.lock')):
            record = next((r for r in self._pending(self.store) if request_id is None or r['id']==request_id), None)
            if request_id is not None and record is None:raise ValueError('Stale request ID')
            request = self._public_request(record) if record is not None else None
        return attach_request_images(self.store, request) if include_images else request

    def _public_request(self,record):
        if record['kind']=='part_views_session':
            from .part_view_session import live_context
            record=deepcopy(record);pid=record['context']['part']['id']
            record['context'].update(live_context(self.store,pid))
        result=agent_request(record,self.store)
        if record['kind']=='assembly_contact_regions':
            attempts=self.store.state().get('contact_annotation_attempts',{}).get(record['context']['basis_fingerprint'],[])
            result['context']['annotation_attempts_used']=len(attempts)
            limit=record['context'].get('contact_max_attempts',CONTACT_MAX_ATTEMPTS)
            result['context']['annotation_attempts_remaining']=max(0,limit-len(attempts))
            if attempts:
                latest=attempts[-1]
                key='assembly_contact_check:'+latest['request_id']+':'+latest['draft'][:24]
                task=self.store.state()['tasks'].get(key,{})
                if task.get('status')=='complete' and self.store.cached(key,task['fingerprint']):
                    data=deepcopy(task['result'])
                    result['context']['check_images']=data.pop('views')
                    result['context']['latest_annotation_feedback']=data
        from .run_statistics import enabled
        if enabled(self.store):
            result['telemetry_contract']=dict(tool='record_model_call',
                instructions='The transport host must record every actual agent/image call, including failures and retries, with this request_id, unique call_id, measured times, token usage, resolved model/version and reasoning effort when returned. Never guess usage or infer actual settings from defaults; leave unavailable fields null. Metadata belongs outside the task response.')
        return result

    def submit_artifact(self, request_id, response, request_sha256=None):
        receipt = public_receipt(self._submit(self.store, request_id, response, request_sha256))
        feedback = receipt.get('result',{}).get('contact_feedback')
        if feedback:
            from .image_delivery import encode_images, image_catalog
            receipt['images'] = encode_images(self.store,image_catalog(self.store,feedback))
        return receipt

    def record_model_call(self, **report):
        from .run_statistics import record_model_call
        return record_model_call(self.store, report)

    @measured('inspect_contact_regions', request_arg='request_id')
    def inspect_contact_regions(self, request_id, part_id, **kwargs):
        from .contact_inspection import inspect_contact_regions
        from .image_delivery import encode_images, image_catalog
        result = dict(inspect_contact_regions(self.store, request_id=request_id, part_id=part_id, **kwargs))
        result['images'] = encode_images(self.store, image_catalog(self.store, {'views':result['views']}))
        return result

    @measured('check_contact_regions', request_arg='request_id')
    def check_contact_regions(self, request_id, response):
        from .contact_feedback import check_contact_regions
        from .image_delivery import encode_images, image_catalog
        result = check_contact_regions(self.store,request_id=request_id,response=response)
        result['images'] = encode_images(self.store,image_catalog(self.store,result))
        return result

    @measured('inspect_deformation', request_arg='request_id')
    def inspect_deformation(self, request_id, part_ids=None, camera=None,
                            context='full_scene', size=1024, focus=None,
                            expected_revision=None, show_controls=True):
        """Render supplementary camera views without changing the assembly camera."""
        from .deformation_inspection import inspect_deformation
        from .image_delivery import encode_images, image_catalog
        result = dict(inspect_deformation(
            self.store, request_id, part_ids=part_ids, camera=camera,
            context=context, size=size, focus=focus,
            expected_revision=expected_revision, show_controls=show_controls))
        result['images'] = encode_images(self.store, image_catalog(self.store, {'views':result['views']}))
        return result

    @measured('apply_arap', request_arg='request_id')
    def apply_arap(self, request_id, *, details=False, **kwargs):
        """One solve, with same-camera images; keep the task pending for review."""
        from .single_arap import apply_arap,compact_receipt
        from .image_delivery import encode_images, image_catalog
        result = dict(apply_arap(self.store, request_id, **kwargs))
        if not details:result=compact_receipt(result)
        result['images'] = encode_images(self.store, image_catalog(self.store, {'views':result['views']}))
        return result

    def arap_candidate_details(self, request_id, candidate_id):
        """Explicit audit read, scoped to this task or its pending candidate."""
        from .engine import pending
        record=next((r for r in pending(self.store) if r['id']==request_id),None)
        if record is None or record['kind'] != 'assembly_deform_step':raise ValueError('Expected a pending deformation task')
        c=record['context'];state=self.store.state()
        candidate=state.get('visual_deformations',{}).get(c.get('owner'),{}).get('candidate')
        for key,task in state['tasks'].items():
            if not key.startswith('deformation_arap:') or task.get('result',{}).get('candidate_id')!=candidate_id:continue
            if key!='deformation_arap:'+request_id+':'+candidate_id and not (candidate and candidate.get('arap_candidate_id')==candidate_id):continue
            if self.store.cached_task(key,task['fingerprint'],task=task) is None:raise ValueError('ARAP audit changed')
            return deepcopy(task['result'])
        raise ValueError('Candidate is outside this request scope')

    @measured('part_view_attempt', request_arg='request_id')
    def part_view_attempt(self, request_id, action, **kwargs):
        from .part_view_session import attempt
        if kwargs.get('images'):
            kwargs['images']=self._resolve_part_images(kwargs['images'],request_id)
        return attempt(self.store,request_id,action,**kwargs)

    def _resolve_part_images(self,images,request_id=None):
        from .agent_context import resolve_image_reference
        request=self.next_request(include_images=False,request_id=request_id)
        return {v:resolve_image_reference(request['context'],p) if p.startswith('@image:') else p for v,p in images.items()}

    def read_images(self, paths, request_id=None):
        from .image_delivery import read_images
        request = self.next_request(include_images=False,request_id=request_id)
        return read_images(self.store, request, paths)

    def answer_next(self, provider: GenerationProvider, *, request_id=None) -> dict[str, Any]:
        """Consume one request; its lease does not block sibling image calls."""
        request = self.next_request(request_id=request_id)
        if request is None:return {'status':'idle','run_status':self.store.state()['status']}
        with lock(self.store.request_path(request['id'])/'.generation.lock',blocking=False):
            request=self.next_request(request_id=request['id'])
            if request['kind'] not in provider.supported_kinds:
                raise ValueError(f"Provider does not support task kind: {request['kind']}")
            if request['kind']=='part_views_session':
                from .part_view_provider import run_session
                return run_session(self,provider,request)
            response=invoke_provider(self,provider,'generate',request)
            if not isinstance(response,dict):raise ValueError('Generation provider must return a response object')
            return self.submit_artifact(request['id'],response,request['request_sha256'])

    def answer_pending(self, provider_factory, *, gpu='auto'):
        """Drain this image phase with bounded independent providers and Stores.

        provider_factory(request) must return an isolated, explicitly configured
        provider for that request. Network/image calls run outside state locks.
        Failures remain pending for recovery; siblings continue and return receipts.
        Other workflow phases remain under the ordinary foreground driver.
        """
        from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
        from .graph_flow import policy
        from .engine import engine_hash
        if self.store.state()['engine_sha256']!=engine_hash():
            raise ValueError('Harness code changed since run creation; use the saved runtime_snapshot or create a new run')
        limit=policy(self.store).part_image_max_concurrency
        receipts={};errors={};started=set()
        def consume(rid):
            channel=TaskChannel(Store(self.store.root))
            request=channel.next_request(request_id=rid,include_images=False)
            return channel.answer_next(provider_factory(request),request_id=rid)
        with ThreadPoolExecutor(max_workers=limit) as pool:
            running={}
            while True:
                # run() serializes short scheduler/commit boundaries; it never
                # waits for these provider calls. Stop before entering modeling.
                with lock(self.store.path('.submission.lock')), self.store.operation():
                    from .multiview_flow import schedule_parts
                    if not any(r['kind']!='part_views_session' for r in self._pending(self.store)):
                        from .part_availability import PartSkipped
                        try:schedule_parts(self.store)
                        except PartSkipped:continue
                available=[r for r in self._pending(self.store) if r['kind']=='part_views_session' and r['id'] not in started]
                for r in available[:limit-len(running)]:
                    started.add(r['id']);running[pool.submit(consume,r['id'])]=r['id']
                if not running:break
                done,_=wait(running,return_when=FIRST_COMPLETED)
                for future in done:
                    rid=running.pop(future)
                    try:receipts[rid]=future.result()
                    except Exception as exc:errors[rid]=str(exc)
        return dict(receipts=receipts,errors=errors,pending=self.pending())


# Public data projections are shared by all transports and extensions.
from .agent_context import agent_request, agent_status, public_receipt


class AssemblySession:
    """Foreground, single-process execution sharing one Store and mesh runtime.

    step() returns the next public request. The caller supplies an answer through
    submit_artifact(), then calls step() again. No daemon, thread or subprocess is
    needed for assembly/rendering; disk transactions remain the recovery record.
    """
    def __init__(self, root, gpu='auto'):
        self.store = root if isinstance(root, Store) else Store(root)
        self.channel = TaskChannel(self.store)
        self.gpu = gpu

    @measured('session_step')
    def step(self, request_id=None):
        with self.store.operation():
            result=self._step()
            return self.channel.next_request(request_id=request_id) if request_id is not None else result

    def _step(self):
        from .engine import run
        request = self.channel.next_request()
        if (request is not None and request['kind']!='part_views_session'
):
            return request
        if not self.store.state()['status'].startswith(('complete', 'stopped', 'failed')):
            run(self.store, gpu=self.gpu)
        return self.channel.next_request()

    def pending_requests(self, *, include_images=True):
        # Avoid encoding the first task twice on every batch request.
        from .engine import run, pending
        with self.store.operation():
            ready=pending(self.store)
            if (not ready or ready[0]['kind']=='part_views_session') and not self.store.state()['status'].startswith(('complete','stopped','failed')):
                run(self.store,gpu=self.gpu)
            return self.channel.pending(include_images=include_images)

    def submit_artifact(self, request_id, response, request_sha256=None):
        return self.channel.submit_artifact(request_id,response,request_sha256)

    def submit_and_advance(self, request_id, response, request_sha256=None):
        """Commit structured annotations, then return the next task and its images.

        A post-commit advance failure must not look like a rejected submission:
        retain the receipt so callers recover with step(), not a duplicate submit.
        """
        with self.store.operation():
            receipt=self.submit_artifact(request_id,response,request_sha256)
            try:
                return dict(receipt=receipt,request=self.step())
            except Exception as exc:
                from .agent_context import redact_text
                return dict(receipt=receipt,request=None,advance_error=redact_text(str(exc)),
                            recovery='Submission committed; call next_request to resume advancement.')

    @measured('apply_arap_and_advance', request_arg='request_id')
    def apply_arap_and_advance(self, request_id, request_sha256, response, **kwargs):
        """Solve, register an unreviewed candidate, return its scene-review task.

        The journal makes a lost tool reply replayable across process restarts,
        including a commit followed by an advancement/render failure.
        """
        from .storage import digest,write,sha
        from .single_arap import apply_arap,compact_receipt,live_tool
        from .visual_deformation import DeformResponse
        operation=dict(request_id=request_id,request_sha256=request_sha256,response=response,options=kwargs)
        identity=digest(operation)
        with self.store.operation():
            record=self.store.state()['requests'].get(request_id)
            if record is None or record['kind']!='assembly_deform_step':raise ValueError('Expected a deformation request')
            if request_sha256!=record['request_sha256'] or sha(self.store.request_path(request_id)/'request.json')!=request_sha256:
                raise ValueError('Request checksum mismatch')
            key='arap_advance:'+request_id
            task=self.store.state()['tasks'].get(key)
            if task is not None:
                if task['fingerprint']!=identity:raise ValueError('Combined ARAP operation already has different arguments')
                verified=self.store.cached_task(key,identity,task=task)
                if verified is None:raise ValueError('Combined ARAP operation journal changed')
                saved=verified['result']
                if saved['identity']!=identity:raise ValueError('Combined ARAP operation already has different arguments')
                return dict(arap=saved['arap'],**self.submit_and_advance(request_id,saved['response'],request_sha256))
            if record['status']!='pending':raise ValueError('Request already submitted; resume with next_request')
            c=record['context']
            if set(response)-set(DeformResponse.model_fields) or any(k in response for k in ('action','arap_candidate_id')):
                raise ValueError('Combined ARAP response supplies review fields only; action and candidate ID are host-owned')
            checked=DeformResponse.model_validate(dict(response,action='adjust',arap_candidate_id='arap_'+'0'*24))
            if checked.candidate_fingerprint!=c['candidate_fingerprint']:raise ValueError('Stale deformation fingerprint')
            deformation_state=self.store.state()['visual_deformations'][c['owner']]
            candidate=deformation_state.get('candidate')
            if bool(candidate)!=(checked.previous_candidate!='none'):raise ValueError('Explicit retain/reject required for candidate')
            from .visual_deformation import validate_candidate_progress
            validate_candidate_progress(deformation_state,checked)
            if c.get('whole_scene_review') and checked.scene_status!='visible_penetration':
                raise ValueError('ARAP adjustment requires visible penetration in the complete scene')
            if kwargs.get('part_id')!=c['part_id']:raise ValueError('ARAP requires the current part')
            if c.get('local_view_contract') and checked.focus_boxes:raise ValueError('Local requests do not accept focus_boxes')
            from .connection_policy import validate_visible_evidence
            validate_visible_evidence(checked.visible_penetration_evidence,c['cameras'],store=self.store,request_id=request_id)
            # Authenticate the live scene and evidence before reserving any solve.
            live_tool(self.store,request_id)
            if kwargs.get('vertex_controls') is not None:
                kwargs['visible_penetration_evidence'] = response.get('visible_penetration_evidence', {})
            result=apply_arap(self.store,request_id,**kwargs)
            answer=dict(response,action='adjust',arap_candidate_id=result['candidate_id'])
            receipt=compact_receipt(result)
            for field in ('views','cameras','controls'):
                receipt.pop(field,None)  # Supplied by the next scene-review request.
            from .engine import run_task
            def checkpoint(out):
                journal=out/'operation.json';saved=dict(identity=identity,response=answer,arap=receipt)
                write(journal,saved)
                return [journal],saved
            run_task(self.store,key,identity,checkpoint)
            return dict(arap=receipt,**self.submit_and_advance(request_id,answer,request_sha256))


def interactive_session(root, gpu='auto', input_stream=None, output_stream=None):
    """JSON-lines foreground transport; API callers may use AssemblySession directly."""
    import json
    import sys
    session = AssemblySession(root,gpu)
    input_stream = input_stream or sys.stdin
    output_stream = output_stream or sys.stdout
    while True:
        request = session.step()
        from .release import publish_finished
        published=publish_finished(session.store)
        if published:
            print(json.dumps(dict(status=published,request=None),ensure_ascii=False),file=output_stream,flush=True)
            return published['status']
        print(json.dumps(dict(status=agent_status(session.store),request=request),ensure_ascii=False),
              file=output_stream,flush=True)
        if request is None:
            return session.store.state()['status']
        # Supplementary inspections stay inside the pending task: do not advance
        # the workflow or redeliver all task images after each camera change.
        while True:
            line = input_stream.readline()
            if not line:
                return 'waiting_for_agent'
            try:
                command = json.loads(line)
                if command.get('op') not in ('arap_candidate_details', 'apply_arap_and_advance', 'inspect_deformation', 'apply_arap', 'inspect_contact_regions', 'check_contact_regions', 'part_view_attempt', 'pending_requests', 'read_images', 'record_model_call'):
                    break
                result = (dict(requests=session.pending_requests()) if command['op']=='pending_requests' else
                          getattr(session if command['op']=='apply_arap_and_advance' else session.channel, command['op'])(**command['arguments']))
                print(json.dumps(dict(tool=command['op'],result=result),ensure_ascii=False),
                      file=output_stream,flush=True)
                if command['op']=='apply_arap_and_advance':
                    command=None
                    break
                if command['op']=='check_contact_regions' and result.get('task_finished'):
                    command=None
                    break
            except Exception as exc:
                from .agent_context import redact_text
                print(json.dumps(dict(error=redact_text(str(exc))),ensure_ascii=False),
                      file=output_stream,flush=True)
        if command is None:continue
        try:
            answer = command
            receipt = session.submit_artifact(answer['request_id'],answer['response'],answer['request_sha256'])
            print(json.dumps(dict(receipt=receipt),ensure_ascii=False),file=output_stream,flush=True)
        except Exception as exc:
            from .agent_context import redact_text
            print(json.dumps(dict(error=redact_text(str(exc))),ensure_ascii=False),file=output_stream,flush=True)
