# Session-bridge design reference: Procedura (MIT).
# https://github.com/SpatiaOS/Procedura/blob/main/mcp/bridge.py
# Upstream copyright: Copyright (c) 2026 The Procedura Authors.
# This reference credits the bridge design; DuetCrafter's task contracts and
# adapters retain their own license. See LICENSE and THIRD_PARTY_LICENSES.md.
#
"""Small stdio MCP transport, with explicit run path and no nested model calls."""
import json
from pathlib import Path
import sys
from ..harness.storage import Store
from ..harness.generation import TaskChannel, AssemblySession, agent_status
from ..harness.agent_context import redact_text
from ..harness.single_arap import tool_schema,advance_schema
from ..harness.contact_inspection import ContactInspection
from ..harness.contact_feedback import ContactCheck
from ..harness.run_statistics import ModelCall

TOOLS=[
    dict(name='inspect_contact_regions',description='Render an isolated endpoint with nvdiffrast for classic assembly_contact_regions. Omitted yaw/pitch use the placed-neighbor center-line direction transformed to source coordinates; neighbor_part_id selects among multiple neighbors. Explicit source-space angles override it. Returns a bound source_view and exact camera; no geometry or assembly-camera change.',inputSchema=ContactInspection.model_json_schema()),
    dict(name='check_contact_regions',description='Preflight paired contact annotations inside the current task. Directly attaches four source-space annotated views per endpoint and returns all endpoint errors, actual triangle normals in source/world coordinates, and suggested source-space camera angles. Does not automatically move cameras or points. Correct drafts while annotation_attempts_remaining permits. The final failure commits visual-placement fallback and retains the part. Passed preflight requires explicit final submission; identical retries/final submission do not spend another attempt.',inputSchema=ContactCheck.model_json_schema()),
    dict(name='apply_arap', description='Explicit alternative candidate experiment; normal live progression uses apply_arap_and_advance. Execute one ARAP solve on the current deformable part. Use only an input listed in arap_tool.control_modes. Classic defaults to control_plan for image annotations. Returns an unreviewed candidate with unchanged-camera renders, actual 3D controls and before/after projections, ownership maps and part names. Stays in the current task. Select it with action=adjust and arap_candidate_id in the normal submission; subsequent visual review remains required.', inputSchema=tool_schema()),
    dict(name='inspect_deformation',description='Render a new camera view of the current assembly candidate, including yaw, pitch, zoom and surface-pixel recentering. Directly attaches textured/clay, exact RGB pixel-to-part ownership, numbered part-label and optional control-point images, with a stable color/label/part-ID/name legend and part_id_to_name mapping. Full-scene context preserves occlusion; selected-parts context explicitly hides other parts. Read-only, no mesh paths, no change to the frozen assembly camera. Only available for assembly deformation, scan and final review/adjustment tasks.',inputSchema={
        'type':'object','properties':{
            'request_id':{'type':'string'},
            'part_ids':{'type':'array','items':{'type':'string'},'minItems':1,'uniqueItems':True},
            'camera':{'type':'object','properties':{
                'base_view':{'enum':['front','back','left','right']},
                'yaw_offset_degrees':{'type':'number','minimum':-360,'maximum':360},
                'pitch_offset_degrees':{'type':'number','minimum':-89,'maximum':89},
                'zoom':{'type':'number','minimum':0.25,'maximum':16},
                'fov_degrees':{'type':'number','minimum':5,'maximum':100}
            },'additionalProperties':False},
            'context':{'enum':['full_scene','selected_parts']},
            'size':{'type':'integer','minimum':128,'maximum':2048},
            'focus':{'type':'object','properties':{
                'inspection_id':{'type':'string','pattern':'^inspect_[0-9a-f]{24}$'},
                'pixel':{'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}
            },'required':['inspection_id','pixel'],'additionalProperties':False},
            'expected_revision':{'type':'integer','minimum':0},
            'show_controls':{'type':'boolean'}
        },'required':['request_id'],'additionalProperties':False}),
    dict(name='submit_and_advance',description='Submit the structured response directly, commit it through engine validation, and synchronously return the next task WITH native image attachments. No response file or follow-up next_request/read_image is needed. Independent part image sessions can also be fetched with pending_requests.',inputSchema={'type':'object','properties':{'request_id':{'type':'string'},'request_sha256':{'type':'string'},'response':{'type':'object'}},'required':['request_id','request_sha256','response'],'additionalProperties':False}),
    dict(name='status',description='Read concise task status without internal requests, results or asset paths.',inputSchema={'type':'object','properties':{},'additionalProperties':False}),
    dict(name='next_request',description='Advance and return a task WITH images. Supply request_id to refresh one specific parallel part session; omit it for the first ready task. pending_requests returns the complete ready batch.',inputSchema={'type':'object','properties':{'request_id':{'type':'string'}},'additionalProperties':False}),
    dict(name='read_image',description='Backup image reader, not the default workflow. Recover missing/unreadable attachments or reread permitted closeups. Supply paths for multiple images, or path for one. Only current-request images and its contact/deformation inspection outputs are permitted.',inputSchema={'type':'object','properties':{'paths':{'type':'array','items':{'type':'string'},'minItems':1,'maxItems':64},'path':{'type':'string'},'request_id':{'type':'string'}},'oneOf':[{'required':['paths']},{'required':['path']}],'additionalProperties':False}),
    dict(name='submit_artifact',description='Submit a schema-conforming response. Python validates and commits it; next_request advances in this process. Does not bypass checks.',inputSchema={'type':'object','properties':{'request_id':{'type':'string'},'request_sha256':{'type':'string'},'response':{'type':'object'}},'required':['request_id','request_sha256','response'],'additionalProperties':False}),
]

# One budget/review control tool plus the image evidence tool; final submission
# continues to use the existing checked transaction channel.
TOOLS.append(dict(name='arap_candidate_details',description='Explicitly read the full saved control/world/projection audit of a candidate from this task or its pending review, without solving again.',inputSchema=dict(type='object',properties=dict(request_id=dict(type='string'),candidate_id=dict(type='string',pattern='^arap_[0-9a-f]{24}$')),required=['request_id','candidate_id'],additionalProperties=False)))
TOOLS.append(dict(name='apply_arap_and_advance',description='Follow arap_tool.control_modes. Use control_plan for image annotations or vertex_controls for direct mesh-space displacements when enabled. Solve ARAP, commit the checked action=adjust submission as an UNREVIEWED candidate, and return the next scene-review task with native images. response contains current visual observations, candidate_fingerprint, scene_status, visible_penetration_evidence and an explicit previous_candidate decision. The next task must retain/reject the candidate; no acceptance is implied. Identical retries recover without another solve.',inputSchema=advance_schema()))
TOOLS.insert(0,dict(name='part_view_attempt',description='Manage the active part_views_session: begin reserves a durable image-generation attempt before calling the image tool; generated accepts one RGBA 2x2 sheet at any actual resolution, crops actual quadrants and resizes them to four stored 518x518 views; generation_failed records an actual service error; review records one explicit four-view summary plus only actual issues, bound to the automatically captured check_id; directly inspect raw views and full references without overlays; status resumes the same budget.',inputSchema=dict(type='object',properties=dict(
    request_id=dict(type='string'),action=dict(enum=['describe','begin','generated','generation_failed','review','status']),
    description=dict(type='object'),generation_feedback=dict(type='string'),
    call_id=dict(type='string'),attempt_id=dict(type='string'),check_id=dict(type='string'),review=dict(type='object'),error=dict(type='string'),sheet=dict(type='string',description='Original RGBA PNG at any actual resolution; front/back top row, left/right bottom row; crop actual quadrants and resize each to 518x518 while preserving the original sheet'),images=dict(type='object',additionalProperties=dict(type='string'))),
    required=['request_id','action'],additionalProperties=False)))
from ..harness.part_image_review import ContentReview
_review_schema=ContentReview.model_json_schema()
_review_defs=_review_schema.pop('$defs',{})
TOOLS[0]['inputSchema']['properties']['review']=_review_schema
TOOLS[0]['inputSchema']['$defs']=_review_defs
from ..harness.part_description import PartDescription
_description_schema=PartDescription.model_json_schema()
TOOLS[0]['inputSchema']['$defs'].update(_description_schema.pop('$defs',{}))
TOOLS[0]['inputSchema']['properties']['description']=_description_schema
TOOLS[0]['description']+=' New sessions require describe first: save detailed_description and all four view_descriptions grounded in the complete reference views and brief. begin returns generation_input: pass its exact prompt, four referenced_image_paths and transparent_background to the built-in image tool. Description submission does not spend image budget.'
TOOLS.append(dict(name='pending_requests',description='Advance and return all ready tasks WITH request-bound images. Independent part image sessions may run concurrently up to graph_policy.part_image_max_concurrency (default 5). Use each request ID for its describe/begin/generated/review/submit calls. With assembly_batch_size > 1, ready sibling poses and contacts have separate IDs. Use only images bound to each request. Submit via submit_artifact then refresh this batch.',inputSchema=dict(type='object',properties={},additionalProperties=False)))
TOOLS.append(dict(name='record_model_call',description='Host accounting: persist one actual agent/image call receipt, including failed attempts, actual tokens, model/version and reasoning effort. Use a globally unique call_id and the task request_id. Exact duplicate receipts are idempotent; unavailable counters/settings stay null. This does not submit or accept a task.',inputSchema=ModelCall.model_json_schema()))




def image_content(value):
    """Convert portable attachments to native MCP images, never base64 prose."""
    if not isinstance(value, dict):
        return {'content':[dict(type='text',text=json.dumps(value,ensure_ascii=False))]}
    if isinstance(value.get('request'),dict):
        # submit_and_advance wraps a request; do not leak its base64 as JSON text.
        request=dict(value['request']);images=request.pop('images',[])
        value={**value,'request':request,'images':list(value.get('images',[]))+images}
    if isinstance(value.get('receipt'),dict) and value['receipt'].get('images'):
        receipt=dict(value['receipt']);images=receipt.pop('images')
        value={**value,'receipt':receipt,'images':list(value.get('images',[]))+images}
    if isinstance(value.get('requests'),list):
        requests=[];images=[];seen={}
        for r in value['requests']:
            r=dict(r)
            for i in r.pop('images',[]):
                key=(i['mime_type'],i['data'])
                binding=dict(request_id=r['id'],image_id=i['image_id'],context_refs=i['context_refs'])
                if key in seen:
                    row=seen[key];row['request_bindings'].append(binding)
                    row['paths'].extend(p for p in i['paths'] if p not in row['paths'])
                else:
                    row=dict(i,image_id='batch_image_'+str(len(images)+1),paths=list(i['paths']),request_bindings=[binding])
                    seen[key]=row;images.append(row)
            requests.append(r)
        value={**value,'requests':requests,'images':images}
    metadata = {k:v for k,v in value.items() if k != 'images'}
    content = [dict(type='text',text=json.dumps(metadata,ensure_ascii=False))]
    for image in value.get('images', []):
        label = {k:v for k,v in image.items() if k not in ('data','encoding','mime_type')}
        content.append(dict(type='text',text=json.dumps(dict(attached_image=label),ensure_ascii=False)))
        content.append(dict(type='image',mimeType=image['mime_type'],data=image['data']))
    return {'content':content}


def dispatch(store,message):
    method=message.get('method');params=message.get('params',{})
    if method=='initialize':
        requested=params.get('protocolVersion','2024-11-05')
        return dict(protocolVersion=requested if requested in ('2024-11-05','2025-03-26','2025-06-18') else '2024-11-05',
                    capabilities={'tools':{}},serverInfo={'name':'duetcrafter','version':'0.1.0'},
                    instructions='Use the supplied schemas and directly attached task images. Do not call read_image by default; it is only for missing/unreadable attachments or permitted supplementary evidence. This process owns execution and acceptance; no separate worker is required. Image generation requires your session image tools; never report placeholder assets as generated.')
    if method=='ping':return {}
    if method=='tools/list':return {'tools':TOOLS}
    if method=='tools/call':
        name=params['name'];args=params.get('arguments',{})
        try:
            if getattr(store,'_published',None):
                return image_content(store._published)
            if name=='status':value=agent_status(store)
            elif name=='inspect_contact_regions':value=TaskChannel(store).inspect_contact_regions(**args)
            elif name=='check_contact_regions':value=TaskChannel(store).check_contact_regions(**args)
            elif name=='inspect_deformation':value=TaskChannel(store).inspect_deformation(**args)
            elif name=='arap_candidate_details':value=TaskChannel(store).arap_candidate_details(**args)
            elif name=='apply_arap':value=TaskChannel(store).apply_arap(**args)
            elif name=='part_view_attempt':value=TaskChannel(store).part_view_attempt(**args)
            elif name=='record_model_call':value=TaskChannel(store).record_model_call(**args)
            elif name=='pending_requests':
                if not hasattr(store,'_foreground_session'):store._foreground_session=AssemblySession(store)
                value=dict(requests=store._foreground_session.pending_requests())
            elif name in ('next_request','submit_and_advance','apply_arap_and_advance'):
                if not hasattr(store,'_foreground_session'):store._foreground_session=AssemblySession(store)
                value=(store._foreground_session.step(**args) if name=='next_request' else
                       getattr(store._foreground_session,name)(**args))
            elif name=='submit_artifact':value=TaskChannel(store).submit_artifact(**args)
            elif name=='read_image':
                if ('path' in args)==('paths' in args):raise ValueError('Supply either path or paths')
                paths=[args['path']] if 'path' in args else args['paths']
                value=TaskChannel(store).read_images(paths,args.get('request_id'))
            else:raise ValueError('Unknown tool')
            from ..harness.release import publish_finished
            published = publish_finished(store) if name in ('status','next_request','pending_requests',
                                                              'submit_and_advance','apply_arap_and_advance') else None
            return image_content(published or value)
        except Exception as e:
            return {'isError':True,'content':[{'type':'text','text':redact_text(str(e))}]}
    raise ValueError('Method not found')


def serve(root, *, gpu='auto'):
    from ..harness.release import open_run
    store=root if isinstance(root,Store) else open_run(root)
    store._foreground_session=AssemblySession(store,gpu)
    for line in sys.stdin:
        try:
            message=json.loads(line)
            if 'id' not in message:continue
            result=dispatch(store,message)
            response=dict(jsonrpc='2.0',id=message['id'],result=result)
        except Exception as e:
            response=dict(jsonrpc='2.0',id=message.get('id') if 'message' in locals() else None,
                          error={'code':-32603,'message':redact_text(str(e))})
        print(json.dumps(response,ensure_ascii=False),flush=True)


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('run',type=Path)
    serve(p.parse_args().run)
