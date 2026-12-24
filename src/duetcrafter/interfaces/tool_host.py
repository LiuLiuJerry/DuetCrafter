"""Resident foreground tool adapter: backend wait and image delivery stay local.

One command produces exactly one completed packet. The outer host forwards native
content automatically; no model decisions are needed to ACK, poll or open images.
"""
import base64
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from .mcp import image_content
from ..harness.storage import write


def dispatch(session, command):
    op=command.get('op')
    if op=='next_request':return session.step(**command.get('arguments',{}))
    if op=='pending_requests':return dict(requests=session.pending_requests())
    if op=='apply_arap_and_advance':return session.apply_arap_and_advance(**command['arguments'])
    if op in ('part_image_completed','part_image_selected'):
        from ..harness.part_image_completion import complete_image,select_image
        return (complete_image if op=='part_image_completed' else select_image)(session,**command['arguments'])
    if op in ('read_images','part_view_attempt','record_model_call','inspect_contact_regions',
              'check_contact_regions','inspect_deformation','arap_candidate_details','apply_arap'):
        return getattr(session.channel,op)(**command['arguments'])
    if op is not None:raise ValueError('Unknown host operation: '+str(op))
    return session.submit_and_advance(command['request_id'],command['response'],command['request_sha256'])


def serve(session, *, input_stream=None, output_stream=None, packet_root=None):
    input_stream=input_stream or sys.stdin;output_stream=output_stream or sys.stdout
    root=Path(packet_root) if packet_root is not None else session.store.path('state.json').parent/'host_packets'
    root.mkdir(parents=True,exist_ok=True)
    index=max((int(p.stem) for p in root.glob('[0-9]'*6+'.json')),default=0)
    def deliver(command):
        nonlocal index
        started=datetime.now(timezone.utc).isoformat();tick=time.perf_counter()
        try:
            # Library/backend progress must never become partial model packets.
            with redirect_stdout(sys.stderr):value=dispatch(session,command)
            from ..harness.release import publish_finished
            published=publish_finished(session.store)
            if published:
                print(json.dumps(dict(published=published)),file=output_stream,flush=True)
                return True
            packet=image_content(value)
        except Exception as exc:
            from ..harness.agent_context import redact_text
            packet=image_content(dict(error=redact_text(str(exc))))
        index+=1
        folder=root/f'{index:06d}';folder.mkdir(exist_ok=True)
        for i,item in enumerate(packet['content']):
            if item['type']=='image':
                path=folder/f'{i:03d}.png';path.write_bytes(base64.b64decode(item.pop('data'),validate=True))
                item['path']=str(path)
        # Text blocks are chunked so tool-host stdout limits cannot truncate schemas.
        text_files=[];images=[]
        for i,item in enumerate(packet['content']):
            if item['type']=='text':
                for j in range(0,len(item['text']),6000):
                    path=folder/f'{i:03d}_{j:06d}.txt';path.write_text(item['text'][j:j+6000]);text_files.append(str(path))
            elif item['type']=='image':images.append(item['path'])
        manifest=root/f'{index:06d}.json';write(manifest,packet)
        result=dict(packet_file=str(manifest),text_files=text_files,images=images)
        # Preserve text/image interleaving in the automatic outer adapter.
        result['blocks']=[dict(type=x['type'],**({'path':x['path'],'mimeType':x['mimeType']} if x['type']=='image' else
            {'chunks':[str(folder/f'{i:03d}_{j:06d}.txt') for j in range(0,len(x['text']),6000)]})) for i,x in enumerate(packet['content'])]
        with (root/'operations.jsonl').open('a') as log:
            log.write(json.dumps(dict(started_at=started,finished_at=datetime.now(timezone.utc).isoformat(),
                seconds=time.perf_counter()-tick,command=command,packet_file=str(manifest)))+'\n')
        print(json.dumps(result),file=output_stream,flush=True)
        return False
    if deliver(dict(op='next_request')):return
    for line in input_stream:
        command=json.loads(line)
        if command.get('op')=='close':return
        if deliver(command):return
