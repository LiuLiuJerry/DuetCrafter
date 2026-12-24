"""Foreground session client: materialize native attachments without stdout base64.

This is a transport adapter for the current tool host, not an API provider or a
background service. Responses arrive as structured JSON on stdin and are passed
to the ordinary submit_and_advance transaction. Attached PNG bytes are unchanged.
"""
import argparse
import base64
import json
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);parser.add_argument('--gpu',default='auto')
    parser.add_argument('--native-packets',action=argparse.BooleanOptionalAction,default=True,help='Deliver native image content instead of materializing attachment paths')
    parser.add_argument('--host-json',action='store_true',help='Resident automatic-wait adapter for exec tool hosts; use scripts/session_tool_host.js')
    args=parser.parse_args()
    from duetcrafter.harness.generation import AssemblySession,agent_status
    from duetcrafter.harness.release import open_run, publish_finished
    session=AssemblySession(open_run(args.run),args.gpu)
    if args.host_json:
        from duetcrafter.harness.engine import engine_hash
        if session.store.state()['engine_sha256'] != engine_hash():
            raise ValueError('Resume with the same code version as the temporary run')
        if sys.stdin.isatty():
            import termios
            attrs=termios.tcgetattr(sys.stdin);attrs[3]&=~(termios.ICANON|termios.ECHO)
            termios.tcsetattr(sys.stdin,termios.TCSANOW,attrs)
        from duetcrafter.interfaces.tool_host import serve
        return serve(session)
    if args.native_packets:
        from duetcrafter.interfaces.packet_transport import serve_packets
        return serve_packets(session)
    def materialize(value):
        if isinstance(value,dict) and 'requests' in value:
            for request in value['requests']:materialize(request)
        request=value.get('request') if isinstance(value,dict) and 'receipt' in value else value
        if request and 'images' in request:
            from duetcrafter.harness.layout import task_stage
            stage=task_stage(request['kind']) if request.get('kind') else 'decompose'
            identity=request.get('source_view') or request.get('id') or request.get('check_id') or request.get('request_id','tool')
            root=session.store.path(stage+'/data/client_attachments')/identity;root.mkdir(parents=True,exist_ok=True);attachments=[]
            for i,row in enumerate(request.pop('images')):
                path=root/f'{i:02d}.png';path.write_bytes(base64.b64decode(row['data']))
                attachments.append(dict(path=str(path),roles=row['context_refs'],size=row['original_size']))
            request['attachments']=attachments
    def deliver(value):
        published=publish_finished(session.store)
        if published:
            print(json.dumps(dict(status=published,result=None),ensure_ascii=False),flush=True)
            return True
        materialize(value)
        print(json.dumps(dict(status=agent_status(session.store),result=value),ensure_ascii=False),flush=True)
        return False
    if deliver(session.step()):return
    for line in sys.stdin:
        try:
            command=json.loads(line)
            if command.get('op')=='close':return
            if command.get('op')=='next_request':value=session.step(**command.get('arguments',{}))
            elif command.get('op')=='arap_candidate_details':
                value=session.channel.arap_candidate_details(**command['arguments'])
            elif command.get('op')=='apply_arap_and_advance':value=session.apply_arap_and_advance(**command['arguments'])
            elif command.get('op')=='apply_arap':value=session.channel.apply_arap(**command['arguments'])
            elif command.get('op')=='inspect_deformation':value=session.channel.inspect_deformation(**command['arguments'])
            elif command.get('op')=='inspect_contact_regions':value=session.channel.inspect_contact_regions(**command['arguments'])
            elif command.get('op')=='check_contact_regions':value=session.channel.check_contact_regions(**command['arguments'])
            elif command.get('op')=='part_view_attempt':value=session.channel.part_view_attempt(**command['arguments'])
            elif command.get('op')=='record_model_call':value=session.channel.record_model_call(**command['arguments'])
            elif command.get('op')=='pending_requests':value=dict(requests=session.pending_requests())
            elif command.get('op') in ('part_image_completed','part_image_selected'):
                from duetcrafter.harness.part_image_completion import complete_image,select_image
                handler=complete_image if command['op']=='part_image_completed' else select_image
                value=handler(session,**command['arguments'])
            elif command.get('op')=='read_image':value=session.channel.read_images(**command['arguments'])
            else:value=session.submit_and_advance(command['request_id'],command['response'],command['request_sha256'])
            if deliver(value):return
        except Exception as exc:
            from duetcrafter.harness.agent_context import redact_text
            print(json.dumps(dict(error=redact_text(str(exc))),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
