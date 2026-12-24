"""Foreground native-image bridge for tool hosts without a registered run MCP.

The host reassembles bounded packets and emits MCP content blocks as native images.
This is byte transport, not another image-reader task or a model/provider call.
No response files, server, background worker or rendering subprocess is involved.
"""
import json
import sys
from .mcp import image_content


def send_packet(value,input_stream,output_stream,chunk_size=16000):
    payload=json.dumps(image_content(value),ensure_ascii=False)
    for offset in range(0,len(payload),chunk_size):
        print(json.dumps({'packet_chunk':payload[offset:offset+chunk_size]},ensure_ascii=False),
              file=output_stream,flush=True)
        line=input_stream.readline()
        if not line or json.loads(line)!={'transport_ack':True}:
            raise ValueError('Native-image packet transport requires a host acknowledgment')
    print('{"packet_end":true}',file=output_stream,flush=True)


def receive_packet(input_stream,output_stream):
    """Host-side decoder: ACK bytes locally, return native content once complete.

    The adapter forwards the returned content blocks to its tool result. Neither
    ACKs nor waiting for backend completion require a model turn.
    """
    chunks=[]
    for line in input_stream:
        row=json.loads(line)
        if set(row)=={'packet_chunk'}:
            chunks.append(row['packet_chunk'])
            print('{"transport_ack":true}',file=output_stream,flush=True)
        elif row=={'packet_end':True}:
            return json.loads(''.join(chunks))
        else:raise ValueError('Invalid native-image transport packet')
    raise EOFError('Native-image transport ended before packet_end')


def serve_packets(session,input_stream=None,output_stream=None):
    from ..harness.release import publish_finished
    input_stream=input_stream or sys.stdin;output_stream=output_stream or sys.stdout
    value=session.step()
    published=publish_finished(session.store) if hasattr(session,'store') else None
    send_packet(published or value,input_stream,output_stream)
    if published:return
    for line in input_stream:
        try:
            command=json.loads(line)
            if command.get('op')=='close':return
            if command.get('op')=='next_request':value=session.step(**command.get('arguments',{}))
            elif command.get('op')=='pending_requests':
                value=dict(requests=session.pending_requests())
            elif command.get('op') in ('part_image_completed','part_image_selected'):
                from ..harness.part_image_completion import complete_image,select_image
                handler=complete_image if command['op']=='part_image_completed' else select_image
                value=handler(session,**command['arguments'])
            elif command.get('op')=='read_images':
                value=session.channel.read_images(**command['arguments'])
            elif command.get('op')=='part_view_attempt':
                value=session.channel.part_view_attempt(**command['arguments'])
            elif command.get('op')=='record_model_call':
                value=session.channel.record_model_call(**command['arguments'])
            elif command.get('op')=='inspect_contact_regions':
                value=session.channel.inspect_contact_regions(**command['arguments'])
            elif command.get('op')=='check_contact_regions':
                value=session.channel.check_contact_regions(**command['arguments'])
            elif command.get('op')=='inspect_deformation':
                value=session.channel.inspect_deformation(**command['arguments'])
            elif command.get('op')=='arap_candidate_details':
                value=session.channel.arap_candidate_details(**command['arguments'])
            elif command.get('op')=='apply_arap_and_advance':
                value=session.apply_arap_and_advance(**command['arguments'])
            elif command.get('op')=='apply_arap':
                value=session.channel.apply_arap(**command['arguments'])
            else:
                value=session.submit_and_advance(command['request_id'],command['response'],command['request_sha256'])
            published=publish_finished(session.store) if hasattr(session,'store') else None
            send_packet(published or value,input_stream,output_stream)
            if published:return
        except Exception as exc:
            from ..harness.agent_context import redact_text
            send_packet(dict(error=redact_text(str(exc))),input_stream,output_stream)
