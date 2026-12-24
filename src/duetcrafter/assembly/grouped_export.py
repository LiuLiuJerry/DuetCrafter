"""Export separate root nodes without merging part geometry."""
import json
import struct

def independent_roots(data):
    magic, version, length = struct.unpack_from('<III', data)
    assert magic == 0x46546C67 and version == 2 and length == len(data)
    size, kind = struct.unpack_from('<II', data, 12)
    assert kind == 0x4E4F534A
    doc = json.loads(data[20:20+size])
    nodes = doc['nodes']
    assert nodes[0]['name'] == 'world' and 'mesh' not in nodes[0]
    assert not any(k in nodes[0] for k in ('matrix', 'translation', 'rotation', 'scale'))
    assert nodes[0]['children'] == list(range(1, len(nodes)))
    assert all('mesh' in n and 'children' not in n for n in nodes[1:])
    doc['nodes'] = nodes[1:]
    doc['scenes'] = [{'name': 'Character parts', 'nodes': list(range(len(nodes)-1))}]
    doc['scene'] = 0
    chunk = json.dumps(doc, separators=(',', ':')).encode()
    chunk += b' ' * (-len(chunk) % 4)
    rest = data[20+size:]
    result = struct.pack('<III', magic, version, 20+len(chunk)+len(rest))
    return result + struct.pack('<II', len(chunk), kind) + chunk + rest, [n['name'] for n in doc['nodes']]
