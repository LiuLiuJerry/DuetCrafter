"""Explicit four-view adjacency revision; no asset or mounting-tree mutation."""
from ..graph import GraphNeighborsResponse, PartGraph
from .storage import sha, write


def request_neighbors(store):
    from .graph_flow import _request, current_graph
    graph=current_graph(store)
    refs={v:str(store.root/p) for v,p in graph.reference_views.items()}
    if set(refs)!={'front','back','left','right'}:
        raise ValueError('Neighbor revision requires four reference views')
    context=dict(reference_views=refs,
        parts=[dict(id=n.id,name=n.name,description=n.description) for n in graph.nodes],
        mounting_edges=[e.model_dump() for e in graph.edges],
        assembly_precedence=[e.model_dump() for e in graph.assembly_precedence],
        neighbor_edges=[e.model_dump() for e in graph.neighbor_edges],
        input_hashes={p:sha(p) for p in refs.values()})
    return _request(store,'graph_neighbors','graph_neighbors',context,GraphNeighborsResponse.model_json_schema())


def submit_neighbors(store, record, response):
    from .graph_flow import current_graph
    result=GraphNeighborsResponse.model_validate(response)
    graph=current_graph(store)
    if any(sha(p)!=h for p,h in record['context']['input_hashes'].items()):
        raise ValueError('Reference image changed during neighbor review')
    raw=graph.model_dump();raw['neighbor_edges']=[e.model_dump() for e in result.neighbor_edges]
    updated=PartGraph.model_validate(raw)
    # Only this new metadata changes. Keep every old graph byte/value otherwise,
    # rather than refreezing hundreds of existing assets during a relation edit.
    from .storage import read
    data=read(store.root/store.state()['graph'])
    data['neighbor_edges']=raw['neighbor_edges']
    with store.transaction() as state:
        version=state['graph_revision']+1;path=store.relative(f'graphs/{version:04d}.json')
        if (store.root/path).exists():raise ValueError('Graph revision already exists')
        write(store.root/path,data);write(store.path('graph.json'),data)
        state.update(graph=path,graph_revision=version,graph_sha256=sha(store.root/path),status='ready')
        for request in state['requests'].values():
            if request['status']=='pending':request['status']='superseded'
    adjacency={n.id:updated.neighbor_ids(n.id) for n in updated.nodes}
    report=dict(graph_revision=version,neighbors_by_part=adjacency,**result.model_dump())
    write(store.path(f'checks/graph_neighbors/{version:04d}.json'),report)
    store.event('graph_neighbors_updated',revision=version,neighbor_edges=len(result.neighbor_edges))
    return dict(graph_revision=version,neighbor_edges=len(result.neighbor_edges))
