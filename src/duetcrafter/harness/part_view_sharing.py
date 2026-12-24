"""Canonical image reuse without inventing member registration or review evidence."""
from ..multiview import VIEWS, PartView
from .storage import sha


def source_record(store, graph, node):
    from .part_view_session import fingerprint
    group=next((g for g in graph.groups if node.id in g.members and node.id!=g.canonical),None)
    if group is None:return None
    source=next(n for n in graph.nodes if n.id==group.canonical)
    if source.shape_class=='regular':
        from .procedural import reference_evidence
        if not source.procedural_reference:return None
        reference_evidence(store,graph,source)
        return dict(contract='shared_procedural_reference_v1',canonical_part=source.id,
            group=group.model_dump(),status='skipped_shared',source_verdict='not_applicable_procedural',
            source_fingerprint=source.procedural_reference['basis'],
            images={v:source.views[v].image for v in VIEWS},
            image_sha256={v:sha(store.root/r.image) for v,r in source.views.items() if r.image},
            sheet=None,image_transform='none',geometry_transform='mirror' if group.kind=='mirror' else 'identity',
            overlap_coverage='excluded_unregistered')
    check=store.state()['part_checks'].get(source.id)
    selected=store.state().get('part_view_selected',{}).get(source.id)
    if not check or not selected or check.get('fingerprint')!=fingerprint(store,source):return None
    if sha(store.root/selected['review'])!=selected['review_sha256']:
        raise ValueError('Shared source visual review changed')
    return dict(contract='canonical_images_mesh_mirror_v1',canonical_part=source.id,
        group=group.model_dump(),status='skipped_shared',source_fingerprint=check['fingerprint'],
        source_verdict='passed' if check['passed'] else 'failed',source_admission=check.get('admission'),source_selection=selected,
        images={v:source.views[v].image for v in VIEWS},
        image_sha256={v:sha(store.root/source.views[v].image) for v in VIEWS},
        sheet=source.image_view_sheet,sheet_sha256=sha(store.root/source.image_view_sheet) if source.image_view_sheet else None,
        image_transform='none',geometry_transform='mirror' if group.kind=='mirror' else 'identity',
        overlap_coverage='excluded_unregistered')


def matches(node, source, record):
    return bool(record and node.shared_image_source==record
        and node.image==source.image and node.image_view_sheet==source.image_view_sheet
        and node.image_four_views==source.image_four_views
        and set(node.views)==set(VIEWS)
        and all(node.views[v].image==record['images'][v] and node.views[v].placement is None
                and node.views[v].registration is None and node.views[v].overlay is None
                and node.views[v].placed_image is None and node.views[v].comparison is None for v in VIEWS))


def share(store, graph, node):
    """Persist source bytes and relation via normal graph installation, idempotently."""
    from .graph_flow import install_graph, current_graph
    from .part_view_session import alignment
    record=source_record(store,graph,node)
    if record is None:raise ValueError('Shared member requires a completed canonical image session')
    source=next(n for n in graph.nodes if n.id==record['canonical_part'])
    if matches(node,source,record):return graph
    alignment(store,source)  # A rejected source is usable, but changed evidence is not.
    node.views={v:PartView(image=source.views[v].image,image_box=node.views[v].image_box,visibility=node.views[v].visibility) for v in VIEWS}
    node.image=source.image;node.image_view_sheet=source.image_view_sheet;node.image_four_views=source.image_four_views
    node.shared_image_source=record
    install_graph(store,graph.model_dump())
    store.event('part_views_shared',part=node.id,canonical=source.id,relation=record['group']['kind'],
                image_review='skipped_shared',source_verdict=record['source_verdict'])
    return current_graph(store)


def evidence(store, graph, node):
    from .part_view_session import alignment
    record=source_record(store,graph,node)
    source=next((n for n in graph.nodes if record and n.id==record['canonical_part']),None)
    if source is None or not matches(node,source,record):raise ValueError('Shared image provenance is stale or missing')
    alignment(store,source)
    return dict(status='skipped_shared',placement_mode='none',views={},part_preview=source.image_four_views,
                shared_image_source=record,overlap_coverage='excluded_unregistered')
