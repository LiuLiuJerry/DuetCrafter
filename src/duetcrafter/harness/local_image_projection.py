"""Project the requested local render modes into public assembly evidence."""
from copy import deepcopy


def compact(kind, context):
    if not context.get('local_view_contract'):return context
    out=deepcopy(context)
    if kind=='assembly_fit_adjust':
        for field in ('views','previous_views'):
            if field in out:
                out[field]={v:{'part_colored':row['part_colored']} for v,row in out[field].items()}
    elif kind=='assembly_deform_step':
        # Clean local scene pixels, numbered control coordinates in metadata,
        # isolated child views and independent reference crops remain available.
        out['views']={v:{'clean':row['clean']} for v,row in out.get('views',{}).items()}
        if out.get('deformation_evidence_contract')=='local_part_scene_reference_v1':
            out.pop('scene_overview',None)
    return out
