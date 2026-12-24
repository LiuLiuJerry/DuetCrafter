"""Task-specific public payloads. Private requests remain the submission authority."""
from copy import deepcopy
from pathlib import Path
import ast
import io
import re
import tokenize
from urllib.parse import unquote
from .storage import read
from ..multiview import VIEWS
from ..pipeline import CONTACT_MAX_ATTEMPTS, FACE_ON_LIMIT_DEGREES

# This catalog is also used to export the human-reviewable request inventory.
FIELDS = {
 'assembly_projection_rework': 'candidate_fingerprint reference_views views part_color_legend failed_parts failed_groups repairable_parts',
 'assembly_initial_pose': 'projection_rework part_id parts references reference_crops basis_fingerprint cameras source_cameras source_geometry canonical_scale_allowed coordinate_contract',
 'assembly_fit_adjust': 'original part_id parts relations neighbor_edges views previous_views reference_views candidate_fingerprint previous_candidate remaining_rounds adjustment_mode contact_fallback canonical_scale_allowed source_geometry current_canonical_scale current_canonical_to_world coordinate_contract scene_revision',
 'assembly_deform_step': 'penetration_review_mode deformation_evidence_contract part_color_legend part_colored_views whole_scene_review scene_views part_views reference_views part_id parts views references previous_views local_views relations issue can_deform previous_candidate remaining_rounds coordinate_contract control_ids candidate_fingerprint scene_revision visible_penetration_required control_plan_contract control_plan_views control_plan_points control_plan_scope',
 'graph_neighbors': 'reference_views parts mounting_edges assembly_precedence neighbor_edges',
 'reference_description': 'original brief source_fingerprint',
 'reference_views': 'original brief view_order source_description description_fingerprint generation_prompt frame_note',
 'reference_mask': 'original brief',
 'organization_plan': 'original references camera_convention brief max_parts',
 'part_view_plan': 'original references frames camera_convention part relations group canonical_part canonical_images pose_requirement placement_mode is_adjustment previous_check source_fingerprint',
 'part_views_session': 'original references part relations group canonical_part canonical_images part_images part_image_size image_generation pose_requirement session all_parts review_rule review_contract latest_check tool_contract context_policy latest_feedback description_required part_description view_directions',
 'procedural_mesh': 'part source_fingerprint reference_views reference_crops remaining_attempts max_attempts timeout_seconds previous_program previous_error coordinate_contract',
 'assembly_camera': 'reference_views initial_estimates coordinate_contract basis_fingerprint',
 'assembly_contact_regions': 'face_on_required hang_visual_adjustments part_id parts references required_edges basis_fingerprint slot_surface_contract connection_workflow connection_motion contact_requirement annotation_retry previous_annotation_feedback default_contact_views',
 'plan': 'original brief',
 'decompose': 'original remaining part target_size',
 'review': 'original remaining_revisions',
 'pointcloud_segmentation': 'original reference_views images views parts labels coordinate_contract',
 'pointcloud_assembly': 'original reference_views images views parts relations groups coordinate_contract',
 'pointcloud_refinement': 'original reference_views images views parts relations feedback allowed_changes coordinate_contract',
 'pointcloud_normalization': 'images views parts bounds coordinate_contract allowed_changes',
 'pointcloud_normalization_activate': 'candidate_id candidate_fingerprint observations changes',
 'pointcloud_review': 'original reference_views images views parts relations criteria',
}
for _kind in ('assembly_fit_adjust','assembly_deform_step'):
    FIELDS[_kind] += ' local_view_contract local_view_frames reference_crops observation_note'
FIELDS['assembly_fit_adjust'] += ' scene_overview whole_reference_views whole_scene_views front_projection projection_rework'
FIELDS['assembly_deform_step'] += ' convergence arap_max_rounds arap_mode'
FIELDS['assembly_fit_adjust'] += ' max_adjustments fit_scale_range slot_scale_range'
FIELDS['assembly_projection_rework'] += ' remaining_reworks'
FIELDS['assembly_contact_regions'] += ' contact_max_attempts face_on_limit_degrees slot_scale_range'
FIELDS['assembly_fit_adjust'] += ' part_color_legend  parent_part_id parent_local_orientation_required parent_local_orientation parent_orientation_instruction cumulative_axis_ratio_limit scale_limit_feedback render_scope'

for _kind in FIELDS:
    FIELDS[_kind] += ' unavailable_policy'
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp'}
MESH_TOKEN = re.compile(r'[^\s\"\'<>;,()\[\]{}]*\.(?:glb|gltf|obj|ply|stl|off|fbx|blend|usd|usdz|dae|3ds|vtk|vtu|mesh|ctm|amf|3mf|wrl|vrml|las|laz|xyz|pts|abc|usdc|npz|npy)(?:[?#][^\s\"\'<>]*)?', re.I)
ABS_TOKEN = re.compile(r'(?<![\w])(?:[A-Za-z]:[\\/]|/|(?:file|https?)://)[^\s\"\'<>;,()\[\]{}]+')
PRIVATE = {'mesh','meshes','textured_mesh','source','sources','mesh_hashes','source_sha256','surface_maps',
 'input_hashes','evidence_sha256','hashes','evidence_tasks','geometry_task','render_cache','task_key','task_fingerprint',
 'directory','candidate_directory','run_directory','audit','resolved','pose_mesh_npz','mesh_npz','outputs',
 'region_faces','faces','vertices','triangles','anchor','tangent','face','barycentric',
 'annotation_four_views','textured_four_views','geo_four_views','image_four_views','four_views','part_four_views',
 'part_preview','overview','comparison','keypoint_comparison','clay_four_views','mesh_sha256'}
NODE_FIELDS = 'id name description requirements group level shape_class shape_reason physical_type deformable deformation_reason size bbox image_box image_box_source views'.split()
FEEDBACK_FIELDS = 'action decision passed front_matches_reference matches_reference single_object indivisible box_overlap box_observations orientation_matches placement_matches observations view_observations view_checks edge_checks fit_checks connections no_visible_penetration view_consistency'.split()


def pick(data, fields):
    return {k: deepcopy(data[k]) for k in fields if k in data and data[k] is not None}


def image_path(value):
    return isinstance(value,str) and Path(value.split('?')[0]).suffix.lower() in IMAGE_SUFFIXES


def redact_text(value):
    value=MESH_TOKEN.sub('[internal asset]',unquote(value))
    return ABS_TOKEN.sub(lambda m: m.group() if image_path(m.group()) else '[internal path]',value)


def redact_python(value):
    """Redact literal text without mistaking Python division for file paths."""
    lines=value.splitlines(keepends=True)
    offsets=[0]
    for line in lines:offsets.append(offsets[-1]+len(line))
    edits=[]
    try:
        for token in tokenize.generate_tokens(io.StringIO(value).readline):
            replacement=token.string
            if token.type==tokenize.COMMENT:
                replacement=redact_text(token.string)
            elif token.type==tokenize.STRING:
                tree=ast.parse(token.string,mode='eval')
                changed=False
                for literal in ast.walk(tree):
                    if isinstance(literal,ast.Constant) and isinstance(literal.value,str):
                        cleaned=redact_text(literal.value)
                        if cleaned!=literal.value:
                            literal.value=cleaned;changed=True
                if changed:replacement=ast.unparse(tree.body)
            if replacement!=token.string:
                start=offsets[token.start[0]-1]+token.start[1]
                end=offsets[token.end[0]-1]+token.end[1]
                edits.append((start,end,replacement))
    except (tokenize.TokenError,IndentationError,SyntaxError):
        # Broken historical programs must still not expose internal assets.
        return redact_text(value)
    for start,end,replacement in reversed(edits):
        value=value[:start]+replacement+value[end:]
    return value


def clean(value):
    """Last barrier, including unknown extensions, schemas and error messages."""
    if isinstance(value,str):return redact_text(value)
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,dict):
        return {k:(redact_python(v) if k=='python_code' and isinstance(v,str) else clean(v))
                for k,v in value.items() if k not in PRIVATE
                and not k.endswith('_sha256') and not k.startswith('/') and not MESH_TOKEN.search(k)}
    return value


def path(store, value):
    p=Path(value)
    return p if p.is_absolute() or store is None else store.root/p


def image_paths(value, store):
    if isinstance(value,str) and image_path(value):return str(path(store,value))
    if isinstance(value,list):return [image_paths(v,store) for v in value]
    if isinstance(value,dict):return {k:image_paths(v,store) for k,v in value.items()}
    return value


def node(value, *, identity=False, registration=False, include_bounds=True):
    keys=('id','name','description','requirements') if identity else NODE_FIELDS
    result=pick(value,keys)
    if not include_bounds:
        result.pop('bbox',None);result.pop('size',None)
    if 'views' in result:
        result['views']={v:pick(r,(('image_box','visibility','registration') if registration else ('image_box','visibility'))) for v,r in result['views'].items() if v in VIEWS}
    return result


def feedback(value):
    if isinstance(value,list):return [feedback(v) for v in value]
    if not isinstance(value,dict):return value
    result=pick(value,FEEDBACK_FIELDS)
    return clean(result)


def load_document(store, value):
    if isinstance(value,dict):return value
    if value and path(store,value).is_file():return read(path(store,value))
    return {}


def graph_data(store, c):
    graph=load_document(store,c.get('graph'))
    if not graph and store is not None:
        graph=load_document(store,store.state().get('graph'))
    return graph


def render_views(store, directory):
    if isinstance(directory,dict):directory=directory.get('directory')
    if not directory:return {}
    folder=path(store,directory);result={}
    for view in VIEWS:
        row={}
        for label,mode in [('geo','clay'),('textured','textured')]:
            for filename in (f'assembly_{mode}_{view}.png',f'{mode}_{view}.png'):
                p=folder/filename
                if p.is_file():row[label]=str(p);break
        if row:result[view]=row
    return result


def model_views(store, record):
    return image_paths({v:pick(r,('geo','textured')) for v,r in record.get('views',{}).items() if v in VIEWS},store)


def alignment(value, store, registration=False):
    result=pick(value,('image_box','original_size','placed_box','orientation','overlay_legend','placement_mode'))
    if 'paths' in value:result['paths']=pick(value['paths'],('overlay','placed'))
    if 'views' in value:
        result['views']={v:pick(r,('expected_box','overlay','visible_overlay','visibility','contours'))
                         for v,r in value['views'].items() if v in VIEWS}
        if registration:
            for v,r in value['views'].items():
                if v not in result['views'] or not r.get('overlay'):continue
                folder=path(store,r['overlay']).parent
                for name in ('source_points','target_points','residuals'):
                    p=folder/f'{v}_{name}.png'
                    if p.is_file():result['views'][v][name]=str(p)
    return image_paths(result,store)


def connections(values):
    result=[]
    for c in values:
        row=pick(c,('id','parent','child','kind','overlap_policy','observations'))
        if c.get('slot'):row['slot']=pick(c['slot'],('contact','receiver','depth_ratio','surface_mode','surface_reviews','observations'))
        row['contacts']=[pick(x,('name','gap_min','gap_max','coverage_min','max_angle_degrees','axis_relation')) for x in c.get('contacts',[])]
        row['exposure']=[pick(x,('name','side','views','fraction')) for x in c.get('exposure',[])]
        if c.get('kind')=='hang':
            row.update(geometric_gate='anchor_distance_and_orientation',coverage_role='diagnostic_only')
        if c.get('kind')=='slot' and (c.get('slot') or {}).get('surface_mode')=='complete_surface':
            row['geometric_gate']='contact_exists_only'
            row['contacts']=[pick(x,('name',)) for x in c.get('contacts',[])]
            row['exposure']=[]
        result.append(row)
    return result


def local_context(kind,c):
    result=pick(c,FIELDS[kind].split())
    result['local_mesh_views']={pid:pick(e,('annotation_render','annotation_views','source_appearance')) for pid,e in c['local_mesh_views'].items()}
    if kind in ('assembly_initial_pose') and c.get('reference_crops'):
        result['references']={v:r['image'] for v,r in c['reference_crops'].items()}
        result['reference_crops']={v:pick(r,('crop_box','original_size','display_size','crop_to_reference','box_source')) for v,r in c['reference_crops'].items()}
    scope=c['observation_scope']
    # One copy of each image mapping; the internal image allowlist stays private.
    result['observation_scope']=pick(scope,('allowed_part_ids','forbidden_evidence','history_policy','enforcement'))
    supplied=list(result['references'].values())
    supplied += [p for e in result['local_mesh_views'].values() for p in e['annotation_views'].values()]
    if set(supplied)!=set(scope['allowed_images']):raise ValueError('Agent image context differs from the observation allowlist')
    if kind=='assembly_contact_regions':
        result.setdefault('contact_max_attempts', CONTACT_MAX_ATTEMPTS)
        result.setdefault('face_on_limit_degrees', FACE_ON_LIMIT_DEGREES)
        result['additional_views_tool']=dict(name='inspect_contact_regions',
            parameters='request_id, part_id, neighbor_part_id, yaw_degrees, pitch_degrees, zoom, size',
            instructions=('Both endpoints already have default contact_* images looking from the placed neighbor, transformed into source coordinates. '
                'Use these attached views first; omit yaw/pitch to reuse the default direction. Only request another camera if necessary. '
                'For every contact of both endpoints use an inspected view facing the actual contact surface. '
                'Use only returned contact_* views for region polygons; provide face_on_view and face_on_observations on each endpoint. '
                'The anchor normal must face the camera within face_on_limit_degrees. Cover all supported mounts separately. ' if c.get('face_on_required') else '')+
                'If a contact surface is hidden in the fixed views, render additional clay views first. '
                'Use the returned source_view ID and original pixels for annotation. Only these endpoints are allowed; '
                'other parts are hidden and supplementary views have no matching reference view.')
        result['annotation_check_tool']=dict(name='check_contact_regions',parameters='request_id, response',
            max_attempts=result['contact_max_attempts'],instructions='Check your paired draft before final submission. Returns actual source/world triangle normals, '
            'all endpoint errors, suggested source-space camera angles and four directly attached annotated views per endpoint. '
            'Suggestions do not change cameras or anchors and do not prove semantic correctness or visibility. '
            'Correct failures while attempts remain. The last failed draft automatically commits visual-placement fallback, '
            'retaining this component; call next_request afterwards. Identical retries and final submission reuse the checked draft without extra attempts. '
            'After a passed check inspect the attached overlays, then submit that same response. Explicit unresolved/unavailable may end annotation early.')
    if result.get('previous_feedback'):result['previous_feedback']=feedback(result['previous_feedback'])
    for key in ('previous_landmarks','previous_feedback'):
        if not result.get(key):result.pop(key,None)
    return result


def public_context(kind,c,store=None):
    if kind in ('assembly_initial_pose','assembly_contact_regions') and 'observation_scope' in c:
        out=local_context(kind,c)
    else:out=pick(c,FIELDS.get(kind,'').split())
    from .local_image_projection import compact
    out=compact(kind,out)
    if 'instructions' in c:out['instructions']=c['instructions']
    colored_only=kind=='assembly_deform_step' and c.get('penetration_review_mode')=='part_colored_only_v1'
    if colored_only and c.get('deformation_evidence_contract')!='local_part_scene_reference_v1':
        for key in ('original','references','reference_views','whole_reference_views','reference_crops'):
            out.pop(key,None)
        for frame in out.get('local_view_frames',{}).values():
            frame.pop('reference_crop',None)
            frame.pop('reference_independently_cropped',None)
    if 'execution_policy' in c:out['execution_policy']=pick(c['execution_policy'],('quality_failure','merge_checks'))
    for key in ('part','failed_part','failed_member','canonical_part'):
        if key in out:out[key]=node(out[key],
            include_bounds=kind not in ('part_view_plan','part_views_session','procedural_mesh'))
    if isinstance(out.get('parts'),list):
        out['parts']=[node(n) if isinstance(n,dict) else n for n in out['parts'] if isinstance(n,(dict,str))]
    elif isinstance(out.get('parts'),dict):
        local=kind in ('assembly_initial_pose','assembly_contact_regions')
        out['parts']={pid:node(n,identity=local) for pid,n in out['parts'].items() if isinstance(n,dict)}
    for key in ('previous_check','previous_feedback','check','previous_reviews'):
        if key in out:out[key]=feedback(out[key])
    if 'alignment' in out:out['alignment']=alignment(out['alignment'],store)
    if kind in ('assembly_fit_adjust','assembly_deform_step'):
        out['deformation_inspection']={
            'tool':'inspect_deformation',
            'purpose':'Render additional yaw/pitch/zoom camera views of the current candidate by part ID. '
                      'Attached exact ownership and numbered label images identify pixels using the returned part-ID/name legend. '
                      'Use full_scene to preserve occlusion; selected_parts explicitly hides other parts. '
                      'These views supplement the frozen reference cameras and supplement the four views used for this adjustment.',
            'focus':'Optionally recenter on a surface pixel from an earlier inspection_id.'}
        if kind=='assembly_fit_adjust' and c.get('render_scope'):
            out['deformation_inspection']['purpose']='Render supplementary views within render_scope.shown_parts only. '
            out['deformation_inspection']['purpose']+='full_scene shows the whole related-part scope; selected_parts hides additional parts within it. Unrelated assembled parts remain hidden.'
    if kind == 'assembly_deform_step' and c.get('can_deform'):
        mode = c.get('arap_mode','all')
        choices = {'image_annotation':['control_plan'], '3d_annotation':['vertex_controls'],
                   'all':['control_plan','vertex_controls']}[mode]
        out['arap_tool'] = dict(tool='apply_arap_and_advance',
            control_modes=choices,
            purpose='Correct visible penetration within the per-part ARAP budget.',
            submission='Use apply_arap_and_advance with ' + ' or '.join(choices) + ' and the response review fields. '
                'Each combined call advances to the next review task; use that task for any further adjustment. '
                'Review the resulting candidate in the next deformation task before retaining it.',
            details_tool='arap_candidate_details',
            visible_penetration_evidence_required=bool(c.get('visible_penetration_required')),
            control_plan_contract=c.get('control_plan_contract'),
            region_planning='For image annotations supply control_plan to apply_arap_and_advance. Omit both views and scene_views for the current original-size control_plan_views; no extra inspection is required. '
                'For supplementary cameras supply both isolated views and bound complete scene_views. '
                'Use the request candidate_fingerprint; scene polygons justify regions, target-part polygons select actual cloth surfaces. '
                'Each target supplies offset_pixel, not target_pixel: add [dx,dy] to the control point projected from the CURRENT mesh into that original-size camera. Never use the old source pick or displayed crop as the offset origin.',
            evidence_coordinates='Current full-scene render pixels; map displayed crops using local_views crop_box/scale. '
                'Alternatively use a current full_scene inspection_id with its original pixels.')
        if mode == '3d_annotation':
            out['arap_tool'].pop('region_planning')
            out['arap_tool'].pop('control_plan_contract')
    if colored_only:
        out['deformation_inspection']['purpose']='Render supplementary part-colored views only, with the same planned part colors. Use full_scene for penetration evidence; selected_parts hides occluders and is only for actual-surface ARAP annotation. '
        if c.get('deformation_evidence_contract')=='local_part_scene_reference_v1':
            out['deformation_inspection']['purpose']+='Use supplied reference crops to judge intended coverage, openings and layering; do not re-fit global pose.'
        else:
            out['deformation_inspection']['purpose']+='Do not compare pose or reference appearance in this stage.'
    if kind=='review':
        out['views']=render_views(store,c.get('previews'))
        scene=load_document(store,c.get('scene'))
        out['scene']=pick(scene,('name','image_size','decomposition_order','relations'))
        out['scene']['parts']=[pick(n,('id','name','bbox','requirements','rotation','depth','transform','visible_regions')) for n in scene.get('parts',[])]
        out['previous_views']=[render_views(store,d) for d in c.get('previous_previews',[])]
    if kind not in FIELDS:
        out=pick(c,('instructions','observations'))
        out['unsupported_context']=True
    for key in ('previous_check','previous_feedback','previous_reviews'):
        if not out.get(key):out.pop(key,None)
    projected=clean(out)
    if kind=='assembly_deform_step' and c.get('can_deform') and c.get('vertex_geometry'):
        projected['vertex_geometry'] = c['vertex_geometry']
    if kind in ('assembly_initial_pose','assembly_contact_regions') and 'observation_scope' in c:
        # In these two validated maps the keys are part IDs, not fields of a mesh.
        # A legitimate part named "face" must retain its allowlisted annotations.
        allowed=set(c['observation_scope']['allowed_part_ids'])
        for field in ('parts','local_mesh_views'):
            rows=out.get(field)
            if isinstance(rows,dict):
                for pid in allowed.intersection(PRIVATE, rows):
                    projected[field][pid]=clean(rows[pid])
    return image_paths(projected,store)


def agent_request(record,store=None):
    kind=record['kind'];out=pick(record,('id','kind','status','request_sha256','response_schema'))
    for key in ('id','kind','status','request_sha256'):
        if isinstance(out.get(key),str):out[key]=redact_text(out[key])
    # Schemas describe output file fields; strip literal private paths, not schema keys.
    def schema_clean(v):
        # Local JSON Schema pointers are schema structure, not filesystem paths.
        if isinstance(v,str):return v if v.startswith('#/') else redact_text(v)
        if isinstance(v,list):return [schema_clean(x) for x in v]
        if isinstance(v,dict):return {k:schema_clean(x) for k,x in v.items()}
        return v
    if 'response_schema' in out:out['response_schema']=schema_clean(out['response_schema'])
    if 'context' in record:
        out['context']=deduplicate_images(public_context(kind,record['context'],store))
        if '@image:' in str(out['context']):
            out['context']['instructions']=out['context'].get('instructions','')+'\nImage aliases @image:/field/path refer to the same image at another context field; they are not additional images.'
    return out


def agent_status(store):
    s=store.state()
    parts={p:('complete' if s['tasks'].get('assembly_part:'+p, {}).get('status')=='complete' else 'unassembled')
           for p in s.get('assembly_session', {}).get('sources', {})}
    return clean(dict(status=s.get('status'),workflow=s.get('workflow'),assembly_parts=parts,
        tasks={k:pick(v,('status','attempt')) for k,v in s.get('tasks',{}).items()},
        requests=[pick(r,('id','kind','status')) for r in s.get('requests',{}).values() if r.get('status')=='pending'],
        skipped_parts=[pick(r,('part_id','stage','reason','source_part','status')) for r in s.get('skipped_parts',{}).values()],
        has_error=bool(s.get('error'))))


def public_receipt(value):
    if not isinstance(value,dict):return clean(value)
    out=pick(value,('status','request_id','id','action','passed','observations','contact_feedback'))
    if isinstance(value.get('result'),dict):out['result']=public_receipt(value['result'])
    return clean(out)


def deduplicate_images(context):
    """Keep one image payload per byte-identical file, preserving each role by alias."""
    from .storage import sha
    seen={}
    def visit(value, location):
        if isinstance(value,str) and image_path(value):
            p=Path(value)
            key=sha(p) if p.is_file() else str(p)
            if key in seen:return '@image:'+seen[key]
            seen[key]=location
            return value
        if isinstance(value,dict):return {k:visit(v,location+'/'+k.replace('~','~0').replace('/','~1')) for k,v in value.items()}
        if isinstance(value,list):return [visit(v,location+'/'+str(i)) for i,v in enumerate(value)]
        return value
    result=visit(context,'')
    return result


def resolve_image_reference(context, value):
    seen=set()
    while isinstance(value,str) and value.startswith('@image:'):
        if value in seen:raise ValueError('Cyclic image reference')
        seen.add(value);item=context
        for key in value[len('@image:'):].strip('/').split('/'):
            key=key.replace('~1','/').replace('~0','~')
            item=item[int(key)] if isinstance(item,list) else item[key]
        value=item
    if not image_path(value):raise ValueError('Image reference required')
    return value
