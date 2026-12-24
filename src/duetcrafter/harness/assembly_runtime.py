"""Assembly inputs and session-local, material-preserving mesh residency."""
from pathlib import Path
import trimesh
from .storage import sha, write
from ..assembly.query_cache import GeometryQueryCache


class AssemblyRuntime:
    def __init__(self):
        self.loaded = {}
        self.meshes_by_hash = {}
        self.versions = {}
        self.assembled = {}
        self.assembled_paths = {}
        self.scene = trimesh.Scene()
        self.queries = GeometryQueryCache()
        self.sequence = None
        self.pending = {}
        self.final_candidate = None
        from .mesh_artifacts import TextureEncoder
        self.texture_encoder = TextureEncoder()
        self.arap_bindings = {}

    def source(self, part, path):
        path = str(Path(path).resolve())
        version = (path, sha(path))
        if self.versions.get(part) != version:
            if version[1] not in self.meshes_by_hash:
                from .mesh_artifacts import load_mesh
                self.meshes_by_hash[version[1]] = load_mesh(path,resident=self)
            self.loaded[part] = self.meshes_by_hash[version[1]]
            self.versions[part] = version
        return self.loaded[part]

    def remember(self, path, mesh):
        self.meshes_by_hash[sha(path)] = mesh

    def checkpoint(self, mesh, path, source):
        from .mesh_artifacts import save_checkpoint
        return save_checkpoint(mesh,path,source,resident=self)

    def place(self, part, mesh, path):
        if part in self.scene.geometry:
            self.scene.delete_geometry(part)
        self.remember(path,mesh)
        self.assembled[part] = mesh
        self.assembled_paths[part] = str(Path(path).resolve())
        self.scene.add_geometry(mesh, node_name=part, geom_name=part)

    def restore(self, part, path):
        path = str(Path(path).resolve())
        if self.assembled_paths.get(part) != path:
            self.place(part, self.source('placed:'+part,path), path)
        return self.assembled[part]


def runtime(store):
    version = (revision(store.state()), store.external_epoch)
    if not hasattr(store, '_assembly_runtime') or getattr(store, '_assembly_runtime_revision', None) != version:
        old=getattr(store,'_assembly_runtime',None)
        store._assembly_runtime = AssemblyRuntime()
        # Source content is independent of scene revision; keep only parsed
        # immutable sources, never old placements, queries or acceptance state.
        if old is not None:
            store._assembly_runtime.meshes_by_hash=old.meshes_by_hash
            store._assembly_runtime.texture_encoder=old.texture_encoder
        store._assembly_runtime_revision = version
    return store._assembly_runtime


def imported_face_count(store, source):
    """Cache routing metadata without running an acceptance check in build_assets."""
    from .engine import run_task
    checksum = sha(store.root/source)
    def build(out):
        mesh = runtime(store).source('asset:'+checksum, store.root/source)
        result = dict(faces=len(mesh.faces))
        write(out/'faces.json', result)
        return [out/'faces.json'], result
    return run_task(store, 'imported_texture_faces:'+checksum, checksum, build)['faces']


def checked_mesh(store, source, *, textured=False, loaded=None, persist=True):
    """One structural validation per content/contract, shared by preparation stages."""
    from ..evaluation import mesh_check
    from .asset_integrity import stored_validation, remember_validation
    checksum=sha(source)
    cache=getattr(store,'_mesh_validations',None)
    if cache is None:cache=store._mesh_validations={}
    # Texture validation is a strict superset of geometry validation.
    key=(checksum,bool(textured))
    if not textured and (checksum,True) in cache:return cache[(checksum,True)]
    if key not in cache:
        reused=stored_validation(store,checksum,textured=textured) if Path(source).suffix.lower()=='.glb' else None
        if reused is not None:
            cache[key]=reused
            return cache[key]
        if loaded is None:loaded=runtime(store).source('asset:'+checksum,source)
        cache[key]=mesh_check(source,textured=textured,loaded=loaded)
        if sha(source)!=checksum:raise ValueError('Mesh changed during validation')
        if persist:remember_validation(store,source,cache[key],textured=textured)
    return cache[key]


def session(store):
    state = store.state()
    saved = state.get('assembly_session')
    if saved and saved['revision'] == revision(state):
        return saved
    return None



def revision(state):
    return {k: state.get(k) for k in ('graph_sha256', 'graph_policy_sha256',
                                     'scene_sha256', 'engine_sha256')}


def begin(store, sources, group_geometry, acceptance, model_checks, *, generated_parts=None):
    """Record the audit for each final generated mesh and open assembly."""
    audit = {part: dict(mesh=sources[part], validation=model_checks['parts'][part]['validation'])
             for part in (sources if generated_parts is None else generated_parts)}
    write(store.path('generate/checks/mesh_integrity.json'), dict(parts=audit))
    with store.transaction() as state:
        saved = dict(revision=revision(state), sources=sources, group_geometry=group_geometry,
                     acceptance=acceptance, model_checks=model_checks)
        state['assembly_session'] = saved
    return saved


def clear_part_progress(state, parts):
    for field in ('direct_poses', 'mesh_landmarks', 'node_contact_regions', 'visual_fits',
                  'visual_deformations', 'deformation_controls', 'control_evidence'):
        records = state.get(field, {})
        for part in parts:
            records.pop(part, None)


def restart_unfinished(store, state):
    """Discard draft assembly progress, leaving completed outputs and files intact."""
    session = state.get('assembly_session')
    if not session:
        return
    tasks = state['tasks']
    parts = {part for part in session['sources']
             if tasks.get('assembly_part:'+part, {}).get('status') != 'complete'}
    restart_parts(store, state, parts)


def restart_parts(store, state, parts):
    """Invalidate only these placements and their draft requests, keeping source assets."""
    if not parts:
        return
    tasks = state['tasks']
    clear_part_progress(state, parts)
    for request in state['requests'].values():
        if not request['kind'].startswith('assembly_'):
            continue
        context = request['context']
        if context.get('part_id') in parts or context.get('owner') in parts:
            request['status'] = 'superseded'
            state.get('contact_annotation_attempts', {}).pop(context.get('basis_fingerprint'), None)
            state.get('contact_inspection_order', {}).pop(request['id'], None)
    for part in parts:
        for stage in ('assembly_part', 'assembly_placement', 'assembly_initial_pose',
                      'assembly_visual_pose', 'assembly_provisional_pose'):
            tasks.pop(stage+':'+part, None)
    for stage in ('assembly', 'graph_checks'):
        tasks.pop(stage, None)
    skipped = state.get('skipped_parts', {})
    for part in parts:
        row = skipped.get(part)
        if row and row['stage'].startswith('assembly'):
            del skipped[part]
    issues = state.get('quality_issues', {})
    for key, issue in list(issues.items()):
        if (issue.get('part') in parts and issue['reason']=='part_unavailable'
                and (issue.get('evidence') or {}).get('stage', '').startswith('assembly')):
            del issues[key]
    store._assembly_runtime_revision = None
