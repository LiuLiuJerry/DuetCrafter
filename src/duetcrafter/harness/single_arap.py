"""One image- or vertex-constrained ARAP solve, with immutable same-camera evidence.

Inputs use bound task four views or inspection images, never arbitrary mesh paths. Candidates
are separate files; choosing one still goes through the deformation transaction.
"""
from pathlib import Path
from typing import Literal
import re
import hashlib

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from ..assembly.vertex_arap import VERTEX_CONTRACT, prepare_vertices

from ..assembly.arap_deform import (ArapBinding, control_positions, resolve_controls,
    arap_solver_settings, DEFAULT_ARAP_ENERGY, DEFAULT_SMOOTHED_ALPHA, CONSTRAINT_CONTRACT)
from ..assembly.control_visibility import self_visible
from ..assembly.pixel_offsets import resolve_pixel_offsets, CONTRACT as OFFSET_CONTRACT
from ..multiview import VIEWS
from .deformation_inspection import DeformationInspector
from .storage import digest, lock, read, sha, write
from .deformation_control_plan import SUPPORTED_CONTRACTS, DeformationControlPlan, bind_plan


class InputModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class ArapView(InputModel):
    inspection_id: str = Field(pattern=r'^inspect_[0-9a-f]{24}$')
    image: str = Field(min_length=1, description='Exact part_colored, textured or clay image path returned by inspect_deformation; use part_colored in the colored-only penetration mode')
    camera: dict = Field(description='Unchanged full camera object returned with this image')


class ArapTarget(InputModel):
    view: str = Field(min_length=1)
    offset_pixel: list[float] = Field(min_length=2, max_length=2,
        description='[dx,dy] relative to this control point projected from the current mesh into this original-size view; +x right, +y down')


class ArapControl(InputModel):
    id: str = Field(min_length=1)
    source_view: str | None = Field(default=None, min_length=1)
    source_pixel: list[float] | None = Field(default=None, min_length=2, max_length=2)
    feature: str | None = Field(default=None, min_length=1)
    mode: Literal['moving', 'fixed', 'free']
    targets: list[ArapTarget] = Field(default_factory=list)

    @model_validator(mode='after')
    def targets_match_mode(self):
        if self.mode == 'moving':
            if len(self.targets) < 2 or len({r.view for r in self.targets}) != len(self.targets):
                raise ValueError('Moving controls require targets in at least two distinct views')
        elif self.targets:
            raise ValueError('Only moving controls have pixel offsets')
        return self


class VertexControls(InputModel):
    moving: list[StrictInt] = Field(min_length=1, description='Original indices in the current vertex_geometry')
    fixed: list[StrictInt] = Field(default_factory=list)
    direction: list[float] | list[list[float]] = Field(description='One XYZ direction or one per moving vertex')
    magnitude: float | list[float] = Field(description='Distance in current mesh units, shared or per moving vertex')


class ArapOptions(InputModel):
    vertex_controls: VertexControls | None = Field(default=None, description='Direct XYZ displacement instead of image annotations')
    part_id: str = Field(min_length=1)
    views: dict[str, ArapView] = Field(default_factory=dict, max_length=8,
        description='Omit views and scene_views together to use the live request control_plan_views. Otherwise supply at least two bound isolated inspection views.')
    controls: list[ArapControl] = Field(default_factory=list, max_length=512)
    control_plan: DeformationControlPlan | None = None
    scene_views: dict[str, ArapView] = Field(default_factory=dict, max_length=8)
    control_set_id: str | None = Field(default=None, pattern=r'^controls_[0-9a-f]{24}$')

    @model_validator(mode='after')
    def source_contract(self):
        if self.vertex_controls is not None:
            if self.views or self.controls or self.scene_views or self.control_plan or self.control_set_id:
                raise ValueError('Choose vertex_controls or image annotations, never both')
            return self
        if self.views and len(self.views)<2:raise ValueError('At least two bound views required')
        if self.control_plan:
            if self.controls:raise ValueError('Use control_plan or legacy controls, not both')
            if bool(self.views)!=bool(self.scene_views):raise ValueError('Supply both views and scene_views, or omit both for request four-view evidence')
            return self
        if not self.views:raise ValueError('Explicit views required without a control_plan')
        if self.scene_views:raise ValueError('scene_views belong to a control_plan')
        if len(self.controls)<4:raise ValueError('At least four controls required')
        for p in self.controls:
            if self.control_set_id:
                if p.source_view is not None or p.source_pixel is not None or p.feature is not None:
                    raise ValueError('Registered controls use immutable IDs, not new source annotations')
            elif p.source_view is None or p.source_pixel is None or p.feature is None:
                raise ValueError('Unregistered controls require source_view, source_pixel and feature')
        return self


class SurfacePick(InputModel):
    id: str = Field(min_length=1)
    source_view: str = Field(min_length=1)
    source_pixel: list[float] = Field(min_length=2, max_length=2)
    feature: str = Field(min_length=1)


class AddControlsOptions(InputModel):
    part_id: str = Field(min_length=1)
    views: dict[str, ArapView] = Field(min_length=1, max_length=8)
    points: list[SurfacePick] = Field(min_length=4, max_length=512)


class SingleArapTool:
    def __init__(self, inspector, output, *, allowed_parts, max_calls=10, iterations=100, max_reprojection=8., control_source_key=None,
                 energy=DEFAULT_ARAP_ENERGY, smoothed_alpha=DEFAULT_SMOOTHED_ALPHA, resource_retries=False,
                 require_control_plan=False, plan_fingerprint=None, default_context=None, arap_mode="all"):
        self.arap_mode = arap_mode
        self.inspector = inspector
        self.output = Path(output)
        self.allowed_parts = set(allowed_parts)
        self.max_calls = max_calls
        self.resource_retries = resource_retries
        self.require_control_plan = require_control_plan
        self.plan_fingerprint = plan_fingerprint or inspector.source_key
        self.default_context = default_context
        self.iterations = iterations
        self.max_reprojection = max_reprojection
        self.solver = arap_solver_settings(energy, smoothed_alpha)
        # A standalone continuation explicitly binds all revisions to one source.
        self.control_source_key = control_source_key or inspector.source_key
        from .assembly_runtime import AssemblyRuntime
        self.resident = AssemblyRuntime()
        self.bindings = {}
        self.candidate_meshes = {}

    @staticmethod
    def _topology(mesh):
        return dict(vertices=len(mesh.vertices), faces=len(mesh.faces),
                    face_sha256=hashlib.sha256(np.asarray(mesh.faces,dtype=np.int64).tobytes()).hexdigest())

    def _views(self, views):
        host=self.inspector; records={};cameras={};maps={}
        for name,view in views.items():
            record=host._record(view.inspection_id);evidence=record['public']
            if Path(view.image).resolve() not in [Path(p).resolve() for m,p in evidence['views']['inspection'].items()
                                                if m in ('part_colored','textured','clay')]:
                raise ValueError('Input image is not the original render of this inspection')
            if digest(view.camera)!=digest(evidence['camera']):raise ValueError('Input camera differs from the image camera')
            records[name]=record;cameras[name]=evidence['camera']
            with np.load(host.output/view.inspection_id/'surface.npz') as data:
                maps[name]={k:data[k] for k in ('owners','face_ids','barycentric')}
        return records,cameras,maps

    def _default_views(self, part_id):
        """Bind the live task's existing four views without rendering input again."""
        c=self.default_context
        if not c or not c.get('control_plan_evidence'):
            raise ValueError('Default four-view evidence requires a live deformation request')
        if c['part_id']!=part_id or set(c['paths'])!=set(self.inspector.meshes):
            raise ValueError('Default evidence belongs to another part or scene')
        evidence=c['control_plan_evidence']; cameras=evidence['cameras']
        images=c['control_plan_views']; scene_cameras=c['scene']['cameras']
        if any(set(rows)!=set(VIEWS) for rows in (cameras,evidence['surface_maps'],images['part'],images['scene'],scene_cameras)):
            raise ValueError('Default evidence requires all four original views')
        files=[*evidence['surface_maps'].values(),*images['scene'].values(),
               *[f for row in images['part'].values() for f in row.values()]]
        if c.get('vertex_geometry'):
            files.append(c['vertex_geometry'])
        if any(c['input_hashes'].get(str(f))!=sha(f) for f in files):
            raise ValueError('Default deformation evidence changed or is not bound to the request')
        records={v:dict(public=dict(context='selected_parts',framed_parts=[part_id],shown_parts=[part_id])) for v in VIEWS}
        return records,cameras,evidence['surface_maps'],scene_cameras

    @staticmethod
    def _check_pick(part_id, point, records, maps):
        if point.source_view not in maps:raise ValueError('Unknown source view')
        data=maps[point.source_view];x,y=np.floor(point.source_pixel).astype(int);h,w=data['owners'].shape
        if not (0<=point.source_pixel[0]<w and 0<=point.source_pixel[1]<h):raise ValueError('Control pixel outside source image')
        owner=int(data['owners'][y,x]);shown=records[point.source_view]['public']['shown_parts']
        if owner<0 or shown[owner]!=part_id:raise ValueError('Control pixel does not hit the requested part visible surface')

    def add_deformation_controls(self, **kwargs):
        options=AddControlsOptions.model_validate(kwargs);host=self.inspector;host.verify()
        if options.part_id not in self.allowed_parts:raise ValueError('Control part is outside deformable scope')
        records,cameras,maps=self._views(options.views)
        for p in options.points:self._check_pick(options.part_id,p,records,maps)
        mesh=host.meshes[options.part_id]
        rows=resolve_controls(mesh,options.points,dict(surface_maps={v:host.output/r.inspection_id/'surface.npz' for v,r in options.views.items()}))
        for row,point in zip(rows,options.points):row['source_pixel']=point.source_pixel
        evidence_hashes={str(host.output/options.views[v].inspection_id/name):checksum
                         for v,record in records.items() for name,checksum in record['hashes'].items()}
        record=dict(source_key=self.control_source_key,part_id=options.part_id,topology=self._topology(mesh),
                    controls=rows,evidence_hashes=evidence_hashes)
        control_set_id='controls_'+digest(record)[:24]
        folder=self.output/'control_sets';folder.mkdir(parents=True,exist_ok=True)
        with lock(self.output/'.lock'):
            for path in folder.glob('controls_*.json'):
                old=read(path)
                if old['part_id']==options.part_id and path.stem!=control_set_id:
                    raise ValueError('This part already has a frozen control set; do not reannotate it')
            write(folder/(control_set_id+'.json'),record)
        positions=control_positions(mesh,rows)
        projected={v:self_visible(mesh,rows,c) for v,c in cameras.items()}
        return dict(control_set_id=control_set_id,part_id=options.part_id,annotation_count=1,
            controls=[dict(id=p['id'],feature=p['feature'],source_view=p['source_view'],source_pixel=p['source_pixel'],
                world=q.tolist(),pixels={v:pixels[i].tolist() for v,(visible,pixels) in projected.items() if visible[i]})
                for i,(p,q) in enumerate(zip(rows,positions))],
            instructions='Surface face/barycentric bindings are frozen. Reuse IDs with moving/fixed/free modes; do not pick new pixels.')

    def registered_controls(self, control_set_id, part_id):
        if not re.fullmatch(r'controls_[0-9a-f]{24}',control_set_id):raise ValueError('Invalid control set ID')
        record=read(self.output/'control_sets'/(control_set_id+'.json'))
        if 'controls_'+digest(record)[:24]!=control_set_id:raise ValueError('Control catalog changed')
        if record['source_key']!=self.control_source_key or record['part_id']!=part_id:
            raise ValueError('Control catalog belongs to another source/part')
        if record['topology']!=self._topology(self.inspector.meshes[part_id]):raise ValueError('Control topology changed')
        for path,checksum in record['evidence_hashes'].items():
            if sha(path)!=checksum:raise ValueError('Original control evidence changed')
        return record['controls']

    def candidate(self, candidate_id):
        if not re.fullmatch(r'arap_[0-9a-f]{24}', candidate_id):
            raise ValueError('Invalid ARAP candidate ID')
        self.inspector.verify()
        folder = self.output / candidate_id
        record = read(folder / 'result.json')
        if record['source_key'] != self.inspector.source_key or record['revision'] != self.inspector.revision:
            raise ValueError('Stale ARAP candidate')
        for filename, checksum in record['hashes'].items():
            if sha(folder / filename) != checksum:
                raise ValueError('ARAP candidate evidence changed')
        from .mesh_artifacts import checkpoint_base
        checkpoint_base(record['mesh'])
        inputs=read(folder / 'attempt.json')['input']
        if not inputs['views']:self._default_views(inputs['part_id'])
        for view in [*inputs['views'].values(),*inputs.get('scene_views',{}).values()]:
            self.inspector._record(view['inspection_id'])
        return record

    def apply(self, **kwargs):
        options = ArapOptions.model_validate(kwargs)
        direct = options.vertex_controls is not None
        if direct and self.arap_mode == 'image_annotation':
            raise ValueError('ARAP image_annotation mode requires an image control_plan')
        if not direct and self.arap_mode == '3d_annotation':
            raise ValueError('ARAP 3d_annotation mode requires vertex_controls')
        if self.require_control_plan and not (options.control_plan or direct):
            raise ValueError('This request requires a deformation control_plan or vertex_controls before solving')
        host = self.inspector
        host.verify()
        if options.part_id not in self.allowed_parts or options.part_id not in host.meshes:
            raise ValueError('ARAP requires an explicitly deformable part in the current scope')
        payload = options.model_dump()
        if not direct:
            payload.pop('vertex_controls')  # Preserve existing image candidate keys.
        contract = VERTEX_CONTRACT if direct else CONSTRAINT_CONTRACT
        candidate_id = 'arap_' + digest(dict(source=host.source_key, revision=host.revision,
            options=payload, iterations=self.iterations, max_reprojection=self.max_reprojection, solver=self.solver,
            target_coordinate_contract=VERTEX_CONTRACT if direct else OFFSET_CONTRACT,
            constraint_contract=contract,
            projection_contract='raster_self_visible_controls_v1'))[:24]
        folder = self.output / candidate_id
        self.output.mkdir(parents=True, exist_ok=True)
        # The resident protocols are sequential; also serialize direct Python calls.
        with lock(self.output / '.lock'):
            if (folder / 'result.json').is_file():
                return dict(self.candidate(candidate_id)['public'],
                    remaining_calls=max(0,self.max_calls-len(list(self.output.glob('arap_*/attempt.json')))))
            if (folder / 'solved.json').is_file():
                return self._resume_render(folder, options, payload)
            if (folder / 'attempt.json').exists():
                raise ValueError('This ARAP attempt failed or was interrupted; its budget remains consumed')
            if len(list(self.output.glob('arap_*/attempt.json'))) >= self.max_calls:
                raise ValueError('ARAP solve budget exhausted')
            if options.views:
                records, cameras, maps = self._views(options.views)
                surface_maps={v:host.output/r.inspection_id/'surface.npz' for v,r in options.views.items()}
            else:
                records,cameras,surface_maps,scene_cameras=self._default_views(options.part_id)
            mesh = host.meshes[options.part_id]
            plan_validation=None
            if direct:
                # Keep previous image picks available if a later round switches back.
                controls = host.controls.get(options.part_id, [])
            elif options.control_plan:
                # Scene evidence must keep every current occluder. Source patches
                # require target-only rasters, so a visible skin pixel cannot bind cloth.
                if options.views:
                    scene_records,scene_cameras,_=self._views(options.scene_views)
                    if any(r['public']['context']!='full_scene' or r['public'].get('hidden_parts')
                           or set(r['public']['shown_parts'])!=set(host.meshes) for r in scene_records.values()):
                        raise ValueError('Penetration regions require current complete-scene evidence')
                if any(r['public']['shown_parts']!=[options.part_id] for r in records.values()):
                    raise ValueError('Surface regions require isolated target-part views')
                existing=self.registered_controls(options.control_set_id,options.part_id) if options.control_set_id else host.controls.get(options.part_id,[])
                controls,moving,fixed,plan_validation=bind_plan(options.control_plan,mesh=mesh,part_id=options.part_id,
                    expected_fingerprint=self.plan_fingerprint,existing=existing,
                    surface_maps=surface_maps,
                    cameras=cameras,scene_sizes={v:c['size'] for v,c in scene_cameras.items()},scene_parts=host.meshes)
                options.controls=[ArapControl(id=c['id'],mode='moving',targets=[t.model_dump() for t in moving[c['id']]]) if c['id'] in moving else
                    ArapControl(id=c['id'],mode='fixed' if c['id'] in fixed else 'free') for c in controls]
                local={v:dict(size=c['size'],scale=[1,1],crop_box=[0,0,*c['size']]) for v,c in cameras.items()}
            else:
                # Check owners before resolving local face indices: another part's
                # face 0 is not face 0 of the target mesh.
                for control in options.controls:
                    if not options.control_set_id:
                        self._check_pick(options.part_id,control,records,maps)
                    for target in control.targets:
                        if target.view not in cameras:
                            raise ValueError('Unknown target view')
                if options.control_set_id:
                    catalog={p['id']:p for p in self.registered_controls(options.control_set_id,options.part_id)}
                    ids=[p.id for p in options.controls]
                    if len(set(ids))!=len(ids) or set(ids)!=set(catalog):
                        raise ValueError('Specify every registered control exactly once, including free controls')
                    controls=[catalog[p.id] for p in options.controls]
                else:
                    controls = resolve_controls(mesh, options.controls, dict(surface_maps={
                        v:host.output / row.inspection_id / 'surface.npz' for v,row in options.views.items()}))
                moving = {p.id:p.targets for p in options.controls if p.mode == 'moving'}
                if not moving:
                    raise ValueError('At least one moving control required')
                fixed = [p.id for p in options.controls if p.mode == 'fixed']
                local = {v:dict(size=c['size'], scale=[1,1], crop_box=[0,0,*c['size']]) for v,c in cameras.items()}
            binding_key=digest(self._topology(mesh))
            cache=self.resident.arap_bindings if self.resident is not None else self.bindings
            binding=cache.get(binding_key)
            if binding is None or not binding.matches(mesh):
                binding=cache[binding_key]=ArapBinding(mesh)
            if direct:
                preflight = prepare_vertices(binding, mesh, **options.vertex_controls.model_dump())
                offset_resolution = None
            else:
                moving,offset_resolution=resolve_pixel_offsets(mesh,controls,moving,cameras)
                preflight=binding.prepare_constraints(mesh,controls,moving,fixed,local,cameras,self.max_reprojection)
            folder.mkdir(parents=True, exist_ok=True)
            write(folder/'constraint_preflight.json',dict(valid=True,hard_vertices=len(preflight['ids']),
                lifted_targets=preflight['lifted_targets'],pixel_offset_resolution=offset_resolution,
                constraint_contract=contract,control_vertex_mapping=preflight['control_vertex_mapping']))
            if plan_validation is not None:write(folder/'control_plan_validation.json',plan_validation)
            write(folder/'controls.json',controls)
            if options.control_plan:write(folder/'control_plan.json',options.control_plan.model_dump())
            # Persist before calling Open3D. Restart/failure cannot reset budget.
            write(folder / 'attempt.json', dict(source_key=host.source_key, revision=host.revision, input=payload,
                solver=self.solver,constraint_contract=contract))
            solve=lambda:binding.solve_prepared(mesh, preflight, self.iterations, **self.solver)
            if self.resource_retries:
                from .connection_policy import resource_retry_solve
                result,metrics=resource_retry_solve(solve,folder/'attempt.json')
            else:result,metrics=solve()
            from .mesh_artifacts import save_checkpoint,TextureEncoder
            source=(self.default_context or {}).get('paths',{}).get(options.part_id)
            if source is None:
                # Standalone tools need one immutable material/topology source.
                source=self.output/('source_'+digest(dict(source=host.source_key,part=options.part_id))+'.glb')
                if not source.is_file():TextureEncoder().export(mesh,source)
            save_checkpoint(result,folder/'part.mesh.npz',source,resident=self.resident)
            self.candidate_meshes[candidate_id]=result
            np.savez_compressed(folder / 'deformation.npz', before=mesh.vertices, after=result.vertices)
            host.verify()
            solved=dict(source_key=host.source_key,revision=host.revision,input=payload,
                controls=controls,commands=[p.model_dump() for p in options.controls],
                cameras=cameras,records={v:dict(public=r['public']) for v,r in records.items()},
                metrics=metrics,plan_validation=plan_validation,
                hashes={p.name:sha(p) for p in folder.iterdir() if p.is_file()})
            write(folder/'solved.json',solved)
            return self._finish_render(folder,options,mesh,controls,cameras,records,metrics,plan_validation)

    def _resume_render(self,folder,options,payload):
        """Finish a durable solve; rendering retries never reserve another attempt."""
        saved=read(folder/'solved.json');host=self.inspector
        if saved['source_key']!=host.source_key or saved['revision']!=host.revision or saved['input']!=payload:
            raise ValueError('Stale ARAP solved checkpoint')
        for filename,checksum in saved['hashes'].items():
            if sha(folder/filename)!=checksum:raise ValueError('ARAP solved evidence changed')
        if options.views:
            self._views(options.views)
            if options.scene_views:self._views(options.scene_views)
        else:self._default_views(options.part_id)
        mesh=host.meshes[options.part_id]
        with np.load(folder/'deformation.npz') as data:
            if not np.array_equal(mesh.vertices,data['before']):raise ValueError('ARAP source mesh changed')
        options.controls=[ArapControl.model_validate(p) for p in saved['commands']]
        return self._finish_render(folder,options,mesh,saved['controls'],saved['cameras'],
            saved['records'],saved['metrics'],saved['plan_validation'])

    def _finish_render(self,folder,options,mesh,controls,cameras,records,metrics,plan_validation):
        host=self.inspector;candidate_id=folder.name
        # Same in-memory candidate is used for evidence and checked adoption.
        # A restarted process reconstructs it from the geometry-only checkpoint.
        from .mesh_artifacts import load_mesh
        result=self.candidate_meshes.get(candidate_id)
        if result is None:
            result=load_mesh(folder/'part.mesh.npz',resident=self.resident)
            self.candidate_meshes[candidate_id]=result
        meshes = dict(host.meshes); meshes[options.part_id] = result
        after = DeformationInspector(meshes, folder / 'renders', source_key=candidate_id,
            revision=host.revision+1, controls={options.part_id:controls}, verify=host.verify,
            part_names={p:n for p,n in host.part_names.items() if host.name_sources[p] == 'provided'},
            review_colors=host.review_colors)
        renders = {}; views = {}; before = control_positions(mesh, controls); new = control_positions(result, controls)
        projections = []
        before_views = {}; after_views = {}
        for v, record in records.items():
            prior = record['public']
            render_id = 'inspect_' + digest(dict(candidate=candidate_id, view=v))[:24]
            if (after.output/render_id/'manifest.json').is_file():
                rendered = after._record(render_id)['public']
            else:
                rendered = after.render_fixed(render_id, cameras[v], prior['framed_parts'], prior['shown_parts'],
                                               dict(context=prior['context'], show_controls=True))
            renders[v] = rendered
            views[v] = rendered['views']['inspection']
            if prior['shown_parts']==[options.part_id]:
                source_map=(host.output/options.views[v].inspection_id/'surface.npz' if options.views
                    else Path(self.default_context['control_plan_evidence']['surface_maps'][v]))
                with np.load(source_map) as data:
                    before_views[v]=self_visible(mesh,controls,cameras[v],face_ids=data['face_ids'])
                with np.load(after.output/render_id/'surface.npz') as data:
                    after_views[v]=self_visible(result,controls,cameras[v],face_ids=data['face_ids'])
            else:
                before_views[v]=self_visible(mesh,controls,cameras[v])
                after_views[v]=self_visible(result,controls,cameras[v])
        vertex_mapping={r['id']:r for r in metrics['control_vertex_mapping']}
        for i, control in enumerate(options.controls):
            mapped=vertex_mapping.get(control.id)
            if mapped:
                # Report the serialized candidate actually used downstream.
                vertex_after=np.asarray(result.vertices)[mapped['vertex_index']]
                surface_target=np.asarray(mapped['surface_world'])+mapped['displacement_world']
                mapped=dict(mapped,vertex_after_world=vertex_after.tolist(),
                    vertex_target_error=float(np.linalg.norm(vertex_after-mapped['vertex_target_world'])),
                    surface_target_world=surface_target.tolist(),
                    surface_target_error=float(np.linalg.norm(new[i]-surface_target)))
            projections.append(dict(id=control.id, mode=control.mode, source_view=controls[i]['source_view'],
                source_pixel=controls[i].get('source_pixel',control.source_pixel), before_world=before[i].tolist(), after_world=new[i].tolist(),
                mapped_vertex=mapped,
                before_pixels={v:pixels[i].tolist() for v,(visible,pixels) in before_views.items() if visible[i]},
                after_pixels={v:pixels[i].tolist() for v,(visible,pixels) in after_views.items() if visible[i]},
                targets=[t.model_dump() for t in control.targets], visibility='self_visible_per_view; other parts ignored'))
        public = dict(candidate_id=candidate_id, part_id=options.part_id, status='candidate_unreviewed',
            source_revision=host.revision, cameras=cameras, views=views, renders=renders,
            part_id_to_name=host.part_names, controls=projections, metrics=metrics, solver=self.solver,
            constraint_contract=CONSTRAINT_CONTRACT,
            camera_unchanged=True, solve_calls=1,
            control_set_id=options.control_set_id,control_plan_contract=options.control_plan.version if options.control_plan else None,
            control_plan_validation=plan_validation,
            coordinate_contract='Original-size individual images, origin top-left. Source pixels select raster cells; '
                'the actual surface point normally projects to the cell center (x+0.5,y+0.5). '
                'offset_pixel is a continuous [dx,dy] from the actual CURRENT surface projection in each original-size view; +x right, +y down. '
                'Absolute target_pixel inputs are not accepted. Same-camera output may clip moved geometry; no automatic reframing.',
            constraint_description='Only the nearest vertex of the bound triangle is constrained, by the triangulated surface displacement. '
                'Other triangle vertices remain free unless independently constrained. The barycentric surface point may miss its target; '
                'mapped_vertex reports the vertex target and actual vertex/surface errors.',
            remaining_calls=max(0,self.max_calls-len(list(self.output.glob('arap_*/attempt.json')))))
        if options.vertex_controls is not None:
            public.update(constraint_contract=VERTEX_CONTRACT, control_plan_contract=VERTEX_CONTRACT,
                          coordinate_contract='Original vertex indices and XYZ displacements in the current mesh frame.',
                          constraint_description='Moving and fixed vertices constrain welded positions. All other vertices are free.')
        host.verify()
        hashes = {str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}
        write(folder / 'result.json', dict(source_key=host.source_key, revision=host.revision,
            mesh=str(folder / 'part.mesh.npz'), controls=controls, public=public, hashes=hashes))
        return public


def budget_directory(store, owner, state):
    return store.path('checks/single_arap') / digest(dict(owner=owner, basis=state['basis']))


def tool_calls(store, owner, state):
    """Count reserved solves per part across requests, including failed attempts."""
    counts = {}
    for path in budget_directory(store, owner, state).glob('*/arap_*/attempt.json'):
        part = read(path)['input']['part_id']
        counts[part] = counts.get(part, 0) + 1
    return counts


def live_tool(store, request_id):
    from .deformation_inspection import bound_inspector
    from .graph_flow import policy, current_graph
    from .visual_deformation import arap_allowed
    host, record = bound_inspector(store, request_id)
    c = record['context']
    if record['kind'] != 'assembly_deform_step' or not c.get('can_deform'):
        raise ValueError('Single ARAP requires a pending deformable-part step')
    if c.get('control_plan_contract') not in SUPPORTED_CONTRACTS:
        raise ValueError('Current ARAP requires a region control_plan request')
    state = store.state()['visual_deformations'][c['owner']]
    cfg = policy(store); pid = c['part_id']
    from .visual_deformation import convergence
    if convergence(state)['stopped']:
        raise ValueError('ARAP stopped at the consecutive non-improvement limit')
    if not arap_allowed(current_graph(store),pid):
        raise ValueError('ARAP requires explicit deformable=true on the current component')
    # One durable tool journal per part across requests; adoption costs no solve.
    output = budget_directory(store,c['owner'],state) / digest(pid)
    tool=SingleArapTool(host, output, allowed_parts=[pid],
        max_calls=cfg.arap_max_rounds, arap_mode=cfg.arap_mode,
        iterations=cfg.arap_iterations, max_reprojection=cfg.arap_max_reprojection,
        resource_retries=True,
        require_control_plan=True,plan_fingerprint=c['candidate_fingerprint'],default_context=c)
    from .assembly_runtime import runtime
    tool.resident=runtime(store)
    return tool,record


def compact_receipt(result):
    """Full result.json/run-task audit stays intact; only public delivery shrinks."""
    out={k:result[k] for k in ('candidate_id','part_id','status','request_id','source_revision',
        'views','cameras','camera_unchanged','remaining_calls','solve_calls','control_set_id','control_plan_contract',
        'coordinate_contract','constraint_contract') if k in result}
    out['controls']=[dict(id=r['id'],mode=r['mode'],pixels=r['after_pixels']) for r in result.get('controls',[])]
    metrics=result.get('metrics',{})
    out['validation']={k:metrics[k] for k in ('topology_preserved','pose_matrix_unchanged','hard_vertices',
        'max_displacement','arap_seconds','constraint_prepare_seconds','lifting_seconds') if k in metrics}
    out['deviations']=[dict(id=r['id'],surface_target_error=r['mapped_vertex']['surface_target_error'])
        for r in result.get('controls',[]) if r.get('mapped_vertex') and r['mapped_vertex'].get('surface_target_error',0)>1e-6]
    report=result.get('control_plan_validation')
    if report is not None:out['control_plan_validation']={k:report[k] for k in ('annotation_valid','counts','failures','sampling') if k in report}
    out['details_available']=True
    return out


def apply_arap(store, request_id, **kwargs):
    from .engine import run_task
    tool, record = live_tool(store, request_id)
    evidence=kwargs.pop('visible_penetration_evidence',{})
    if record['context'].get('visible_penetration_required') and not kwargs.get('control_plan'):
        from .connection_policy import validate_visible_evidence
        validate_visible_evidence(evidence,record['context']['cameras'],store=store,request_id=request_id)
    result = dict(tool.apply(**kwargs), request_id=request_id,visible_penetration_evidence=evidence)
    candidate = tool.candidate(result['candidate_id'])
    def register(out):
        write(out / 'arap.json', result)
        return [out / 'arap.json', *(tool.output / result['candidate_id']).rglob('*.*')], result
    registered = run_task(store, 'deformation_arap:'+request_id+':'+result['candidate_id'],
                          digest(candidate), register)
    return dict(registered, remaining_calls=result['remaining_calls'])


def tool_schema():
    schema = ArapOptions.model_json_schema()
    schema['properties']['request_id'] = dict(type='string')
    schema['required'].append('request_id')
    schema['properties']['visible_penetration_evidence']=dict(type='object',description='Required in visual-only workflows: current scene view -> {box:[left,top,right,bottom],description:visible penetration}; original full-render pixels.')
    schema['properties']['details']=dict(type='boolean',default=False,description='Explicitly retrieve the full control/world/projection audit instead of the compact receipt.')
    return schema


def advance_schema():
    from .visual_deformation import DeformResponse
    schema=tool_schema()
    schema['properties'].pop('details',None)
    schema['properties'].pop('visible_penetration_evidence',None)
    response=DeformResponse.model_json_schema()
    for field in ('action','arap_candidate_id'):
        response['properties'].pop(field,None)
        if field in response['required']:response['required'].remove(field)
    schema.setdefault('$defs',{}).update(response.pop('$defs',{}))
    schema['properties'].update(request_sha256=dict(type='string'),response=response)
    schema['required']+=['request_sha256','response']
    return schema
