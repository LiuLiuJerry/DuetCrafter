"""Read-only, arbitrary-camera inspection of an explicitly bound mesh candidate.

Observation cameras never replace assembly cameras. The offline host and live
TaskChannel use the same renderer, validation and evidence format. No ARAP or
acceptance state is changed by this tool.
"""
from pathlib import Path
from typing import Literal
import re
import colorsys

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..assembly.camera import rotation, perspective
from ..assembly.landmark_pose import YAW, render
from ..assembly.control_visibility import self_visible
from .storage import digest, read, sha, write


class OrbitCamera(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    base_view: Literal['front', 'back', 'left', 'right'] = 'front'
    yaw_offset_degrees: float = Field(default=0, ge=-360, le=360)
    pitch_offset_degrees: float = Field(default=0, ge=-89, le=89)
    zoom: float = Field(default=1, ge=.25, le=16)
    fov_degrees: float = Field(default=30, ge=5, le=100)


class SurfaceFocus(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    inspection_id: str = Field(pattern=r'^inspect_[0-9a-f]{24}$')
    pixel: list[float] = Field(min_length=2, max_length=2)


class InspectionOptions(BaseModel):
    model_config = ConfigDict(extra='forbid')
    part_ids: list[str] | None = None
    camera: OrbitCamera = Field(default_factory=OrbitCamera)
    context: Literal['full_scene', 'selected_parts'] = 'full_scene'
    size: int = Field(default=1024, ge=128, le=2048, strict=True)
    focus: SurfaceFocus | None = None
    expected_revision: int | None = Field(default=None, ge=0, strict=True)
    show_controls: bool = True

    @model_validator(mode='after')
    def valid(self):
        if self.part_ids is not None and (not self.part_ids or len(set(self.part_ids)) != len(self.part_ids)):
            raise ValueError('Choose distinct nonempty part IDs, or omit part_ids for the whole scene')
        return self


class DeformationInspector:
    def __init__(self, meshes, output, *, source_key, revision=0, controls=None, verify=None, part_names=None,
                 review_colors=None):
        if not meshes or any(not isinstance(m, trimesh.Trimesh) or not len(m.faces) for m in meshes.values()):
            raise ValueError('Inspection requires nonempty triangle meshes')
        if any(not np.isfinite(m.vertices).all() for m in meshes.values()):
            raise ValueError('Nonfinite candidate mesh')
        self.meshes = meshes
        self.output = Path(output).resolve()
        self.source_key = source_key
        self.revision = revision
        self.controls = controls or {}
        self.verify = verify or (lambda: None)
        if review_colors is not None and set(review_colors)!=set(meshes):
            raise ValueError('Part-colored inspection requires the complete planned scene color mapping')
        self.review_colors = review_colors
        supplied_names = part_names or {}
        if not isinstance(supplied_names, dict) or not set(supplied_names) <= set(meshes):
            raise ValueError('Part names must map known part IDs to names')
        if any(not isinstance(n, str) or not n.strip() for n in supplied_names.values()):
            raise ValueError('Part names must be nonempty strings')
        self.part_names = {p:supplied_names.get(p, p) for p in meshes}
        self.name_sources = {p:'provided' if p in supplied_names else 'part_id_fallback' for p in meshes}
        # Stable across camera changes and selected_parts; raster owners are local
        # indices and must not be exposed as though they were persistent labels.
        self.part_labels = {p:i+1 for i,p in enumerate(sorted(meshes))}
        self.part_colors = {}; used = {(0, 0, 0)}
        for p,label in self.part_labels.items():
            rgb = tuple(round(c*255) for c in colorsys.hsv_to_rgb((label*.61803398875) % 1, .72, .94))
            packed = (rgb[0]<<16) | (rgb[1]<<8) | rgb[2]
            while rgb in used:
                packed = (packed+1) % (1<<24)
                rgb = (packed>>16, (packed>>8)&255, packed&255)
            self.part_colors[p] = rgb; used.add(rgb)

    @classmethod
    def from_glb(cls, source, output, *, part_names=None):
        """Host-only binding: mesh paths are not accepted by inspect()."""
        source = Path(source).resolve()
        checksum = sha(source)
        scene = trimesh.load(source, force='scene', process=False)
        meshes = {}
        for name in scene.graph.nodes_geometry:
            transform, geometry = scene.graph[name]
            mesh = scene.geometry[geometry].copy()
            mesh.apply_transform(transform)
            meshes[str(name)] = mesh
        def verify():
            if sha(source) != checksum:
                raise ValueError('Bound inspection source changed; create a new inspection session')
        verify()
        return cls(meshes, output, source_key=checksum, verify=verify, part_names=part_names)

    def catalog(self):
        return dict(revision=self.revision, part_id_to_name=self.part_names,
                    parts=[dict(id=p, name=self.part_names[p], name_source=self.name_sources[p],
                    label=self.part_labels[p], rgb=list(self.part_colors[p]), has_texture=m.visual.kind == 'texture',
                    control_count=len(self.controls.get(p, []))) for p, m in self.meshes.items()],
                    instructions='Use inspect_deformation to orbit/tilt around selected parts. full_scene preserves all occluders. '
                    'selected_parts explicitly hides other parts and cannot prove visibility in the full assembly. '
                    'New views have no matching reference image. Surface focus uses a prior individual render pixel. '
                    'This is observation only; no mesh edit or acceptance verdict.')

    def _ownership_images(self, owners, shown, folder):
        """Exact lossless RGB lookup plus a separate numbered visual aid.

        Both use the very same raster as RGB/clay, including occlusion. Never put
        text, outlines, antialiasing or shading into the exact per-pixel map.
        """
        from scipy.ndimage import distance_transform_edt
        h,w = owners.shape
        rgb = np.zeros((h,w,3), dtype=np.uint8)
        legend = []
        for p,label in self.part_labels.items():
            mask = owners == shown.index(p) if p in shown else np.zeros((h,w), dtype=bool)
            rgb[mask] = self.part_colors[p]
            count = int(mask.sum())
            entry = dict(label=label, part_id=p, name=self.part_names[p], name_source=self.name_sources[p],
                         rgb=list(self.part_colors[p]), shown=p in shown, visible_pixels=count, label_pixel=None)
            if count:
                # A genuine interior pixel, even for a ring, thin/disjoint part.
                distance = distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
                y,x = np.unravel_index(distance.argmax(), distance.shape)
                entry['label_pixel'] = [int(x), int(y)]
            legend.append(entry)
        exact = Image.fromarray(rgb)
        exact.save(folder/'part_ownership.png')
        annotated = exact.copy(); draw = ImageDraw.Draw(annotated)
        font_size = max(12, min(32, h//40))
        try:font = ImageFont.truetype('DejaVuSans.ttf', font_size)
        except OSError:font = ImageFont.load_default(size=font_size)
        for entry in legend:
            if entry['label_pixel'] is None:continue
            x,y = entry['label_pixel']
            draw.text((x,y), str(entry['label']), font=font, anchor='mm', fill='white',
                      stroke_width=2, stroke_fill='black')
        annotated.save(folder/'part_labels.png')
        return dict(encoding='exact_rgb_palette', background=dict(label=0, rgb=[0,0,0], part_id=None),
                    legend=legend, pixel_grid='Same original-size pixel grid as textured/clay; origin top-left.',
                    instructions='Match each RGB pixel in part_ownership to legend.rgb to obtain part_id and name. '
                    'Black is background. part_labels adds numeric labels for visual identification only; '
                    'do not decode its text pixels. Ownership is the visible surface in this context, not hidden geometry.')

    def _record(self, inspection_id):
        if not re.fullmatch(r'inspect_[0-9a-f]{24}', inspection_id):
            raise ValueError('Invalid inspection ID')
        folder = self.output / inspection_id
        record = read(folder / 'manifest.json')
        if record['source_key'] != self.source_key or record['revision'] != self.revision:
            raise ValueError('Stale inspection evidence')
        for filename, checksum in record['hashes'].items():
            if sha(folder / filename) != checksum:
                raise ValueError('Inspection evidence changed')
        return record

    def _focus(self, focus, selected):
        record = self._record(focus.inspection_id)
        with np.load(self.output / focus.inspection_id / 'surface.npz') as maps:
            x, y = np.floor(focus.pixel).astype(int)
            h, w = maps['face_ids'].shape
            if not (0 <= focus.pixel[0] < w and 0 <= focus.pixel[1] < h):
                raise ValueError('Focus pixel outside inspection image')
            owner = int(maps['owners'][y, x])
            if owner < 0:
                raise ValueError('Focus pixel is background, not a mesh surface')
            part = record['public']['shown_parts'][owner]
            if part not in selected:
                raise ValueError('Focus surface is outside selected framing parts')
            face = int(maps['face_ids'][y, x])
            bary = maps['barycentric'][y, x]
            return bary @ self.meshes[part].triangles[face]

    def inspect(self, **kwargs):
        options = InspectionOptions.model_validate(kwargs)
        if options.expected_revision is not None and options.expected_revision != self.revision:
            raise ValueError('Stale inspection revision')
        selected = options.part_ids or list(self.meshes)
        if not set(selected) <= set(self.meshes):
            raise ValueError('Part IDs are outside this inspection scope')
        self.verify()
        points = np.concatenate([self.meshes[p].vertices for p in selected])
        center = self._focus(options.focus, selected) if options.focus else (points.min(0) + points.max(0)) / 2
        spec = options.camera
        orientation = [spec.pitch_offset_degrees, YAW[spec.base_view] + spec.yaw_offset_degrees, 0.]
        rotated = (points - center) @ rotation(dict(rotation_xyz_degrees=orientation)).T
        tangent = np.tan(np.radians(spec.fov_degrees) / 2)
        extent = max(float(np.ptp(points, axis=0).max()), 1e-5)
        distance = float(max(np.max(rotated[:, 2] + 1.15 * np.max(np.abs(rotated[:, :2]), axis=1) / tangent), extent))
        # Optical zoom leaves the orbit eye outside the framed object; no near-plane
        # slicing masquerading as a surface hole when requesting closeups.
        focal = options.size / (2 * tangent) * spec.zoom
        shown = list(self.meshes) if options.context == 'full_scene' else selected
        # Tight clipping preserves depth precision on large textured assemblies.
        # An arbitrarily tiny near plane produces false triangle speckles from
        # depth quantization even when the meshes themselves are well formed.
        view_rotation = rotation(dict(rotation_xyz_degrees=orientation))
        depth_ranges = {p:distance-(self.meshes[p].vertices-center) @ view_rotation[2] for p in shown}
        closest = min(float(d.min()) for d in depth_ranges.values())
        furthest = max(float(d.max()) for d in depth_ranges.values())
        near = closest*.5 if closest > 0 else max(distance*1e-4, 1e-7)
        far = max(furthest*1.05, near*2)
        cam = dict(projection='perspective', center=center.tolist(), size=[options.size]*2,
                   rotation_xyz_degrees=orientation, distance=distance, focal_pixels=focal,
                   fov_degrees=float(np.degrees(2*np.arctan(options.size/(2*focal)))),
                   scale=focal/distance, cx=options.size/2, cy=options.size/2,
                   near=near, far=far)
        inspection_id = 'inspect_' + digest(dict(source=self.source_key, revision=self.revision,
                                                names=self.part_names, name_sources=self.name_sources,
                                                controls=self.controls, review_colors=self.review_colors, options=options.model_dump(),
                                                contract='orbit_inspection_v4_raster_self_visible_controls'))[:24]
        folder = self.output / inspection_id
        if (folder / 'manifest.json').is_file():
            return self._record(inspection_id)['public']
        return self.render_fixed(inspection_id, cam, selected, shown, options.model_dump())

    def render_fixed(self, inspection_id, cam, selected, shown, options):
        """Internal rendering entry: preserve every camera parameter for before/after."""
        self.verify()
        folder = self.output / inspection_id
        folder.mkdir(parents=True, exist_ok=True)
        row = render({p:self.meshes[p] for p in shown}, cam)
        for mode in (() if self.review_colors is not None else ('textured', 'clay')):
            row[mode].save(folder / f'{mode}.png')
        if self.review_colors is not None:
            from ..render.part_colors import colored_clay
            row['part_colored']=colored_clay(row,self.review_colors)
            row['part_colored'].save(folder/'part_colored.png')
        np.savez_compressed(folder / 'surface.npz', face_ids=row['face_ids'], owners=row['owners'], barycentric=row['barycentric'])
        modes=('part_colored',) if self.review_colors is not None else ('textured','clay')
        views = dict(inspection={m:str(folder / f'{m}.png') for m in modes})
        ownership = self._ownership_images(row['owners'], shown, folder) if self.review_colors is None else None
        if self.review_colors is None:
            views['inspection'].update({m:str(folder/f'{m}.png') for m in ('part_ownership', 'part_labels')})
        controls = []
        if options.get('show_controls', True):
            overlay = row[modes[0]].convert('RGB'); draw = ImageDraw.Draw(overlay)
            for part in selected:
                catalog = self.controls.get(part, [])
                visible, pixels = self_visible(self.meshes[part], catalog, cam,
                    face_ids=row['face_ids'] if shown==[part] else None)
                for control, pixel, show in zip(catalog, pixels, visible):
                    if not show:continue
                    inside = bool(np.isfinite(pixel).all() and np.all(pixel >= 0) and np.all(pixel < cam['size']))
                    controls.append(dict(part_id=part, id=control['id'], pixel=pixel.tolist(), in_crop=inside, visibility='self_visible'))
                    if inside:
                        x,y = pixel; draw.ellipse((x-3,y-3,x+3,y+3), fill='cyan')
                        draw.text((x+4,y), f'{part}:{control["id"]}', fill='cyan', stroke_width=1, stroke_fill='black')
            if controls:
                overlay.save(folder / 'controls.png'); views['inspection']['controls'] = str(folder / 'controls.png')
        result = dict(inspection_id=inspection_id, revision=self.revision, views=views, camera=cam,
                      part_id_to_name=dict(self.part_names), part_ownership=ownership,
                      framed_parts=selected, shown_parts=shown, hidden_parts=[p for p in self.meshes if p not in shown],
                      context=options['context'], controls=controls, size=cam['size'],
                      near_clipped_parts=[p for p in shown if perspective(cam) and np.min(cam['distance'] -
                          (self.meshes[p].vertices-np.asarray(cam.get('center', [0,0,0]))) @ rotation(cam)[2]) < cam.get('near',.01)],
                      reference_available=False, coordinate_contract='Pixels refer to this individual original-size render. '
                      'Use inspection_id + pixel to focus on a visible surface. Self-occluded controls are omitted; '
                      'other parts can still occlude the displayed controls, so labels do not prove full-scene visibility.')
        if self.review_colors is not None:
            result.pop('part_ownership')
            result.update(penetration_review_mode='part_colored_only_v1',part_color_legend=self.review_colors)
        self.verify()
        hashes = {p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name != 'manifest.json'}
        write(folder / 'manifest.json', dict(source_key=self.source_key, revision=self.revision,
                                            options=options, public=result, hashes=hashes))
        return result


def bound_inspector(store, request_id):
    """Resolve and validate the immutable scene belonging to a pending request."""
    from .engine import pending
    from .assembly_runtime import runtime
    allowed = {'assembly_fit_adjust', 'assembly_deform_step'}
    record = next((r for r in pending(store) if r['id'] == request_id), None)
    if record is None or record['kind'] not in allowed:
        raise ValueError('New-camera inspection requires a pending assembly/deformation review')
    state = store.state(); c = record['context']
    if record.get('graph_sha256') != state.get('graph_sha256'):
        raise ValueError('Stale graph request')
    if sha(store.request_path(request_id) / 'request.json') != record['request_sha256']:
        raise ValueError('Request changed')
    if record['kind']=='assembly_fit_adjust':
        live=state.get('visual_fits',{}).get(c['owner'])
        if live is None or digest(live)!=c['stage_token']:raise ValueError('Stale visual fit scene')
        sources=c['paths']
        if c.get('render_scope'):
            shown=set(c['render_scope']['shown_parts'])
            sources={p:f for p,f in sources.items() if p in shown}
    else:
        from .visual_deformation import _token
        live = state.get('visual_deformations', {}).get(c['owner'])
        if live is None or _token(live) != c['stage_token']:
            raise ValueError('Stale deformation scene revision')
        sources = c['paths']
    sources = {p:str((store.root / f).resolve()) for p,f in sources.items()}
    hashes = {p:sha(f) for p,f in sources.items()}
    expected = {str((store.root / path).resolve()): checksum
                for path,checksum in c.get('input_hashes', {}).items()}
    if any(expected.get(path) != hashes[part] for part,path in sources.items()):
        raise ValueError('Inspection candidate changed from the pending request')
    def verify():
        if any(sha(sources[p]) != checksum for p,checksum in hashes.items()):
            raise ValueError('Inspection candidate changed')
    revision = c.get('scene_revision', 0)
    source_key = digest(dict(request=request_id, sources=hashes))
    from .agent_context import graph_data, redact_text
    graph = graph_data(store, c)
    names = {n['id']:redact_text(n['name']) for n in graph.get('nodes', [])
             if n.get('id') in sources and n.get('name')}
    # Deformation contexts already carry identity for the active endpoint(s).
    local_parts = c.get('parts', [])
    if isinstance(local_parts, dict):local_parts = local_parts.values()
    for node in local_parts:
        if isinstance(node, dict) and node.get('id') in sources and node.get('name'):
            names.setdefault(node['id'], redact_text(node['name']))
    inspectors = getattr(store, '_deformation_inspectors', {})
    store._deformation_inspectors = inspectors
    review_colors=None
    if c.get('penetration_review_mode')=='part_colored_only_v1':
        review_colors=c['scene']['part_colors']
    cache_key = (source_key, revision, digest(names), digest(review_colors))
    if cache_key not in inspectors:
        from .visual_deformation import _rows
        resident = runtime(store)
        meshes = {p:resident.restore(p,f) for p,f in sources.items()}
        controls = {p:_rows(store,p) for p in meshes}
        inspectors.clear()
        inspectors[cache_key] = DeformationInspector(meshes, store.path('checks/deformation_inspection') / request_id,
            source_key=source_key, revision=revision, controls=controls, verify=verify, part_names=names,
            review_colors=review_colors)
    return inspectors[cache_key], record


def inspect_deformation(store, request_id, part_ids=None, camera=None, context='full_scene', size=1024,
                        focus=None, expected_revision=None, show_controls=True):
    """Live request adapter; only assembly/deformation inspection scopes allowed."""
    from .engine import pending, run_task
    inspector, _ = bound_inspector(store, request_id)
    result = inspector.inspect(part_ids=part_ids, camera=camera or {}, context=context, size=size, focus=focus,
                               expected_revision=expected_revision, show_controls=show_controls)
    inspection_id = result['inspection_id']
    result = dict(result, request_id=request_id)
    fp = digest(dict(source=inspector.source_key, result=result))
    def register(out):
        write(out/'inspection.json', result)
        return [out/'inspection.json', *(inspector.output / inspection_id).glob('*')], result
    registered = run_task(store, 'deformation_inspection:'+request_id+':'+inspection_id, fp, register)
    if not any(r['id']==request_id for r in pending(store)):
        raise ValueError('Inspection request is no longer pending')
    return registered
