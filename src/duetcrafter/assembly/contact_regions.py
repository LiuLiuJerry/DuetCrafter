"""Back-project visible pixel polygons on exact mesh surface maps."""
from pathlib import Path
from typing import Literal, Annotated
import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field, model_validator
from ..schemas import Model
from ..multiview import View, VIEWS
from ..connections import Connection, CompleteSurfaceReview

SourceView = Annotated[str, Field(pattern=r'^(front|back|left|right|contact_[0-9a-f]{24})$')]


class PixelPick(Model):
    source_view: SourceView
    source_pixel: list[float] = Field(min_length=2, max_length=2)

    @model_validator(mode='after')
    def finite(self):
        if not np.isfinite(self.source_pixel).all():
            raise ValueError('Finite source pixels required')
        return self


class RegionPolygon(Model):
    source_view: SourceView
    pixels: list[list[float]] = Field(min_length=3)
    observations: str = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        xy = np.asarray(self.pixels, dtype=float)
        if xy.shape != (len(self.pixels), 2) or not np.isfinite(xy).all():
            raise ValueError('Region polygon requires finite 2D pixels')
        area = abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], 1))) / 2
        if area < .5 or len({tuple(p) for p in self.pixels}) != len(self.pixels):
            raise ValueError('Region polygon must have distinct vertices and positive pixel area')
        return self


class PixelEndpoint(Model):
    regions: list[RegionPolygon] = Field(min_length=1)
    anchor: PixelPick
    face_on_view: SourceView | None = None
    face_on_observations: str | None = Field(default=None,min_length=1)
    # The anchor face supplies its actual outward normal. This second surface
    # pick supplies a directed tangent after projection into that tangent plane.
    tangent: PixelPick


class PixelContact(Model):
    name: str = Field(min_length=1)
    parent: PixelEndpoint
    child: PixelEndpoint
    gap_min: float = Field(default=0., ge=0, le=.2)
    gap_max: float = Field(default=.008, gt=0, le=.2)
    coverage_min: float = Field(default=.95, gt=0, le=1)
    max_angle_degrees: float = Field(default=15., gt=0, le=45)
    axis_relation: Literal['parallel', 'opposed'] = 'opposed'


class PixelExposure(Model):
    name: str = Field(min_length=1)
    side: Literal['parent', 'child']
    regions: list[RegionPolygon] = Field(min_length=1)
    views: dict[View, Literal['visible', 'covered']]
    fraction: float = Field(default=.95, gt=0, le=1)


class PixelSlotInterface(Model):
    contact: str = Field(min_length=1)
    receiver: Literal['parent','child']
    surface_mode: Literal['complete_surface'] = 'complete_surface'
    surface_reviews: dict[Literal['parent','child'],CompleteSurfaceReview] = Field(default_factory=dict)
    parent_loop: list[PixelPick] = Field(default_factory=list)
    child_loop: list[PixelPick] = Field(default_factory=list)
    depth_ratio: float = Field(default=0.,ge=0,le=1)
    observations: str = Field(min_length=1)

    @model_validator(mode='after')
    def surface_contract(self):
        if set(self.surface_reviews)!={'parent','child'}:
            raise ValueError('Complete slot surfaces require both complete-surface visual reviews')
        return self


class PixelConnection(Model):
    id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')
    parent: str
    child: str
    kind: Literal['slot','hang']
    slot: PixelSlotInterface | None = None
    contacts: list[PixelContact] = Field(min_length=1)
    exposure: list[PixelExposure] = Field(default_factory=list)
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def paired_complete_surface(self):
        if self.kind=='slot' and self.slot and self.slot.surface_mode=='complete_surface':
            if len(self.contacts)!=1 or self.contacts[0].name!=self.slot.contact:
                raise ValueError('Complete slot requires exactly one named paired full surface contact')
        return self


class ContactRegionAnnotations(Model):
    basis_fingerprint: str
    status: Literal['annotated', 'unresolved'] = 'annotated'
    connections: list[PixelConnection] = Field(default_factory=list)
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        if (self.status == 'annotated') != bool(self.connections):
            raise ValueError('Annotated requires connections; unresolved must not invent regions')
        if any(not x.strip() for x in self.observations):
            raise ValueError('Nonempty observations required')
        return self


class SurfaceMaps:
    def __init__(self, mesh, evidence):
        self.mesh, self.evidence, self.maps = mesh, evidence, {}

    def get(self, view):
        if view not in self.maps:
            if view not in self.evidence['surface_maps'] or view not in self.evidence['annotation_views']:
                raise ValueError('Source view was not rendered for this contact endpoint and request')
            path = self.evidence['surface_maps'][view]
            with np.load(path, allow_pickle=False) as data:
                m = {k: data[k] for k in ('face_ids', 'barycentric')}
            with Image.open(self.evidence['annotation_views'][view]) as image:
                if m['face_ids'].shape != (image.height, image.width):
                    raise ValueError('Surface map and annotation image grids differ')
            if m['barycentric'].shape != (*m['face_ids'].shape, 3):
                raise ValueError('Invalid barycentric raster')
            if np.any(m['face_ids'] >= len(self.mesh.faces)) or np.any(m['face_ids'] < -1):
                raise ValueError('Surface map does not index this mesh')
            self.maps[view] = m
        return self.maps[view]

    def point(self, pick):
        m = self.get(pick.source_view)
        x, y = np.floor(pick.source_pixel).astype(int)
        h, w = m['face_ids'].shape
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError('Source pixel outside original annotation render')
        face = int(m['face_ids'][y, x])
        if face < 0:
            raise ValueError('Contact source pixel is background, not a mesh surface')
        bary = m['barycentric'][y, x].astype(float)
        if not np.isfinite(bary).all() or min(bary) < -1e-6 or not np.isclose(sum(bary), 1., atol=1e-6):
            raise ValueError('Invalid surface barycentric coordinates')
        bary = np.maximum(bary, 0); bary /= sum(bary)
        point = bary @ self.mesh.triangles[face]
        return dict(face=face, barycentric=bary.tolist()), point

    def region(self, polygons):
        faces = set()
        for polygon in polygons:
            m = self.get(polygon.source_view); h, w = m['face_ids'].shape
            xy = np.asarray(polygon.pixels)
            if np.any(xy < 0) or np.any(xy > [w, h]):
                raise ValueError('Region polygon outside original annotation render')
            mask = Image.new('1', (w, h)); ImageDraw.Draw(mask).polygon([tuple(p) for p in xy], fill=1)
            ids = m['face_ids'][np.asarray(mask, dtype=bool)]
            visible = np.unique(ids[ids >= 0])
            if not len(visible):
                raise ValueError('Contact polygon contains only background')
            faces.update(map(int, visible))
        return sorted(faces)

    def endpoint(self, endpoint, mesh_hash):
        region = self.region(endpoint.regions)
        anchor, point = self.point(endpoint.anchor)
        tangent_anchor, tangent_point = self.point(endpoint.tangent)
        if anchor['face'] not in region:
            raise ValueError('Contact anchor must lie on its back-projected region')
        normal = self.mesh.face_normals[anchor['face']]
        tangent = tangent_point - point
        tangent -= np.dot(tangent, normal) * normal
        if np.linalg.norm(normal) < .5 or np.linalg.norm(tangent) < max(self.mesh.extents) * 1e-6:
            raise ValueError('Contact tangent surface pick is degenerate')
        tangent /= np.linalg.norm(tangent)
        return dict(mesh_sha256=mesh_hash, anchor=anchor, tangent_anchor=tangent_anchor, region_faces=region,
                    axis=normal.tolist(), tangent=tangent.tolist())


def resolve_connections(value, meshes, evidence, hashes, *, component_audit=None):
    maps = {p: SurfaceMaps(m, evidence[p]) for p, m in meshes.items()}
    result = []
    for connection in value.connections:
        raw = connection.model_dump()
        for index, contact in enumerate(connection.contacts):
            for side in ('parent', 'child'):
                part = getattr(connection, side)
                raw['contacts'][index][side] = maps[part].endpoint(getattr(contact, side), hashes[part])
        if connection.slot:
            for side in ('parent','child'):
                raw['slot'][side+'_loop']=[maps[getattr(connection,side)].point(p)[0] for p in getattr(connection.slot,side+'_loop')]
        for index, exposure in enumerate(connection.exposure):
            item = raw['exposure'][index]; item.pop('regions')
            item['faces'] = maps[getattr(connection, exposure.side)].region(exposure.regions)
        raw.update(overlap_policy='contact_regions')
        result.append(Connection.model_validate(raw))
    from .contact_components import filter_contact_regions
    result, audit = filter_contact_regions(result, meshes)
    if component_audit is not None:component_audit.extend(audit)
    return result


def region_previews(connections, evidence, directory):
    """Show selected actual faces on the annotation renders, with real occlusion."""
    from ..render.views import four_view_sheet
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    regions = {part: [] for part in evidence}
    for connection in connections:
        for contact in connection.contacts:
            for side in ('parent', 'child'):
                part = getattr(connection, side)
                regions.setdefault(part, []).append((connection.id+'/'+contact.name, getattr(contact, side).region_faces))
        for exposure in connection.exposure:
            part = getattr(connection, exposure.side)
            regions.setdefault(part, []).append((connection.id+'/exposure/'+exposure.name, exposure.faces))
    colors = [(255, 70, 70), (0, 190, 230), (240, 170, 0), (150, 60, 240), (20, 200, 90)]
    outputs = {}
    for part, patches in regions.items():
        paths = []
        view_names = list(evidence[part]['annotation_views'])
        for view in view_names:
            im = Image.open(evidence[part]['annotation_views'][view]).convert('RGBA')
            rgba = np.array(im)
            with np.load(evidence[part]['surface_maps'][view], allow_pickle=False) as data:
                faces = data['face_ids']
            for index, (_, ids) in enumerate(patches):
                mask = np.isin(faces, ids)
                rgba[mask, :3] = (.35*rgba[mask, :3] + .65*np.array(colors[index % len(colors)])).astype('uint8')
            tile = Image.new('RGB', (im.width, im.height+24+16*len(patches)), 'white')
            marked = Image.fromarray(rgba); tile.paste(marked, (0, 0), marked)
            draw = ImageDraw.Draw(tile); draw.text((4, im.height+3), part+' / '+view+' / visible faces only', fill='black')
            for index, (name, _) in enumerate(patches):
                draw.text((4, im.height+23+16*index), name, fill=colors[index % len(colors)])
            path = directory/f'{part}_{view}.png'; tile.save(path); paths.append(path)
        collage = directory/f'{part}_four_views.png'
        views = dict(zip(view_names, map(str, paths)))
        order = evidence[part].get('preview_view_order',
            [v for v in VIEWS if v in views]+[v for v in view_names if v not in VIEWS])
        latest = order[-4:]
        four_view_sheet([views[v] for v in latest], latest, collage)
        outputs[part] = dict(views=views, four_views=str(collage), four_view_ids=latest,
            cameras={v:evidence[part]['cameras'][v] for v in latest},
            source_images={v:evidence[part]['annotation_views'][v] for v in latest},
            selection='latest_four_distinct_views_per_endpoint', annotated=bool(patches))
    return outputs
