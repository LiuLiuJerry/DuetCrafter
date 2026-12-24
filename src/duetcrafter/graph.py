"""Graph-first contracts: one rooted mounting tree in normalized model coordinates."""
from typing import Literal
import numpy as np
from pydantic import AliasChoices, Field, model_validator, StrictBool
from .schemas import Model, Part, Policy, Primitive
from .multiview import View, ViewFrame, PartView, VIEWS
from .pipeline import (ArapMode, ClassicReviewConfig, DecompositionLevel, Pipeline, RequiredContactRegions, ScaleRange,
                       FACE_ON_LIMIT_DEGREES, FIT_MAX_AXIS_RATIO, FIT_SCALE_RANGE, SLOT_SCALE_RANGE)


class GraphPolicy(ClassicReviewConfig):
    agent_model: str | None = None
    pipeline_mode: Literal['classic', 'lightweight'] = 'classic'
    arap_mode: ArapMode = 'image_annotation'
    require_contact_region: RequiredContactRegions = Field(default_factory=RequiredContactRegions)
    pipeline: Pipeline = Field(default_factory=Pipeline)
    decomposition_level: DecompositionLevel | None = None
    part_image_prompt: Literal['description_first_v1', 'legacy'] = 'description_first_v1'
    quality_failure: Literal['continue', 'stop'] = 'continue'
    merge_checks: bool = True
    assembly_pipeline: Literal['landmark_regions'] = 'landmark_regions'
    mesh_face_limit: int = Field(default=100000, ge=100, description='Pre-texture geometry and final texture triangle cap; new landmark-region runs')
    assembly_batch_size: int = Field(default=1, ge=1, le=8,
        description='Concurrent independent classic poses or contact requests.')
    assembly_landmark_size: int = Field(default=512, ge=128, le=2048)
    assembly_translation_limit: float = Field(default=.2, gt=0, le=.5)
    slot_scale_range: ScaleRange = SLOT_SCALE_RANGE
    face_on_limit_degrees: float = Field(default=FACE_ON_LIMIT_DEGREES, strict=True, gt=0, le=90)
    fit_scale_range: ScaleRange = FIT_SCALE_RANGE
    fit_max_axis_ratio: float = Field(default=FIT_MAX_AXIS_RATIO, strict=True, ge=1)
    connection_workflow: Literal['visual_fit_soft_arap_v1'] = 'visual_fit_soft_arap_v1'
    assembly_visual_arap: bool = True
    assembly_contact_regions: StrictBool = Field(default=True,
        description='When false, retain the existing agent placement and skip contact-region annotation, automatic connection adjustment and its slot/hang follow-up. ARAP remains independently controlled.')
    assembly_camera_projection: Literal['perspective','orthographic'] = 'perspective'
    assembly_camera_fov: float = Field(default=30.,gt=1,lt=150)
    final_renderer: Literal['auto', 'blender_cycles', 'assembly'] = Field(default='auto',
        description='auto preserves the workflow default; assembly reuses the configured assembly raster backend, cameras and checked geometry for the final preview; blender_cycles explicitly requests studio rendering.')
    arap_iterations: int = Field(default=100,ge=1,le=200)
    arap_max_reprojection: float = Field(default=8.,gt=0,le=50)
    image_pipeline: Literal['multiview'] = 'multiview'
    max_view_generations: int = Field(default=3, strict=True, ge=1,
        validation_alias=AliasChoices('max_view_generations', 'part_view_max_regenerations'))
    part_image_max_concurrency: int = Field(default=5,ge=1,le=256,strict=True,
        description='Maximum independent canonical image sessions in flight; retries within a part remain sequential')
    stop_after: Literal['images', 'assembly'] = 'assembly'
    max_parts: int = Field(default=120, ge=1, le=256)
    procedural_timeout_seconds: int = Field(default=60,ge=1,le=600)
    max_mesh_regenerations: int = Field(default=2, ge=0, le=10)
    # Diagnostic alert thresholds do not replace visual review.
    min_iou: float = Field(default=.85, gt=0, le=1, description='Final silhouette IoU review-alert threshold, not an acceptance gate')
    min_front_box_iou: float = Field(default=.30, gt=0, le=1,
        description='Visible front box IoU diagnostic alert only.')
    front_size_tolerance: float = Field(default=.10, ge=0, lt=1,
        description='Maximum relative deviation of each visible width and height from the planned front box.')
    front_center_tolerance: float = Field(default=.20, ge=0, le=1,
        description='Maximum absolute front center offset per axis in units of reference width or height.')
    @model_validator(mode='before')
    @classmethod
    def front_defaults(cls, data):
        # A saved/explicit tolerance always wins over the pipeline default.
        if isinstance(data, dict) and data.get('pipeline_mode') == 'lightweight':
            return {'front_size_tolerance': .20, **data}
        return data

    connection_threshold: Literal[0.01] = .01
    surface_samples: int = Field(default=8192, ge=128, le=200000)
    model: Policy = Field(default_factory=Policy)


SHAPE_CLASS_DESCRIPTION = (
    'Use regular when predictable parameters faithfully capture the characteristic surface and silhouette. '
    'Prefer irregular for organic volumes, intricate compound curvature, sculpted transitions or natural drape. Favor native 3D if the characteristic surface is difficult to reconstruct reliably in code. '
    'Deformation permission and fit do not determine this choice.'
)


class GraphNode(Model):
    id: str
    group: str | None = None
    name: str = Field(min_length=1)
    generation_orientation: Literal['standard', 'hair_reverse_xz'] = 'standard'
    # Explicit physical metadata, not a heuristic based on the object's name.
    # Missing legacy metadata is conservative: rigid and no local deformation.
    physical_type: Literal['rigid', 'soft'] = 'rigid'
    deformable: StrictBool | None = Field(default=None, description='Only explicit true permits local ARAP; fit children are forced true when admitting a new plan')
    deformation_reason: str = ''
    cage: str | None = None  # Optional enclosing control mesh in source-mesh coordinates.
    size: list[float] | None = None
    bbox: list[float] | None = None  # Estimated during second planning; normalized world [-1,1].
    level: Literal['L0', 'L1', 'L2'] = 'L1'
    description: str = ''
    shape_class: Literal['regular','irregular'] = Field(default='irregular', description=SHAPE_CLASS_DESCRIPTION)
    shape_reason: str = ''
    procedural_reference: dict | None = None
    views: dict[View, PartView] = Field(default_factory=dict)
    bbox_source: Literal['agent', 'multiview_plan'] = 'agent'
    image: str | None = None
    image_four_views: str | None = None
    image_view_sheet: str | None = None  # Original PNG at actual resolution; reviewed quadrant views are resized to 518px.
    shared_image_source: dict | None = None  # Harness-owned canonical provenance; no member visual verdict.
    # Original, unnormalized image pixels; independent of assembly's 3D bbox.
    image_box: list[float] | None = None  # left,top,right,bottom; right/bottom exclusive
    image_box_source: Literal['agent', 'legacy_bbox'] = 'agent'
    visible_mask: str | None = None
    # Explicit assembly evaluation targets in the normalized camera frame.
    # These are original-image visible regions, not complete generated parts.
    assembly_visible_masks: dict[Literal['front', 'back', 'left', 'right'], str] = Field(default_factory=dict)
    visible_box: list[int] | None = None
    image_placement: Literal['alpha_fit', 'seed_canvas'] = 'alpha_fit'
    mesh: str | None = None
    textured_mesh: str | None = None
    backend: Literal['step1x', 'recipe', 'procedural_python', 'asset'] = 'step1x'
    recipe: list[Primitive] = Field(default_factory=list)
    procedural: dict | None = None  # Frozen Python program, parameters and execution provenance.
    requirements: list[str] = Field(default_factory=list)

    @property
    def can_deform(self):
        return self.deformable is True

    @model_validator(mode='after')
    def check(self):
        if self.backend == 'step1x':
            from .harness.hair_orientation import HAIR, is_hair_label
            if is_hair_label(self.id) or is_hair_label(self.name):
                self.generation_orientation = HAIR
        Part.valid_id(self.id)
        if self.backend=='recipe' and not self.recipe:raise ValueError('Recipe required')
        if self.backend=='asset' and not self.mesh:raise ValueError('Existing mesh required')
        if self.image_box is not None:
            b=np.asarray(self.image_box,dtype=float)
            if b.shape!=(4,) or not np.isfinite(b).all() or (b[:2]<0).any() or (b[2:]<=b[:2]).any():
                raise ValueError('image_box requires finite positive original-pixel bounds [left,top,right,bottom]')
        if self.bbox is None or self.size is None:
            if self.bbox is not None or self.size is not None:
                raise ValueError('bbox and size must be estimated together')
            return self
        if len(self.bbox)!=6 or len(self.size)!=3:
            raise ValueError('bbox requires [xmin,ymin,zmin,xmax,ymax,zmax]; size requires [w,h,d]')
        b=np.array(self.bbox);size=np.array(self.size)
        if not np.isfinite(b).all() or not np.isfinite(size).all():raise ValueError('Nonfinite bounds')
        if (np.abs(b)>1.000001).any() or (size<=0).any() or not np.allclose(b[3:]-b[:3],size,atol=1e-6):
            raise ValueError('bbox must be positive and within [-1,1]; size must equal bbox max-min')
        return self


class GraphEdge(Model):
    connection_type: Literal['fit','slot','hang']
    slot_receiver: Literal['parent','child'] | None = None
    parent: str
    child: str
    relation: str = Field(min_length=1)  # e.g. earring mounted on ear/head

    @model_validator(mode='after')
    def describe_fit(self):
        if (self.connection_type=='slot') != (self.slot_receiver is not None):
            raise ValueError('slot requires explicit slot_receiver; other types forbid it')
        if self.connection_type=='fit' and self.relation.strip().lower() in ('','fit','attach','surface_contact'):
            raise ValueError('Fit requires a semantic connection description in relation')
        return self


class GraphNeighbor(Model):
    """Undirected spatial adjacency, separate from the mounting tree.

    Coverage/clearance must never silently become an attach-distance target.
    Evidence is view-specific; inferred adjacency is not verified contact.
    """
    a: str
    b: str
    kind: Literal['coverage', 'contact', 'clearance']
    relation: str = Field(min_length=1)
    evidence: dict[View, str] = Field(min_length=1)
    certainty: Literal['observed', 'inferred']


class GraphNeighborsResponse(Model):
    neighbor_edges: list[GraphNeighbor]
    view_observations: dict[View, str]
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def four_views(self):
        if set(self.view_observations) != set(VIEWS) or any(not s.strip() for s in self.view_observations.values()):
            raise ValueError('Independent observations of all four reference views required')
        if any(not s.strip() for e in self.neighbor_edges for s in e.evidence.values()):
            raise ValueError('Nonempty neighbor evidence required')
        return self


class SymmetryGroup(Model):
    id: str
    members: list[str] = Field(min_length=2)
    canonical: str
    kind: Literal['identical', 'mirror'] = 'identical'
    axis: Literal['x', 'y', 'z'] = 'x'
    note: str = Field(min_length=1)

    @model_validator(mode='after')
    def check(self):
        Part.valid_id(self.id)
        if len(set(self.members))!=len(self.members) or self.canonical not in self.members:
            raise ValueError('Group needs unique members and a canonical member')
        if self.kind=='mirror' and len(self.members)!=2:
            raise ValueError('A mirror group requires exactly two members; use identical for repeated parts')
        return self


class AssemblyPrecedence(Model):
    """An observed layering dependency, separate from the mounting tree."""
    before: str = Field(min_length=1)
    after: str = Field(min_length=1)
    reason: str = Field(min_length=1, pattern=r'\S')


class PartGraph(Model):
    schema_version: Literal[1] = 1
    name: str = Field(min_length=1)
    root: str
    root_reason: Literal['innermost', 'largest']
    nodes: list[GraphNode] = Field(min_length=1)
    edges: list[GraphEdge]
    neighbor_edges: list[GraphNeighbor] = Field(default_factory=list)
    groups: list[SymmetryGroup] = Field(default_factory=list)
    build_order: list[str] = Field(default_factory=list)
    assembly_precedence: list[AssemblyPrecedence] = Field(default_factory=list)
    reference_views: dict[View, str] = Field(default_factory=dict)
    view_frames: dict[View, ViewFrame] = Field(default_factory=dict)

    @model_validator(mode='after')
    def tree(self):
        ids=[n.id for n in self.nodes]
        if len(set(ids))!=len(ids) or self.root not in ids:raise ValueError('Unique IDs and an actual root part required')
        membership={}
        if len({g.id for g in self.groups})!=len(self.groups):raise ValueError('Duplicate symmetry group IDs')
        for g in self.groups:
            for pid in g.members:
                if pid not in ids or pid in membership:raise ValueError('Unknown or multiply grouped part')
                membership[pid]=g.id
        if any(n.group!=membership.get(n.id) for n in self.nodes):
            raise ValueError('Node group must agree with groups membership')
        for group in self.groups:
            members=[n for n in self.nodes if n.id in group.members]
            if len({n.generation_orientation for n in members})!=1:
                raise ValueError('Shared group members must share generation orientation')
            if len({(n.physical_type,n.can_deform) for n in members})!=1:
                raise ValueError('Symmetry group members must share physical type and deformation permission')
        if len(self.edges)!=len(ids)-1:raise ValueError('A tree must have N-1 edges')
        parents={}
        for edge in self.edges:
            if edge.parent not in ids or edge.child not in ids or edge.parent==edge.child:
                raise ValueError('Unknown or self-referencing edge')
            if edge.child in parents:raise ValueError('A part may have only one mounting parent')
            parents[edge.child]=edge.parent
        if self.root in parents or set(parents)!=set(ids)-{self.root}:raise ValueError('Root must be the only parentless part')
        for node in ids:
            seen=set();current=node
            while current!=self.root:
                if current in seen or current not in parents:raise ValueError('Cycle or disconnected subtree')
                seen.add(current);current=parents[current]
        precedence=set()
        for constraint in self.assembly_precedence:
            pair=(constraint.before,constraint.after)
            if constraint.before==constraint.after or not set(pair)<=set(ids):
                raise ValueError('Assembly precedence requires distinct existing parts')
            if pair in precedence:raise ValueError('Duplicate assembly precedence')
            precedence.add(pair)
        if precedence and not self.build_order:
            raise ValueError('Assembly precedence requires an explicit build_order')
        if self.build_order:
            if len(self.build_order)!=len(ids) or set(self.build_order)!=set(ids):
                raise ValueError('build_order must contain every part exactly once')
            positions={pid:i for i,pid in enumerate(self.build_order)}
            if any(positions[e.parent]>=positions[e.child] for e in self.edges):
                raise ValueError('build_order requires every parent before its child')
            if any(positions[g.canonical]>positions[pid] for g in self.groups for pid in g.members):
                raise ValueError('Canonical group member must precede its copies')
            if any(positions[a]>=positions[b] for a,b in precedence):
                raise ValueError('build_order violates inner-to-outer assembly precedence')
        pairs={frozenset((e.parent,e.child)) for e in self.edges}
        for edge in self.neighbor_edges:
            pair=frozenset((edge.a,edge.b))
            if len(pair)!=2 or not pair <= set(ids):
                raise ValueError('Neighbor edge has unknown or identical endpoints')
            if pair in pairs:
                raise ValueError('Duplicate neighbor pair or redundant mounting edge')
            pairs.add(pair)
        return self

    def neighbor_ids(self, part, *, include_candidates=True):
        if part not in {n.id for n in self.nodes}:raise ValueError('Unknown part')
        pairs=[(e.parent,e.child) for e in self.edges]
        pairs += [(e.a,e.b) for e in self.neighbor_edges
                  if include_candidates or e.certainty=='observed']
        return sorted({p for pair in pairs if part in pair for p in pair}-{part})

    def assembly_order(self):
        if self.build_order:return list(self.build_order)
        order=[]
        def visit(node):
            order.append(node)
            for edge in self.edges:
                if edge.parent==node:visit(edge.child)
        visit(self.root)
        return order


def enforce_fit_deformable(graph):
    """Apply the current permission contract only when admitting a new graph.

    Reading frozen graphs never upgrades their metadata. Physical material type
    remains descriptive; fit requires local deformation permission on the child.
    """
    data=graph.model_dump()
    children={e.child for e in graph.edges if e.connection_type=='fit'}
    for node in data['nodes']:
        if node['id'] in children and node['deformable'] is not True:
            node['deformable']=True
            node['deformation_reason']=(node['deformation_reason']+'; ' if node['deformation_reason'] else '') + 'fit child: local ARAP permitted for visible penetration'
    return PartGraph.model_validate(data)
