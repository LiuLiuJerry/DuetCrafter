"""Mesh-bound slot/hang contacts for the current graph assembly contract."""
from typing import Literal
import numpy as np
from pydantic import Field, StrictInt, model_validator
from .schemas import Model
from .multiview import View


class SurfacePoint(Model):
    face: StrictInt = Field(ge=0)
    barycentric: list[float] = Field(default_factory=lambda: [1/3]*3, min_length=3, max_length=3)

    @model_validator(mode='after')
    def valid(self):
        if min(self.barycentric)<0 or not np.isclose(sum(self.barycentric),1.,atol=1e-7):
            raise ValueError('Barycentric coordinates must be nonnegative and sum to one')
        return self


class Endpoint(Model):
    mesh_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    anchor: SurfacePoint
    tangent_anchor: SurfacePoint | None = None
    region_faces: list[StrictInt] = Field(min_length=1)
    # Local directions, transformed by the current world similarity matrix.
    axis: list[float] = Field(min_length=3,max_length=3)
    tangent: list[float] = Field(min_length=3,max_length=3)

    @model_validator(mode='after')
    def valid(self):
        if min(self.region_faces)<0 or len(set(self.region_faces))!=len(self.region_faces):
            raise ValueError('Region face IDs must be unique and nonnegative')
        if self.anchor.face not in self.region_faces:raise ValueError('Anchor must belong to its contact region')
        a,b=np.array(self.axis),np.array(self.tangent)
        if min(np.linalg.norm(a),np.linalg.norm(b))<1e-8 or np.linalg.norm(np.cross(a,b))/(np.linalg.norm(a)*np.linalg.norm(b))<.1:
            raise ValueError('Two independent local directions are required to constrain twist')
        return self


class Contact(Model):
    name: str = Field(min_length=1)
    parent: Endpoint
    child: Endpoint
    gap_min: float = Field(default=0.,ge=0,le=.2)
    gap_max: float = Field(default=.008,gt=0,le=.2)
    coverage_min: float = Field(default=.95,gt=0,le=1)
    max_angle_degrees: float = Field(default=15.,gt=0,le=45)
    axis_relation: Literal['parallel','opposed'] = 'parallel'

    @model_validator(mode='after')
    def valid(self):
        if self.gap_min>=self.gap_max:raise ValueError('Invalid contact distance interval')
        return self


class Exposure(Model):
    name: str = Field(min_length=1)
    side: Literal['parent','child']
    faces: list[StrictInt] = Field(min_length=1)
    # Only explicitly observable views; never infer a visibility label for hidden views.
    views: dict[View,Literal['visible','covered']]
    fraction: float = Field(default=.95,gt=0,le=1)

    @model_validator(mode='after')
    def valid(self):
        if not self.views or min(self.faces)<0 or len(set(self.faces))!=len(self.faces):
            raise ValueError('Exposure needs unique face IDs and observed reference views')
        return self


class CompleteSurfaceReview(Model):
    complete: Literal[True]
    surface_name: str = Field(min_length=1)
    boundary_description: str = Field(min_length=1)
    observations: str = Field(min_length=1)


class SlotInterface(Model):
    contact: str = Field(min_length=1)
    receiver: Literal['parent','child']
    # Complete actual surfaces are required for current slots.
    surface_mode: Literal['complete_surface'] = 'complete_surface'
    surface_reviews: dict[Literal['parent','child'],CompleteSurfaceReview] = Field(default_factory=dict)
    parent_loop: list[SurfacePoint] = Field(default_factory=list)
    child_loop: list[SurfacePoint] = Field(default_factory=list)
    # Signed inward offset of the inserted section, relative to receiver diameter.
    # Zero is a butt join. Numeric depth is selected only from actual mesh evidence.
    depth_ratio: float = Field(default=0.,ge=0,le=1)
    observations: str = Field(min_length=1)

    @model_validator(mode='after')
    def surface_contract(self):
        if set(self.surface_reviews)!={'parent','child'}:
            raise ValueError('Complete slot surfaces require both complete-surface visual reviews')
        return self


class Connection(Model):
    id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')
    parent: str
    child: str
    kind: Literal['slot','hang']
    slot: SlotInterface | None = None
    contacts: list[Contact] = Field(min_length=1)
    exposure: list[Exposure] = Field(default_factory=list)
    overlap_policy: Literal['contact_regions'] = 'contact_regions'
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        if self.parent==self.child:raise ValueError('Self connection')
        if len({c.name for c in self.contacts})!=len(self.contacts):raise ValueError('Duplicate contact names')
        if (self.kind=='slot') != (self.slot is not None):
            raise ValueError('slot requires cross-section interface evidence; other types forbid it')
        if self.slot and self.slot.contact not in {c.name for c in self.contacts}:
            raise ValueError('slot interface must name an annotated contact')
        if self.slot and self.slot.surface_mode=='complete_surface' and len(self.contacts)!=1:
            raise ValueError('Complete slot requires exactly one paired full surface contact')
        if self.slot and self.slot.surface_mode=='complete_surface' and self.overlap_policy!='contact_regions':
            raise ValueError('Complete slot surfaces require paired contact_regions overlap policy')
        if self.kind=='hang' and any(c.gap_max>=.01 for c in self.contacts):
            raise ValueError('Attachment/contact gap must remain strictly below 0.01')
        if any(not x.strip() for x in self.observations):raise ValueError('Nonempty observations required')
        return self
