"""Versioned contracts. All image coordinates use top-left pixel coordinates."""
from __future__ import annotations
import re
from typing import Literal
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator


class Model(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class Primitive(Model):
    kind: Literal['box', 'sphere', 'cylinder', 'torus']
    size: list[float] = Field(default_factory=lambda: [1., 1., 1.])
    translation: list[float] = Field(default_factory=lambda: [0., 0., 0.])
    rotation: list[float] = Field(default_factory=lambda: [0., 0., 0.])
    color: list[int] = Field(default_factory=lambda: [190, 190, 190, 255])

    @model_validator(mode='after')
    def check(self):
        if any(len(x) != 3 for x in (self.size, self.translation, self.rotation)):
            raise ValueError('Primitive size/translation/rotation must have 3 entries')
        if any(x <= 0 for x in self.size):
            raise ValueError('Primitive sizes must be positive')
        if len(self.color) != 4 or any(x < 0 or x > 255 for x in self.color):
            raise ValueError('color must be RGBA bytes')
        if self.kind == 'torus' and self.size[0] <= self.size[1]:
            raise ValueError('Torus major radius must exceed minor radius')
        return self


class Part(Model):
    id: str
    name: str
    generation_orientation: Literal['standard', 'hair_reverse_xz'] = 'standard'
    bbox: list[float]  # visible reference region, x0,y0,x1,y1
    image: str | None = None
    mesh: str | None = None
    textured_mesh: str | None = None
    backend: Literal['step1x', 'recipe', 'procedural_python', 'asset'] = 'step1x'
    model_views: dict[Literal['front','back','left','right'], str] = Field(default_factory=dict)
    model_view_sheet: str | None = None
    recipe: list[Primitive] = Field(default_factory=list)
    procedural: dict | None = None  # Frozen Python program, parameters and execution provenance.
    transform: list[list[float]] | None = None  # local mesh -> normalized scene, +Z faces camera
    rotation: list[float] = Field(default_factory=lambda: [0., 0., 0.])
    depth: float = 0.0
    requirements: list[str] = Field(default_factory=list)
    visible_regions: list[list[float]] = Field(default_factory=list)  # normalized original UV rectangles
    provenance: str = ''

    @field_validator('id')
    @classmethod
    def valid_id(cls, value):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', value):
            raise ValueError('Invalid part ID')
        return value

    @model_validator(mode='after')
    def check(self):
        if self.backend == 'step1x':
            from .harness.hair_orientation import HAIR, is_hair_label
            if is_hair_label(self.id) or is_hair_label(self.name):
                self.generation_orientation = HAIR
        if len(self.bbox) != 4 or self.bbox[2] <= self.bbox[0] or self.bbox[3] <= self.bbox[1]:
            raise ValueError('bbox must have positive area')
        if len(self.rotation) != 3:
            raise ValueError('rotation must have 3 entries')
        if self.backend == 'recipe' and not self.recipe:
            raise ValueError('recipe backend requires primitives')
        if self.backend == 'asset' and not self.mesh:
            raise ValueError('asset backend requires mesh')
        if self.transform is not None:
            a = np.asarray(self.transform)
            if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], [0, 0, 0, 1]):
                raise ValueError('Expected finite affine 4x4 transform')
            if np.linalg.det(a[:3, :3]) <= 1e-12:
                raise ValueError('Singular or mirrored transforms are not accepted')
        for r in self.visible_regions:
            if len(r) != 4 or not all(0 <= x <= 1 for x in r) or r[2] <= r[0] or r[3] <= r[1]:
                raise ValueError('visible_regions must be normalized positive UV rectangles')
        return self


class Relation(Model):
    source: str
    target: str
    kind: Literal['attached_to', 'fit', 'occludes', 'inside', 'independent']
    allow_intersection: bool = False
    anchor_uv: list[float] | None = None
    confidence: float = Field(default=1., ge=0, le=1)
    note: str = ''

    @field_validator('anchor_uv')
    @classmethod
    def valid_anchor(cls, value):
        if value is not None and len(value) != 2:
            raise ValueError('anchor_uv must have two coordinates')
        return value


class Policy(Model):
    texture: bool = True
    visual_review: bool = True
    max_revisions: int = Field(default=3, ge=0, le=20)
    max_axis_ratio: float = Field(default=1.15, ge=1.)
    render_size: int = Field(default=640, ge=64, le=2048)
    renderer: Literal['cuda', 'cpu'] = 'cuda'
    image_size: int = Field(default=512, ge=64, le=2048)
    seed: int = 666
    mesh_resolution: int = 1024
    num_faces: int = Field(default=100000, ge=100)
    floater_area_ratio: float = Field(default=0.01, ge=0, le=1, allow_inf_nan=False)
    num_tokens: Literal[4096, 8192, 16384, 32768] = 4096


class SceneSpec(Model):
    schema_version: Literal[1] = 1
    name: str
    image_size: list[int]
    parts: list[Part] = Field(min_length=1)
    decomposition_order: list[str]
    relations: list[Relation] = Field(default_factory=list)
    policy: Policy = Field(default_factory=Policy)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def check(self):
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError('image_size must be width,height')
        ids = [p.id for p in self.parts]
        if len(set(ids)) != len(ids) or sorted(ids) != sorted(self.decomposition_order):
            raise ValueError('Unique part IDs and a complete decomposition_order are required')
        w, h = self.image_size
        for p in self.parts:
            x0,y0,x1,y1 = p.bbox
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                raise ValueError(f'{p.id}: bbox outside reference image')
        for r in self.relations:
            if r.source not in ids or r.target not in ids or r.source == r.target:
                raise ValueError('Relation references an unknown or identical part')
            if r.anchor_uv and not (0 <= r.anchor_uv[0] <= w and 0 <= r.anchor_uv[1] <= h):
                raise ValueError('Anchor outside reference')
        return self
