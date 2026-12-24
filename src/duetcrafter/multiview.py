"""Centered model inputs, fixed-reference placements, and native preprocessing."""
from typing import Literal
import numpy as np
from pydantic import Field, model_validator
from .schemas import Model

View = Literal['front', 'back', 'left', 'right']
VIEWS = ('front', 'back', 'left', 'right')
SUBJECT_VIEW_CONVENTION = 'subject_sides_forward_left_right_v1'
ENGINE_VIEW_CONVENTION = 'front_plus_z_left_minus_x_v1'
ENGINE_TO_SUBJECT_VIEW = dict(front='front', back='back', left='right', right='left')


def whole_reference_for_engine(value):
    """Adapt new whole-object panels, leaving legacy/imported references untouched.

    Engine left observes from -X: a +Z forward vector projects image-right.
    New generation left points forward image-left. Map paths and pixel frames
    together at this boundary; never reflect pixels or rename part/model views.
    """
    if value.get('view_convention') != SUBJECT_VIEW_CONVENTION:
        return value
    return dict(value,
        views={v: value['views'][source] for v, source in ENGINE_TO_SUBJECT_VIEW.items()},
        frames={v: value['frames'][source] for v, source in ENGINE_TO_SUBJECT_VIEW.items()},
        view_convention=ENGINE_VIEW_CONVENTION,
        source_view_convention=SUBJECT_VIEW_CONVENTION,
        engine_to_source_view=dict(ENGINE_TO_SUBJECT_VIEW))


class LandmarkMatch(Model):
    name: str = Field(min_length=1)
    source: list[float] = Field(min_length=2,max_length=2)
    target: list[float] = Field(min_length=2,max_length=2)
    confidence: float = Field(gt=0,le=1)
    visibility: Literal['visible','inferred','occluded'] = 'visible'
    role: Literal['fit','check'] = 'fit'
    observations: str = Field(min_length=1)

    @model_validator(mode='after')
    def finite(self):
        if not np.isfinite([*self.source,*self.target]).all():raise ValueError('Finite pixel keypoints required')
        return self


class ContourMatch(Model):
    name: str = Field(min_length=1)
    source: list[list[float]] = Field(min_length=2)
    target: list[list[float]] = Field(min_length=2)
    confidence: float = Field(gt=0,le=1)
    observations: str = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        for curve in (self.source,self.target):
            a=np.asarray(curve,float)
            if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all():raise ValueError('Finite 2D contour points required')
            if np.linalg.norm(np.diff(a,axis=0),axis=1).sum()<1e-6:raise ValueError('Contour must have positive length')
        return self


class ViewRegistration(Model):
    status: Literal['matched','unobservable']
    landmarks: list[LandmarkMatch] = Field(default_factory=list,max_length=32)
    observations: list[str] = Field(min_length=1)
    contours: list[ContourMatch] = Field(default_factory=list,max_length=16)
    visible_regions: list[list[list[float]]] = Field(default_factory=list)

    @model_validator(mode='after')
    def unique(self):
        if len({p.name for p in self.landmarks})!=len(self.landmarks):raise ValueError('Keypoint names must be unique per view')
        if len({p.name for p in self.contours})!=len(self.contours):raise ValueError('Contour names must be unique per view')
        for polygon in self.visible_regions:
            a=np.asarray(polygon,float)
            if a.ndim!=2 or a.shape[1]!=2 or len(a)<3 or not np.isfinite(a).all():raise ValueError('Visible regions require finite polygons')
        return self


class ViewFrame(Model):
    cx: float
    cy: float
    scale: float = Field(gt=0, description='Original pixels per normalized world unit')
    calibrated: Literal[False] = False


class PartView(Model):
    visibility: Literal['visible','partially_visible','hidden'] | None = None
    image: str
    image_box: list[float]
    cropped_image: str | None = None
    placed_image: str | None = None
    placement: 'ViewPlacement | None' = None
    overlay: str | None = None
    comparison: str | None = None
    preprocessing: str | None = None
    conditioning_source: str | None = None  # canonical node for shared geometry
    reference_keypoints: dict[str,list[float]] = Field(default_factory=dict)
    reference_contours: dict[str,list[list[float]]] = Field(default_factory=dict)
    reference_visible_regions: list[list[list[float]]] = Field(default_factory=list)
    registration: ViewRegistration | None = None

    @model_validator(mode='after')
    def valid(self):
        box=np.asarray(self.image_box,float)
        if box.shape!=(4,) or not np.isfinite(box).all() or (box[:2]<0).any() or (box[2:]<=box[:2]).any():
            raise ValueError('image_box must contain positive original-pixel bounds')
        for point in self.reference_keypoints.values():
            if len(point)!=2 or not np.isfinite(point).all():raise ValueError('Finite reference pixel keypoints required')
        return self


class ViewPlacement(Model):
    method: Literal['agent_similarity','keypoint_fit','box_fit','original_canvas']
    source_size: list[int] = Field(min_length=2,max_length=2)
    source_alpha_box: list[int] = Field(min_length=4,max_length=4)
    target_size: list[int] = Field(min_length=2,max_length=2)
    target_box: list[float] = Field(min_length=4,max_length=4)
    scale: float = Field(gt=0)
    image_to_reference: list[list[float]]
    reference_to_image: list[list[float]]
    rotation_degrees: float = 0.
    landmark_errors: dict[str,float] = Field(default_factory=dict)
    inliers: list[str] = Field(default_factory=list)
    ignored: list[str] = Field(default_factory=list)
    rms_error: float | None = None
    max_error: float | None = None
    registration_passed: bool | None = None
    normalized_rms_error: float | None = None
    normalized_max_error: float | None = None
    effective_max_error: float | None = None
    landmark_coverage: float | None = None
    fit_point_count: int = 0
    check_point_count: int = 0
    failure_reasons: list[str] = Field(default_factory=list)
    contour_errors: dict[str,float] = Field(default_factory=dict)
    refinement: dict = Field(default_factory=dict)
    alpha_cleanup: dict = Field(default_factory=dict)

    @model_validator(mode='after')
    def uniform(self):
        forward=np.asarray(self.image_to_reference,float);inverse=np.asarray(self.reference_to_image,float)
        if (forward.shape!=(3,3) or inverse.shape!=(3,3) or not np.isfinite(forward).all()
            or not np.isfinite(inverse).all() or not np.allclose(forward@inverse,np.eye(3),atol=1e-8)
            or not np.allclose(forward[:2,:2].T@forward[:2,:2],np.eye(2)*self.scale**2)
            or np.linalg.det(forward[:2,:2])<=0 or not np.allclose(forward[2],[0,0,1])):
            raise ValueError('Placement requires an invertible uniform similarity transform without reflection or shear')
        if self.method not in ('keypoint_fit','agent_similarity') and not np.allclose(forward[:2,:2],np.eye(2)*self.scale):
            raise ValueError('Legacy box placement does not rotate')
        if min(*self.source_size,*self.target_size)<=0:raise ValueError('Positive canvas dimensions required')
        return self


PartView.model_rebuild()


def four_keys(value):
    if set(value)!=set(VIEWS):
        raise ValueError('Exactly front/back/left/right are required')
    return value
