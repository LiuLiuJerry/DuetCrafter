"""Versioned visual penetration regions and actual-surface control ownership.

Scene polygons are agent-provided visible evidence. Surface polygons are selected
on separate actual target-part renders. Coverage is annotation coverage only.
"""
from __future__ import annotations
from typing import Literal
import math
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, model_validator

VIEWS = ('front', 'back', 'left', 'right')
CONTRACT = 'visual_region_controls_v2'
REGION_CONTRACT = 'visual_region_motion_v3'
SUPPORTED_CONTRACTS = (CONTRACT, REGION_CONTRACT)


class Model(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class SceneEvidence(Model):
    id: str = Field(min_length=1)
    view: str = Field(min_length=1)
    polygon: list[list[float]] = Field(min_length=3)
    observations: str = Field(min_length=1)


class SurfacePatch(Model):
    id: str = Field(min_length=1)
    view: str = Field(min_length=1)
    role: Literal['core', 'transition'] = 'core'
    polygon: list[list[float]] = Field(min_length=3)
    evidence_ids: list[str] = Field(min_length=1)
    observations: str = Field(min_length=1)


class PenetrationRegion(Model):
    id: str = Field(min_length=1)
    part_id: str = Field(min_length=1)
    other_part_ids: list[str] = Field(min_length=1)
    verdict: Literal['visible_penetration', 'uncertain']
    scene_evidence: list[SceneEvidence] = Field(min_length=1)
    target_patches: list[SurfacePatch] = Field(min_length=1)
    observations: str = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        ids = [r.id for r in self.scene_evidence]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate scene evidence ID')
        if len({p.id for p in self.target_patches}) != len(self.target_patches):
            raise ValueError('Duplicate surface patch ID')
        if self.part_id in self.other_part_ids or len(set(self.other_part_ids)) != len(self.other_part_ids):
            raise ValueError('Penetration counterparts must be distinct other parts')
        if any(not set(p.evidence_ids) <= set(ids) for p in self.target_patches):
            raise ValueError('Surface patch refers to unknown scene evidence')
        if self.verdict == 'visible_penetration' and not any(p.role == 'core' for p in self.target_patches):
            raise ValueError('Confirmed penetration needs an actual target core surface patch')
        return self


class ProtectionRegion(Model):
    id: str = Field(min_length=1)
    view: str = Field(min_length=1)
    polygon: list[list[float]] = Field(min_length=3)
    observations: str = Field(min_length=1)


class PixelTarget(Model):
    view: str = Field(min_length=1)
    offset_pixel: list[float] = Field(min_length=2, max_length=2,
        description='[dx,dy] from this bound control point projected on the CURRENT mesh into this original-size view; +x right, +y down; [0,0] preserves this projection')


class ControlAnnotation(Model):
    id: str = Field(min_length=1)
    source_view: str | None = Field(default=None, min_length=1)
    source_pixel: list[float] | None = Field(default=None, min_length=2, max_length=2)
    feature: str | None = Field(default=None, min_length=1)
    region_ids: list[str] = Field(default_factory=list)
    mode: Literal['moving', 'fixed', 'free'] = 'free'
    targets: list[PixelTarget] = Field(default_factory=list)
    reason: str = Field(min_length=1)
    protection_ids: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def valid(self):
        source = (self.source_view, self.source_pixel, self.feature)
        if any(x is not None for x in source) and any(x is None for x in source):
            raise ValueError('New controls need source_view, source_pixel and feature together')
        if self.mode == 'moving':
            if len(self.targets) < 2 or len({t.view for t in self.targets}) != len(self.targets):
                raise ValueError('Moving points require >=2 distinct target views')
            if not self.region_ids:
                raise ValueError('Moving point needs a confirmed penetration region')
        elif self.targets:
            raise ValueError('Only moving points have targets')
        if self.mode == 'fixed' and not self.protection_ids:
            raise ValueError('Fixed point needs positive evidence of an already-fitted protected region')
        if self.mode != 'fixed' and self.protection_ids:
            raise ValueError('Protection references are only for fixed controls')
        return self


class MotionAnchor(Model):
    source_view: str = Field(min_length=1)
    source_pixel: list[float] = Field(min_length=2, max_length=2)
    targets: list[PixelTarget] = Field(min_length=2)
    reason: str = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        if len({t.view for t in self.targets}) != len(self.targets):
            raise ValueError('Motion anchors require distinct target views')
        return self


class RegionMotion(Model):
    region_id: str = Field(min_length=1)
    anchors: list[MotionAnchor] = Field(min_length=1, max_length=8)


class GlobalAlignmentReview(Model):
    decision: Literal['adequate_for_local_deformation', 'reposition_before_arap']
    view_observations: dict[str, str]
    observations: str = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        if set(self.view_observations) != set(VIEWS) or any(not s.strip() for s in self.view_observations.values()):
            raise ValueError('Global position/rotation/uniform-scale review needs all four views')
        return self


class CoveragePolicy(Model):
    short_side_fraction: float = Field(default=.25, ge=.1, le=.5)
    min_surface_spacing_pixels: float = Field(default=12, ge=1, le=100)
    max_surface_spacing_pixels: float = Field(default=60, ge=8, le=200)
    min_covered_cell_fraction: float = Field(default=.8, ge=.5, le=1)
    min_moving_per_core_patch: int = Field(default=4, ge=3, le=30)


class DeformationControlPlan(Model):
    version: Literal['visual_region_controls_v2', 'visual_region_motion_v3'] = CONTRACT
    candidate_fingerprint: str = Field(min_length=1)
    part_id: str = Field(min_length=1)
    global_alignment: GlobalAlignmentReview
    regions: list[PenetrationRegion] = Field(min_length=1)
    protection_regions: list[ProtectionRegion] = Field(default_factory=list)
    controls: list[ControlAnnotation] = Field(default_factory=list, max_length=512)
    motions: list[RegionMotion] = Field(default_factory=list)
    protection_review: str | None = None
    observations: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def valid(self):
        regions = {r.id: r for r in self.regions}
        if len(regions) != len(self.regions) or len({c.id for c in self.controls}) != len(self.controls):
            raise ValueError('Region and control IDs must be unique')
        if any(r.part_id != self.part_id for r in self.regions):
            raise ValueError('All target patches must belong to the selected deformable part')
        protection_ids = {p.id for p in self.protection_regions}
        if len(protection_ids) != len(self.protection_regions):
            raise ValueError('Duplicate protection-region ID')
        if self.version == REGION_CONTRACT:
            confirmed = {r.id for r in self.regions if r.verdict == 'visible_penetration'}
            if self.controls or {m.region_id for m in self.motions} != confirmed or len(self.motions) != len(confirmed):
                raise ValueError('Region motion requires exactly one motion per confirmed region and no explicit controls')
            if not self.protection_review or not self.protection_review.strip():
                raise ValueError('Review already-fitted surfaces and opposite-side protection before region motion')
            return self
        if self.motions:
            raise ValueError('motions require visual_region_motion_v3')
        if len(self.controls) < 4:
            raise ValueError('Explicit control plans require at least four controls')
        for c in self.controls:
            if not set(c.region_ids) <= set(regions) or not set(c.protection_ids) <= protection_ids:
                raise ValueError('Control refers to an unknown region')
            if c.mode == 'moving' and any(regions[r].verdict != 'visible_penetration' for r in c.region_ids):
                raise ValueError('Uncertain regions cannot justify moving constraints')
        for r in self.regions:
            if r.verdict == 'visible_penetration' and not any(c.mode == 'moving' and r.id in c.region_ids for c in self.controls):
                raise ValueError('Confirmed penetration has no moving controls')
        return self


def polygon_mask(polygon, size):
    p = np.asarray(polygon, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError('Polygon must contain finite original-image [x,y] coordinates')
    w, h = size
    if np.any(p < 0) or np.any(p[:, 0] >= w) or np.any(p[:, 1] >= h):
        raise ValueError('Polygon outside its original image')
    area = abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))) / 2
    if area < 1:
        raise ValueError('Degenerate region polygon')
    image = Image.new('1', (w, h)); ImageDraw.Draw(image).polygon([tuple(x) for x in p], fill=1)
    return np.asarray(image, dtype=bool)


def annotation_image_errors(plan,part_sizes,scene_sizes):
    """Independent image/view checks; no surface binding is assumed here."""
    failures=[]
    for control in plan.controls:
        for field,view in [('source_view',control.source_view),*[('targets.view',t.view) for t in control.targets]]:
            if view is not None and view not in part_sizes:
                failures.append(dict(control=control.id,view=view,field=field,reason='Unknown or unbound control image view'))
    def check(row,sizes,**identity):
        try:
            if row.view not in sizes:raise ValueError('Unknown image view')
            polygon_mask(row.polygon,sizes[row.view])
        except ValueError as exc:
            failures.append(dict(**identity,view=row.view,field='polygon',reason=str(exc)))
    for region in plan.regions:
        for evidence in region.scene_evidence:check(evidence,scene_sizes,region=region.id)
        for patch in region.target_patches:check(patch,part_sizes,region=region.id,patch=patch.id)
    for protection in plan.protection_regions:check(protection,part_sizes,protection=protection.id)
    return failures


def validate_annotations(plan, *, expected_fingerprint, part_sizes, scene_sizes, projected_controls, face_maps, coverage_policy=None):
    """No collision tests. Missing cells are annotation defects, never visual verdicts.

    projected_controls contains only same-mesh/camera self-visible projections.
    face_maps are target-part-only rasters, never visible skin/other-part maps.
    """
    plan = DeformationControlPlan.model_validate(plan)
    if plan.candidate_fingerprint != expected_fingerprint:
        raise ValueError('Stale candidate fingerprint')
    if plan.global_alignment.decision != 'adequate_for_local_deformation':
        raise ValueError('Resolve global alignment before local ARAP')
    failures = annotation_image_errors(plan,part_sizes,scene_sizes)
    if failures:
        raise PlanValidationError(dict(annotation_valid=False,visual_acceptance='not_evaluated',failures=failures,
            skipped_checks=['surface membership and coverage for malformed image annotations'],solve_reserved=False))
    patches = []; membership = {c.id:set() for c in plan.controls}
    policy = coverage_policy or CoveragePolicy()
    for control in plan.controls:
        if (control.source_view is not None and control.source_view not in part_sizes) or any(t.view not in part_sizes for t in control.targets):
            raise ValueError('Unknown or unbound control image view')
    for r in plan.regions:
        for e in r.scene_evidence:
            if e.view not in scene_sizes:raise ValueError('Unknown complete-scene evidence view')
            polygon_mask(e.polygon, scene_sizes[e.view])
        for p in r.target_patches:
            if p.view not in part_sizes or p.view not in face_maps:raise ValueError('Unknown target-part surface view')
            mask = polygon_mask(p.polygon, part_sizes[p.view]) & (face_maps[p.view] >= 0)
            ys, xs = np.nonzero(mask)
            if not len(xs):
                failures.append(dict(region=r.id, patch=p.id, reason='No actual target surface in polygon')); continue
            eligible = []
            for c in plan.controls:
                xy = projected_controls.get(c.id, {}).get(p.view)
                if xy is None:continue
                x, y = np.floor(xy).astype(int)
                if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and mask[y, x]):continue
                membership[c.id].add(r.id)
                if c.mode == 'fixed' and p.role == 'core' and r.verdict == 'visible_penetration':
                    failures.append(dict(region=r.id, patch=p.id, control=c.id, reason='Fixed point lies in confirmed penetration core'))
                if c.mode == 'moving' and r.id in c.region_ids:eligible.append((c.id, np.asarray(xy)))
            if p.role != 'core' or r.verdict != 'visible_penetration':continue
            pixel_scale = min(part_sizes[p.view])/1024.
            spacing = float(np.clip(min(xs.max()-xs.min()+1, ys.max()-ys.min()+1)*policy.short_side_fraction,
                                    policy.min_surface_spacing_pixels*pixel_scale, policy.max_surface_spacing_pixels*pixel_scale))
            x0, y0 = int(xs.min()), int(ys.min()); cells = {}; covered = 0; missing = []
            for y, x in zip(ys, xs):
                key = (int((x-x0)//spacing), int((y-y0)//spacing));cells.setdefault(key, []).append((x+.5,y+.5))
            for key, pixels in cells.items():
                center = np.mean(pixels, axis=0)
                distance = min((np.linalg.norm(center-xy) for _,xy in eligible), default=math.inf)
                if distance <= spacing:covered += 1
                else:missing.append(dict(cell=list(key), image_center=center.tolist()))
            fraction = covered/len(cells)
            entry = dict(region=r.id, patch=p.id, view=p.view, moving_controls=[k for k,_ in eligible], spacing_pixels=spacing,
                         occupied_cells=len(cells), covered_fraction=fraction, missing_cells=missing)
            patches.append(entry)
            if len(eligible) < policy.min_moving_per_core_patch or fraction < policy.min_covered_cell_fraction:
                failures.append(dict(region=r.id, patch=p.id, reason='Insufficient moving-point coverage',
                                     moving_count=len(eligible), covered_fraction=fraction, missing_cells=missing))
    for c in plan.controls:
        if not set(c.region_ids) <= membership[c.id]:
            failures.append(dict(control=c.id, reason='Control is outside its assigned actual surface regions', region_ids=sorted(set(c.region_ids)-membership[c.id])))
        for t in c.targets:
            reference = projected_controls.get(c.id, {}).get(t.view)
            if reference is not None:
                target = np.asarray(reference) + t.offset_pixel
                if not (target>=0).all() or not (target<part_sizes[t.view]).all():
                    failures.append(dict(control=c.id, reason='Pixel-offset target outside unchanged original view'))
        if c.mode == 'fixed':
            visible_protection = False
            for p in plan.protection_regions:
                if p.id not in c.protection_ids:continue
                if p.view not in part_sizes:raise ValueError('Unknown protection-region view')
                mask = polygon_mask(p.polygon, part_sizes[p.view]);xy=projected_controls.get(c.id,{}).get(p.view)
                if xy is not None:
                    x,y=np.floor(xy).astype(int)
                    visible_protection |= bool(0<=x<mask.shape[1] and 0<=y<mask.shape[0] and mask[y,x])
            if not visible_protection:failures.append(dict(control=c.id,reason='Fixed point has no matching visible protected patch'))
    return dict(annotation_valid=not failures, visual_acceptance='not_evaluated', failures=failures, coverage=patches,
                counts={m:sum(c.mode==m for c in plan.controls) for m in ('moving','fixed','free')})



class PlanValidationError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__('Deformation control plan needs revision: ' + str(report['failures']))


def bind_plan(plan, *, mesh, part_id, expected_fingerprint, existing, surface_maps,
              cameras, scene_sizes, scene_parts):
    """Bind actual source picks, enforce surface membership and measure coverage.

    Callers authenticate the current complete-scene images and isolated surface
    rasters. This function cannot certify the agent's visual penetration judgment.
    Existing IDs retain their immutable face/barycentric binding; new IDs select
    pixels on the current part. Unmentioned existing controls remain free.
    """
    from ..assembly.arap_deform import resolve_controls, control_positions
    from ..assembly.control_visibility import self_visible
    plan = DeformationControlPlan.model_validate(plan)
    if plan.candidate_fingerprint != expected_fingerprint:
        raise ValueError('Stale candidate fingerprint')
    if plan.part_id != part_id:
        raise ValueError('Control plan belongs to another part')
    if any(not set(r.other_part_ids) <= set(scene_parts)-{part_id} for r in plan.regions):
        raise ValueError('Penetration counterpart is outside the current scene')
    if plan.version == REGION_CONTRACT:
        from .region_sampling import sample_plan
        expanded, sampling = sample_plan(plan, mesh=mesh, surface_maps=surface_maps, cameras=cameras,
                                         scene_sizes=scene_sizes, existing=existing)
        rows, moving, fixed, report = bind_plan(expanded, mesh=mesh, part_id=part_id,
            expected_fingerprint=expected_fingerprint, existing=existing, surface_maps=surface_maps,
            cameras=cameras, scene_sizes=scene_sizes, scene_parts=scene_parts)
        report['sampling'] = sampling
        return rows, moving, fixed, report
    known = {r['id']:r for r in existing}
    picks = [];failures=annotation_image_errors(plan,{v:c['size'] for v,c in cameras.items()},scene_sizes)
    for c in plan.controls:
        if c.id in known:
            if c.source_view is not None:
                failures.append(dict(control=c.id,field='source_view',reason='Existing control IDs have immutable surface bindings; omit source fields'))
        elif c.source_view is None:
            failures.append(dict(control=c.id,field='source_pixel',reason='New control requires an actual source surface pixel'))
        else:
            if c.source_view not in surface_maps:
                failures.append(dict(control=c.id,view=c.source_view,field='source_view',reason='Unknown source surface view'));continue
            picks.append(c)
    from ..assembly.arap_deform import AnnotationPreflightError
    try:rows = resolve_controls(mesh, picks, dict(surface_maps=surface_maps), existing)
    except AnnotationPreflightError as exc:
        failures.extend(exc.report['failures']);rows=None
    except ValueError:
        if not failures:raise
        rows=None
    if failures:
        raise PlanValidationError(dict(annotation_valid=False,failures=failures,
            skipped_checks=['surface membership','coverage','constraint preparation'],solve_reserved=False))
    for row,c in zip(rows[len(existing):],picks):
        row['source_pixel'] = c.source_pixel
    selected = [r for r in rows if r['id'] in {c.id for c in plan.controls}]
    positions = control_positions(mesh, selected)
    if len(np.unique(np.round(positions,8),axis=0)) != len(selected):
        raise ValueError('Repeated annotations of one surface point are not distinct controls')
    maps = {}
    for view,path in surface_maps.items():
        with np.load(path) as data:maps[view] = data['face_ids']
    projected = {r['id']:{} for r in selected}
    for view,camera in cameras.items():
        visible,pixels = self_visible(mesh,selected,camera,face_ids=maps[view])
        for row,shown,xy in zip(selected,visible,pixels):
            if shown:projected[row['id']][view] = xy.tolist()
    report = validate_annotations(plan, expected_fingerprint=expected_fingerprint,
        part_sizes={v:c['size'] for v,c in cameras.items()}, scene_sizes=scene_sizes,
        projected_controls=projected, face_maps=maps)
    if not report['annotation_valid']:raise PlanValidationError(report)
    selected_ids={c.id for c in plan.controls}
    report['implicit_free_ids']=[r['id'] for r in existing if r['id'] not in selected_ids]
    report['counts']['free']+=len(report['implicit_free_ids'])
    moving = {c.id:c.targets for c in plan.controls if c.mode=='moving'}
    fixed = [c.id for c in plan.controls if c.mode=='fixed']
    return rows,moving,fixed,report
