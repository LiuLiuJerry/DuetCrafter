"""Independent content reviews bound to actual candidate and reference bytes."""
from typing import Literal
from pydantic import Field
from ..schemas import Model
from ..multiview import View, VIEWS, four_keys

RULE = 'part_content_v1'
FIELDS = ('visible_consistency', 'hidden_plausibility', 'atomicity')


class Issue(Model):
    view: View
    field: Literal['visible_consistency', 'hidden_plausibility', 'atomicity']
    problem: str = Field(min_length=1)
    suggested_fix: str | None = None


class RetryAssessment(Model):
    compared_check_id: str
    outcome: Literal['improved', 'no_improvement']
    observations: str = Field(min_length=1)


class ContentReview(Model):
    check_id: str
    visible_consistency: Literal['pass', 'fail', 'not_visible']
    hidden_plausibility: Literal['pass', 'fail', 'not_applicable']
    atomicity: Literal['pass', 'fail']
    view_observations: dict[View, str]
    issues: list[Issue] = Field(default_factory=list)
    observations: str = Field(min_length=1)
    retry_assessment: RetryAssessment | None = None
    verdict: Literal['accepted', 'failed'] | None = None


def validate(review, evidence):
    value = ContentReview.model_validate(review).model_dump(exclude_none=True)
    if value['check_id'] != evidence['check_id']:
        raise ValueError('Review check_id mismatch')
    four_keys(value['view_observations'])
    if any(not value['view_observations'][v].strip() for v in VIEWS):
        raise ValueError('Actual observations required for every view')
    if value['visible_consistency'] == 'not_visible' and value['hidden_plausibility'] == 'not_applicable':
        raise ValueError('Cannot have neither visible nor hidden evidence')
    for field in FIELDS:
        issues = [i for i in value['issues'] if i['field'] == field]
        if (value[field] == 'fail') != bool(issues):
            raise ValueError('Failed judgments require view-specific issues; passing judgments cannot carry issues: ' + field)
    verdict = 'failed' if any(value[f] == 'fail' for f in FIELDS) else 'accepted'
    if value.get('verdict', verdict) != verdict:
        raise ValueError('Overall verdict contradicts explicit judgments')
    value['verdict'] = verdict
    return value


def contract():
    return dict(scope='Review the original native RGBA four-view sheet directly when supplied, without recomposing a review image, resizing or flattening alpha. '
        'When no native sheet exists, use the four original individual views. Compare all four candidate views with complete object references and the part description. '
        'Check shape, proportions, orientation, pose, materials, owned decorations, excluded objects and single-part integrity; '
        'distinguish hidden inference from visible facts. Atomicity includes duplicate decomposition against all_parts. '
        'No 2D registration, overlay or inter-part intersection judgment. This does not certify 3D fit.',
        schema=ContentReview.model_json_schema())
