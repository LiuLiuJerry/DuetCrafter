"""Resolve pipeline presets once, at run creation; resumed runs use frozen values."""
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, StrictBool, TypeAdapter, model_validator

from .schemas import Model

DecompositionLevel = Annotated[int, Field(strict=True, ge=1, le=3)]
_level = TypeAdapter(DecompositionLevel)


def resolve_decomposition_level(level, *, lightweight=False):
    # Unspecified graph runs retain the original object/layer/topology policy.
    if level is None:
        return 1 if lightweight else None
    return _level.validate_python(level)


class Planning(Model):
    routing_policy: Literal['fidelity_first', 'procedural_first'] = 'fidelity_first'


class Generation(Model):
    target: Literal['neural_and_procedural', 'neural_only'] = 'neural_and_procedural'


class Assembly(Model):
    strategy: Literal['structured', 'agent_script'] = 'structured'


class Pipeline(Model):
    planning: Planning = Field(default_factory=Planning)
    generation: Generation = Field(default_factory=Generation)
    assembly: Assembly = Field(default_factory=Assembly)

    @model_validator(mode='after')
    def supported_combination(self):
        if self.assembly.strategy == 'agent_script':
            if self.generation.target != 'neural_only' or self.planning.routing_policy != 'procedural_first':
                raise ValueError('agent_script requires procedural_first and neural_only')
        elif self.generation.target != 'neural_and_procedural' or self.planning.routing_policy != 'fidelity_first':
            raise ValueError(f'{self.assembly.strategy} requires fidelity_first and neural_and_procedural')
        return self


class Agent(Model):
    model: str | None = Field(default=None, min_length=1)


class ReviewerConfig(Model):
    max_rounds: int = Field(default=3, strict=True, ge=1)


def _scale_range(bounds):
    lo, hi = bounds
    if not 0 < lo <= 1 <= hi or lo == hi:
        raise ValueError('Scale bounds must be positive, increasing and include 1')
    return bounds


Scale = Annotated[float, Field(strict=True, allow_inf_nan=False)]
ScaleRange = Annotated[tuple[Scale, Scale], AfterValidator(_scale_range)]
FIT_SCALE_RANGE = (.83, 1.2)
SLOT_SCALE_RANGE = (.85, 1.2)
FIT_MAX_AXIS_RATIO = 1.3
FACE_ON_LIMIT_DEGREES = 45.
CONTACT_MAX_ATTEMPTS = 2


class ClassicGeneration(Model):
    max_view_generations: int = Field(default=3, strict=True, ge=1)
    max_mesh_regenerations: int = Field(default=2, strict=True, ge=0, le=10)


class ContactSettings(Model):
    max_attempts: int = Field(default=CONTACT_MAX_ATTEMPTS, strict=True, ge=1, serialization_alias='contact_max_attempts')
    slot_scale_range: ScaleRange = SLOT_SCALE_RANGE
    face_on_limit_degrees: float = Field(default=FACE_ON_LIMIT_DEGREES, strict=True, gt=0, le=90)


class ClassicContact(ContactSettings):
    enabled: StrictBool = Field(default=True, serialization_alias='assembly_contact_regions')
    max_adjustments: int = Field(default=3, strict=True, ge=0, serialization_alias='post_contact_max_adjustments')


class ClassicFit(Model):
    max_adjustments: int = Field(default=3, strict=True, ge=0, le=50, serialization_alias='fit_max_adjustments')
    scale_range: ScaleRange = Field(default=FIT_SCALE_RANGE, serialization_alias='fit_scale_range')
    max_axis_ratio: float = Field(default=FIT_MAX_AXIS_RATIO, strict=True, ge=1, serialization_alias='fit_max_axis_ratio')


ArapMode = Literal['image_annotation', '3d_annotation', 'all']


class ArapConfig(Model):
    mode: ArapMode = Field(default='image_annotation', serialization_alias='arap_mode')


class RequiredContactRegions(Model):
    slot: StrictBool = True
    hang: StrictBool = True


class ClassicArap(ArapConfig):
    enabled: StrictBool = Field(default=True, serialization_alias='assembly_visual_arap')
    max_rounds: int = Field(default=8, strict=True, ge=0, le=50, serialization_alias='arap_max_rounds')
    no_improvement_limit: int = Field(default=2, strict=True, ge=1, serialization_alias='arap_no_improvement_limit')
    iterations: int = Field(default=100, strict=True, ge=1, le=200, serialization_alias='arap_iterations')
    max_reprojection: float = Field(default=8., strict=True, gt=0, le=50, serialization_alias='arap_max_reprojection')


class ClassicAssembly(Model):
    require_contact_region: RequiredContactRegions = Field(default_factory=RequiredContactRegions)
    contact: ClassicContact = Field(default_factory=ClassicContact)
    fit: ClassicFit = Field(default_factory=ClassicFit)
    arap: ClassicArap = Field(default_factory=ClassicArap)


class LightweightArap(ArapConfig):
    mode: ArapMode = Field(default='all', serialization_alias='arap_mode')


class LightweightAssembly(Model):
    arap: LightweightArap = Field(default_factory=LightweightArap)


_ASSEMBLY_TYPES = {'classic': ClassicAssembly, 'lightweight': LightweightAssembly}


class ClassicReviewer(Model):
    size_tolerance: float = Field(default=.1, strict=True, ge=0, lt=1, serialization_alias='front_size_tolerance')
    center_tolerance: float = Field(default=.2, strict=True, ge=0, le=1, serialization_alias='front_center_tolerance')
    min_front_box_iou: float = Field(default=.3, strict=True, gt=0, le=1)
    min_iou: float = Field(default=.85, strict=True, gt=0, le=1)
    max_reworks: int = Field(default=1, strict=True, ge=0, serialization_alias='projection_max_reworks')


class ClassicReviewConfig(Model):
    """Classic assembly and review counters frozen into each run policy."""
    fit_max_adjustments: int = Field(default=3, strict=True, ge=0, le=50)
    contact_max_attempts: int = Field(default=CONTACT_MAX_ATTEMPTS, strict=True, ge=1)
    post_contact_max_adjustments: int = Field(default=3, strict=True, ge=0)
    arap_max_rounds: int = Field(default=8, strict=True, ge=0, le=50)
    arap_no_improvement_limit: int = Field(default=2, strict=True, ge=1)
    projection_max_reworks: int = Field(default=1, strict=True, ge=0)


class RunConfig(Model):
    agent: Agent = Field(default_factory=Agent)
    pipeline: Literal['auto', 'classic', 'lightweight'] = 'auto'
    decomposition_level: DecompositionLevel | None = None
    generation: ClassicGeneration = Field(default_factory=ClassicGeneration)
    assembly: ClassicAssembly | LightweightAssembly = Field(default_factory=ClassicAssembly)
    reviewer: ClassicReviewer | ReviewerConfig | ClassicReviewConfig = Field(default_factory=ClassicReviewer)

    @model_validator(mode='after')
    def pipeline_defaults(self):
        mode = resolve_mode(self.agent.model, self.pipeline)
        # The union can select ClassicAssembly for the common ARAP fields.
        # Preserve explicit fields when resolving the mode-specific defaults.
        if 'assembly' not in self.model_fields_set:
            self.assembly = _ASSEMBLY_TYPES[mode]()
            self.model_fields_set.discard('assembly')
        elif self.pipeline!='auto' and type(self.assembly) is not _ASSEMBLY_TYPES[mode]:
            self.assembly = _ASSEMBLY_TYPES[mode].model_validate(self.assembly.model_dump(exclude_unset=True))
        if 'reviewer' not in self.model_fields_set and mode == 'lightweight':
            self.reviewer = ReviewerConfig()
            # A default is not a YAML override of an existing graph policy.
            self.model_fields_set.discard('reviewer')
        return self


def _load_yaml(path):
    import yaml
    try:
        return yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as error:
        raise ValueError('Invalid YAML configuration: '+str(error)) from error


def read_config(path):
    return RunConfig.model_validate(_load_yaml(path))


def default_mode(model):
    # Match the family and its variants; never compare model strings as versions.
    if model and re.fullmatch(r'gpt-?6\.3(?:-[a-z0-9][a-z0-9.-]*)?', model.strip(), re.I):
        return 'lightweight'
    return 'classic'


def resolve_mode(model, requested='auto'):
    if requested not in ('auto', 'classic', 'lightweight'):
        raise ValueError('pipeline must be auto, classic or lightweight')
    return default_mode(model) if requested == 'auto' else requested


def resolve_policy(raw=None, *, agent_model=None, pipeline=None):
    """Explicit mode wins over the model default; existing resolved policies persist."""
    raw = dict(raw or {})
    model = agent_model if agent_model is not None else raw.get('agent_model')
    requested = pipeline if pipeline is not None else raw.get('pipeline_mode', 'auto')
    mode = resolve_mode(model, requested)
    if mode == 'classic':
        if 'generation' in raw:
            raw.update(ClassicGeneration.model_validate(raw.pop('generation')).model_dump(exclude_unset=True))
        assembly = ClassicAssembly.model_validate(raw.pop('assembly', {}))
        overrides = assembly.require_contact_region.model_dump(exclude_unset=True)
        raw['require_contact_region'] = RequiredContactRegions.model_validate(
            {**raw.get('require_contact_region', {}), **overrides}).model_dump()
        raw.update(assembly.contact.model_dump(exclude_unset=True, by_alias=True))
        raw.update(assembly.fit.model_dump(exclude_unset=True, by_alias=True))
        if 'reviewer' in raw:
            review = TypeAdapter(ClassicReviewer | ClassicReviewConfig).validate_python(raw.pop('reviewer'))
            raw.update(review.model_dump(exclude_unset=True, by_alias=True))
    else:
        if 'generation' in raw or set(raw.get('assembly', {})) - {'arap'}:
            raise ValueError('Generation and non-ARAP assembly overrides require classic')
        assembly = LightweightAssembly.model_validate(raw.pop('assembly', {}))
        if 'reviewer' in raw:
            raw['reviewer'] = ReviewerConfig.model_validate(raw['reviewer']).model_dump()
    if 'arap' in assembly.model_fields_set:
        raw.update(assembly.arap.model_dump(exclude_unset=True, by_alias=True))
    raw['arap_mode'] = TypeAdapter(ArapMode).validate_python(
        raw.get('arap_mode', 'all' if mode=='lightweight' else 'image_annotation'))
    if pipeline is None and agent_model is None and 'pipeline' in raw:
        settings = Pipeline.model_validate(raw['pipeline'])
    else:
        presets = _load_yaml(Path(__file__).with_name('pipelines.yaml'))
        settings = Pipeline.model_validate(presets[mode])
    strategies = {'classic':'structured', 'lightweight':'agent_script'}
    if settings.assembly.strategy != strategies[mode]:
        raise ValueError(f'{mode} requires {strategies[mode]} assembly')
    raw.update(agent_model=model, pipeline_mode=mode, pipeline=settings.model_dump(),
               decomposition_level=resolve_decomposition_level(raw.get('decomposition_level'), lightweight=mode=='lightweight'))
    return raw
