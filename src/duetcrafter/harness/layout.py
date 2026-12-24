"""Logical harness paths for new four-stage runs; old runs keep their layout.

Persisted artifact references are already run-relative physical paths. Only
creation/lookup of named harness files goes through this module.
"""
from pathlib import Path

STAGES = ('plan', 'decompose', 'generate', 'assemble')
VERSION = 'stages-v1'
STATE = 'plan/runtime/state.json'


def task_stage(kind):
    kind = kind.split(':', 1)[0]
    if kind.startswith(('assembly', 'connection', 'deform')) or kind in ('review', 'inspection', 'contact_inspection', 'graph_checks', 'arap_advance'):
        return 'assemble'
    if kind.startswith(('geometry', 'texture', 'mesh_', 'model_', 'procedural_', 'imported_texture', 'simplify_geometry', 'symmetry')):
        return 'generate'
    if kind in ('plan', 'graph_neighbors', 'reference_description', 'reference_views',
                'reference_mask', 'organization_plan', 'part_view_plan'):
        return 'plan'
    if kind.startswith(('part_', 'image', 'group_')) or kind == 'decompose':
        return 'decompose'
    raise ValueError('No output stage registered for task: ' + kind)


def input_stage(category):
    if category.startswith(('reference', 'config')) or category == 'assets':
        return 'plan'
    if category.startswith(('assembly', 'node_contact', 'mesh_landmarks')) or category == 'cage':
        return 'assemble'
    if category in ('mesh', 'textured_mesh', 'previous_geometry', 'previous_texture',
                    'model_history', 'generation_failure', 'mesh_review', 'procedural_script', 'procedural_parameters'):
        return 'generate'
    return 'decompose'


def stage_path(relative):
    """Route a logical path. Already staged paths are idempotent."""
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Harness path must be relative and contained in the run')
    head, *tail = path.parts
    if head in STAGES:
        return path
    if head == 'inputs':
        return Path(input_stage(tail[0])) / 'data' / Path(*tail)
    if head == 'artifacts':
        stage = task_stage(tail[0])
        if tail[0] in ('geometry', 'texture'):
            return Path(stage) / ('mesh' if tail[0] == 'geometry' else 'textured_mesh') / Path(*tail[1:])
        return Path(stage) / 'intermediate' / Path(*tail)
    if head == 'batches':
        return Path('generate/intermediate') / path
    if head == 'checks':
        name = tail[0]
        stage = ('plan' if name == 'graph_neighbors' else
                 'generate' if name == 'mesh_reviews' else
                 'decompose' if name in ('parts', 'groups', 'multiview') else
                 'assemble')
        return Path(stage) / path
    if head in ('graph.json', 'graph_policy.json', 'reference_description.json', 'reference_views.json', 'reference_normalized.png', 'graphs', 'scenes'):
        return Path('plan') / path
    if head in ('image_acceptance.json', 'image_results.json'):
        return Path('decompose/checks') / path
    if head in ('mesh_reviews.json', 'model_checks.json', 'geometry_checks.json'):
        return Path('generate/checks') / path
    if head == 'graph_artifacts.json':
        return Path('generate') / path
    if head.startswith(('assembly_', 'quality_')):
        return Path('assemble/checks') / path
    if head in ('results', 'deliverables', 'result.json') or head.startswith(('.results-', '.deliverables-')):
        return Path('assemble') / path
    if head in ('state.json', 'state_payloads', 'events.jsonl', 'schemas.json',
                'runtime_snapshot', 'completion.json') or head.endswith('.lock'):
        return Path('plan/runtime') / path
    raise ValueError('No output stage registered for path: ' + str(relative))
