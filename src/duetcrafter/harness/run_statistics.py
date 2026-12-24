"""Durable, vendor-neutral accounting. Unknown usage is never a measured zero.

Only runs created with this contract are written. Continuation snapshots read
their ancestors without modifying them. The statistics lock never protects a
model call or waits for an agent.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime
from functools import wraps
import inspect
import json
import math
import os
import time
import uuid

from pydantic import Field, model_validator
from ..schemas import Model
from .storage import Store, digest, lock, now, read, write

CONTRACT = 'run_statistics_v1'
STAGES = ('plan', 'decompose', 'generate', 'assemble', 'orchestration')
TOKEN_FIELDS = ('input_tokens', 'output_tokens', 'total_tokens',
                'cached_input_tokens', 'reasoning_output_tokens')
_parent = ContextVar('statistics_parent', default=None)


class ModelCall(Model):
    call_id: str = Field(min_length=1, max_length=200)
    request_id: str | None = None
    kind: str = 'agent'
    stage: str | None = None
    source: str  # host_runtime, provider_response, local_backend, etc.
    provider: str | None = None
    requested_model: str | None = None
    requested_model_version: str | None = None
    model: str | None = None
    model_version: str | None = None
    requested_reasoning_effort: str | None = None
    reasoning_effort: str | None = None
    parameter_count: int | None = Field(default=None, ge=0, strict=True)
    configuration_sha256: str | None = None
    model_path: str | None = None
    status: str = 'completed'
    started_at: str | None = None
    finished_at: str | None = None
    seconds: float | None = Field(default=None, ge=0)
    usage: dict = Field(default_factory=dict)
    tokens_applicable: bool = True
    items: int = Field(default=1, ge=1, strict=True)
    evidence: str | None = None
    error: str | None = None

    @model_validator(mode='after')
    def valid(self):
        if self.status not in ('completed', 'failed', 'partial'):
            raise ValueError('Model call status must be completed, failed or partial')
        if self.stage is not None and self.stage not in STAGES:
            raise ValueError('Unknown statistics stage')
        for value in (self.started_at, self.finished_at):
            if value is not None:_timestamp(value)
        if self.started_at and self.finished_at:
            elapsed = _timestamp(self.finished_at)-_timestamp(self.started_at)
            if elapsed < 0:raise ValueError('Model call finished before it started')
            if self.seconds is None:self.seconds = elapsed
        if self.seconds is not None and not math.isfinite(self.seconds):
            raise ValueError('Finite model call duration required')
        normalize_usage(self.usage)
        return self


def _timestamp(value):
    stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if stamp.tzinfo is None:raise ValueError('Statistics timestamps require an explicit timezone')
    return stamp.timestamp()


def normalize_usage(value):
    """Responses/chat/CLI counters; cached and reasoning tokens are subsets."""
    aliases = dict(input_tokens='prompt_tokens', output_tokens='completion_tokens')
    result = {}
    for key in TOKEN_FIELDS:
        count = value.get(key, value.get(aliases.get(key, '')))
        if count is None and key == 'cached_input_tokens':
            count = (value.get('input_tokens_details') or value.get('prompt_tokens_details') or {}).get('cached_tokens')
        if count is None and key == 'reasoning_output_tokens':
            count = (value.get('output_tokens_details') or value.get('completion_tokens_details') or {}).get('reasoning_tokens')
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError('Token counters must be nonnegative integers or null')
        result[key] = count
    if result['total_tokens'] is None and all(result[k] is not None for k in ('input_tokens', 'output_tokens')):
        result['total_tokens'] = result['input_tokens']+result['output_tokens']
    return result


def enabled(store):
    return store.path('state.json').is_file() and store.state().get('statistics', {}).get('contract') == CONTRACT


def _file(store):
    return store.path('plan/runtime/statistics/ledger.json')


def stage_for(kind):
    from .layout import task_stage
    try:return task_stage(kind)
    except ValueError:return 'orchestration'


def _union(intervals):
    total = 0.; end = None
    for a, b in sorted(intervals):
        if b < a:continue
        total += max(0., b-max(a, end if end is not None else a))
        end = b if end is None else max(end, b)
    return total


def _interval(row):
    if row.get('started_at') and row.get('finished_at'):
        return (_timestamp(row['started_at']), _timestamp(row['finished_at']))
    return None


def _tokens(calls):
    applicable = [c for c in calls if c.get('tokens_applicable', True)]
    result = {}
    for key in TOKEN_FIELDS:
        counts = [normalize_usage(c.get('usage', {}))[key] for c in applicable]
        known = [n for n in counts if n is not None]
        result[key] = dict(known=sum(known) if known else None,
                          reported_calls=len(known), missing_calls=len(counts)-len(known))
    return result


def _own(store, ledger):
    state = store.state(); spans = list(ledger['spans'].values()); calls = list(ledger['calls'].values())
    requests = list(state.get('requests', {}).values())
    terminal = state['status'].startswith(('complete', 'stopped', 'failed', 'no_assembly'))
    if terminal:
        if not ledger.get('terminal_at'):ledger['terminal_at'] = now()
    else:ledger['terminal_at'] = None
    finished = ledger.get('terminal_at')
    work = [i for s in spans if s['operation'] != 'runner' and (i := _interval(s))]
    work += [i for c in calls if (i := _interval(c))]
    stages = {}
    for stage in STAGES:
        rs = [r for r in requests if stage_for(r['kind']) == stage]
        ss = [s for s in spans if s['stage'] == stage and s['operation'] != 'runner']
        cs = [c for c in calls if c['stage'] == stage]
        si = [i for s in ss+cs if (i := _interval(s))]
        ri = [(_timestamp(r['created_at']), _timestamp(r['submitted_at'])) for r in rs if r.get('submitted_at')]
        stages[stage] = dict(work_wall_seconds=_union(si),
            request_elapsed_including_idle_seconds=_union(ri),
            model_call_seconds=sum(c['seconds'] for c in cs if c.get('seconds') is not None),
            model_calls=len(cs), failed_model_calls=sum(c['status'] == 'failed' for c in cs),
            pending_requests=sum(r['status'] == 'pending' for r in rs), usage=_tokens(cs))
    models = {}
    for c in calls:
        identity = {k:c.get(k) for k in ('provider', 'requested_model', 'requested_model_version', 'model', 'model_version',
            'requested_reasoning_effort', 'reasoning_effort', 'parameter_count', 'configuration_sha256', 'model_path', 'kind')}
        key = digest(identity)
        group = models.setdefault(key, dict(**identity, calls=0, failed_calls=0, items=0, seconds=0., records=[]))
        group['calls'] += 1; group['failed_calls'] += c['status'] == 'failed'
        group['items'] += c.get('items', 1); group['seconds'] += c.get('seconds') or 0.
        group['records'].append(c)
    for group in models.values():group['usage'] = _tokens(group.pop('records'))
    operations = {}
    for s in spans:
        group = operations.setdefault(s['operation'], dict(calls=0, completed=0, failed=0, unfinished=0, inclusive_seconds=0.))
        group['calls'] += 1
        group['unfinished'] += s['status'] == 'running'
        group['failed'] += s['status'] == 'failed'
        group['completed'] += s['status'] == 'completed'
        group['inclusive_seconds'] += s.get('seconds') or 0.
    reported = {c.get('request_id') for c in calls}
    missing = [r['id'] for r in requests if r['status'] == 'submitted' and r['id'] not in reported]
    return dict(run_id=state['statistics']['run_id'], root=str(store.root), status=state['status'],
        created_at=state['created_at'], finished_at=finished,
        elapsed_seconds=max(0., _timestamp(finished or now())-_timestamp(state['created_at'])),
        work_wall_seconds=_union(work), stages=stages, operations=operations,
        models=list(models.values()), usage=_tokens(calls), model_calls=len(calls),
        coverage=dict(unreported_submitted_requests=missing,
            unfinished_operations=sum(s['status'] == 'running' for s in spans),
            unfinished_model_calls=sum(c['status'] == 'running' for c in calls),
            calls_missing_model=sum(not c.get('model') for c in calls),
            calls_missing_version=sum(not c.get('model_version') for c in calls),
            agent_calls_missing_effort=sum(c['kind'] == 'agent' and not c.get('reasoning_effort') for c in calls),
            calls_missing_duration=sum(c.get('seconds') is None for c in calls)),
        historical_incomplete=False)


def _sum_usage(rows):
    result = {}
    for key in TOKEN_FIELDS:
        known = [r[key]['known'] for r in rows if r[key]['known'] is not None]
        result[key] = dict(known=sum(known) if known else None,
            reported_calls=sum(r[key]['reported_calls'] for r in rows),
            missing_calls=sum(r[key]['missing_calls'] for r in rows))
    return result


def _summary(own, ancestors):
    runs = {r['run_id']:r for r in ancestors}; runs[own['run_id']] = own
    rows = list(runs.values()); stages = {}
    for stage in STAGES:
        values = [r['stages'][stage] for r in rows]
        stages[stage] = {k:sum(r.get(k, 0) for r in values) for k in (
            'work_wall_seconds', 'request_elapsed_including_idle_seconds', 'model_call_seconds',
            'model_calls', 'failed_model_calls', 'pending_requests')}
        stages[stage]['usage'] = _sum_usage([r['usage'] for r in values])
    models = {}
    for r in rows:
        for model in r['models']:
            identity = {k:v for k,v in model.items() if k not in ('calls', 'failed_calls', 'items', 'seconds', 'usage')}
            group = models.setdefault(digest(identity), dict(**identity, calls=0, failed_calls=0, items=0, seconds=0., usages=[]))
            for key in ('calls', 'failed_calls', 'items', 'seconds'):group[key] += model[key]
            group['usages'].append(model['usage'])
    for group in models.values():group['usage'] = _sum_usage(group.pop('usages'))
    return dict(contract=CONTRACT, updated_at=now(), run_id=own['run_id'], status=own['status'],
        timing=dict(current_run_elapsed_seconds=own['elapsed_seconds'],
            cumulative_elapsed_seconds=sum(r['elapsed_seconds'] for r in rows),
            current_run_work_wall_seconds=own['work_wall_seconds'],
            cumulative_work_wall_seconds=sum(r['work_wall_seconds'] for r in rows)),
        stages=stages, models=list(models.values()), model_calls=sum(r['model_calls'] for r in rows),
        distinct_reported_models=len({(m['model'], m.get('model_version')) for m in models.values() if m.get('model')}),
        usage=_sum_usage([r['usage'] for r in rows]), own=own,
        lineage=[dict(run_id=r['run_id'],root=r['root'],historical_incomplete=r['historical_incomplete']) for r in rows if r['run_id'] != own['run_id']],
        coverage=dict(current=own['coverage'], historical_incomplete_runs=sum(r['historical_incomplete'] for r in rows),
            unreported_submitted_requests=sum(len(r['coverage']['unreported_submitted_requests']) for r in rows)),
        timing_notes=[
            'Elapsed time includes agent waits and offline pauses; cumulative elapsed sums unique run lifetimes, excluding gaps between branches.',
            'Work wall time unions measured operation/call intervals within each run; parallel and nested intervals are not summed.',
            'Per-stage work intervals can overlap across stages. Operation inclusive times and model-call seconds are diagnostic sums, not total wall time.',
            'Request elapsed includes all time from creation to submission, not just model inference. Cached/reasoning tokens are subsets, never additional totals.',
            'Null means unreported, not zero. Providers/hosts must report each actual call, including failures and internal retries; request count is not model-call count.'])


def _change(store, mutate=None):
    if not enabled(store):return None
    with lock(store.path('plan/runtime/statistics/.lock')):
        ledger = read(_file(store))
        if mutate:mutate(ledger)
        own = _own(store, ledger); summary = _summary(own, ledger['ancestors'])
        write(_file(store), ledger)
        write(store.root/'summary.json', summary)
        return summary


def refresh(store):
    return _change(store)


def initialize(store, source=None):
    ancestors = []
    if source is not None:
        source = source if isinstance(source, Store) else Store(source)
        ancestors = snapshot(source)
    write(_file(store), dict(spans={}, calls={}, ancestors=ancestors, terminal_at=None))
    return refresh(store)


def snapshot(store, _seen=None):
    """Read-only source snapshot, including measurable history of pre-contract runs."""
    _seen = set() if _seen is None else _seen
    identity = str(store.root)
    if identity in _seen:return []
    _seen.add(identity)
    if enabled(store):
        with lock(store.path('plan/runtime/statistics/.lock')):
            ledger = read(_file(store)); own = _own(store, ledger)
        return [*ledger['ancestors'], own]
    state = store.state(); end = state['created_at']; starts = {}; spans = {}
    events = store.path('events.jsonl')
    if events.is_file():
        for line in events.read_text().splitlines():
            if not line.strip():continue
            event = json.loads(line); at = event['at']; end = max(end, at)
            key = event.get('key')
            if event['event'] == 'task_started':starts[key] = at
            elif event['event'] in ('task_complete', 'task_failed') and key in starts:
                stamp = starts.pop(key); token = str(len(spans))
                spans[token] = dict(operation=key, stage=stage_for(key), started_at=stamp, finished_at=at,
                    seconds=max(0., _timestamp(at)-_timestamp(stamp)), status='failed' if event['event'] == 'task_failed' else 'completed')
    # Do not run the current engine or write files in the historical source.
    pseudo = deepcopy(dict(state.items())); pseudo['statistics'] = dict(run_id='historical:'+digest(
        dict(created_at=state['created_at'], engine=state.get('engine_sha256'), reference=state.get('reference'))))
    pseudo['status'] = 'complete_historical_snapshot'
    class View:
        root = store.root
        def state(self):return pseudo
    own = _own(View(), dict(spans=spans, calls={}, terminal_at=end))
    own.update(status=state['status'], historical_incomplete=True)
    own['coverage']['historical_note'] = 'Only existing event task intervals are measurable; model usage and unlogged execution are unavailable.'
    ancestors=[];missing=[]
    sources={state.get(key,{}).get('source_run') for key in ('image_continuation',)}
    for root in sorted(p for p in sources if p):
        parent=Store(root)
        if parent.path('state.json').is_file():ancestors.extend(snapshot(parent,_seen))
        else:missing.append(root)
    own['coverage']['historical_missing_sources']=missing
    return [*ancestors,own]


@contextmanager
def span(store, operation, stage='orchestration', **metadata):
    if not enabled(store):
        yield
        return
    token = uuid.uuid4().hex; stamp = now(); tick = time.perf_counter()
    parent = _parent.get()
    record = dict(operation=operation, stage=stage, started_at=stamp, finished_at=None,
        seconds=None, status='running', pid=os.getpid(), parent_id=parent, metadata=metadata)
    _change(store, lambda d:d['spans'].update({token:record}))
    context = _parent.set(token); error = None
    try:yield
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        _parent.reset(context)
        record.update(finished_at=now(), seconds=time.perf_counter()-tick,
            status='failed' if error else 'completed', error_type=error)
        _change(store, lambda d:d['spans'].update({token:record}))


def measured(operation, *, stage='orchestration', key_arg=None, request_arg=None):
    def decorate(fn):
        signature = inspect.signature(fn)
        @wraps(fn)
        def wrapped(resource, *args, **kwargs):
            store = resource if isinstance(resource, Store) else resource.store
            bound = signature.bind(resource, *args, **kwargs).arguments
            label = operation; phase = stage
            if key_arg:
                label += ':'+str(bound[key_arg]); phase = stage_for(str(bound[key_arg]))
            if request_arg and enabled(store):
                rid = bound[request_arg]; request = store.state().get('requests', {}).get(rid, {})
                label += ':'+request.get('kind', 'unknown'); phase = stage_for(request.get('kind', ''))
            with span(store, label, phase):return fn(resource, *args, **kwargs)
        return wrapped
    return decorate


def record_model_call(store, report):
    if not enabled(store):raise ValueError('Frozen run has no statistics contract; create a new continuation branch')
    call = ModelCall.model_validate(report).model_dump()
    if call['request_id']:
        request = store.state().get('requests', {}).get(call['request_id'])
        if request is None:raise ValueError('Unknown model-call request ID')
        stage = stage_for(request['kind'])
        if call['stage'] is not None and call['stage'] != stage:raise ValueError('Model call stage differs from request')
        call['stage'] = stage
    call['stage'] = call['stage'] or stage_for(call['kind'])
    call['raw_usage'] = deepcopy(call['usage'])
    call['usage'] = normalize_usage(call['usage'])
    def save(ledger):
        previous = ledger['calls'].get(call['call_id'])
        if previous is not None and previous.get('status') != 'running' and previous != call:
            raise ValueError('Model call ID already has a different receipt')
        ledger['calls'][call['call_id']] = call
    summary = _change(store, save)
    return dict(status='recorded', call_id=call['call_id'], model_calls=summary['model_calls'])


@contextmanager
def model_call(store, *, kind='agent', request_id=None, **metadata):
    """Transport adapters populate the yielded receipt with actual response data."""
    record = dict(call_id=uuid.uuid4().hex, kind=kind, request_id=request_id,
                  source='provider_response', started_at=now())
    record.update(metadata)
    tick = time.perf_counter()
    if enabled(store):
        phase = stage_for(store.state()['requests'][request_id]['kind']) if request_id else stage_for(kind)
        started = dict(record, stage=phase, status='running', usage={}, seconds=None)
        _change(store, lambda d:d['calls'].update({record['call_id']:started}))
    try:yield record
    except BaseException as exc:
        record.update(status='failed', error=type(exc).__name__)
        raise
    finally:
        record.setdefault('status', 'completed')
        record.update(finished_at=now(), seconds=time.perf_counter()-tick)
        attempts = record.pop('_attempts', None)
        if enabled(store):
            if attempts is None:record_model_call(store, record)
            else:
                # The wrapper measures transport wall time, not an additional
                # model call on top of its actual retry attempts.
                def replace(d):
                    d['calls'].pop(record['call_id'], None)
                    d['spans'][record['call_id']] = dict(operation='provider_transport',stage=phase,
                        started_at=record['started_at'],finished_at=record['finished_at'],
                        seconds=record['seconds'],status=record['status'])
                _change(store, replace)
                for attempt in attempts:record_model_call(store, attempt)
