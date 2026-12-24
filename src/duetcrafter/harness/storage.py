"""Atomic state, advisory process locks, immutable copied inputs, and content keys."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import copy
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time


_hashes = ContextVar('harness_operation_hashes', default=None)
_owner = ContextVar('harness_operation_store', default=None)
_PAYLOAD = '__state_payload_v1__'
# Some filesystems expose coarse mtime/ctime even through the nanosecond API.
# Never memoize a version still in the timestamp granularity window: two equal-
# length writes in the same tick can otherwise appear to be the same file.
_HASH_SETTLE_NS = 2_000_000_000


def _signature(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def operation(fn):
    """Share resident records; file versions are checked at each boundary."""
    @wraps(fn)
    def wrapped(store, *args, **kwargs):
        with store.operation():
            return fn(store, *args, **kwargs)
    return wrapped


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sha(path):
    path = Path(path).resolve()
    cache = _hashes.get()
    before = _signature(path)
    key = str(path)
    owner = _owner.get()
    settled = time.time_ns() - max(before[-2:]) >= _HASH_SETTLE_NS
    if cache is not None and settled and cache.get(key, (None,))[0] == before:
        if owner is not None:owner.metrics['hash_cache_hits'] += 1
        return cache[key][1]
    tick = time.perf_counter()
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
            if owner is not None:owner.metrics['hash_bytes_read'] += len(b)
    if _signature(path) != before:
        raise ValueError('File changed during verification: ' + str(path))
    value = h.hexdigest()
    if cache is not None and settled:
        cache[key] = (before, value)
    if owner is not None:
        owner.metrics['hash_reads'] += 1
        owner.metrics['hash_read_seconds'] += time.perf_counter()-tick
    return value


class _LazyRecord(dict):
    """A normal mutable state view, with large fields hydrated only on access.

    Raw references survive unrelated transactions. Each state() view owns its
    decoded values, so accidental edits outside a transaction never persist.
    """
    def __init__(self, store, values):
        super().__init__(values)
        self.store = store
        self._opened = set()

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if isinstance(value, dict) and set(value) == {_PAYLOAD}:
            value = self.store._payload(value[_PAYLOAD])
            super().__setitem__(key, value)
        elif isinstance(value, (dict, list)) and key not in self._opened:
            value = self.store._view(value)
            super().__setitem__(key, value)
        self._opened.add(key)
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def __iter__(self):
        return super().__iter__()

    def copy(self):
        return dict(self.items())

    def __eq__(self, other):
        if isinstance(other, _LazyRecord):
            other = dict(other.items())
        return dict(self.items()) == other

    def __ne__(self, other):
        return not self == other

    def items(self):
        return ((key, self[key]) for key in self)

    def values(self):
        return (self[key] for key in self)

    def pop(self, key, *default):
        if key in self:
            value = self[key]
            del self[key]
            return value
        return super().pop(key, *default)

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __deepcopy__(self, memo):
        return _LazyRecord(self.store, copy.deepcopy(dict(dict.items(self)), memo))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


@contextmanager
def lock(path, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError('Another worker owns this run/resource') from None
        try:
            yield f
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class Store:
    def __init__(self, root, *, layout=None):
        self.root = Path(root).resolve()
        from .layout import STATE, VERSION
        self.layout = layout or (VERSION if (self.root / STATE).is_file() else 'legacy')
        if self.layout not in (VERSION, 'legacy'):
            raise ValueError('Unsupported run layout: ' + self.layout)
        self._input_registry = None
        self._input_registry_signature = None
        self._operation_depth = 0
        self._snapshot = None
        self._payloads = {}
        self._verified_hashes = {}
        self._staged = None
        self.external_epoch = 0
        from collections import defaultdict
        self.metrics = defaultdict(float)

    def path(self, relative):
        """Locate a named harness file; stored artifact paths are already physical."""
        from .layout import stage_path
        return self.root / (stage_path(relative) if self.layout != 'legacy' else relative)

    def relative(self, logical):
        return str(self.path(logical).relative_to(self.root))

    def request_path(self, request_id, kind=None):
        if self.layout == 'legacy':
            return self.root / 'requests' / request_id
        from .layout import task_stage
        kind = kind or self.state()['requests'][request_id]['kind']
        return self.path(Path(task_stage(kind)) / 'requests' / request_id)

    def publish_link(self, logical, target):
        """Atomic relocatable convenience link; immutable artifacts stay in place."""
        import uuid
        link = self.path(logical)
        target = self.root / target
        link.parent.mkdir(parents=True, exist_ok=True)
        temporary = link.with_name('.' + link.name + '-' + uuid.uuid4().hex)
        temporary.symlink_to(os.path.relpath(target, link.parent), target_is_directory=target.is_dir())
        os.replace(temporary, link)

    def publish_views(self, folder, views):
        if self.layout == 'legacy':
            return
        for view, target in views.items():
            if target:
                self.publish_link(f'{folder}/{view}{Path(target).suffix}', target)

    @contextmanager
    def operation(self):
        outer = self._operation_depth == 0
        if outer:
            token = _hashes.set(self._verified_hashes)
            owner_token = _owner.set(self)
        self._operation_depth += 1
        try:
            yield self
        finally:
            self._operation_depth -= 1
            if outer:
                _hashes.reset(token)
                _owner.reset(owner_token)

    def _view(self, value):
        if isinstance(value, dict):
            # Do not visit a payload until its owning field is requested.
            # Copy only this level. Children are detached on first access, so
            # reading one task never walks all historical task outputs.
            return _LazyRecord(self, dict(dict.items(value)))
        if isinstance(value, list):
            return [self._view(v) for v in value]
        return value

    def _payload(self, reference):
        checksum = reference['sha256']
        expected = self.relative(f'state_payloads/{checksum}.json')
        if reference['path'] != expected or len(checksum) != 64 or any(c not in '0123456789abcdef' for c in checksum):
            raise ValueError('Invalid state payload reference')
        path = self.root / expected
        if sha(path) != checksum:
            raise ValueError('State payload changed: ' + expected)
        if checksum in self._payloads:
            return self._view(self._payloads[checksum])
        value = read(path)
        self._payloads[checksum] = value
        return self._view(value)

    def _external(self, value):
        # Preserve view/part insertion order: image deduplication uses the first
        # occurrence as the public reference target (front precedes back).
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        checksum = hashlib.sha256(encoded).hexdigest()
        relative = self.relative(f'state_payloads/{checksum}.json')
        path = self.root / relative
        if path.exists():
            if sha(path) != checksum:
                raise ValueError('State payload changed: ' + relative)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix='.payload-', dir=path.parent)
            try:
                with os.fdopen(fd, 'wb') as f:
                    f.write(encoded); f.flush(); os.fsync(f.fileno())
                os.replace(temp, path)
            finally:
                Path(temp).unlink(missing_ok=True)
        return {_PAYLOAD: dict(path=relative, sha256=checksum)}

    def _pack(self, value, path=()):
        if isinstance(value, dict):
            if set(value) == {_PAYLOAD}:
                return dict(value)
            result = {}
            # Bypass lazy hydration when copying references in an unrelated write.
            for key, item in dict.items(value):
                field = (*path, key)
                external = (len(field) == 3 and field[0] in ('tasks', 'requests')
                            and key in ('result', 'context', 'response_schema')) or (
                            len(field) == 1 and key in ('assembly_checks', 'assembly_review', 'mesh_review_history', 'assembly_session'))
                if isinstance(item, dict) and set(item) == {_PAYLOAD}:
                    result[key] = item
                elif external:
                    result[key] = self._external(item)
                else:
                    result[key] = self._pack(item, field)
            return result
        if isinstance(value, list):
            return [self._pack(v, (*path, i)) for i, v in enumerate(value)]
        return value

    def _save(self, state):
        tick = time.perf_counter()
        # Old/frozen layouts remain inline. Only new runs opt into indexed state.
        packed = self._pack(state) if state.get('storage_format') == 'indexed-v1' else copy.deepcopy(state)
        path = self.path('state.json')
        write(path, packed)
        self._snapshot = (_signature(path), packed)
        self.metrics['state_commits'] += 1
        self.metrics['state_write_seconds'] += time.perf_counter()-tick

    def state(self):
        self.metrics['state_views'] += 1
        if self._staged is not None:return self._view(self._staged)
        path = self.path('state.json')
        signature = _signature(path)
        if self._snapshot is not None and self._snapshot[0] == signature:
            packed = self._snapshot[1]
        else:
            if self._snapshot is not None:self.external_epoch += 1
            packed = read(path)
            self.metrics['state_disk_reads'] += 1
            self._snapshot = (signature, packed)
        return self._view(packed)

    def event(self, event_type, **data):
        with (self.path('events.jsonl')).open('a') as f:
            f.write(json.dumps(dict(at=now(), event=event_type, **data), ensure_ascii=False) + '\n')
            f.flush()

    @contextmanager
    def transaction(self):
        if self._staged is not None:
            yield self._staged
            return
        with lock(self.path('.state.lock')):
            state = self.state()
            yield state
            self._save(state)

    @contextmanager
    def batch_transaction(self):
        """Commit related receipt/state changes once; abort leaves state intact.

        Use under the submission lock. No compute or agent wait belongs here.
        Artifact files are written before the atomic state commit as usual.
        """
        if self._staged is not None:
            yield
            return
        with lock(self.path('.state.lock')):
            staged = self.state()
            self._staged = staged
            try:
                yield
                self._save(staged)
            finally:
                self._staged = None

    def freeze(self, source, category='assets'):
        source = Path(source).expanduser().resolve()
        checksum = sha(source)
        destination = self.path(Path('inputs') / category / (checksum + source.suffix.lower()))
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination)
        relative = str(destination.relative_to(self.root))
        if sha(destination) != checksum or sha(source) != checksum:
            raise ValueError('Input changed during snapshot')
        if self._staged is not None:
            existing = self._staged['inputs'].get(relative)
            if existing is not None and existing != checksum:
                raise ValueError('Frozen input registry changed: ' + relative)
            self._staged['inputs'][relative] = checksum
            return relative
        # Graph revisions re-freeze every unchanged image. Rewriting the entire
        # state for each existing input is quadratic in the size of the run.
        # Bytes above are always verified; the registry cache is valid only for
        # the exact atomic state-file version, under the usual state lock.
        with lock(self.path('.state.lock')):
            state_path = self.path('state.json')
            stat = state_path.stat()
            signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            state = None
            if signature != self._input_registry_signature:
                state = self.state()
                self._input_registry = dict(state['inputs'])
                self._input_registry_signature = signature
            registered = self._input_registry.get(relative)
            if registered is not None:
                if registered != checksum:
                    raise ValueError('Frozen input registry changed: ' + relative)
                return relative
            state = state if state is not None else self.state()
            state['inputs'][relative] = checksum
            self._save(state)
            stat = state_path.stat()
            self._input_registry_signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            self._input_registry = dict(state['inputs'])
        return relative

    def verify_inputs(self):
        for relative, checksum in self.state()['inputs'].items():
            if sha(self.root / relative) != checksum:
                raise ValueError(f'Frozen input changed: {relative}')

    def task(self, key, **fields):
        with self.transaction() as state:
            state['tasks'].setdefault(key, {}).update(fields)

    def artifact(self, path):
        p = Path(path).resolve()
        return dict(path=str(p.relative_to(self.root)), sha256=sha(p))

    def cached(self, key, fingerprint):
        return self.cached_task(key, fingerprint) is not None

    def cached_task(self, key, fingerprint, *, task=None, paths=None):
        t = task if task is not None else self.state()['tasks'].get(key, {})
        outputs = t.get('outputs', [])
        if paths is not None:
            wanted = {str(Path(p).resolve()) for p in paths}
            outputs = [x for x in outputs if str((self.root/x['path']).resolve()) in wanted]
            if len(outputs) != len(wanted):return None
        valid = (t.get('status') == 'complete' and t.get('fingerprint') == fingerprint
                and bool(outputs) and all((self.root / x['path']).is_file()
                and sha(self.root / x['path']) == x['sha256'] for x in outputs))
        return t if valid else None
