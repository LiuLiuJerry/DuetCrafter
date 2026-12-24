"""Batch adapters: reuse a model within each batch, preserve legacy verification."""
from pathlib import Path
import os
import shutil
import signal
import subprocess
import sys
from ..harness.storage import lock, read, write, sha


class ModelResourceError(RuntimeError):
    """Temporary GPU contention or allocation failure, not defective part data."""


class ModelIntegrityError(RuntimeError):
    """Immutable inference inputs/source changed; never recover by accepting new bytes."""


def resource_failure(log):
    return any(marker in log for marker in (
        'No idle GPU with at least', 'Requested GPU is not idle:',
        'torch.OutOfMemoryError:', 'CUDA out of memory')) or (
        '[cumesh]' in log.lower() and 'out of memory' in log.lower())


def run_batch(kind, jobs, directory, config, policy, gpu='auto', dry_run=False, *, continue_on_error=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    inputs = directory / 'images'
    meshes = directory / 'meshes'
    inputs.mkdir(exist_ok=True)
    meshes.mkdir(exist_ok=True)
    backend=jobs[0].get('backend','step1x')
    if kind=='geometry' and any(job.get('backend','step1x')!=backend for job in jobs):
        raise ValueError('Geometry batches must use one explicit backend')
    if kind == 'geometry' and backend != 'step1x':
        raise ValueError('Neural geometry requires the step1x backend')
    multiview=kind=='geometry'
    view_jobs=[]
    for job in jobs:
        shutil.copy2(job['image'], inputs / (job['id'] + '.png'))
        if multiview:
            from ..multiview import four_keys
            four_keys(job['views']);folder=inputs/job['id'];folder.mkdir()
            views={}
            for view,path in job['views'].items():
                target=folder/(view+'.png');shutil.copy2(path,target)
                if sha(target)!=sha(path):raise ValueError('View changed while copying')
                views[view]=dict(path=str(target.resolve()),sha256=sha(target))
            view_job=dict(id=job['id'],views=views)
            if backend=='step1x':view_job['seed']=job.get('seed',policy.seed)
            if job.get('sheet'):
                target=folder/'native_sheet.png';shutil.copy2(job['sheet'],target)
                if sha(target)!=sha(job['sheet']):raise ValueError('Part sheet changed while copying')
                view_job['sheet']=dict(path=str(target.resolve()),sha256=sha(target))
            view_jobs.append(view_job)
        if kind == 'texture':
            shutil.copy2(job['mesh'], meshes / (job['id'] + '.glb'))
    if multiview:write(directory/'multiview_jobs.json',view_jobs)
    module = 'step1x_worker' if kind == 'geometry' else 'texture_worker'
    args = [sys.executable, '-u', '-m', 'duetcrafter.backends.' + module,
            '--config', str(config), '--input-dir', str(inputs), '--output-dir', str(directory),
            '--run-name', 'result', '--gpu', gpu]
    from .mesh_delivery import options_for
    delivery = {job['id']: job.get('delivery') or dict(options_for(None, job['id']),
                renderer=policy.renderer, render_size=policy.render_size,
                floater_area_ratio=policy.floater_area_ratio,
                face_limit=job.get('face_limit'), generation_orientation=job.get('generation_orientation', 'standard'),
                reference=job['image']) for job in jobs}
    write(directory / 'delivery_config.json', delivery)
    args += ['--delivery-config', str((directory / 'delivery_config.json').resolve())]
    if kind == 'geometry':
        args += ['--num-tokens', str(policy.num_tokens)]
        args += ['--mesh-resolution', str(policy.mesh_resolution),
                 '--num-faces', str(policy.num_faces), '--seed', str(policy.seed)]
    else:
        args += ['--mesh-dir', str(meshes)]
        # Use one explicit effective configuration, snapshot it with the batch.
        effective = read(config)
        effective.update(seed=policy.seed, num_faces=policy.num_faces)
        write(directory / 'effective_texture_config.json', effective)
        args[args.index('--config') + 1] = str(directory / 'effective_texture_config.json')
    if dry_run:
        args.append('--dry-run')
    if continue_on_error:
        if kind!='geometry' or backend!='step1x':
            raise ValueError('Persistent per-part error recovery requires Step1X-3D geometry')
        args.append('--continue-on-error')
    write(directory / 'invocation.json', dict(argv=args, config_sha256=sha(config), jobs=jobs))
    # Only serializes this harness's GPU work; nvidia-smi also checks external usage.
    resource = Path(os.environ.get('DUETCRAFTER_RESOURCE_DIR', '~/.cache/duetcrafter')).expanduser()
    # run_harness.py and frozen snapshots add their source tree to sys.path.
    # Child interpreters must use that same tree, not another installed harness.
    env = os.environ.copy()
    source_root = str(Path(__file__).resolve().parents[2])
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (source_root, env.get('PYTHONPATH'))))
    with lock(resource / 'gpu-model.lock') as resource_lock:
        with (directory / 'worker.log').open('w') as log:
            process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, pass_fds=(resource_lock.fileno(),), env=env)
            write(directory / 'process.json', dict(pid=process.pid, argv=args))
            try:
                code = process.wait(timeout=7200)
            except BaseException:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
    if code:
        from .mesh_delivery import DeliveryError
        log_path=directory/'worker.log'
        log_text=log_path.read_text(errors='replace')
        error=(ModelIntegrityError if 'ModelIntegrityError:' in log_text else
               ModelResourceError if resource_failure(log_text) else
               DeliveryError if 'DeliveryError:' in log_text else RuntimeError)
        raise error(f'{kind} worker exited {code}; see {log_path}')
    return directory / 'result'
