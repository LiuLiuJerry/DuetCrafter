"""Shared GPU admission, immutable-input hashing and approved-alpha preparation."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

from .contracts import DEFAULT_MODEL_MIN_FREE_MIB

ROOT = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_gpu(requested, *, min_free_mib=DEFAULT_MODEL_MIN_FREE_MIB):
    # Existing render contexts need not leave the whole card empty. The host
    # serializes model work; each backend supplies its free-memory requirement.
    if isinstance(min_free_mib, bool) or not isinstance(min_free_mib, int) or min_free_mib <= 0:
        raise ValueError('min_free_mib must be a positive integer')
    rows = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free',
        '--format=csv,noheader,nounits'], text=True).splitlines()
    cards = []
    for row in rows:
        index, uid, used, free = [s.strip() for s in row.split(',')]
        cards.append(dict(index=index, uuid=uid, used_mib=int(used), free_mib=int(free)))
    if requested == 'auto':
        candidates = [c for c in cards if c['free_mib'] >= min_free_mib]
    else:
        candidates = [c for c in cards if requested in (c['index'], c['uuid'])]
        if candidates and candidates[0]['free_mib'] < min_free_mib:
            raise RuntimeError(f'Requested GPU is not idle: {candidates[0]}; requires {min_free_mib} MiB free')
    if not candidates:
        raise RuntimeError(f'No idle GPU with at least {min_free_mib} MiB free; retry later.')
    return max(candidates, key=lambda c: c['free_mib'])


def preserve_alpha_forward(self, rgba):
    """Binarize supplied alpha at 125/255 before crop and white compositing."""
    import torch
    import torch.nn.functional as F
    rgb = rgba[:, :3].float().clamp(0, 1)
    alpha = (rgba[:, 3:4].float().clamp(0, 1) > (125.0 / 255.0)).float()
    foreground = alpha[0, 0].bool()
    if not bool(foreground.any()):
        raise ValueError('Input alpha has no foreground above 125/255')
    ys = foreground.any(1).nonzero(as_tuple=False)
    xs = foreground.any(0).nonzero(as_tuple=False)
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    alpha = alpha[:, :, y0:y1, x0:x1]
    rgb = rgb[:, :, y0:y1, x0:x1] * alpha + (1.0 - alpha)
    h, w = rgb.shape[-2:]
    size = (max(1, int(h * .95)), max(1, int(w * .95)))
    rgb = F.interpolate(rgb, size=size, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
    alpha = F.interpolate(alpha, size=size, mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
    rgb, alpha = self._pad(rgb, alpha, h, w)
    if h != w:
        rgb, alpha = self._pad(rgb, alpha, max(h, w), max(h, w))
    return torch.cat([rgb, alpha], 1).contiguous()


def prepare_approved_alpha(processor, rgba, image_size):
    """Apply the reviewed mask and produce the DINO encoder's square canvas."""
    import torch.nn.functional as F
    prepared = preserve_alpha_forward(processor, rgba)
    if prepared.shape[-2:] != (image_size, image_size):
        prepared = F.interpolate(prepared, size=(image_size, image_size), mode='bicubic',
                                 align_corners=False, antialias=True).clamp(0, 1)
    return prepared.contiguous()
