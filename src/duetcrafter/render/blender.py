"""Final assembly figures, rendered by one isolated Blender/Cycles process.

Studio setup adapted from figures/render_teaser.py. Assembly evidence continues
to use its original cameras and rasterizer; these are independently framed figures.
"""
import os
from pathlib import Path
import shutil
import subprocess

from PIL import Image

from ..harness.storage import digest, read, sha, write
from .part_colors import part_color_manifest
from .views import four_view_sheet, sheet


PASTEL_PALETTE = (
    '#B8D9EE', '#F2C5B8', '#C9E1BE', '#D6C9EA', '#F5DDAE',
    '#B8DDD5', '#EDC4D7', '#CCD6EC', '#E5D4BD', '#D5E5AD',
    '#B9DFE5', '#E9CDBE', '#DCD0E9', '#F1D4BC', '#C3DCCB',
    '#DDDDBA', '#C6D3E3', '#E4C8CC', '#CDE1D9', '#E8DABF',
)
VIEWS = ('front', 'back', 'left', 'right', 'hero')
MODES = ('clay', 'textured', 'part_colored')


def final_colors(part_ids, groups=(), *, nodes=()):
    """Keep the complete plan's group/index mapping, with a lighter final palette."""
    manifest = part_color_manifest(part_ids, groups)
    manifest['palette'] = list(PASTEL_PALETTE)
    manifest['color_space'] = 'sRGB; converted to linear for Blender materials'
    sources = {n['id']: n for n in (n.model_dump() if hasattr(n, 'model_dump') else n for n in nodes)}
    for pid, row in manifest['parts'].items():
        color = PASTEL_PALETTE[row['palette_index']]
        row.update(color=color, rgb=[int(color[i:i+2], 16) for i in (1, 3, 5)])
        source = sources.get(row['shared_with'], sources.get(pid, {}))
        procedural = source.get('backend') in ('procedural_python', 'recipe') or bool(source.get('procedural'))
        row['render_style'] = 'white_triangles_black_wire' if procedural else 'mode_material'
    manifest['procedural_style'] = dict(modes=list(MODES), wire_width_pixels=1.0,
        faces='white', edges='black', topology='actual mesh triangles; surface shader only')
    return manifest


def render_contract():
    """Include executable identity, settings and implementation in task caches."""
    executable = shutil.which(os.environ.get('DUETCRAFTER_BLENDER', 'blender'))
    if not executable:
        raise RuntimeError('Final rendering requires Blender; set DUETCRAFTER_BLENDER to its executable')
    binary = Path(executable).resolve()
    size = int(os.environ.get('DUETCRAFTER_FINAL_RENDER_SIZE', '1024'))
    samples = int(os.environ.get('DUETCRAFTER_FINAL_RENDER_SAMPLES', '24'))
    if not 64 <= size <= 4096 or not 1 <= samples <= 4096:
        raise ValueError('Final render size must be 64..4096 and samples 1..4096')
    return dict(renderer='blender_cycles', device='GPU',
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), executable=str(binary),
        executable_size=binary.stat().st_size, executable_mtime_ns=binary.stat().st_mtime_ns,
        size=size, samples=samples, threads=min(12, os.cpu_count() or 1),
        implementation={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name('blender_worker.py'))})


def render_final(source, directory, color_manifest, *, contract=None, parts_directory=None):
    """Render the exported assembly without modifying it; failures never fall back."""
    source = Path(source).resolve()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    contract = render_contract() if contract is None else contract
    fingerprint = digest(dict(source=sha(source), colors=color_manifest, contract=contract))
    progress_path = directory/'blender_progress.json'
    progress = read(progress_path) if progress_path.exists() else {}
    completed = {}
    if progress.get('fingerprint') == fingerprint:
        for name, checksum in progress.get('images', {}).items():
            path = directory/name
            if path.is_file() and sha(path) == checksum:
                completed[name] = checksum
    job = dict(source=str(source), source_sha256=sha(source), output=str(directory),
        fingerprint=fingerprint, settings=contract, colors=color_manifest,
        completed=completed, views=list(VIEWS), modes=list(MODES))
    write(directory/'blender_job.json', job)
    command = [contract['executable'], '--background', '--factory-startup',
        '--threads', str(contract['threads']), '--python-exit-code', '1',
        '--python', str(Path(__file__).with_name('blender_worker.py')),
        '--', str(directory/'blender_job.json')]
    log = directory/'blender.log'
    with log.open('w') as stream:
        try:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=3600)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f'Blender final rendering failed; inspect {log}') from exc
    if sha(source) != job['source_sha256']:
        raise RuntimeError('Assembly changed during final rendering')
    metadata = read(directory/'blender_metadata.json')
    if metadata['fingerprint'] != fingerprint:
        raise ValueError('Blender output does not match this assembly/render job')
    for mode in MODES:
        for view in VIEWS:
            path = directory/f'assembly_{mode}_{view}.png'
            with Image.open(path) as im:
                if im.mode != 'RGBA' or im.size != (contract['size'],)*2 or im.getchannel('A').getbbox() is None:
                    raise ValueError(f'Invalid or empty Blender output: {path}')
        four_view_sheet([directory/f'assembly_{mode}_{v}.png' for v in VIEWS[:4]],
            list(VIEWS[:4]), directory/f'assembly_{mode}_four_views.png')
        shutil.copy2(directory/f'assembly_{mode}_left.png', directory/f'assembly_{mode}_side.png')
    sheet([directory/f'assembly_{m}_hero.png' for m in MODES], list(MODES),
        directory/'assembly_comparison.png', tile=contract['size'], columns=3)
    parts = {}
    if parts_directory is not None:
        parts_directory = Path(parts_directory)
        parts = read(parts_directory/'part_previews.json')['parts']
        for path in parts_directory.iterdir():
            if path.suffix == '.png' or path.name == 'part_previews.json':
                shutil.copy2(path, directory/path.name)
    write(directory/'part_colors.json', color_manifest)
    manifest = dict(parts=parts, raster_backend='blender_cycles', render_contract=contract,
        procedural_style=color_manifest.get('procedural_style'),
        camera_model='independent_orthographic_studio', cameras=metadata['cameras'],
        original_mask_gate_evidence='original_mask_diagnostic',
        metadata='blender_metadata.json', geometry_policy='Exported assembly unchanged; no mesh/UV/pose edits',
        views={v: dict(geo=f'assembly_clay_{v}.png', textured=f'assembly_textured_{v}.png',
            part_colored=f'assembly_part_colored_{v}.png') for v in VIEWS},
        assembly=dict(geo='assembly_clay_front.png', textured='assembly_textured_front.png',
            part_colored='assembly_part_colored_front.png', comparison='assembly_comparison.png',
            geo_four_views='assembly_clay_four_views.png', textured_four_views='assembly_textured_four_views.png',
            part_colored_four_views='assembly_part_colored_four_views.png', part_color_manifest='part_colors.json',
            geo_hero='assembly_clay_hero.png', textured_hero='assembly_textured_hero.png',
            part_colored_hero='assembly_part_colored_hero.png'))
    write(directory/'preview_manifest.json', manifest)
    return manifest
