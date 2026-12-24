"""Content-bound pixels; requested channels select artifacts, not cache identity."""
from pathlib import Path
import shutil
from ..assembly.landmark_pose import render_four
from .assembly_runtime import runtime
from .storage import digest, sha


def cached_four(store, paths, cameras, size, *, save_maps=False, modes=None, save_depth=False):
    from .engine import run_task
    from ..render.part_colors import part_color_manifest
    from .storage import write
    root=Path(__file__).resolve().parents[1]
    modes=tuple(dict.fromkeys(modes or ('clay','textured','part_colored')))
    if set(modes)-{'clay','textured','part_colored'}:
        raise ValueError('Unknown assembly render mode')
    state=store.state()
    if state.get('graph'):
        from .graph_flow import current_graph
        graph=current_graph(store)
        manifest=part_color_manifest(graph.assembly_order(),graph.groups)
    else:manifest=part_color_manifest(paths)
    colors={p:manifest['parts'][p]['rgb'] for p in paths}
    color_manifest=dict(palette=manifest['palette'],parts={p:manifest['parts'][p] for p in paths})
    # Checkpoint bytes bind geometry to external source visuals. Validate that
    # source even on a cache hit, before any resident mesh would be loaded.
    from .mesh_artifacts import SUFFIX, checkpoint_base
    for path in paths.values():
        if str(path).endswith(SUFFIX):checkpoint_base(path)
    implementation=[Path(__file__).resolve(),root/'assembly/landmark_pose.py',root/'assembly/camera.py',root/'assembly/front_boxes.py',
        root/'render/raster.py',root/'render/part_colors.py',root/'harness/mesh_artifacts.py']
    # Owner indices depend on part order. GLB hashes include materials/textures;
    # the palette manifest also binds shared-color metadata.
    fp=digest(dict(parts=[(p,sha(f)) for p,f in paths.items()],cameras=cameras,size=size,
        part_colors=color_manifest,implementation={str(p.relative_to(root)):sha(p) for p in implementation}))
    key='assembly_render:'+fp
    metadata=['part_colors.json']+[f'{v}_raster.json' for v in cameras]
    wanted=metadata+[f'{mode}_{v}.png' for mode in modes for v in cameras]
    wanted += [f'{mode}_four_views.png' for mode in modes]
    if save_maps:wanted += [f'{v}_surface.npz' for v in cameras]
    if save_depth:wanted += [f'depth_{v}.npy' for v in cameras]
    prior=state['tasks'].get(key,{})
    previous_directory=prior.get('result',{}).get('directory')

    def requested(result):
        # Subset requests do not expose channels they did not ask for.
        result={k:v for k,v in result.items() if not k.endswith('_four_views')}
        result.update({mode+'_four_views':str(Path(result['directory'])/f'{mode}_four_views.png') for mode in modes})
        return result

    if previous_directory:
        required=[Path(previous_directory)/name for name in wanted]
        if store.cached_task(key,fp,task=prior,paths=required) is not None:
            return requested(prior['result'])
    # Complete entries may lack newly requested artifacts. Reopen this task
    # through the normal transaction/journal, keeping one identity for all
    # channels. Failed tasks still require the normal retry path.
    if prior.get('status')=='complete' and prior.get('fingerprint')==fp:
        store.task(key,status='pending')

    def build(out):
        recover={}
        if prior.get('fingerprint')==fp:
            for item in prior.get('outputs',[]):
                source=store.root/item['path']
                try:
                    if source.is_file() and sha(source)==item['sha256']:recover[source.name]=source
                except OSError:continue
        # With trustworthy camera metadata, supplement the existing directory.
        # Otherwise rebuild metadata in a new directory, retaining valid pixels.
        if previous_directory and all(name in recover for name in metadata):
            out=Path(previous_directory)
        else:
            for name,source in recover.items():shutil.copy2(source,out/name)
        trusted=set(recover)
        for name in wanted:
            file=out/name
            # Existence is not evidence of a completed write. Never re-journal
            # corrupt files or uncommitted outputs from an interrupted attempt.
            if name not in trusted and file.is_file():file.unlink()
        resident=runtime(store)
        meshes={p:resident.source('render:'+p,f) for p,f in paths.items()}
        # All missing channels share one rasterization per affected view.
        result=render_four(meshes,cameras,out,size,save_maps=save_maps,save_depth=save_depth,
            query_cache=resident.queries,query_prefix='assembly',part_colors=colors,modes=modes,repair=True)
        if 'part_colors.json' not in trusted:
            write(out/'part_colors.json',color_manifest)
        outputs=[out/name for name in sorted(trusted | set(wanted))]
        return outputs,result

    return requested(run_task(store,key,fp,build))
