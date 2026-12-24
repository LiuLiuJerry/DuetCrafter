"""CLI for DuetCrafter's multiview graph workflow."""
import argparse
import json
from pathlib import Path
import sys
from ..harness.storage import read
from ..harness.engine import run, retry
from ..harness.generation import TaskChannel, agent_status
from ..harness.agent_context import redact_text
from ..harness.release import open_run, publish_finished, result as published_plan, start, working_path


def main(argv=None):
    parser=argparse.ArgumentParser(prog='duetcrafter')
    sub=parser.add_subparsers(dest='command',required=True)
    new=sub.add_parser('new',help='Start a multiview run from a reference image')
    new.add_argument('--run',type=Path,required=True);new.add_argument('--image',type=Path,required=True)
    new.add_argument('--graph-policy',type=Path)
    new.add_argument('--config',type=Path,help='YAML with agent, pipeline, decomposition, generation, assembly and review settings')
    new.add_argument('--reviewer-max-rounds',type=int,help='Maximum independent lightweight reviews per run (default 3)')
    new.add_argument('--reference-views',type=Path,help='Lightweight whole-object reference directory with front/back/left/right PNGs')
    new.add_argument('--agent-model',help='Agent base model, used to choose the default pipeline')
    new.add_argument('--pipeline',choices=('auto','classic','lightweight'))
    new.add_argument('--decomposition-level',type=int,choices=(1,2,3),
                     help='Group small accessories with hosts (1), separate objects and accessories (2), or split composite objects into physical components (3)')
    new.add_argument('--config-dir',type=Path);new.add_argument('--brief',default='')
    p=sub.add_parser('edit',help='Regenerate one part of a published result')
    p.add_argument('source',type=Path);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--spec',type=Path,required=True);p.add_argument('--config-dir',type=Path,required=True)
    for name in ('run','start','session'):
        p=sub.add_parser(name);p.add_argument('run',type=Path);p.add_argument('--gpu',default='auto')
        p.add_argument('--texture-gpu',help='Optional separate GPU for the lightweight texture model')
        if name=='session':
            p.add_argument('--reviewer',choices=('host','codex'),default='host',
                           help='Lightweight visual review by a separate host agent or a fresh Codex CLI process')
        if name=='run':p.add_argument('--watch',action='store_true')
        else:p.add_argument('--native-packets',action=argparse.BooleanOptionalAction,default=True,help='Bounded native-image packets for a tool-host adapter; structured responses on stdin')
    for name in ('status','next-request','retry','export'):
        p=sub.add_parser(name);p.add_argument('run',type=Path)
    p=sub.add_parser('record-model-call',help='Record actual host token/model/timing receipt without submitting a task')
    p.add_argument('run',type=Path);p.add_argument('receipt',type=Path)
    p=sub.add_parser('submit');p.add_argument('run',type=Path);p.add_argument('request_id');p.add_argument('response',type=Path)
    p.add_argument('--request-sha256')
    p=sub.add_parser('mcp');p.add_argument('run',type=Path);p.add_argument('--gpu',default='auto')
    a=parser.parse_args(argv)
    try:
        if a.command=='new':
            from ..pipeline import RunConfig,read_config,resolve_mode
            config=read_config(a.config) if a.config else RunConfig()
            graph_policy=read(a.graph_policy) if a.graph_policy else {}
            level = a.decomposition_level if a.decomposition_level is not None else config.decomposition_level
            if level is not None:
                graph_policy['decomposition_level'] = level
            if graph_policy.setdefault('image_pipeline','multiview') != 'multiview':
                raise ValueError('New DuetCrafter runs use the multiview image pipeline')
            graph_policy['stop_after']='assembly'
            graph_policy.setdefault('model',{})['texture']=True
            selected = a.pipeline if a.pipeline is not None else (config.pipeline if a.config else None)
            graph_policy.update(config.model_dump(include={'generation','assembly','reviewer'}, exclude_unset=True))
            model = a.agent_model or config.agent.model or graph_policy.get('agent_model')
            requested = selected if selected is not None else graph_policy.get('pipeline_mode', 'auto')
            mode = resolve_mode(model, requested)
            if mode == 'lightweight':
                from ..lightweight.session import create
                if a.reviewer_max_rounds is not None:
                    graph_policy.setdefault('reviewer', {})['max_rounds'] = a.reviewer_max_rounds
                result = create(a.run,a.image,config_dir=a.config_dir,brief=a.brief,
                                reference_views=a.reference_views,
                                graph_policy=graph_policy,agent_model=model)
                print(json.dumps(result,ensure_ascii=False,indent=2))
                return
            if a.reference_views is not None:
                raise ValueError('--reference-views requires lightweight')
            if a.reviewer_max_rounds is not None:
                raise ValueError('--reviewer-max-rounds requires lightweight')
            store=start(a.run,a.image,config_dir=a.config_dir,brief=a.brief,graph_policy=graph_policy,
                        agent_model=model,
                        pipeline=selected)
            result=dict(run=str(a.run.resolve()),status=store.state()['status'])
            if graph_policy.get('decomposition_level') is not None:
                result['decomposition_level']=graph_policy['decomposition_level']
        elif a.command=='edit':
            from ..harness.editing import start_edit
            store=start_edit(a.source,a.run,read(a.spec),config_dir=a.config_dir)
            result=dict(run=str(a.run.resolve()),status=store.state()['status'])
        elif (a.run/'tmp'/'lightweight.json').is_file() or (a.run.name=='tmp' and (a.run/'lightweight.json').is_file()):
            from ..lightweight.session import serve, status
            if a.command=='status':
                result=status(a.run)
            elif a.command=='export':
                from ..lightweight.session import export_result
                result=export_result(a.run)
            elif a.command in ('run','start','session'):
                from ..lightweight.reviewer import codex_review
                serve(a.run,a.gpu,a.texture_gpu,
                      review_agent=codex_review if getattr(a,'reviewer','host')=='codex' else None)
                return
            else:
                raise ValueError('Lightweight uses the session command and a trusted model.py script')
        elif a.command=='mcp':
            from .mcp import serve
            serve(a.run,gpu=a.gpu);return
        else:
            published=published_plan(a.run) if a.command=='status' else None
            if published is not None:
                if working_path(a.run).is_dir():
                    publish_finished(open_run(a.run))
                print(json.dumps(dict(status=published['status'],output=str(a.run.resolve())),indent=2))
                return
            store=open_run(a.run)
            if a.command=='run':result=dict(status=run(store,a.gpu,a.watch))
            elif a.command in ('start','session'):
                if a.native_packets:
                    from ..harness.generation import AssemblySession
                    from .packet_transport import serve_packets
                    serve_packets(AssemblySession(store,a.gpu));return
                from ..harness.generation import interactive_session
                interactive_session(store,a.gpu)
                return
            elif a.command=='status':
                result=agent_status(store)
            elif a.command=='record-model-call':
                result=TaskChannel(store).record_model_call(**read(a.receipt))
            elif a.command=='next-request':result=TaskChannel(store).pending(include_images=True)
            elif a.command=='submit':result=TaskChannel(store).submit_artifact(a.request_id,read(a.response),a.request_sha256)
            elif a.command=='retry':retry(store);result=dict(status='ready')
            elif a.command=='export':
                result=publish_finished(store, force=True)
                if result is None:
                    raise ValueError('Export requires a finished assembly')
            if a.command in ('run','status'):
                result=publish_finished(store) or result
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (ValueError,RuntimeError,FileNotFoundError) as e:
        print(json.dumps(dict(error=redact_text(str(e))),ensure_ascii=False),file=sys.stderr)
        raise SystemExit(1)


if __name__=='__main__':main()
