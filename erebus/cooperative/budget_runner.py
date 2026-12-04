"""Compare byte-limited messages using fixed v1 observations; no inference."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import time
import yaml
from PIL import Image
from ..runtime import path,new_run,sha256,write_json,environment
from ..data import NAMES
from .runner import validate_config as validate_replay,select_scenes,truth_for_selected
from .messages import Detection,HEADER,RECORD,encode,frame_id
from .views import View,make_views
from .replay import receive
from .fusion import as_json
from .evaluation import score_scene,summarize
from .policies import METHODS,select_packet


def validate_config(config):
    keys={'schema_version','split','budgets','methods','random_seeds','diversity_weight'}
    if set(config)!=keys or config['schema_version']!=1 or config['split']!='val':
        raise ValueError('Budget engineering runs require schema v1/validation only; test is sealed.')
    caps=config['budgets'];seeds=config['random_seeds']
    if not caps or len(set(caps))!=len(caps) or any(isinstance(b,bool) or not isinstance(b,int) or b<0 for b in caps):
        raise ValueError('Budgets must be distinct nonnegative integers.')
    if not seeds or len(set(seeds))!=len(seeds) or any(isinstance(s,bool) or not isinstance(s,int) for s in seeds):
        raise ValueError('Random seeds must be distinct integers.')
    if set(config['methods'])!=set(METHODS) or len(config['methods'])!=len(METHODS):
        raise ValueError('All three prespecified methods are required.')
    weight=config['diversity_weight']
    if not isinstance(weight,(int,float)) or not 0<=weight<=1:raise ValueError('Invalid diversity weight.')


def load_cache(filename):
    filename=path(filename);origin=json.loads((filename.parent/'run.json').read_text())
    if origin.get('status')!='complete' or origin.get('command')!='cooperative-replay' or origin.get('test_evaluated') is not False:
        raise ValueError('A completed validation replay cache is required.')
    config=origin['config'];validate_replay(config)
    if origin.get('observations_sha256')!=sha256(filename):raise ValueError('Modified observation cache.')
    cache=json.loads(filename.read_text())
    if set(cache)!={'provenance','scenes'}:raise ValueError('Unexpected observation cache fields.')
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    provenance={'config_sha256':config_hash,'manifest_sha256':origin['manifest_sha256'],
                'pool_sha256':origin['pool_sha256'],'model_sha256':origin['model_sha256']}
    if cache['provenance']!=provenance:raise ValueError('Cache/origin provenance mismatch.')
    root=path(config['dataset']);selected,audit=select_scenes(root,config['scenes'],config['seed'])
    if provenance['manifest_sha256']!=audit['manifest_sha256'] or provenance['pool_sha256']!=audit['pool_index_sha256']:
        raise ValueError('Cache uses a different prepared dataset.')
    checkpoint=path(config['model'])
    if sha256(checkpoint)!=provenance['model_sha256']:raise ValueError('Checkpoint changed since observation collection.')
    lineage=json.loads((checkpoint.parents[2]/'run.json').read_text())
    if lineage.get('command')!='train' or lineage.get('status')!='complete' or lineage.get('dataset_manifest_sha256')!=provenance['manifest_sha256']:
        raise ValueError('Cache checkpoint has mismatched training lineage.')
    if [s['sample'] for s in cache['scenes']]!=selected:raise ValueError('Cache includes unexpected/non-validation scenes.')
    for scene in cache['scenes']:
        if set(scene)!={'sample','frame_id','agents'} or scene['frame_id']!=frame_id(scene['sample']['id']):
            raise ValueError('Unexpected scene cache fields/ID.')
        image=root/scene['sample']['image']
        if sha256(image)!=scene['sample']['image_sha256']:raise ValueError('Selected image changed.')
        with Image.open(image) as im:expected=make_views(*im.size,config['views'])
        if len(scene['agents'])!=3:raise ValueError('Expected three agents.')
        for agent,view in zip(scene['agents'],expected):
            if set(agent)!={'view','detections'} or set(agent['view'])!={'agent','width','height','crop'}:
                raise ValueError('Observation cache must be label-free.')
            av=agent['view'];actual=View(av['agent'],av['width'],av['height'],tuple(av['crop']))
            if actual!=view:raise ValueError('Cache crop geometry mismatch.')
            rows=[]
            for row in agent['detections']:
                if set(row)!={'sender','local_id','class_id','confidence','box'}:
                    raise ValueError('Predicted observations must contain no label fields.')
                rows.append(Detection(row['sender'],row['local_id'],row['class_id'],row['confidence'],tuple(row['box'])))
            encode(scene['frame_id'],view,(view.agent+1)%3,rows)
    return cache,origin,root,selected


def cases_for(config):
    cases=[{'id':m,'method':m,'budget':None,'seed':None} for m in ('none','unrestricted','threshold-matched')]
    for budget in config['budgets']:
        for method in config['methods']:
            seeds=config['random_seeds'] if method=='random' else [None]
            for seed in seeds:
                cases.append({'id':f'{method}-b{budget}'+(f'-s{seed}' if seed is not None else ''),
                              'method':method,'budget':budget,'seed':seed})
    return cases


def run(args):
    config=yaml.safe_load(path(args.config).read_text());validate_config(config)
    cache,origin,root,selected=load_cache(args.cache)
    settings=origin['config'];cutoff=settings['report_conf'];cases=cases_for(config)
    output=new_run(args.output);started=time.perf_counter()
    record={'command':'cooperative-budget','status':'running','split':'val','test_evaluated':False,'config':config,
            'cache':str(path(args.cache)),'observations_sha256':sha256(path(args.cache)),
            'origin_provenance':cache['provenance'],'environment':environment(),
            'source_sha256':{p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    write_json(output/'run.json',record)
    write_json(output/'contract.json',{'config':config,'candidate_cutoff':cutoff,
        'input_provenance':cache['provenance'],'budget_unit':'application bytes per sender-to-receiver link per scene',
        'codec':{'header_bytes':HEADER.size,'record_bytes':RECORD.size,'max_packets_per_link':1},
        'selection':'Sender sees only its own predicted observations; random ordering stable by seed/scene/sender/receiver; confidence descending; selective greedy confidence*(1-weight*max_same_class_IoU_to_selected).',
        'local_information':'No recipient observations, GT, global labels, ACKs or receiver summaries enter ranking.',
        'controls':'No communication; raw unrestricted at collection floor; threshold-matched unrestricted at report cutoff, omitting empty packets.',
        'channel':'Immediate reliable unicast. No loss, delay, link-layer overhead or physical modem/energy claims.',
        'replication':'Five random shuffle seeds; deterministic confidence/selective cases run once. Receiver rotations are paired roles, not independent scenes.',
        'metric':'Same fixed-threshold counts as v1; AP/broader independent validation remain future work.',
        'class_semantics':'Only model-predicted class IDs enter policy; ground-truth labels opened after all choices are frozen.'})
    try:
        observations={}
        for scene in cache['scenes']:
            views={a['view']['agent']:View(a['view']['agent'],a['view']['width'],a['view']['height'],tuple(a['view']['crop'])) for a in scene['agents']}
            local={a['view']['agent']:[Detection(d['sender'],d['local_id'],d['class_id'],d['confidence'],tuple(d['box'])) for d in a['detections']] for a in scene['agents']}
            observations[scene['sample']['id']]={'frame':scene['frame_id'],'views':views,'local':local}
        trials=[]
        totals={case['id']:{'attempted_bytes':0,'delivered_bytes':0,'header_bytes':0,'packets':0,'records':0,'links':0,
                  'omitted_by_budget':0,'filtered_by_cutoff':0,'max_packet_bytes':0,'receiver_trials':0} for case in cases}
        # Freeze every policy choice and encoded payload before evaluator labels are opened.
        with (output/'packets.bin').open('wb') as blob,(output/'selections.jsonl').open('w') as journal:
            for case in cases:
                print(f'Selecting {case["id"]}',flush=True)
                for sample_id,obs in observations.items():
                    for receiver in range(3):
                        packets=[];links=[];stats=totals[case['id']];stats['receiver_trials']+=1
                        for sender in range(3):
                            if sender==receiver:continue
                            own=obs['local'][sender];method=case['method'];budget=case['budget']
                            if method in METHODS:
                                packet,selection=select_packet(obs['frame'],obs['views'][sender],receiver,own,budget,method,
                                    seed=case['seed'] or 0,candidate_min_conf=cutoff,diversity_weight=config['diversity_weight'])
                            else:
                                chosen=[] if method=='none' else [d for d in own if method=='unrestricted' or d.confidence>=cutoff]
                                packet=encode(obs['frame'],obs['views'][sender],receiver,chosen) if chosen or method=='unrestricted' else None
                                selection={'selected_ids':[d.local_id for d in chosen],'omitted_by_budget':0,
                                           'filtered_by_cutoff':len(own)-len(chosen) if method=='threshold-matched' else 0}
                            length=len(packet) if packet else 0
                            if budget is not None and length>budget:raise AssertionError('Byte budget violated.')
                            offset=blob.tell() if packet else None
                            if packet:blob.write(packet);packets.append(packet)
                            stats['attempted_bytes']+=length;stats['delivered_bytes']+=length
                            stats['header_bytes']+=HEADER.size if packet else 0;stats['packets']+=int(packet is not None)
                            stats['records']+=(length-HEADER.size)//RECORD.size if packet else 0;stats['links']+=1
                            stats['max_packet_bytes']=max(stats['max_packet_bytes'],length)
                            stats['omitted_by_budget']+=selection['omitted_by_budget'];stats['filtered_by_cutoff']+=selection['filtered_by_cutoff']
                            links.append({'sender':sender,'receiver':receiver,'offset':offset,'length':length,
                                          'budget':budget,**selection})
                        journal.write(json.dumps({'case':case['id'],'sample_id':sample_id,'receiver':receiver,'links':links})+'\n')
                        trials.append((case,sample_id,receiver,packets))
        record['selection_sha256']=sha256(output/'selections.jsonl');record['packets_sha256']=sha256(output/'packets.bin')
        truth=truth_for_selected(root,selected)
        scores={case['id']:{scope:[] for scope in ('full','overlap')} for case in cases}
        checks={'all_packet_caps_respected':True,'zero_budget_equals_local':True,'threshold_control_equals_unrestricted_counts':True,
                'raw_references_match_v1':True,'choices_frozen_before_truth':True}
        with (output/'replay.jsonl').open('w') as stream:
            for case,sample_id,receiver,packets in trials:
                obs=observations[sample_id]
                fused=receive(obs['frame'],receiver,obs['views'],obs['local'][receiver],packets,settings['fusion_iou'])
                if case['budget']==0:
                    if as_json(fused)!=as_json(receive(obs['frame'],receiver,obs['views'],obs['local'][receiver],[],settings['fusion_iou'])):
                        raise AssertionError('Zero budget differs from local-only.')
                for scope in ('full','overlap'):
                    scores[case['id']][scope].append(score_scene(fused,truth[sample_id],list(obs['views'].values()),cutoff,
                        settings['match_iou'],settings['min_visible_fraction'],overlap=scope=='overlap'))
                stream.write(json.dumps({'case':case['id'],'sample_id':sample_id,'receiver':receiver,'fused':as_json(fused)})+'\n')
        results={case['id']:{**case,'communication':totals[case['id']],
                     **{scope:summarize(scores[case['id']][scope],NAMES) for scope in ('full','overlap')}} for case in cases}
        for scope in ('full','overlap'):
            if results['threshold-matched'][scope]!=results['unrestricted'][scope]:raise AssertionError('Confidence-cutoff control changed fixed metrics.')
        original=json.loads((path(args.cache).parent/'metrics.json').read_text())
        for method in ('none','unrestricted'):
            for scope in ('full','overlap'):
                if results[method][scope]!=original['policies'][method][scope]:raise AssertionError('Reference metrics differ from v1.')
            if totals[method]['attempted_bytes']!=original['policies'][method]['communication']['bytes']:
                raise AssertionError('Reference byte accounting differs from v1.')
        if (output/'packets.bin').stat().st_size!=sum(t['attempted_bytes'] for t in totals.values()):raise AssertionError('Packet blob does not reconcile.')
        report={'engineering_only':True,'split':'val','test_evaluated':False,'scenes':len(selected),'receiver_trials_per_case':3*len(selected),
                'report_conf':cutoff,'match_iou':settings['match_iou'],'config':config,'checks':checks,'cases':results}
        write_json(output/'metrics.json',report)
        with (output/'comparison.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=['case','method','budget','seed','scope','class','tp','fp','fn','instances','precision','recall','bytes_per_receiver'])
            writer.writeheader()
            for cid,result in results.items():
                for scope in ('full','overlap'):
                    for name,values in result[scope]['per_class'].items():
                        writer.writerow({'case':cid,'method':result['method'],'budget':result['budget'],'seed':result['seed'],'scope':scope,'class':name,
                                         **values,'bytes_per_receiver':result['communication']['attempted_bytes']/result['communication']['receiver_trials']})
        record.update(status='complete',elapsed_seconds=time.perf_counter()-started,metrics_sha256=sha256(output/'metrics.json'))
        print(json.dumps({'output':str(output),'cases':len(cases),'receiver_trials':len(trials),'checks':checks},indent=2))
        return {'output':str(output),'status':'complete','cases':len(cases)}
    except Exception as exc:
        record.update(status='failed',error=str(exc));raise
    finally:write_json(output/'run.json',record)
