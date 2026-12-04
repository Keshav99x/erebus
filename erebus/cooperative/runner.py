"""Validation-only engineering replay with immutable observations and provenance."""
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import json
import random
import time
import yaml
from PIL import Image
from ..runtime import path,sha256,write_json,new_run,environment,device
from ..data import NAMES
from ..model import load_model
from .views import View,make_views
from .messages import Detection,encode,decode,frame_id,HEADER,RECORD
from .fusion import fuse,as_json
from .replay import receive
from .evaluation import score_scene,summarize
from .visualize import montage


def validate_config(config):
    keys={'schema_version','dataset','model','scenes','seed','split','imgsz','predict_conf','predict_iou',
          'report_conf','fusion_iou','match_iou','min_visible_fraction','views'}
    if set(config)!=keys or config['schema_version']!=1 or config['split']!='val':
        raise ValueError('Engineering replay requires schema v1 and validation split only; test is sealed.')
    if not isinstance(config['scenes'],int) or config['scenes']<=0 or not isinstance(config['seed'],int):
        raise ValueError('Positive scene count and integer seed required.')
    if not isinstance(config['imgsz'],int) or config['imgsz']<32 or config['imgsz']%32:
        raise ValueError('Image size must be a positive multiple of 32.')
    for key in ('predict_conf','report_conf','predict_iou','fusion_iou','match_iou','min_visible_fraction'):
        if not 0 < config[key] < 1:raise ValueError(f'Invalid {key}.')
    if config['predict_conf']>config['report_conf']:raise ValueError('Prediction cutoff exceeds report cutoff.')
    make_views(640,480,config['views'])


def select_scenes(root,count,seed):
    """Only the hashed label-free pool is parsed; annotation manifest is hashed."""
    audit=json.loads((root/'audit.json').read_text())
    if sha256(root/'manifest.jsonl')!=audit['manifest_sha256'] or sha256(root/'pool.jsonl')!=audit['pool_index_sha256']:
        raise ValueError('Dataset provenance mismatch.')
    rows=[json.loads(line) for line in (root/'pool.jsonl').read_text().splitlines()]
    fields={'id','image','group','image_sha256','split'}
    if any(set(r)!=fields for r in rows):raise ValueError('Replay observations require a label-free index.')
    rng=random.Random(seed); by_source=defaultdict(lambda:defaultdict(list))
    for row in rows:
        if row['split']=='val':by_source[row['id'].split('_',1)[0]][row['group']].append(row)
    order={source:sorted(groups) for source,groups in by_source.items()}
    for groups in order.values():rng.shuffle(groups)
    selected=[];used=set()
    while len(selected)<count:
        progressed=False
        for source in sorted(order):
            while order[source] and order[source][-1] in used:order[source].pop()
            if order[source] and len(selected)<count:
                group=order[source].pop();used.add(group)
                selected.append(rng.choice(sorted(by_source[source][group],key=lambda r:r['id'])))
                progressed=True
        if not progressed:raise ValueError('Requested more scenes than distinct validation groups.')
    if len({frame_id(r['id']) for r in selected})!=len(selected):raise ValueError('Frame-ID hash collision.')
    return selected,audit


def truth_for_selected(root,selected):
    ids={r['id'] for r in selected};truth={}
    for line in (root/'manifest.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['id'] in ids:
            if row['split']!='val':raise ValueError('Non-validation truth requested.')
            truth[row['id']]=row['labels']
    if set(truth)!=ids:raise ValueError('Missing selected validation labels.')
    return truth


def collect(config,selected,root,chosen):
    model=load_model(config['model'])
    if [model.names[i] for i in range(len(model.names))]!=NAMES:raise ValueError('Model class order mismatch.')
    scenes=[]
    for index,row in enumerate(selected):
        filename=root/row['image']
        if sha256(filename)!=row['image_sha256']:raise ValueError('Selected image bytes changed.')
        with Image.open(filename) as handle:image=handle.convert('RGB')
        views=make_views(*image.size,config['views'])
        predictions=model.predict([image.crop(v.crop) for v in views],device=chosen,imgsz=config['imgsz'],
                                  conf=config['predict_conf'],iou=config['predict_iou'],max_det=300,save=False,verbose=False)
        agents=[]
        for view,result in zip(views,predictions):
            detections=[Detection(view.agent,j,int(cls),float(conf),view.to_reference(box))
                        for j,(box,conf,cls) in enumerate(zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist(),result.boxes.cls.tolist()))]
            agents.append({'view':asdict(view),'detections':[asdict(d) for d in detections]})
        scenes.append({'sample':row,'frame_id':frame_id(row['id']),'agents':agents})
        print(f'Observed scene {index+1}/{len(selected)} ({row["id"]})',flush=True)
    return scenes


def run(args):
    config=yaml.safe_load(path(args.config).read_text())
    if args.scenes is not None:config['scenes']=args.scenes
    validate_config(config)
    root=path(config['dataset']);selected,audit=select_scenes(root,config['scenes'],config['seed'])
    for row in selected:
        if sha256(root/row['image'])!=row['image_sha256']:
            raise ValueError('Selected image bytes changed.')
    checkpoint=path(config['model'])
    lineage_file=checkpoint.parents[2]/'run.json'
    lineage=json.loads(lineage_file.read_text()) if lineage_file.is_file() else {}
    if lineage.get('command')!='train' or lineage.get('dataset_manifest_sha256')!=audit['manifest_sha256'] or lineage.get('status')!='complete':
        raise ValueError('A completed fresh-training checkpoint matching this manifest is required.')
    import hashlib
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    provenance={'config_sha256':config_hash,'manifest_sha256':audit['manifest_sha256'],
                'pool_sha256':audit['pool_index_sha256'],'model_sha256':sha256(checkpoint)}
    chosen=device(args.device) if not args.cache else None
    output=new_run(args.output);started=time.perf_counter()
    sources={str(p.relative_to(Path(__file__).parents[1])):sha256(p) for p in Path(__file__).parent.glob('*.py')}
    run_record={'command':'cooperative-replay','status':'running','split':'val','test_evaluated':False,'config':config,
                **provenance,'source_sha256':sources,'environment':environment(),'inference_device':chosen,
                'cache_source':str(path(args.cache)) if args.cache else None}
    write_json(output/'run.json',run_record);write_json(output/'contract.json',{'config':config,**provenance,
        'claims':'2D crop replay only; no true multi-view geometry, metric position, robot dynamics or acoustic validation',
        'metric':'fixed-confidence class-aware one-to-one diagnostic counts; not AP',
        'reference_scope':'eligible full scene; overlap-only restricts GT/prediction centers to >=2 crops',
        'packet':{'header_bytes':HEADER.size,'detection_bytes':RECORD.size,'encoding':'network-order float32 score/xyxy, pixel reference frame',
                  'routing':'two unicast neighbors to each rotated receiver; each delivery counted once',
                  'geometry':'known crop registration assumed; dimensions/crop/reference-frame ID carried in each packet',
                  'other_overhead':'no ACK/retry/request traffic implemented; static agents/codec configured before run'},
        'channel':'immediate reliable delivery; no finite budget, queue, delay or loss model yet',
        'threshold_selection':'predeclared engineering defaults; not optimized or deployment-calibrated'})
    try:
        if args.cache:
            cachefile=path(args.cache);origin=json.loads((cachefile.parent/'run.json').read_text())
            if origin.get('status')!='complete' or origin.get('observations_sha256')!=sha256(cachefile):
                raise ValueError('Observation cache is incomplete or modified.')
            cache=json.loads(cachefile.read_text())
            if cache['provenance']!=provenance or [s['sample'] for s in cache['scenes']]!=selected:
                raise ValueError('Observation cache belongs to a different checkpoint/configuration/scenes.')
            run_record['inference_device']=origin['inference_device']
        else:
            cache={'provenance':provenance,'scenes':collect(config,selected,root,chosen)}
        write_json(output/'observations.json',cache)
        run_record['observations_sha256']=sha256(output/'observations.json')
        # Ground truth is opened only after all observations are frozen on disk.
        truth=truth_for_selected(root,selected)
        scores={p:{scope:[] for scope in ('full','overlap')} for p in ('none','unrestricted')}
        totals={p:{'bytes':0,'header_bytes':0,'packets':0,'records':0,'receiver_trials':0} for p in scores}
        examples=[];checks={'no_communication_equivalence':True,'unrestricted_equivalence':True,'packet_roundtrip_count':0}
        with (output/'replay.jsonl').open('w') as stream:
            for scene in cache['scenes']:
                views={a['view']['agent']:View(a['view']['agent'],a['view']['width'],a['view']['height'],tuple(a['view']['crop'])) for a in scene['agents']}
                local={a['view']['agent']:[Detection(d['sender'],d['local_id'],d['class_id'],d['confidence'],tuple(d['box'])) for d in a['detections']] for a in scene['agents']}
                visual_results={}
                for receiver in range(3):
                    packets=[encode(scene['frame_id'],views[sender],receiver,local[sender]) for sender in range(3) if sender!=receiver]
                    # Store real wire bytes, not JSON-size estimates, for audit/replay.
                    packet_dir=output/'packets'/scene['sample']['id'];packet_dir.mkdir(parents=True,exist_ok=True)
                    for sender,packet in zip([s for s in range(3) if s!=receiver],packets):
                        (packet_dir/f'{sender}-to-{receiver}.bin').write_bytes(packet)
                        checks['packet_roundtrip_count']+=1
                    for policy in scores:
                        delivered=[] if policy=='none' else packets
                        fused=receive(scene['frame_id'],receiver,views,local[receiver],delivered,config['fusion_iou'])
                        reference=list(local[receiver])
                        for packet in delivered:reference.extend(decode(packet,scene['frame_id'],receiver,views))
                        if as_json(fused)!=as_json(fuse(reference,config['fusion_iou'])):raise AssertionError('Reference equivalence failed.')
                        byte_count=sum(map(len,delivered))
                        stats=totals[policy];stats['bytes']+=byte_count;stats['header_bytes']+=len(delivered)*HEADER.size
                        stats['packets']+=len(delivered);stats['records']+=sum((len(p)-HEADER.size)//RECORD.size for p in delivered);stats['receiver_trials']+=1
                        for scope in ('full','overlap'):
                            scores[policy][scope].append(score_scene(fused,truth[scene['sample']['id']],list(views.values()),
                                config['report_conf'],config['match_iou'],config['min_visible_fraction'],overlap=scope=='overlap'))
                        stream.write(json.dumps({'sample_id':scene['sample']['id'],'receiver':receiver,'policy':policy,
                                                 'bytes':byte_count,'fused':as_json(fused)})+'\n')
                        visual_results[(policy,receiver)]={'bytes':byte_count,'fused':fused}
                if len(examples)<3:
                    with Image.open(root/scene['sample']['image']) as handle:image=handle.convert('RGB')
                    examples.append((image,list(views.values()),{k:fuse(v,config['fusion_iou']) for k,v in local.items()},visual_results,scene['sample']['id']))
        report={'engineering_only':True,'split':'val','scenes':len(selected),'distinct_groups':len({r['group'] for r in selected}),
                'receiver_rotation':True,'replications':'one scene/view selection; three receiver rotations are paired roles, not independent scenes',
                'predict_conf':config['predict_conf'],'report_conf':config['report_conf'],'match_iou':config['match_iou'],
                'test_evaluated':False,'ground_truth_instances_repeated_per_receiver':True,'checks':checks,'policies':{}}
        for policy in scores:
            report['policies'][policy]={'communication':totals[policy],**{scope:summarize(scores[policy][scope],NAMES) for scope in scores[policy]}}
        write_json(output/'metrics.json',report)
        for index,(image,views,local,visual_results,sample_id) in enumerate(examples):
            filename='replay-example.png' if index==0 else f'replay-example-{index+1:02d}.png'
            montage(image,views,local,visual_results,output/filename,sample_id)
        run_record.update(status='complete',elapsed_seconds=time.perf_counter()-started)
        print(json.dumps({'output':str(output),'scenes':len(selected),'checks':checks,'communication':totals},indent=2))
        return {'output':str(output),'status':'complete','scenes':len(selected)}
    except Exception as exc:
        run_record.update(status='failed',error=str(exc));raise
    finally:write_json(output/'run.json',run_record)
