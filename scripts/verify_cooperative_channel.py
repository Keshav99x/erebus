"""Read-only reconstruction of delivery, bytes, fusion and all fixed counts."""
from pathlib import Path
from collections import defaultdict
import argparse, hashlib, json, random, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from erebus.runtime import path, sha256
from erebus.cooperative.channel_runner import load_budget, validate_config
from erebus.cooperative.runner import truth_for_selected
from erebus.cooperative.replay import receive
from erebus.cooperative.fusion import as_json
from erebus.cooperative.evaluation import score_scene, summarize
from erebus.data import NAMES


def verify(directory, repeat):
    root=path(directory); repeat=path(repeat)
    record=json.loads((root/'run.json').read_text()); metrics=json.loads((root/'metrics.json').read_text())
    assert record['status']=='complete' and record['command']=='cooperative-channel'
    assert metrics['split']=='val' and metrics['test_evaluated'] is False and all(metrics['checks'].values())
    validate_config(record['config']); assert metrics['config']==record['config']
    for filename,key in [('metrics.json','metrics_sha256'),('delivery.jsonl','delivery_sha256'),('replay.jsonl','replay_sha256')]:
        assert sha256(root/filename)==record[key],filename
    for filename,digest in record['input_sha256'].items():
        assert sha256(path(record['budget_run'])/filename)==digest
    source,prior,dataset,selected,observations,source_rows,blob=load_budget(record['budget_run'])
    assert record['observations_sha256']==source['observations_sha256']
    settings=json.loads((path(source['cache']).parent/'run.json').read_text())['config']
    truth=truth_for_selected(dataset,selected)
    by_case=defaultdict(list)
    for row in source_rows:by_case[row['case']].append(row)
    totals=defaultdict(int); trial_count=0; link_count=0; sent_count=0; variant_count=0
    with (root/'delivery.jsonl').open() as stream,(root/'replay.jsonl').open() as fused_stream:
        for profile in record['config']['profiles']:
            for seed in profile['seeds']:
                # Source journal fixes case order; JSON output sorts dictionary keys.
                for cid,rows in by_case.items():
                    vid=variant_count;variant_count+=1
                    result=metrics['variants'][str(vid)]
                    assert (result['profile'],result['channel_seed'],result['case'])==(profile['name'],seed,cid)
                    counts=defaultdict(int); scores={'full':[],'overlap':[]}
                    for original in rows:
                        row=json.loads(next(stream)); fused_row=json.loads(next(fused_stream));trial_count+=1
                        context={'variant':vid,'case':cid,'sample_id':original['sample_id'],'receiver':original['receiver']}
                        assert {k:row[k] for k in context}==context and {k:fused_row[k] for k in context}==context
                        assert len(row['links'])==2
                        packets=[]
                        for link,origin in zip(row['links'],original['links']):
                            link_count+=1;n=origin['length'];sender=origin['sender'];counts['attempted_bytes']+=n;counts['attempted_packets']+=int(n>0)
                            assert {k:link[k] for k in ('sender','offset','length')}=={k:origin[k] for k in ('sender','offset','length')}
                            key=json.dumps(['erebus-channel-v1',seed,row['sample_id'],sender,row['receiver']],separators=(',',':'))
                            rng=random.Random(int(hashlib.sha256(key.encode()).hexdigest(),16))
                            erased=rng.random()<profile['loss_probability']
                            delay=rng.randrange(profile['delay_min_ms'],profile['delay_max_ms']+1)
                            expected='not_sent' if n==0 else 'lost' if erased else 'late' if delay>profile['deadline_ms'] else 'on_time'
                            assert link['status']==expected
                            assert link['arrival_ms']==(delay if expected in ('late','on_time') else None)
                            if n:
                                sent_count+=1
                                counts[expected+'_packets']+=1
                                counts[{'lost':'lost_bytes','late':'late_bytes','on_time':'delivered_by_deadline_bytes'}[expected]]+=n
                            else:counts['not_sent_links']+=1
                            if expected=='on_time':packets.append(blob[origin['offset']:origin['offset']+n])
                        obs=observations[row['sample_id']];receiver=row['receiver'];counts['receiver_trials']+=1
                        fused=receive(obs['frame'],receiver,obs['views'],obs['local'][receiver],packets,settings['fusion_iou'])
                        digest=hashlib.sha256(json.dumps(as_json(fused),sort_keys=True,separators=(',',':')).encode()).hexdigest()
                        assert fused_row['fused_sha256']==digest
                        for scope in scores:
                            scores[scope].append(score_scene(fused,truth[row['sample_id']],list(obs['views'].values()),settings['report_conf'],settings['match_iou'],settings['min_visible_fraction'],overlap=scope=='overlap'))
                    counts['arrived_bytes']=counts['late_bytes']+counts['delivered_by_deadline_bytes']
                    assert counts['attempted_bytes']==sum(counts[k] for k in ('lost_bytes','late_bytes','delivered_by_deadline_bytes'))
                    assert counts['attempted_bytes']==prior['cases'][cid]['communication']['attempted_bytes']
                    for key,value in result['communication'].items():assert counts[key]==value,(vid,key)
                    for scope in scores:assert summarize(scores[scope],NAMES)==result[scope],(vid,scope)
                    for key,value in counts.items():totals[key]+=value
        assert not stream.read() and not fused_stream.read()
    assert variant_count==len(metrics['variants'])
    assert json.loads((repeat/'run.json').read_text())['status']=='complete'
    identical={}
    for filename in ('metrics.json','delivery.jsonl','replay.jsonl','contract.json'):
        a=sha256(root/filename);assert a==sha256(repeat/filename),filename
        identical[filename]=a
    return {'variants':variant_count,'receiver_trials':trial_count,'links_checked':link_count,'attempted_packets':sent_count,
            'totals':dict(totals),'delivery_outcomes_independently_reconstructed':True,'all_fusion_hashes_and_class_counts_recomputed':True,
            'identical_repeat_sha256':identical,'input_observations_sha256':source['observations_sha256'],'test_evaluated':False}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='artifacts/cooperative/channel-v1');parser.add_argument('--repeat',default='artifacts/cooperative/channel-v1-repeat')
    args=parser.parse_args();print(json.dumps(verify(args.run,args.repeat),indent=2))


if __name__=='__main__':main()
