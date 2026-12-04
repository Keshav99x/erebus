"""Independent read-only packet journal/accounting verification."""
from pathlib import Path
from collections import defaultdict
import argparse,hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from erebus.runtime import path,sha256
from erebus.cooperative.budget_runner import load_cache
from erebus.cooperative.messages import Detection,View,HEADER,RECORD,decode,encode


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='artifacts/cooperative/budget-v1')
    parser.add_argument('--repeat',default='artifacts/cooperative/budget-v1-repeat')
    args=parser.parse_args();root=path(args.run);repeat=path(args.repeat)
    run=json.loads((root/'run.json').read_text());report=json.loads((root/'metrics.json').read_text())
    assert run['status']=='complete' and not report['test_evaluated'] and report['split']=='val'
    assert sha256(root/'metrics.json')==run['metrics_sha256']
    assert sha256(root/'selections.jsonl')==run['selection_sha256']
    assert sha256(root/'packets.bin')==run['packets_sha256']
    cache,origin,dataset,selected=load_cache(run['cache'])
    assert sha256(path(run['cache']))==run['observations_sha256']
    scenes={s['sample']['id']:s for s in cache['scenes']}
    blob=(root/'packets.bin').read_bytes();cursor=0;trials=0;links=0
    sums=defaultdict(lambda:{'attempted_bytes':0,'delivered_bytes':0,'header_bytes':0,'packets':0,'records':0,'max_packet_bytes':0})
    for line in (root/'selections.jsonl').read_text().splitlines():
        row=json.loads(line);case=report['cases'][row['case']];scene=scenes[row['sample_id']]
        views={a['view']['agent']:View(a['view']['agent'],a['view']['width'],a['view']['height'],tuple(a['view']['crop'])) for a in scene['agents']}
        totals=sums[row['case']];trials+=1;trial_bytes=0
        assert len(row['links'])==2 and {r['sender'] for r in row['links']}==set(range(3))-{row['receiver']}
        for link in row['links']:
            links+=1;n=link['length'];sender=link['sender'];cap=case['budget'];trial_bytes+=n
            assert link['receiver']==row['receiver'] and link['budget']==cap
            if cap is not None:assert n<=cap
            if not n:
                assert link['offset'] is None and not link['selected_ids'];continue
            assert link['offset']==cursor and n>=HEADER.size and (n-HEADER.size)%RECORD.size==0
            packet=blob[cursor:cursor+n];cursor+=n
            decoded=decode(packet,scene['frame_id'],row['receiver'],views)
            assert [d.local_id for d in decoded]==link['selected_ids']
            source=scene['agents'][sender]['detections']
            own={d['local_id']:Detection(d['sender'],d['local_id'],d['class_id'],d['confidence'],tuple(d['box'])) for d in source}
            expected=[own[i] for i in link['selected_ids']]
            if cap is not None:assert all(d.confidence>=origin['config']['report_conf'] for d in expected)
            assert encode(scene['frame_id'],views[sender],row['receiver'],expected)==packet
            totals['attempted_bytes']+=n;totals['delivered_bytes']+=n;totals['header_bytes']+=HEADER.size
            totals['packets']+=1;totals['records']+=len(decoded);totals['max_packet_bytes']=max(totals['max_packet_bytes'],n)
        if case['budget'] is not None:assert trial_bytes<=2*case['budget']
    assert cursor==len(blob)
    for cid,totals in sums.items():
        for key,value in totals.items():assert value==report['cases'][cid]['communication'][key],(cid,key)
    for case in report['cases'].values():
        if case['budget']==0:
            for scope in ('full','overlap'):assert case[scope]==report['cases']['none'][scope]
    for scope in ('full','overlap'):
        assert report['cases']['threshold-matched'][scope]==report['cases']['unrestricted'][scope]
    identical={}
    for filename in ('metrics.json','selections.jsonl','packets.bin','replay.jsonl','comparison.csv'):
        a,b=sha256(root/filename),sha256(repeat/filename);assert a==b,filename
        identical[filename]=a
    print(json.dumps({'cases':len(report['cases']),'receiver_trials':trials,'links_checked':links,
        'packet_blob_bytes':len(blob),'all_caps_and_source_predictions_verified':True,
        'zero_budget_and_threshold_controls_verified':True,'identical_repeat_sha256':identical,
        'input_observations_sha256':sha256(path(run['cache'])),'test_evaluated':False},indent=2))


if __name__=='__main__':main()
