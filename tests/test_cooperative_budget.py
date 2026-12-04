from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import hashlib,json
import pytest,yaml
from PIL import Image
from erebus.cooperative.messages import Detection,decode,encode,frame_id
from erebus.cooperative.views import make_views
from erebus.cooperative.policies import select_packet,rank_local,METHODS
from erebus.cooperative.budget_runner import validate_config,load_cache,run


def view():return make_views(100,100,[[0,0,.6,1],[.2,0,.8,1],[.4,0,1,1]])[1]
def detections():
    return [Detection(1,i,i%5,.99-i*.02,(22.+i,10.,27.+i,20.)) for i in range(15)]


@pytest.mark.parametrize('method',METHODS)
def test_packet_caps_include_header_and_never_send_partial_records(method):
    for budget in (0,1,38,62,63,64,87,88,128,256,512):
        packet,stats=select_packet(1,view(),0,detections(),budget,method)
        assert stats['bytes']==(len(packet) if packet else 0)<=budget
        assert stats['selected']==min(15,max(0,(budget-38)//25))
        if budget<63:assert packet is None
        else:
            assert len(packet)==38+25*stats['selected']
            decoded=decode(packet,1,0,{1:view()})
            assert len(decoded)==stats['selected']


@pytest.mark.parametrize('method',METHODS)
def test_nested_and_order_independent_selection(method):
    small,a=select_packet(11,view(),0,detections(),88,method,seed=42)
    large,b=select_packet(11,view(),0,list(reversed(detections())),128,method,seed=42)
    assert b['selected_ids'][:2]==a['selected_ids']
    same,c=select_packet(11,view(),0,detections(),128,method,seed=42)
    assert same==large and c==b


def test_selective_avoids_redundant_boxes_without_global_knowledge():
    rows=[Detection(1,0,4,.9,(25,20,45,40)),Detection(1,1,4,.89,(26,20,46,40)),Detection(1,2,4,.7,(60,20,80,40))]
    _,confidence=select_packet(1,view(),0,rows,88,'confidence')
    _,selective=select_packet(1,view(),0,rows,88,'selective')
    assert confidence['selected_ids']==[0,1] and selective['selected_ids']==[0,2]
    assert rank_local(rows,'selective',1,1,1,0,0)==rank_local(rows,'confidence',1,1,1,0,0)


def test_candidates_are_predicted_only_and_empty_packets_are_omitted(monkeypatch):
    def no_files(*args,**kwargs):raise AssertionError('Policy cannot read labels/files')
    monkeypatch.setattr(Path,'open',no_files)
    packet,stats=select_packet(1,view(),0,[Detection(1,0,4,.1,(30,20,40,40))],2048,'confidence')
    assert packet is None and stats['filtered_by_cutoff']==1 and stats['bytes']==0
    with pytest.raises(ValueError):select_packet(1,view(),0,[Detection(2,0,4,.9,(45,20,55,40))],128,'random')
    with pytest.raises(ValueError):select_packet(1,view(),0,[],True,'confidence')
    with pytest.raises(ValueError):select_packet(1,view(),0,[],-1,'confidence')


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def complete_cache(tmp_path,monkeypatch):
    from erebus import runtime
    from erebus.cooperative import budget_runner
    monkeypatch.setattr(runtime,'ROOT',tmp_path)
    monkeypatch.setattr(budget_runner,'environment',lambda:{'unit_test':True})
    dataset=tmp_path/'dataset';(dataset/'images/val').mkdir(parents=True)
    image=dataset/'images/val/scene.png';Image.new('RGB',(100,100),'white').save(image)
    sample={'id':'trashcan_scene','image':'images/val/scene.png','group':'trashcan:scene','image_sha256':digest(image),'split':'val'}
    (dataset/'pool.jsonl').write_text(json.dumps(sample)+'\n')
    (dataset/'manifest.jsonl').write_text(json.dumps({**sample,'labels':[[4,[.9,.3,.1,.2]]]})+'\n')
    audit={'manifest_sha256':digest(dataset/'manifest.jsonl'),'pool_index_sha256':digest(dataset/'pool.jsonl')}
    (dataset/'audit.json').write_text(json.dumps(audit))
    model=tmp_path/'train/yolo/weights/best.pt';model.parent.mkdir(parents=True);model.write_bytes(b'fixture checkpoint, never loaded')
    (tmp_path/'train/run.json').write_text(json.dumps({'command':'train','status':'complete','dataset_manifest_sha256':audit['manifest_sha256']}))
    config={'schema_version':1,'dataset':str(dataset),'model':str(model),'scenes':1,'seed':42,'split':'val','imgsz':320,
            'predict_conf':.05,'report_conf':.25,'predict_iou':.7,'fusion_iou':.5,'match_iou':.5,'min_visible_fraction':.5,
            'views':[[0,0,.6,1],[.2,0,.8,1],[.4,0,1,1]]}
    provenance={'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
                'manifest_sha256':audit['manifest_sha256'],'pool_sha256':audit['pool_index_sha256'],'model_sha256':digest(model)}
    views=make_views(100,100,config['views']);agents=[]
    for v in views:
        ds=[Detection(2,0,4,.9,(85,20,95,40))] if v.agent==2 else ([Detection(1,0,4,.1,(40,20,50,40))] if v.agent==1 else [])
        agents.append({'view':asdict(v),'detections':[asdict(d) for d in ds]})
    cache=tmp_path/'cache';cache.mkdir();filename=cache/'observations.json'
    filename.write_text(json.dumps({'provenance':provenance,'scenes':[{'sample':sample,'frame_id':frame_id(sample['id']),'agents':agents}]}))
    origin={'command':'cooperative-replay','status':'complete','test_evaluated':False,'config':config,**provenance,'observations_sha256':digest(filename)}
    (cache/'run.json').write_text(json.dumps(origin))
    names=['rov','fish','other_sea_life','plant','trash']
    def metrics(tp=0,fn=0):
        result={name:{'tp':0,'fp':0,'fn':0,'instances':0,'precision':None,'recall':None} for name in names}
        if tp+fn:result['trash']={'tp':tp,'fp':0,'fn':fn,'instances':3,'precision':1.0,'recall':tp/3}
        return {'per_class':result,'trash_false_predictions_overlapping_sea_life':0}
    original={'policies':{'none':{'full':metrics(1,2),'overlap':metrics(),'communication':{'bytes':0}},
                           'unrestricted':{'full':metrics(3,0),'overlap':metrics(),'communication':{'bytes':328}}}}
    (cache/'metrics.json').write_text(json.dumps(original))
    return filename,config


def test_end_to_end_budget_pipeline_known_target_and_exact_traffic(complete_cache,tmp_path):
    filename,_=complete_cache
    config={'schema_version':1,'split':'val','budgets':[0,62,63],'methods':list(METHODS),'random_seeds':[11,42],'diversity_weight':.5}
    cfg=tmp_path/'budget.yaml';cfg.write_text(yaml.safe_dump(config))
    result=run(SimpleNamespace(config=str(cfg),cache=str(filename),output=str(tmp_path/'out')))
    report=json.loads((tmp_path/'out/metrics.json').read_text())
    assert result['cases']==15 and all(report['checks'].values())
    assert report['cases']['none']['full']['per_class']['trash']['tp']==1
    assert report['cases']['confidence-b62']['full']['per_class']['trash']['tp']==1
    full=report['cases']['confidence-b63']
    assert full['full']['per_class']['trash']['tp']==3
    assert full['communication']['attempted_bytes']==126
    assert report['cases']['unrestricted']['communication']['attempted_bytes']==328
    assert report['cases']['threshold-matched']['communication']['attempted_bytes']==126
    blob=(tmp_path/'out/packets.bin').read_bytes()
    total=0
    for line in (tmp_path/'out/selections.jsonl').read_text().splitlines():
        for link in json.loads(line)['links']:
            total+=link['length']
            if link['budget'] is not None:assert link['length']<=link['budget']
            if link['length']:assert len(blob[link['offset']:link['offset']+link['length']])==link['length']
    assert total==len(blob)


def test_cache_tampering_and_hidden_labels_are_rejected(complete_cache):
    filename,_=complete_cache
    cache=json.loads(filename.read_text());cache['scenes'][0]['agents'][0]['detections']=[{'labels':'oracle'}]
    filename.write_text(json.dumps(cache))
    with pytest.raises(ValueError,match='Modified'):load_cache(filename)
    origin=json.loads((filename.parent/'run.json').read_text());origin['observations_sha256']=digest(filename)
    (filename.parent/'run.json').write_text(json.dumps(origin))
    with pytest.raises(ValueError,match='label fields'):load_cache(filename)


def test_budget_config_cannot_unlock_final_test():
    config={'schema_version':1,'split':'test','budgets':[0,128],'methods':list(METHODS),'random_seeds':[42],'diversity_weight':.5}
    with pytest.raises(ValueError,match='test is sealed'):validate_config(config)


def test_channel_end_to_end_delivery_isolation_reproducibility_and_tamper_guard(complete_cache,tmp_path,monkeypatch):
    from erebus.cooperative import channel_runner
    filename,_=complete_cache
    monkeypatch.setattr(channel_runner,'environment',lambda:{'unit_test':True})
    budget_config={'schema_version':1,'split':'val','budgets':[0,63],'methods':list(METHODS),'random_seeds':[11],'diversity_weight':.5}
    cfg=tmp_path/'budget.yaml';cfg.write_text(yaml.safe_dump(budget_config))
    budget=tmp_path/'budget'
    run(SimpleNamespace(config=str(cfg),cache=str(filename),output=str(budget)))
    def p(name,loss=0,delay=0):
        return {'name':name,'loss_probability':loss,'delay_min_ms':delay,'delay_max_ms':delay,'deadline_ms':100,'seeds':[11]}
    config={'schema_version':1,'split':'val','profiles':[p('ideal',delay=100),p('total-loss',loss=1),p('always-late',delay=101),p('partial',loss=.5)]}
    cfg=tmp_path/'channel.yaml';cfg.write_text(yaml.safe_dump(config))
    passed_packets=[];real_receive=channel_runner.receive
    def spy(*args):
        passed_packets.extend(args[4])
        return real_receive(*args)
    monkeypatch.setattr(channel_runner,'receive',spy)
    out=tmp_path/'channel'
    channel_runner.run(SimpleNamespace(config=str(cfg),budget_run=str(budget),output=str(out)))
    metrics=json.loads((out/'metrics.json').read_text())
    assert all(metrics['checks'].values())
    assert len(passed_packets)==sum(v['communication']['on_time_packets'] for v in metrics['variants'].values())
    for v in metrics['variants'].values():
        t=v['communication']
        assert t['attempted_bytes']==t['lost_bytes']+t['late_bytes']+t['delivered_by_deadline_bytes']
        assert t['arrived_bytes']==t['late_bytes']+t['delivered_by_deadline_bytes']
        if v['case']=='confidence-b63':
            assert t['attempted_bytes']==126
            assert v['full']['per_class']['trash']['tp']==(3 if v['profile']=='ideal' else 1 if v['profile'] in ('total-loss','always-late') else 1+t['on_time_packets'])
            if v['profile']=='always-late':assert t['arrived_bytes']==126 and t['delivered_by_deadline_bytes']==0
    repeat=tmp_path/'repeat'
    channel_runner.run(SimpleNamespace(config=str(cfg),budget_run=str(budget),output=str(repeat)))
    for name in ('metrics.json','delivery.jsonl','replay.jsonl','contract.json'):
        assert (out/name).read_bytes()==(repeat/name).read_bytes()
    # Source integrity is checked before creating a new output or opening GT.
    blob=budget/'packets.bin';blob.write_bytes(blob.read_bytes()+b'tamper')
    with pytest.raises(ValueError,match='Modified budget input'):channel_runner.load_budget(budget)
    metadata=json.loads((budget/'run.json').read_text());metadata['packets_sha256']=digest(blob)
    (budget/'run.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='traffic does not reconcile'):channel_runner.load_budget(budget)
