from dataclasses import replace
from pathlib import Path
import hashlib
import json
import struct
import pytest
import yaml
from erebus.cooperative.views import View,make_views,iou
from erebus.cooperative.messages import Detection,encode,decode,frame_id,HEADER,RECORD
from erebus.cooperative.fusion import fuse,as_json
from erebus.cooperative.replay import receive
from erebus.cooperative.evaluation import score_scene,summarize
from erebus.cooperative.runner import select_scenes,validate_config


def views():return {v.agent:v for v in make_views(100,100,[[0,0,.6,1],[.2,0,.8,1],[.4,0,1,1]])}


def detection(sender=0,local_id=0,cls=4,confidence=.9,box=(45.,20.,55.,40.)):
    return Detection(sender,local_id,cls,confidence,box)


def test_crop_mapping_and_invalid_geometry():
    v=views()[1]
    assert v.to_reference((0,10,60,90))==(20,10,80,90)
    assert iou((0,0,10,10),(5,0,15,10))==pytest.approx(1/3)
    with pytest.raises(ValueError):v.to_reference((-1,0,10,10))
    with pytest.raises(ValueError):make_views(1,1,[[0,0,.1,1]]*3)
    with pytest.raises(ValueError):make_views(100,100,[[0,0,float('nan'),1]]*3)


def test_codec_real_bytes_roundtrip_and_empty_packet():
    vs=views();d=detection(1,7,2,.731234567)
    wire=encode(frame_id('scene'),vs[1],0,[d])
    assert len(wire)==HEADER.size+RECORD.size==63
    decoded=decode(wire,frame_id('scene'),0,vs)
    assert decoded[0].box==pytest.approx(d.box)
    assert decoded[0].confidence==pytest.approx(d.confidence)
    assert decoded[0].key==d.key and decoded[0].class_id==2
    assert len(encode(1,vs[1],0,[]))==HEADER.size==38


@pytest.mark.parametrize('change', ['scene','receiver','truncated','extra','magic','nan'])
def test_codec_rejects_wrong_context_and_corruption(change):
    vs=views();wire=encode(10,vs[1],0,[detection(1)])
    scene,receiver=10,0
    if change=='scene':scene=11
    if change=='receiver':receiver=2
    if change=='truncated':wire=wire[:-1]
    if change=='extra':wire+=b'X'
    if change=='magic':wire=b'BAD!'+wire[4:]
    if change=='nan':wire=wire[:HEADER.size]+RECORD.pack(0,4,float('nan'),45,20,55,40)
    with pytest.raises(ValueError):decode(wire,scene,receiver,vs)


def test_codec_rejects_duplicate_ids_and_geometry_mismatch():
    vs=views();d=detection(1)
    with pytest.raises(ValueError):encode(1,vs[1],0,[d,d])
    wire=encode(1,vs[1],0,[d])
    wrong=dict(vs);wrong[1]=View(1,100,100,(21,0,80,100))
    with pytest.raises(ValueError):decode(wire,1,0,wrong)
    with pytest.raises(ValueError):encode(1,vs[1],0,[detection(1,box=(0,0,10,10))])


def test_fusion_class_awareness_provenance_and_retransmissions():
    a=detection(0,confidence=.95);b=detection(1,confidence=.8);c=detection(2,cls=1,confidence=.7)
    result=fuse([b,c,a,a],.5)
    assert len(result)==2 and result[0]['detection']==a
    assert result[0]['sources']==[[0,0],[1,0]]
    assert result[0]['detection'].confidence==.95
    assert as_json(result)==as_json(fuse([c,a,b],.5))
    with pytest.raises(ValueError):fuse([a,replace(a,confidence=.5)],.5)


def test_receiver_cannot_use_undelivered_neighbor_observations():
    vs=views();own=[detection(0,box=(5,5,15,15))]
    remote=[detection(2,box=(80,5,90,15))]
    packet=encode(5,vs[2],0,remote)
    assert as_json(receive(5,0,vs,own,[],.5))==as_json(fuse(own,.5))
    result=receive(5,0,vs,own,[packet,packet],.5)
    assert len(result)==2
    decoded=decode(packet,5,0,vs)
    assert as_json(result)==as_json(fuse(own+decoded,.5))
    with pytest.raises(ValueError):receive(5,0,vs,remote,[],.5)


def test_fixed_metrics_count_wrong_classes_misses_and_overlap():
    vs=list(views().values())
    # Correct trash at overlap center x=50; wrong trash prediction on fish at x=10.
    labels=[[4,[.5,.3,.1,.2]],[1,[.1,.1,.1,.1]],[3,[.9,.9,.1,.1]]]
    preds=fuse([detection(),detection(0,1,box=(5,5,15,15))],.5)
    report=score_scene(preds,labels,vs,.25,.5,.5)
    assert report['classes'][4]['tp']==1 and report['classes'][4]['fp']==1
    assert report['classes'][1]['fn']==1 and report['classes'][3]['fn']==1
    assert report['trash_false_predictions_overlapping_sea_life']==1
    overlap=score_scene(preds,labels,vs,.25,.5,.5,True)
    assert overlap['classes'][4]['tp']==1 and overlap['classes'][4]['fp']==0
    combined=summarize([report],['rov','fish','other','plant','trash'])
    assert combined['per_class']['trash']['precision']==.5
    assert combined['per_class']['plant']['precision'] is None


def test_selection_never_parses_ground_truth_or_selects_test(tmp_path):
    (tmp_path/'manifest.jsonl').write_text('NOT PARSEABLE ANNOTATIONS')
    rows=[{'id':f'{source}_{i}','image':f'{i}.jpg','group':f'{source}:{i}',
           'image_sha256':'abc','split':split} for i,(source,split) in enumerate([
               ('trashcan','val'),('roboflow','val'),('trashcan','test'),('roboflow','train')])]
    (tmp_path/'pool.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    def digest(p):return hashlib.sha256((tmp_path/p).read_bytes()).hexdigest()
    (tmp_path/'audit.json').write_text(json.dumps({'manifest_sha256':digest('manifest.jsonl'),'pool_index_sha256':digest('pool.jsonl')}))
    a,_=select_scenes(tmp_path,2,42);b,_=select_scenes(tmp_path,2,42)
    assert a==b and all(r['split']=='val' for r in a)
    with pytest.raises(ValueError):select_scenes(tmp_path,3,42)
    (tmp_path/'pool.jsonl').write_text('tampered')
    with pytest.raises(ValueError):select_scenes(tmp_path,2,42)


def test_cooperative_test_split_cannot_be_unlocked():
    config=yaml.safe_load((Path(__file__).parents[1]/'configs/cooperative_replay.yaml').read_text())
    validate_config(config)
    config['split']='test'
    with pytest.raises(ValueError,match='test is sealed'):validate_config(config)
