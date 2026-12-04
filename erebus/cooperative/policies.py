"""Local-only, label-free message selection with exact per-link byte caps."""
import hashlib
import math
import random
from .messages import HEADER,RECORD,encode
from .views import iou

METHODS=('random','confidence','selective')


def rank_local(detections,method,seed,scene,sender,receiver,diversity_weight):
    if method not in METHODS:raise ValueError('Unknown communication policy.')
    if not math.isfinite(diversity_weight) or not 0<=diversity_weight<=1:
        raise ValueError('Diversity weight must be in [0,1].')
    if any(d.sender!=sender for d in detections) or len({d.local_id for d in detections})!=len(detections):
        raise ValueError('A sender may rank only its own unique observations.')
    ordered=sorted(detections,key=lambda d:(-d.confidence,d.local_id))
    if method=='confidence':return ordered
    if method=='random':
        # Stable across processes; independent of input ordering and budget.
        material=f'{seed}:{scene}:{sender}:{receiver}'.encode()
        rng=random.Random(int.from_bytes(hashlib.sha256(material).digest(),'big'))
        ordered=sorted(detections,key=lambda d:d.local_id);rng.shuffle(ordered)
        return ordered
    selected=[]
    while ordered:
        def priority(d):
            redundancy=max((iou(d.box,p.box) for p in selected if p.class_id==d.class_id),default=0.)
            return (d.confidence*(1-diversity_weight*redundancy),d.confidence,-d.local_id)
        best=max(ordered,key=priority);selected.append(best);ordered.remove(best)
    return selected


def select_packet(scene,view,receiver,detections,budget,method,seed=42,
                  candidate_min_conf=.25,diversity_weight=.5):
    if isinstance(budget,bool) or not isinstance(budget,int) or budget<0:
        raise ValueError('Byte budget must be a nonnegative integer.')
    if not math.isfinite(candidate_min_conf) or not 0<candidate_min_conf<1:
        raise ValueError('Candidate cutoff must be in (0,1).')
    if receiver not in range(3) or receiver==view.agent:raise ValueError('Invalid receiver.')
    if any(d.sender!=view.agent for d in detections):raise ValueError('Remote observations cannot enter sender ranking.')
    candidates=[d for d in detections if d.confidence>=candidate_min_conf]
    ranked=rank_local(candidates,method,seed,scene,view.agent,receiver,diversity_weight)
    capacity=min(65535,max(0,(budget-HEADER.size)//RECORD.size))
    selected=ranked[:capacity]
    packet=encode(scene,view,receiver,selected) if selected else None
    used=len(packet) if packet else 0
    if used>budget:raise AssertionError('Encoded packet exceeded byte cap.')
    return packet,{'candidates':len(candidates),'selected':len(selected),
                   'filtered_by_cutoff':len(detections)-len(candidates),
                   'omitted_by_budget':len(candidates)-len(selected),
                   'selected_ids':[d.local_id for d in selected],
                   'bytes':used,'header_bytes':HEADER.size if packet else 0,
                   'unused_budget':budget-used}
