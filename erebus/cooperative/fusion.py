"""Deterministic class-aware hard NMS; confidence is never multiplied."""
from .views import iou


def fuse(detections, threshold):
    if not 0 < threshold < 1:
        raise ValueError("Fusion IoU must lie in (0,1).")
    unique={}
    for d in detections:
        if d.key in unique and unique[d.key] != d:
            raise ValueError("Conflicting retransmitted detection ID.")
        unique[d.key]=d
    ordered=sorted(unique.values(),key=lambda d:(-d.confidence,d.class_id,d.sender,d.local_id))
    kept=[]
    for detection in ordered:
        for item in kept:
            previous=item["detection"]
            if previous.class_id==detection.class_id and iou(previous.box,detection.box)>threshold:
                item["sources"].append(list(detection.key))
                break
        else:
            kept.append({"detection":detection,"sources":[list(detection.key)]})
    return kept


def as_json(items):
    return [{"sender":r["detection"].sender,"local_id":r["detection"].local_id,
             "class_id":r["detection"].class_id,"confidence":r["detection"].confidence,
             "box":list(r["detection"].box),"sources":r["sources"]} for r in items]
