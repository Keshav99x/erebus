"""Evaluator-only labels. Engineering counts at fixed confidence/IoU, not AP."""
from collections import Counter
from .views import area, intersection, iou


def visible(box, views, min_fraction):
    return any(area(intersection(box,v.crop))/max(area(box),1e-12)>=min_fraction for v in views)


def center_coverage(box, views):
    x,y=(box[0]+box[2])/2,(box[1]+box[3])/2
    return sum(v.crop[0]<=x<v.crop[2] and v.crop[1]<=y<v.crop[3] for v in views)


def score_scene(predictions, labels, views, confidence, match_iou, min_fraction, overlap=False):
    """Greedy score-ordered class-aware one-to-one matches at one operating point.

    Overlap scope uses both prediction and GT centers in >=2 agent crops.
    Eligible GT has >=min_fraction visible area in at least one view.
    This is a scoped diagnostic, not the Ultralytics AP evaluator.
    """
    width,height=views[0].width,views[0].height
    truth=[]
    for cls,(x,y,w,h) in labels:
        box=((x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height)
        if visible(box,views,min_fraction) and (not overlap or center_coverage(box,views)>=2):
            truth.append((cls,box))
    predictions=[r["detection"] for r in predictions if r["detection"].confidence>=confidence
                 and (not overlap or center_coverage(r["detection"].box,views)>=2)]
    predictions.sort(key=lambda d:(-d.confidence,d.sender,d.local_id))
    matched=set(); counts={cls:Counter(tp=0,fp=0,fn=0,instances=sum(c==cls for c,_ in truth)) for cls in range(5)}
    sea_life_fp=0
    for pred in predictions:
        candidates=[(iou(pred.box,box),j) for j,(cls,box) in enumerate(truth) if cls==pred.class_id and j not in matched]
        overlap_iou,index=max(candidates,default=(0.,-1))
        if index>=0 and overlap_iou>=match_iou:
            matched.add(index); counts[pred.class_id]["tp"]+=1
        else:
            counts[pred.class_id]["fp"]+=1
            if pred.class_id==4 and any(cls in (1,2,3) and iou(pred.box,box)>=match_iou for cls,box in truth):
                sea_life_fp+=1
    for index,(cls,_) in enumerate(truth):
        if index not in matched:counts[cls]["fn"]+=1
    return {"classes":counts,"trash_false_predictions_overlapping_sea_life":sea_life_fp}


def summarize(rows,names):
    classes={}
    for cls,name in enumerate(names):
        counts=Counter()
        for row in rows:counts.update(row["classes"][cls])
        tp,fp,fn=counts["tp"],counts["fp"],counts["fn"]
        classes[name]={**dict(counts),"precision":tp/(tp+fp) if tp+fp else None,
                       "recall":tp/(tp+fn) if tp+fn else None}
    return {"per_class":classes,"trash_false_predictions_overlapping_sea_life":sum(r["trash_false_predictions_overlapping_sea_life"] for r in rows)}
