"""A receiver receives only its own detections and delivered packet bytes."""
from .messages import decode
from .fusion import fuse


def receive(scene, receiver, views, local_detections, delivered_packets, fusion_iou):
    if receiver not in views or any(d.sender!=receiver for d in local_detections):
        raise ValueError("Receiver may start from its own observations only.")
    available=list(local_detections)
    seen=set()
    for packet in delivered_packets:
        if packet in seen:
            continue
        seen.add(packet)
        available.extend(decode(packet,scene,receiver,views))
    return fuse(available,fusion_iou)
