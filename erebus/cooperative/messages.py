"""Versioned binary packets. Only model predictions can enter this schema."""
from dataclasses import dataclass
import hashlib
import math
import struct
from .views import View

# magic/version/sender/receiver/flags/frame-id/sequence/tick-ms,
# reference width,height,crop x0,y0,x1,y1,count. Network byte order.
HEADER = struct.Struct("!4sBBBBQII7H")
RECORD = struct.Struct("!IB5f")  # local detection ID, class, confidence, reference xyxy


@dataclass(frozen=True)
class Detection:
    sender: int
    local_id: int
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]

    def __post_init__(self):
        if not (isinstance(self.sender,int) and 0 <= self.sender < 3
                and isinstance(self.local_id,int) and 0 <= self.local_id < 2**32
                and isinstance(self.class_id,int) and 0 <= self.class_id < 5
                and math.isfinite(self.confidence) and 0 <= self.confidence <= 1
                and len(self.box)==4 and all(math.isfinite(v) for v in self.box)
                and 0 <= self.box[0] < self.box[2] and 0 <= self.box[1] < self.box[3]):
            raise ValueError("Invalid predicted detection.")

    @property
    def key(self):
        return self.sender, self.local_id


def frame_id(sample_id):
    return int.from_bytes(hashlib.sha256(sample_id.encode()).digest()[:8], "big")


def encode(scene, view, receiver, detections, sequence=0, tick_ms=0):
    if receiver not in range(3) or receiver == view.agent:
        raise ValueError("Invalid packet receiver.")
    if not (0 <= scene < 2**64 and 0 <= sequence < 2**32 and 0 <= tick_ms < 2**32):
        raise ValueError("Invalid frame ID, sequence or timestamp.")
    if len(detections) > 65535 or len({d.local_id for d in detections}) != len(detections):
        raise ValueError("Invalid detection count or duplicate local IDs.")
    body = []
    for d in detections:
        if d.sender != view.agent or d.box[2] > view.width+1e-4 or d.box[3] > view.height+1e-4:
            raise ValueError("Detection does not belong to this sender/reference frame.")
        x0,y0,x1,y1=view.crop
        if d.box[0] < x0-1e-4 or d.box[1] < y0-1e-4 or d.box[2] > x1+1e-4 or d.box[3] > y1+1e-4:
            raise ValueError("Detection lies outside sender visibility.")
        body.append(RECORD.pack(d.local_id,d.class_id,d.confidence,*d.box))
    return HEADER.pack(b"ERCP",1,view.agent,receiver,0,scene,sequence,tick_ms,
                       view.width,view.height,*view.crop,len(detections)) + b"".join(body)


def decode(packet, expected_scene, expected_receiver, expected_views):
    if len(packet) < HEADER.size:
        raise ValueError("Truncated packet header.")
    magic,version,sender,receiver,flags,scene,sequence,tick_ms,w,h,x0,y0,x1,y1,count = HEADER.unpack_from(packet)
    if magic != b"ERCP" or version != 1 or flags != 0:
        raise ValueError("Unsupported packet protocol.")
    if scene != expected_scene or receiver != expected_receiver or sender == receiver:
        raise ValueError("Packet scene/receiver does not match this replay.")
    if sender not in expected_views:
        raise ValueError("Unknown sender.")
    view=View(sender,w,h,(x0,y0,x1,y1))
    if view != expected_views[sender]:
        raise ValueError("Packet crop/reference metadata mismatch.")
    if len(packet) != HEADER.size+count*RECORD.size:
        raise ValueError("Invalid packet body length.")
    rows=[]
    for index in range(count):
        local,cls,confidence,*box=RECORD.unpack_from(packet,HEADER.size+index*RECORD.size)
        rows.append(Detection(sender,local,cls,confidence,tuple(box)))
    # Re-encoding validates uniqueness, reference bounds and sender visibility.
    encode(scene,view,receiver,rows,sequence,tick_ms)
    return rows
