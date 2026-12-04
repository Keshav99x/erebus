"""Deterministic validation examples showing both labels and predictions."""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw, ImageFont, ImageOps
from erebus.runtime import ROOT, setup_runtime, sha256, write_json
from erebus.data import NAMES
from erebus.model import load_model


def main():
    setup_runtime()
    dataset = ROOT / "data/processed/underwater_v1"
    records = [json.loads(line) for line in (dataset / "manifest.jsonl").read_text().splitlines()]
    validation = sorted((r for r in records if r["split"] == "val"), key=lambda r:r["id"])
    chosen, used = [], set()
    for cid, name in enumerate(NAMES):
        candidate = next(r for r in validation if r["id"] not in used and any(c==cid for c,_ in r["labels"]))
        chosen.append((name, candidate));used.add(candidate["id"])
    empty = next(r for r in validation if not r["labels"] and r["id"] not in used)
    chosen.append(("background", empty))
    output = ROOT / "artifacts/demo"
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = ROOT / "artifacts/train/baseline-n-pilot/yolo/weights/best.pt"
    model = load_model(checkpoint)
    predictions = model.predict([str(dataset/r["image"]) for _,r in chosen], device="0", imgsz=320, conf=0.25, save=False, verbose=False)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 15)
    small = ImageFont.truetype(font_path, 12)
    canvas = Image.new("RGB", (1000, 370*len(chosen)+65), "#f1f5f9")
    draw = ImageDraw.Draw(canvas)
    draw.text((15, 10), "Erebus: deterministic validation examples (320px, confidence >= 0.25)", fill="#0f172a", font=font)
    draw.text((15, 34), "Ground truth at left; predictions at right. No hardware deployment or field accuracy claim.", fill="#334155", font=small)
    evidence = []
    for row, ((name, record), prediction) in enumerate(zip(chosen,predictions)):
        truth = Image.open(dataset/record["image"]).convert("RGB")
        painter = ImageDraw.Draw(truth)
        width,height = truth.size
        for cls,(x,y,w,h) in record["labels"]:
            box=[(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height]
            painter.rectangle(box, outline="#f97316", width=3)
            painter.text((box[0],max(0,box[1]-16)),NAMES[cls],fill="#f97316",font=font)
        predicted = Image.fromarray(prediction.plot()[:,:,::-1])
        for col,frame in enumerate((truth,predicted)):
            tile = ImageOps.pad(frame,(490,300),color="white")
            canvas.paste(tile,(5+col*500,95+row*370))
        draw.text((10,70+row*370),f"Target example: {name}",fill="#0f172a",font=font)
        draw.text((10,400+row*370),record["id"][:92],fill="#475569",font=small)
        evidence.append({"target_example":name,"id":record["id"],"group":record["group"],
                         "predictions":[{"class":model.names[int(c)],"confidence":float(p)} for c,p in zip(prediction.boxes.cls.tolist(),prediction.boxes.conf.tolist())]})
    canvas.save(output/"validation-examples.png")
    write_json(output/"provenance.json",{"model_sha256":sha256(checkpoint),"manifest_sha256":sha256(dataset/"manifest.jsonl"),
               "selection_rule":"First distinct validation sample by sorted ID containing each class, plus first empty validation image",
               "confidence":0.25,"imgsz":320,"split":"val","examples":evidence})
    print(output/"validation-examples.png")


if __name__ == "__main__":
    main()
