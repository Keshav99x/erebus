"""Small scientific montage showing all agent views and receiver results."""
from PIL import Image,ImageDraw,ImageFont,ImageOps
from ..data import NAMES


def montage(image,views,local,results,filename,scene_id):
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
    canvas=Image.new('RGB',(1500,850),'#f1f5f9');draw=ImageDraw.Draw(canvas)
    draw.text((12,8),'Erebus: 3-agent 2D image-plane replay (synthetic crops; no physical robots/3D mapping)',fill='#0f172a',font=font)
    draw.text((12,31),scene_id[:170],fill='#475569',font=small)
    colors=['#a855f7','#16a34a','#0284c7','#ca8a04','#ea580c']
    def annotated(base,items,size,shift=(0,0)):
        fitted=ImageOps.contain(base,size)
        tile=Image.new('RGB',size,'white')
        ox,oy=(size[0]-fitted.width)//2,(size[1]-fitted.height)//2
        tile.paste(fitted,(ox,oy));p=ImageDraw.Draw(tile)
        sx,sy=fitted.width/base.width,fitted.height/base.height
        for item in items:
            d=item['detection']
            if d.confidence<0.25:continue
            a,b,c,e=d.box
            box=((a-shift[0])*sx+ox,(b-shift[1])*sy+oy,(c-shift[0])*sx+ox,(e-shift[1])*sy+oy)
            color=colors[d.class_id];p.rectangle(box,outline=color,width=2)
            label=f'{NAMES[d.class_id]} {d.confidence:.2f}'
            bounds=p.textbbox((0,0),label,font=small);tw,th=bounds[2]+5,bounds[3]+3
            x=max(0,min(box[0],size[0]-tw));y=max(0,min(box[1]-th,size[1]-th))
            p.rectangle((x,y,x+tw,y+th),fill=color)
            p.text((x+2,y),label,fill='white',font=small)
        return tile
    for agent,v in enumerate(views):
        x,y,_,_=v.crop
        canvas.paste(annotated(image.crop(v.crop),local[agent],(480,300),(x,y)),(10+500*agent,85))
        draw.text((12+500*agent,62),f'Agent {agent}: own crop and local detections',fill='#0f172a',font=font)
    for col,policy in enumerate(('none','unrestricted')):
        trial=results[(policy,0)]
        canvas.paste(annotated(image,trial['fused'],(730,340)),(10+750*col,445))
        draw.text((12+750*col,415),f'Receiver 0: {policy}; received {trial["bytes"]} bytes',fill='#0f172a',font=font)
    draw.text((12,800),'Display confidence >= 0.25; boxes are reference-image pixels. Other receivers are rotated in JSON results.',fill='#334155',font=font)
    draw.text((12,825),'GT is evaluator-only. Packet headers include frame/crop metadata. No bandwidth restriction/loss/delay in this first replay.',fill='#334155',font=small)
    canvas.save(filename)
