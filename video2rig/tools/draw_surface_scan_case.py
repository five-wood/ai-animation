"""Post-hoc visual proof for the archived rabbit screenshot ONLY. Not scanner input.
Run from checkout root with NumPy, OpenCV and Pillow. Pairs come from two prior independent scans.
"""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('verification',type=Path);ap.add_argument('--plates',type=Path,default=Path('work/rabbit-ab-plates'));ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    rep=json.loads((args.verification/'verification.json').read_text());vf=rep['post_scan_development_oracle']['results']['16'];assert vf['matched']==vf['independent_oracle_count']
    seg=np.array(json.loads((args.verification/'frame16_segments.json').read_text()));assert len(seg)==vf['matched']; cam=json.loads((args.plates/'camera.json').read_text());g=seg@np.array(cam['R']).T+cam['t'];p=g@np.array(cam['K']).T;uv=p[...,:2]/p[...,2:3]
    cap=cv2.VideoCapture(str(args.plates/'B_refined.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,16);ok,bgr=cap.read();cap.release();assert ok
    im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));assert im.size==(864,960)
    crop=(245,500,452,777); W,H=1236,678; board=Image.new('RGB',(W,H),'#111e29');d=ImageDraw.Draw(board)
    def font(size,bold=False):
        for f in (('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc'),'/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
            if Path(f).exists():return ImageFont.truetype(f,size)
        return ImageFont.load_default()
    d.text((25,16),'兔子 · 手部穿插的独立复核',font=font(33,True),fill='#edf5f7');d.text((27,67),'同一修后动作，源第 16 帧 / 0.667 秒。扫描器事先不知道是哪一帧、哪块表面。',font=font(19),fill='#c4d3d8')
    x0,x1,x2=26,431,837;y=152; cw,ch=357,478;thumb=im.resize((430,478),Image.Resampling.LANCZOS);thumb=thumb.crop((36,0,393,478));board.paste(thumb,(x0,y));d.rectangle((x0+crop[0]*430/864-36,y+crop[1]*478/960,x0+crop[2]*430/864-36,y+crop[3]*478/960),outline='#ffcc73',width=2)
    roi=im.crop(crop).resize((cw,ch),Image.Resampling.LANCZOS);board.paste(roi,(x1,y)); board.paste(roi,(x2,y))
    for x,word in [(x0,'整帧定位'),(x1,'同一裁切 · 无叠加'),(x2,'同一裁切 · 实际交线')]:d.text((x,110),word,font=font(22,True),fill='#dce9ee')
    q=(uv-np.array(crop[:2]))*[cw/(crop[2]-crop[0]),ch/(crop[3]-crop[1])]+[x2,y]
    for line in q:d.line([tuple(line[0]),tuple(line[1])],fill='#ffcf5c',width=3)
    d.text((28,641),f'金色为盲扫输出中与历史局部裁判吻合的 {len(seg)} 对三角面的三维交线投影；不是穿入深度，也不代表全身只有这里相交。',font=font(17),fill='#e2edef')
    board.save(args.out);print(args.out)

if __name__=='__main__':main()
