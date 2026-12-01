"""Illustrate a *previously archived* real xiyi2 source frame (display only).

No video decoder or new inference required. The independent xiyi2 audit sampled
full 1280x720 source frames to 640x360 tiles, before any bone overlays. Tile
(row 3, col 1) has the visible original caption 'frame 102 | 4.250s'. Recover
the two panel geometries from its recorded split; this is a magnified, compressed
thumbnail for context, not a measurement input or a reconstructed raw video.
"""
from PIL import Image, ImageDraw
import numpy as np

SOURCE = ['work/analyze/xiyi2/results/source_contact_sheet.jpg',
          '8c01478dea1a5ad246987d2a992c634456ef83104e5bbec0f1ea16e96487f702']


def lizard_source_figure(path, source, rig, reading, mask, before, after, font):
    bg,ink,muted,ca,cb,obs='#f4f6f8','#18334a','#465c68','#aa4e17','#006d87','#514989'
    t=102; names=[k['name'] for k in rig['keypoints']]; ids=[names.index(k) for k in ['hip.L','knee.L','ankle.L','ankle.L.tip']]
    with Image.open(source) as sheet:
        if sheet.size != (1920,1440): raise ValueError('Unexpected xiyi2 source sheet resolution')
        tile=sheet.crop((640,1080,1280,1440)).convert('RGB')
    im=Image.new('RGB',(1450,804),bg); d=ImageDraw.Draw(im)
    d.text((28,18),'Lizard / same source frame, before and after',font=font(34,True),fill=ink)
    d.text((30,67),'Source frame 102  /  4.250 s  /  inside the proposed 89-120 hold. Columns share the same recorded pixels and crop.',font=font(20),fill=muted)
    for x,title,col in [(30,'Original view',ink),(299,'Same crop, no overlay',ink),(679,'A  /  source fit',ca),(1059,'B  /  refined fit',cb)]:
        d.text((x,118),title,font=font(21,True),fill=col)
    crops=[]
    for v,(x0,x1,view) in enumerate([(0,642,'FRONT'),(642,1280,'SIDE')]):
        # Undo the contact sheet's uniform 1:2 scale, then reproduce split_views'
        # center-letterbox rounding. Finite thumbnail resolution is not hidden.
        h0=720; scale=min(640/(x1-x0),720/h0); nw,nh=round((x1-x0)*scale),round(h0*scale)
        panel=Image.new('RGB',(640,720),(197,197,197)); panel.paste(tile.crop((x0//2,0,x1//2,360)).resize((nw,nh),Image.Resampling.BILINEAR),((640-nw)//2,(720-nh)//2))
        uv=before[t,v,ids]; center=(uv.min(0)+uv.max(0))/2
        # Static 220x145 source-panel-px crop, centered on baseline hind chain, never B.
        w,h=220,145; l,y=np.round(center-[w/2,h/2]).astype(int); l=int(np.clip(l,0,640-w)); y=int(np.clip(y,0,720-h))
        box=(l,y,l+w,y+h); crops.append(list(box)); top=161+v*271
        ox=45; ow,oh=208,234
        overview=panel.resize((ow,oh),Image.Resampling.LANCZOS); od=ImageDraw.Draw(overview)
        od.rectangle(tuple(float(q)*ow/640 for q in box),outline='#f6d034',width=2)
        im.paste(overview,(ox,top)); d.rounded_rectangle((ox+4,top+3,ox+73,top+25),radius=2,fill=ink); d.text((ox+9,top+7),view,font=font(13,True),fill='white')
        dw,dh=355,234; und=panel.crop(box).resize((dw,dh),Image.Resampling.LANCZOS)
        def map_points(p): return [((u-l)*dw/w,(vv-y)*dh/h) for u,vv in p]
        for x,track,col in [(299,None,None),(679,before,ca),(1059,after,cb)]:
            crop=und.copy()
            if track is not None:
                cd=ImageDraw.Draw(crop); chain=map_points(track[t,v,ids]); reads=map_points(reading['uv'][t,v,ids]);
                cd.line(chain,fill='white',width=6); cd.line(chain,fill=col,width=3)
                for i,((px,py),(u,rv)) in enumerate(zip(chain,reads)):
                    sz=7 if i==len(ids)-1 else 4
                    cd.ellipse((px-sz,py-sz,px+sz,py+sz),fill=col,outline='white',width=2)
                    # Only mark an actual read where it passes the SAME two-view gate.
                    if mask[t,ids[i]]:
                        for color,width in [('white',4),(obs,2)]:
                            cd.line((u-4,rv-4,u+4,rv+4),fill=color,width=width); cd.line((u-4,rv+4,u+4,rv-4),fill=color,width=width)
            im.paste(crop,(x,top))
    n=int(mask[t,ids].sum()); d.text((30,709),f'Lines: hip - knee - ankle - toe proxy. Larger dot = toe center, NOT the footprint. Purple crosses only where both reads pass; {n}/4 eligible on this frame.',font=font(17,True),fill=ink)
    d.text((30,748),'Image source: labeled xiyi2 contact-sheet frame (downsampled archive); closest crop is enlarged for legibility. No painted ground or synthetic ground-truth point.',font=font(17),fill=muted)
    im.save(path)
    return {'file':path.name,'source_sheet':SOURCE,'source_frame':t,'time_s':4.25,'source_original_size':[1280,720],
            'source_tile_size':[640,360],'source_split_x':642,'source_sheet_tile_row_col':[3,1],'crop_in_panel_pixels_front_side':crops,
            'note':'Compact screenshot from independent archived xiyi2 source audit; this display-only crop is not used to set config, masks or compute metrics.'}
