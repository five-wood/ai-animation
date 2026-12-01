"""Strict, fixture-only visualisation adapter; never used by production export.

Use the archived skinned LIZARD GLB only after its old animation numerically
matches the supplied A motion. The hips in this template are under an identity
armature node and Blender Z-up -> glTF Y-up is (x,z,-y). Fail closed otherwise.
Rebase A and B to seconds 0..(T-1)/fps. Keep exactly the same skinned mesh,
materials, inverse bind matrices, nodes and static transforms in BOTH. B is
constructed from the original per-frame local tracks and known rig-space A/B
rotation deltas. Re-read the emitted GLBs, including the BIN track payloads,
and evaluate all head/tail keypoints against A/B independently at every frame.
"""
import copy
import hashlib
import json
import struct

import numpy as np
from scipy.spatial.transform import Rotation

AXIS = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
DIMS = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}


def unpack(raw):
    if struct.unpack_from('<4sII', raw) != (b'glTF', 2, len(raw)):
        raise ValueError('Not a glTF 2.0 binary file')
    n, typ = struct.unpack_from('<I4s', raw, 12)
    nb, tb = struct.unpack_from('<I4s', raw, 20+n)
    g = json.loads(raw[20:20+n]); binary = raw[28+n:]
    if typ != b'JSON' or tb != b'BIN\0' or nb != len(binary) or len(g['buffers']) != 1:
        raise ValueError('Expected exactly a JSON and an embedded BIN chunk')
    return g, binary


def pack(g, binary):
    g['buffers'][0]['byteLength'] = len(binary)
    j = json.dumps(g, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    j += b' '*(-len(j)%4); binary += b'\0'*(-len(binary)%4)
    return b''.join([struct.pack('<4sII', b'glTF', 2, 28+len(j)+len(binary)),
                     struct.pack('<I4s', len(j), b'JSON'), j, struct.pack('<I4s', len(binary), b'BIN\0'), binary])


def accessor(g, buf, i):
    a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]; d = DIMS[a['type']]
    if a['componentType'] != 5126 or v.get('buffer', 0) != 0 or v.get('byteStride', d*4) != d*4 or 'sparse' in a:
        raise ValueError('Only packed float32 animation accessors in this preview fixture')
    offset = v.get('byteOffset',0)+a.get('byteOffset',0)
    return np.frombuffer(buf, dtype='<f4', offset=offset, count=a['count']*d).reshape(-1,d).copy()


def mapping(g, rig):
    names = {n['name']: i for i,n in enumerate(g['nodes'])}; bones = rig['bones']; joints=[names[b['name']] for b in bones]
    parent={kid: i for i,n in enumerate(g['nodes']) for kid in n.get('children',[])}
    if len(g['skins']) != 1 or set(g['skins'][0]['joints']) != set(joints) or 'inverseBindMatrices' not in g['skins'][0]:
        raise ValueError('The complete joint set/skin did not match')
    if len(g['animations']) != 1 or len(g['scenes']) != 1 or not any(n.get('skin')==0 and 'mesh' in n for n in g['nodes']):
        raise ValueError('Expected one skinned animated fixture')
    for i,b in enumerate(bones):
        p = b['parent']; par = g['nodes'][parent[joints[i]]]
        if p >= 0 and parent[joints[i]] != joints[p]: raise ValueError(f"Parent mismatch on {b['name']}")
        if p < 0 and (parent[joints[i]] not in g['scenes'][0]['nodes'] or set(par) - {'name','children'}):
            raise ValueError('Unexpected root basis')
    if not np.array_equal(np.asarray(rig['world_matrix']), np.eye(4)):
        raise ValueError('Only the checked identity-armature LIZARD fixture is supported')
    return joints


def sample(g, blob, rig, fps, T, rebased):
    """Read encoded A/B curves. Original Blender frame 1 corresponds to source frame 0."""
    joints = mapping(g,rig); anim=g['animations'][0]; tv=(np.arange(T)+(0 if rebased else 1))/fps
    tracks={}; max_dt=0.; counts=[]
    for ch in anim['channels']:
        s=anim['samplers'][ch['sampler']]; key=(ch['target']['node'],ch['target']['path'])
        t=accessor(g,blob,s['input']).reshape(-1); y=accessor(g,blob,s['output']); interp=s.get('interpolation','LINEAR')
        if (key in tracks or len(t)!=len(y) or len(t) not in (T,2) or np.any(np.diff(t)<=0)
                or interp not in ('STEP','LINEAR') or not np.isfinite(y).all()):
            raise ValueError('Unexpected animation sample layout')
        want=tv if len(t)==T else tv[[0,-1]]; dt=float(np.max(abs(t-want))); max_dt=max(max_dt,dt); counts.append(len(t))
        if dt>1e-6 or (rebased and len(t)!=T): raise ValueError('A track has the wrong source clock')
        if len(t)==2 and len(t)!=T:
            if interp=='STEP': y=np.vstack((np.repeat(y[:1],T-1,axis=0),y[-1:]))
            elif key[1]=='rotation':
                # In this fixed file short LINEAR tracks are effectively constant. Interpolate
                # the exact rotation rather than assume the endpoints are identical.
                from scipy.spatial.transform import Slerp
                y=Slerp([0.,1.],Rotation.from_quat(y))(np.linspace(0.,1.,T)).as_quat()
            else: y=y[0]+np.linspace(0.,1.,T)[:,None]*(y[-1]-y[0])
        tracks[key]=np.asarray(y,dtype=float)
    if set(tracks)!={(j,c) for j in joints for c in ('translation','rotation','scale')}:
        raise ValueError('Expected explicit TRS on every bone and no unrelated tracks')
    # Calculate glTF world transforms from the READ tracks (no reuse of NPZ FK).
    world=[]
    for j,b in zip(joints,rig['bones']):
        rot=Rotation.from_quat(tracks[j,'rotation']).as_matrix(); scl=tracks[j,'scale']
        local=np.broadcast_to(np.eye(4),(T,4,4)).copy(); local[:,:3,:3]=rot*scl[:,None,:]
        local[:,:3,3]=tracks[j,'translation']; p=b['parent']; world.append(local if p<0 else world[p]@local)
    kp=[]
    for k in rig['keypoints']:
        bi=k['bone']; typ=k['type']; off= k['local'] if typ=='offaxis' else [0,k.get('tail_len',rig['bones'][bi]['length']) if typ=='tail' else 0,0]
        kp.append((world[bi]@[*off,1])[:,:3]@AXIS)
    return tracks, np.stack(kp,axis=1), {'sample_span_s':float(tv[-1]-tv[0]),'key_time_min_s':float(tv[0]),
           'max_track_time_rounding_s':max_dt,'frames':T,'fps':fps,'dense_tracks':counts.count(T),'total_tracks':len(counts)}


def add_array(g, data, buffer, gltf_type, bounds=False):
    a=np.ascontiguousarray(data, dtype='<f4').reshape(-1,DIMS[gltf_type]); buffer+=b'\0'*(-len(buffer)%4); start=len(buffer)
    raw=a.tobytes(); buffer.extend(raw); v=len(g['bufferViews'])
    g['bufferViews'].append({'buffer':0,'byteOffset':start,'byteLength':len(raw)})
    i=len(g['accessors']); acc={'bufferView':v,'componentType':5126,'count':len(a),'type':gltf_type}
    if bounds: acc.update(min=a.min(0).tolist(),max=a.max(0).tolist())
    g['accessors'].append(acc); return i


def roundtrip_error(actual, reference, size):
    dist=np.linalg.norm(actual-reference,axis=-1); err=float(dist.max())
    # Fixed representation tolerances, not a contact/reading selection threshold.
    if err>size*1e-4: raise ValueError(f'Preview readback mismatch: max {err:.6g} world units; not publishing as A/B')
    return err


def preview_pair(template, out, rig, before, after):
    tet=template.read_bytes(); g0,buf=unpack(tet); joints=mapping(g0,rig); fps=float(before['fps']); T=len(before['kp'])
    if float(after['fps'])!=fps or len(after['kp'])!=T: raise ValueError('A/B frame count/rate differs')
    base, kp0, clock0=sample(g0,buf,rig,fps,T,rebased=False)
    report={'role':'Skinned visual A/B previews derived from the archived LIZARD GLB, NOT production exports.',
        'source_template_sha256':hashlib.sha256(tet).hexdigest(),'source_template_clock':clock0,'matched_named_bones_and_parents':len(joints),
        'source_template_vs_A_kp_max_world_units':roundtrip_error(kp0,before['kp'],rig['size']),
        'time':'Original Blender 1..T keys shifted from (f+1)/fps to f/fps; both previews source 0-based.',
        'validation':'Read GLB bytes, sample channels, recursively evaluate local TRS, convert glTF (x,z,-y) back to Blender, compare every rig keypoint at every source sample. No skin vertex/deformed sole claim.'}
    for tag,motion in [('A',before),('B',after)]:
        d=copy.deepcopy(g0); data=bytearray(buf[:g0['buffers'][0]['byteLength']]); tracks={k:v.copy() for k,v in base.items()}
        if tag=='B':
            if not np.array_equal(before['G'][:,:3,:3],after['G'][:,:3,:3]):
                raise ValueError('Preview delta adapter does not approximate changed global orientations')
            for bi,(j,b) in enumerate(zip(joints,rig['bones'])):
                if b['parent']<0:
                    off=(after['G'][:,:3,3].astype(float)-before['G'][:,:3,3])@AXIS.T
                    tracks[j,'translation']+=off
                # Blender local rest @ A; B = (rest @ A) @ inv(A) @ B.
                qa=before['quat'][:,bi]; qb=after['quat'][:,bi]
                if not np.array_equal(qa,qb):
                    ra=Rotation.from_quat(qa[:,[1,2,3,0]]); rb=Rotation.from_quat(qb[:,[1,2,3,0]])
                    q=(Rotation.from_quat(tracks[j,'rotation'])*ra.inv()*rb).as_quat()
                    for t in range(1,T):
                        if q[t]@q[t-1]<0: q[t]*=-1
                    tracks[j,'rotation']=q
        ti=add_array(d,np.arange(T)/fps,data,'SCALAR',bounds=True); anim={'name':tag+' | experimental source-time preview','samplers':[],'channels':[]}
        for (node,attr),v in tracks.items():
            ix=add_array(d,v,data,'VEC4' if attr=='rotation' else 'VEC3'); si=len(anim['samplers'])
            anim['samplers'].append({'input':ti,'output':ix,'interpolation':'LINEAR'})
            anim['channels'].append({'sampler':si,'target':{'node':node,'path':attr}})
        d['animations']=[anim]; d['asset']['generator']='v2r fixture preview (original mesh/skin; not production export)'
        raw=pack(d,data); path=out/(tag+'_preview.glb')
        with path.open('xb') as f: f.write(raw)
        g,checked_bin=unpack(path.read_bytes()); _,kp,clock=sample(g,checked_bin,rig,fps,T,rebased=True)
        if (any(g[k]!=g0[k] for k in ('nodes','meshes','skins','materials','scenes')) or not checked_bin.startswith(buf)):
            raise ValueError('Original geometry / weights / inverse binds / hierarchy changed')
        report[tag]={'file':path.name,'sha256':hashlib.sha256(raw).hexdigest(),'keyframes_compared':T*len(rig['keypoints']),
                     'kp_max_world_units':roundtrip_error(kp,motion['kp'],rig['size']),'clock':clock,
                     'unchanged_mesh_skin_materials_inverse_bind_data':True}
    return report
