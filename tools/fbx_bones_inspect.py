"""Minimal binary FBX parser: list skeleton/model nodes and classify Biped vs Bone."""
import struct, sys, zlib, json
from collections import defaultdict


def read_fbx(path):
    data = open(path, 'rb').read()
    assert data[:20] == b'Kaydara FBX Binary  '
    version = struct.unpack_from('<I', data, 23)[0]
    wide = version >= 7500
    pos = 27

    def read_prop(p):
        t = chr(data[p]); p += 1
        if t == 'Y': return struct.unpack_from('<h', data, p)[0], p + 2
        if t == 'C': return bool(data[p]), p + 1
        if t == 'I': return struct.unpack_from('<i', data, p)[0], p + 4
        if t == 'F': return struct.unpack_from('<f', data, p)[0], p + 4
        if t == 'D': return struct.unpack_from('<d', data, p)[0], p + 8
        if t == 'L': return struct.unpack_from('<q', data, p)[0], p + 8
        if t in 'SR':
            n = struct.unpack_from('<I', data, p)[0]; p += 4
            raw = data[p:p + n]
            return (raw.decode('utf-8', 'replace') if t == 'S' else raw), p + n
        if t in 'fdlib':
            n, enc, clen = struct.unpack_from('<III', data, p); p += 12
            raw = data[p:p + clen]; p += clen
            if enc == 1: raw = zlib.decompress(raw)
            fmt = {'f': 'f', 'd': 'd', 'l': 'q', 'i': 'i', 'b': 'B'}[t]
            return list(struct.unpack('<%d%s' % (n, fmt), raw)), p
        raise ValueError('bad prop type %r at %d' % (t, p))

    def read_node(p):
        if wide:
            end, nprops, plen = struct.unpack_from('<QQQ', data, p); p += 24
        else:
            end, nprops, plen = struct.unpack_from('<III', data, p); p += 12
        nlen = data[p]; p += 1
        if end == 0:
            return None, p
        name = data[p:p + nlen].decode(); p += nlen
        props = []
        for _ in range(nprops):
            v, p = read_prop(p); props.append(v)
        children = []
        sentinel = 25 if wide else 13
        while p < end:
            if end - p == sentinel:
                p = end; break
            c, p = read_node(p)
            if c is None: break
            children.append(c)
        return {'name': name, 'props': props, 'children': children}, end

    nodes = []
    while pos < len(data) - 200:
        n, pos = read_node(pos)
        if n is None: break
        nodes.append(n)
    return version, nodes


def child(n, name):
    for c in n['children']:
        if c['name'] == name: return c
    return None


def props70(n):
    out = {}
    p = child(n, 'Properties70')
    if p:
        for c in p['children']:
            out[c['props'][0]] = c['props'][1:]
    return out


def main(path):
    version, nodes = read_fbx(path)
    top = {n['name']: n for n in nodes}
    objs = top['Objects']['children']
    models, attrs = {}, {}
    for o in objs:
        if o['name'] == 'Model':
            models[o['props'][0]] = o
        elif o['name'] == 'NodeAttribute':
            attrs[o['props'][0]] = o
    parent, attr_of = {}, {}
    for c in top['Connections']['children']:
        if c['props'][0] == 'OO':
            s, d = c['props'][1], c['props'][2]
            if s in models and (d in models or d == 0):
                parent[s] = d
            if s in attrs and d in models:
                attr_of[d] = s
    # cluster (skin) usage
    deformer_bones = set()
    for c in top['Connections']['children']:
        if c['props'][0] == 'OO' and c['props'][1] in models:
            pass
    clusters = {o['props'][0] for o in objs if o['name'] == 'Deformer' and o['props'][2] == 'Cluster'}
    for c in top['Connections']['children']:
        if c['props'][0] == 'OO' and c['props'][1] in models and c['props'][2] in clusters:
            deformer_bones.add(c['props'][1])

    def nm(m): return m['props'][1].split('\x00')[0]
    rows = []
    for mid, m in models.items():
        a = attrs.get(attr_of.get(mid))
        ap = props70(a) if a else {}
        mp = props70(m)
        rows.append({
            'id': mid, 'name': nm(m), 'type': m['props'][2],
            'attr_type': a['props'][2] if a else None,
            'attr_flags': [c['props'] for c in a['children'] if c['name'] == 'TypeFlags'] if a else None,
            'attr_props': {k: v[-1] for k, v in ap.items()},
            'model_props': {k: v[-1] for k, v in mp.items()},
            'parent': nm(models[parent[mid]]) if parent.get(mid) in models else None,
            'skinned': mid in deformer_bones,
        })
    creator = None
    for n in nodes:
        if n['name'] == 'Creator': creator = n['props']
    hdr = top.get('FBXHeaderExtension')
    print('FBX version', version, 'Creator', creator)
    if hdr:
        for c in hdr['children']:
            if c['name'] == 'Creator': print('Header creator', c['props'])
    print(json.dumps(rows, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main(sys.argv[1])
