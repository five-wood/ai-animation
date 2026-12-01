"""Conservative supplemental evidence for *strict* containment in a convex closed mesh.

No surface crossing is required. Prove every vertex is inside the oriented halfspaces,
so every triangle of the subject is inside. Do not assign a sign to a garment/open
surface. An enclosed component can be intentional: this is a relation, not an edit.
This bounded pass treats a mesh object as one shell. Unsupported shells are counted.
"""
import numpy as np


class ConvexShells:
    def __init__(self, faces, mesh_ids, scale, *, max_products=250_000):
        self.faces = faces
        self.scale = float(scale)
        self.budget = max_products
        self.regions = {}
        self.eligibility = {}
        for m in np.unique(mesh_ids):
            fi = np.flatnonzero(mesh_ids == m)
            tri = faces[fi]
            vi = np.unique(tri)
            m = int(m)
            self.regions[m] = (fi, vi)
            if len(fi) * len(vi) > max_products:
                self.eligibility[m] = 'convex_certification_budget'
                continue
            # A closed, connected, consistently oriented manifold is necessary;
            # disconnected shells and self-overlapping triangle soups are not solids.
            edge = {}; graph = [[] for _ in range(len(fi))]; valid = len(fi) >= 4
            for i, (a,b,c) in enumerate(tri):
                for u,v in ((a,b),(b,c),(c,a)):
                    key = (min(u,v),max(u,v)); edge.setdefault(key, []).append((i,u<v))
            for links in edge.values():
                if len(links) != 2 or links[0][1] == links[1][1]:
                    valid = False; break
                a, b = links[0][0], links[1][0]; graph[a].append(b); graph[b].append(a)
            if not valid:
                self.eligibility[m] = 'open_or_unoriented'; continue
            seen = {0}; stack = [0]
            while stack:
                for j in graph[stack.pop()]:
                    if j not in seen: seen.add(j); stack.append(j)
            self.eligibility[m] = 'check_convexity_per_sample' if len(seen)==len(fi) else 'multiple_shells'

    def find(self, xyz):
        eps = self.scale * 1e-8
        boxes = {m: (xyz[vi].min(axis=0), xyz[vi].max(axis=0)) for m, (_,vi) in self.regions.items()}
        hits = []; stats = {'convex_hosts':0, 'nonconvex_or_degenerate_hosts':0, 'tested_pairs':0, 'over_budget_pairs':0}
        for outer, (fi,vi) in self.regions.items():
            if self.eligibility[outer] != 'check_convexity_per_sample': continue
            tri = xyz[self.faces[fi]]; center = xyz[vi].mean(axis=0); tri = tri - center
            n = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]); area = np.linalg.norm(n, axis=1)
            signed_volume6 = float(np.einsum('ij,ij->',tri[:,0],n));
            if area.min() <= eps**2 or abs(signed_volume6) <= eps**3:
                stats['nonconvex_or_degenerate_hosts'] += 1; continue
            n = n * np.sign(signed_volume6) / area[:,None]; offsets = np.einsum('ij,ij->i',n,tri[:,0])
            if np.max((xyz[vi]-center) @ n.T-offsets) > eps:
                stats['nonconvex_or_degenerate_hosts'] += 1; continue
            stats['convex_hosts'] += 1
            lo, hi = boxes[outer]
            for inner,(sub_f,sub_v) in self.regions.items():
                if inner == outer: continue
                il,ih = boxes[inner]
                if np.any(il <= lo + eps) or np.any(ih >= hi - eps): continue
                if len(sub_v)*len(fi)>self.budget:
                    stats['over_budget_pairs']+=1; continue
                stats['tested_pairs']+=1
                distances = offsets - (xyz[sub_v]-center) @ n.T
                index = np.unravel_index(distances.argmin(),distances.shape)
                clearance = float(distances[index]);
                if clearance > eps:
                    v = int(sub_v[index[0]]); host_face = int(fi[index[1]])
                    sub_face = int(sub_f[np.flatnonzero((self.faces[sub_f]==v).any(axis=1))[0]])
                    hits.append({'inner_mesh':inner,'outer_mesh':outer,'subject_face':sub_face,'target_face':host_face,
                                 'closest_subject_vertex':v,'clearance_world':clearance})
        return hits, stats
