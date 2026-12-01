"""Native CPU MuJoCo proxy for a solved video2rig skeleton (SI units, Z up).

A single free joint applies the source world-space G to *all* armature roots.
At rest the shared body is the world frame. The source world_matrix is baked
into the bone frames, scaling armature lengths once; G translations and rig.size
are already in source *world* units. Each active bone then right-multiplies its
rest-local frame by a wxyz ball rotation, just as in Skeleton.fk_rot. Fixed
chains are welded to their nearest moving ancestor without adding any DOFs.

Mass/COM/inertia are proxies, not measurements. Deforming or active segments
longer than 0.1% of rig.size get geometrically similar +Y bone capsules of
radius 0.1 * length, hence mass proportional to length cubed. Tiny/helper bones
are never inflated to a minimum visible size. Empty moving carriers get only a
numerical inertia (nominal mass 1 ppm of the total). Foot spheres are massless;
only explicit foot/ground pairs collide. No self-collision or mesh contact is
modeled, and the ball joints do not impose the solver's Euler-channel limits.
"""
from collections.abc import Mapping
from numbers import Integral
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def _array(x, shape, name):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return a


def _scalar(x, name, *, positive=False, nonnegative=False):
    if np.asarray(x).dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a real number')
    n = float(_array(x, (), name))
    if (positive and n <= 0) or (nonnegative and n < 0):
        raise ValueError(f"invalid {name}: {n}")
    return n


def _affine(x, name, *, allow_scale=False, tol=1e-5):
    """Positive uniform similarity (or rigid) only. Polar-clean rounded exports."""
    m = _array(x, (4, 4), name)
    if not np.allclose(m[3], [0, 0, 0, 1], atol=1e-7, rtol=0):
        raise ValueError(f"{name} must be affine")
    u, singular, vt = np.linalg.svd(m[:3, :3])
    r = u @ vt
    s = float(singular.mean()) if allow_scale else 1.0
    if (np.linalg.det(r) < 0 or s <= 0 or np.any(np.abs(singular - s) > tol * s)):
        kind = 'a rotation times positive uniform scale' if allow_scale else 'rigid'
        raise ValueError(f"{name} must be {kind}; reflection, shear or invalid scale")
    return r, m[:3, 3], s


def _index(x, low, high, name):
    if isinstance(x, bool) or not isinstance(x, Integral) or not low <= x < high:
        raise ValueError(f"{name} must be an integer in [{low}, {high})")
    return int(x)


def _names(records, kind):
    if not isinstance(records, (list, tuple)) or not records:
        raise ValueError(f"rig needs at least one {kind}")
    names = [r['name'] for r in records]
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError(f"{kind} names must be nonempty and unique")
    return names


def _vec(a):
    return ' '.join(format(x, '.17g') for x in a)


def _wxyz(r):
    return Rotation.from_matrix(r).as_quat(scalar_first=True)


def _unit_quats(q):
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-12):
        raise ValueError('zero or invalid quaternion')
    return q / norm


class Proxy:
    """A single-frame, mutable MuJoCo model/data pair; ``xml`` is standalone MJCF.

    ``meters_per_unit`` converts source *world* units (not raw armature units).
    ``feet`` maps exact keypoint names to physical radii in meters. Sphere centers
    coincide with the named sites. ``friction`` is their sliding coefficient on
    the ground; both tangential directions use it. Names/indices returned for
    keypoints are always in rig order, not MuJoCo's depth-first compiler order.
    """

    def __init__(self, rig, *, meters_per_unit, ground_z_m, feet, total_mass_kg, friction=0.8):
        self.meters_per_unit = _scalar(meters_per_unit, 'meters_per_unit', positive=True)
        self.ground_z_m = _scalar(ground_z_m, 'ground_z_m')
        self.total_mass_kg = _scalar(total_mass_kg, 'total_mass_kg', positive=True)
        self.friction = _scalar(friction, 'friction', nonnegative=True)
        self.size_m = _scalar(rig['size'], 'rig size', positive=True) * self.meters_per_unit
        bones, kps = rig['bones'], rig['keypoints']
        _names(bones, 'bone')
        self.kp_names = _names(kps, 'keypoint')
        self._kp_index = {name: k for k, name in enumerate(self.kp_names)}
        if not isinstance(feet, Mapping) or not set(feet).issubset(self._kp_index):
            raise ValueError('feet must map known keypoint names to radii in meters')
        radii = {k: _scalar(v, f'radius of {k}', positive=True) for k, v in feet.items()}

        # Store absolute rest frames, with -1 indexing the last (identity) frame.
        # Taking relatives *after* polar repair avoids accumulating errors in N
        # nearly-orthogonal float32 rest matrices. Actual lizard rests need 3e-5.
        wr, wt, world_scale = _affine(rig['world_matrix'], 'world_matrix', allow_scale=True)
        arm_to_m = world_scale * self.meters_per_unit
        self._n = len(bones)
        head = np.zeros((self._n + 1, 3))
        rot = np.tile(np.eye(3), (self._n + 1, 1, 1))
        parents, active, lengths, eligible = [], [], [], []
        for i, b in enumerate(bones):
            # Skeleton.fk_rot and video2rig bone indices require parents first.
            parents.append(_index(b['parent'], -1, i, f'bone {i} parent (topological order)'))
            r, t, _ = _affine(b['rest'], f'bone {i} rest', tol=1e-4)
            head[i] = (wt + world_scale * (wr @ t)) * self.meters_per_unit
            rot[i] = wr @ r
            lengths.append(_scalar(b['length'], f'bone {i} length', nonnegative=True))
            if not isinstance(b['active'], (bool, np.bool_)):
                raise ValueError(f'bone {i} active must be boolean')
            active.append(b['active'])
            length_m = lengths[-1] * arm_to_m
            eligible.append((b['active'] or b.get('deform', True)) and length_m > .001 * self.size_m)
        self._active = np.flatnonzero(active)
        self._inactive = np.flatnonzero(np.logical_not(active))

        xml = ET.Element('mujoco', model='video2rig_proxy')
        ET.SubElement(xml, 'compiler', angle='radian', fusestatic='false')
        ET.SubElement(xml, 'option', gravity='0 0 -9.81', cone='elliptic')
        # No automatic geom pairs at all, including collisions between feet.
        ET.SubElement(ET.SubElement(xml, 'default'), 'geom', contype='0', conaffinity='0')
        world = ET.SubElement(xml, 'worldbody')
        fr = _vec([self.friction, .005, .0001])
        ET.SubElement(world, 'geom', name='ground', type='plane', size='0 0 0.05',
                      pos=_vec([0, 0, self.ground_z_m]), friction=fr)
        root = ET.SubElement(world, 'body', name='shared_root')
        ET.SubElement(root, 'freejoint', name='global', align='false')
        nodes = {-1: root}
        carrier = np.full(self._n + 1, -1, dtype=int)
        for i, p in enumerate(parents):
            j = carrier[p]
            if active[i]:
                pos, ori = rot[j].T @ (head[i] - head[j]), rot[j].T @ rot[i]
                nodes[i] = ET.SubElement(nodes[j], 'body', name=f'bone_{i}',
                                         pos=_vec(pos), quat=_vec(_wxyz(ori)))
                ET.SubElement(nodes[i], 'joint', name=f'rot_{i}', type='ball')
                carrier[i] = i
            else:
                carrier[i] = j

        def at(i, local):
            """Armature bone-local point -> its welded carrier's frame in meters."""
            j = carrier[i]
            return rot[j].T @ ((head[i] - head[j]) + rot[i] @ (arm_to_m * np.asarray(local)))

        self._add_masses(nodes, carrier, at, np.asarray(lengths), arm_to_m, eligible)
        contact = ET.SubElement(xml, 'contact')
        for k, kp in enumerate(kps):
            i = _index(kp['bone'], 0, self._n, f'keypoint {k} bone')
            typ = kp['type']
            if typ == 'head':
                local = [0, 0, 0]
            elif typ == 'tail':
                local = [0, _scalar(kp.get('tail_len', lengths[i]), f'tail_len {k}', nonnegative=True), 0]
            elif typ == 'offaxis':
                local = _array(kp['local'], (3,), f'keypoint {k} local')
            else:
                raise ValueError(f'unknown keypoint type {typ!r}')
            node, pos = nodes[carrier[i]], _vec(at(i, local))
            ET.SubElement(node, 'site', name=f'kp_{k}', pos=pos, size=str(self.size_m * .003))
            if kp['name'] in radii:
                foot = f'foot_{k}'
                ET.SubElement(node, 'geom', name=foot, type='sphere', pos=pos,
                              size=str(radii[kp['name']]), mass='0', friction=fr)
                ET.SubElement(contact, 'pair', geom1='ground', geom2=foot, condim='3',
                              friction=_vec([self.friction, self.friction, .005, .0001, .0001]))

        ET.indent(xml, space='  ')
        self.xml = ET.tostring(xml, encoding='unicode')
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self._root = self.model.body('shared_root').id
        self.ground_geom = self.model.geom('ground').id
        self.kp_sites = np.array([self.model.site(f'kp_{k}').id for k in range(len(kps))], dtype=int)
        self.foot_geoms = {n: self.model.geom(f'foot_{self._kp_index[n]}').id for n in feet}
        self.float_dof = np.arange(6)
        self.translation_dofs = self.float_dof[:3]
        self.bone_dofs = {}
        starts = [3]  # free joint: xyz, followed by wxyz
        for i in self._active:
            j = self.model.joint(f'rot_{i}').id
            d = int(self.model.jnt_dofadr[j])
            self.bone_dofs[int(i)] = slice(d, d + 3)
            starts.append(self.model.jnt_qposadr[j])
        self._q_indices = np.asarray(starts)[:, None] + np.arange(4)
        mujoco.mj_forward(self.model, self.data)

    def _add_masses(self, nodes, carrier, at, lengths, arm_to_m, eligible):
        kept = np.flatnonzero(eligible)
        if not len(kept):
            raise ValueError('no non-tiny active/deforming bone for the proxy mass estimate')
        # No minimum capsule radius or minimum per-bone share. A joint cannot
        # own zero inertia in MJCF; regularize only carriers with no mass geom.
        empty = nodes.keys() - set(carrier[kept])
        numerical_mass = max(10 * mujoco.mjMINVAL, 1e-6 * self.total_mass_kg)
        remaining = self.total_mass_kg - len(empty) * numerical_mass
        if remaining <= 0:
            raise ValueError('total mass too small for MuJoCo inertias')
        for j in empty:
            moment = max(10 * mujoco.mjMINVAL, numerical_mass * (.1 * self.size_m) ** 2)
            ET.SubElement(nodes[j], 'inertial', pos='0 0 0', mass=str(numerical_mass),
                          diaginertia=_vec([moment] * 3))
        weights = (lengths[kept] / lengths[kept].max()) ** 3
        for i, mass in zip(kept, remaining * weights / weights.sum()):
            a, b = at(i, [0, 0, 0]), at(i, [0, lengths[i], 0])
            ET.SubElement(nodes[carrier[i]], 'geom', name=f'segment_{i}', type='capsule',
                          fromto=_vec([*a, *b]), size=str(.1 * arm_to_m * lengths[i]), mass=str(mass))

    def pose(self, G, quat):
        """Encode one native-world rigid G (4,4) and all bone-local wxyz (B,4).

        Quaternions are normalized. Inactive source bones must have the identity
        rotation (either sign); silently dropping rotations would violate FK.
        The result is a complete qpos, independent of the current data.qpos.
        """
        r, t, _ = _affine(G, 'G')
        quat = _unit_quats(_array(quat, (self._n, 4), 'quat'))
        if np.any(np.abs(quat[self._inactive, 1:]) > 1e-7):
            raise ValueError('inactive bone quaternion must represent identity')
        qpos = self.model.qpos0.copy()
        qpos[:3] = self.meters_per_unit * t
        qpos[self._q_indices[0]] = _wxyz(r)
        qpos[self._q_indices[1:]] = quat[self._active]
        return qpos

    def _qpos(self, qpos):
        q = _array(qpos, (self.model.nq,), 'qpos').copy()
        q[self._q_indices] = _unit_quats(q[self._q_indices])
        return q

    def decode(self, qpos):
        """Invert pose(), returning G in native world units and (B,4) local wxyz.

        Inactive bones get +identity. Quaternion sign is not part of a rotation;
        pose/decode are inverses on poses, not on arbitrary quaternion scalings.
        """
        q = self._qpos(qpos)
        G = np.eye(4)
        G[:3, 3] = q[:3] / self.meters_per_unit
        G[:3, :3] = Rotation.from_quat(q[self._q_indices[0]], scalar_first=True).as_matrix()
        local = np.zeros((self._n, 4))
        local[:, 0] = 1.0
        local[self._active] = q[self._q_indices[1:]]
        return G, local

    def set_pose(self, qpos):
        """Set normalized qpos and run native mj_forward; leave qvel unchanged."""
        self.data.qpos[:] = self._qpos(qpos)
        mujoco.mj_forward(self.model, self.data)

    def points(self):
        """Return (K,3) keypoint positions in world meters, in rig order."""
        return self.data.site_xpos[self.kp_sites].copy()

    def jac_point(self, name):
        """d(world point)/dt = jac_point(name) @ qvel, not a qpos/Euler derivative."""
        jac = np.empty((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac, None, self.kp_sites[self._kp_index[name]])
        return jac

    def com(self):
        """Combined proxy COM for all source roots, in world meters."""
        return self.data.subtree_com[self._root].copy()

    def jac_com(self):
        """Combined proxy COM translational Jacobian in MuJoCo's nv coordinates."""
        jac = np.empty((3, self.model.nv))
        mujoco.mj_jacSubtreeCom(self.model, self.data, jac, self._root)
        return jac
