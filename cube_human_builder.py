bl_info = {
    "name": "Cube Human Builder",
    "author": "",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "3D Viewport > Sidebar (N) > Cube Human",
    "description": "Build cubical humans with a layered pose/animation engine, editable path, pose library, handshake and look-at",
    "category": "Rigging",
}

import bisect
import json
import math
import random

import bmesh
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)
from mathutils import Euler, Matrix, Quaternion, Vector

D2R = math.pi / 180.0
IDQ = Quaternion((1, 0, 0, 0))
ZERO = Vector((0, 0, 0))
_BUSY = False  # True while building / baking so property callbacks stay quiet


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def smooth(x):
    x = clamp(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def E(rx=0.0, ry=0.0, rz=0.0):
    return Euler((rx * D2R, ry * D2R, rz * D2R), "XYZ").to_quaternion()


# ==========================================================================
# 1. POSE DATA MODEL  (rotation quaternions, location in body-height units, scale deltas)
#    Rotations are expressed in the *rest axes* of the parent:
#      +X = pitch (hanging limbs swing forward, head nods up), +Y = roll, +Z = turn left
#    so the same numbers work no matter how the bones are rolled.
# ==========================================================================
def arm_rot(u, f):
    """Two-bone helper: upper-arm direction u, forearm direction f (chest frame: x right, y fwd, z up)
    -> (upper arm quaternion, elbow flexion in radians)."""
    u = Vector(u).normalized()
    f = Vector(f).normalized()
    c = clamp(u.dot(f), -1.0, 1.0)
    yv = f - u * c
    s = yv.length
    if s < 1e-5:
        phi = 0.0 if c > 0 else math.pi
        yv = Vector((0, 1, 0)) - u * u.y
        if yv.length < 1e-5:
            yv = Vector((1, 0, 0)) - u * u.x
        yv.normalize()
    else:
        phi = math.atan2(s, c)
        yv = yv / s
    z = -u
    x = yv.cross(z)
    return Matrix((x, yv, z)).transposed().to_quaternion(), phi


class Pose:
    def __init__(self):
        self.rot, self.loc, self.scl = {}, {}, {}

    def r(self, b, x=0.0, y=0.0, z=0.0):
        self.rot[b] = E(x, y, z)
        return self

    def radd(self, b, x=0.0, y=0.0, z=0.0):
        self.rot[b] = E(x, y, z) @ self.rot.get(b, IDQ)
        return self

    def ladd(self, b, x=0.0, y=0.0, z=0.0):
        self.loc[b] = self.loc.get(b, ZERO) + Vector((x, y, z))
        return self

    def sadd(self, b, x=0.0, y=0.0, z=0.0):
        self.scl[b] = self.scl.get(b, ZERO) + Vector((x, y, z))
        return self

    def arm(self, side, u, f):
        q, phi = arm_rot(u, f)
        self.rot["UpperArm_" + side] = q
        self.rot["Forearm_" + side] = Quaternion((1, 0, 0), phi)
        return self

    def arms(self, u, f):  # mirrored pair
        self.arm("R", u, f)
        self.arm("L", (-u[0], u[1], u[2]), (-f[0], f[1], f[2]))
        return self


def blend(entries):
    """Weighted blend of poses (quaternion nlerp for rotations)."""
    entries = [(w, p) for w, p in entries if w > 1e-6]
    tot = sum(w for w, _ in entries)
    out = Pose()
    if tot <= 0:
        return out
    rb, lb, sb = set(), set(), set()
    for _, p in entries:
        rb |= set(p.rot)
        lb |= set(p.loc)
        sb |= set(p.scl)
    for b in rb:
        acc = Quaternion((0, 0, 0, 0))
        ref = None
        for w, p in entries:
            q = p.rot.get(b, IDQ)
            if ref is None:
                ref = q
            if q.dot(ref) < 0:
                q = Quaternion((-q.w, -q.x, -q.y, -q.z))
            acc = acc + q * (w / tot)
        out.rot[b] = acc.normalized()
    for b in lb:
        v = Vector((0, 0, 0))
        for w, p in entries:
            v = v + p.loc.get(b, ZERO) * (w / tot)
        out.loc[b] = v
    for b in sb:
        v = Vector((0, 0, 0))
        for w, p in entries:
            v = v + p.scl.get(b, ZERO) * (w / tot)
        out.scl[b] = v
    return out


def is_upper(b):
    return b.split("_")[0] in ("UpperArm", "Forearm", "Hand", "Chest", "Spine", "Neck", "Head")


def override(base, g, w, mask=None):
    """Blend base toward g, only for bones g defines (so a 'wave' leaves the other arm alone)."""
    if w <= 1e-4:
        return
    for b, q in g.rot.items():
        if mask is None or mask(b):
            base.rot[b] = base.rot.get(b, IDQ).slerp(q, w)
    for b, v in g.loc.items():
        if mask is None or mask(b):
            base.loc[b] = base.loc.get(b, ZERO).lerp(v, w)


def add_pose(base, p, w):
    """Additive layer."""
    if w <= 1e-4:
        return
    for b, q in p.rot.items():
        base.rot[b] = IDQ.slerp(q, w) @ base.rot.get(b, IDQ)
    for b, v in p.loc.items():
        base.loc[b] = base.loc.get(b, ZERO) + v * w
    for b, v in p.scl.items():
        base.scl[b] = base.scl.get(b, ZERO) + v * w


# ==========================================================================
# 2. STATIC POSTURES  (full body, proportion aware)  ->  (Pose, grounded)
#    grounded=True: pelvis height is solved automatically so the feet touch the floor
# ==========================================================================
def P_sit(d):
    p = Pose()
    for s, sg in (("R", -1), ("L", 1)):
        p.r("Thigh_" + s, 88, 0, sg * 4)
        p.r("Shin_" + s, -88)
    p.arms((0.1, 0.15, -1), (0.05, 0.65, -0.75))
    p.r("Spine", -2)
    p.r("Chest", -2)
    return p, True


def P_sit_ground(d):
    p = Pose()
    for s, sg in (("R", -1), ("L", 1)):
        p.r("Thigh_" + s, 85, 0, sg * 12)
        p.r("Shin_" + s, -2)
        p.r("Foot_" + s, -5)
    p.arms((0.2, 0.3, -0.9), (0.1, 0.65, -0.75))
    return p, True


def P_kneel(d):
    p = Pose()
    for s in "RL":
        p.r("Thigh_" + s, 0)
        p.r("Shin_" + s, -90)
        p.r("Foot_" + s, -90)
    p.arms((0.1, 0.2, -1), (0.05, 0.6, -0.8))
    p.ladd("Hips", 0, 0, (d["thigh"] + 0.6 * d["lt"] - d["hipz"]) / d["H"])
    return p, False


def P_crouch(d):
    p = Pose()
    for s in "RL":
        p.r("Thigh_" + s, 75)
        p.r("Shin_" + s, -135)
        p.r("Foot_" + s, 60)
    p.r("Spine", -18)
    p.r("Chest", -10)
    p.r("Head", 15)
    p.arms((0.15, 0.5, -0.85), (0.1, 0.9, -0.3))
    return p, True


def P_bow(d):
    p = Pose()
    p.r("Spine", -30)
    p.r("Chest", -25)
    p.r("Neck", -8)
    p.arms((0.1, 0.25, -1), (0.05, 0.5, -0.9))
    return p, True


def P_sleep_back(d):
    p = Pose()
    p.r("Hips", 90)
    p.ladd("Hips", 0, 0, (d["td"] * 0.5 - d["hipz"]) / d["H"])
    for s, sg in (("R", -1), ("L", 1)):
        p.r("Thigh_" + s, 0, 0, sg * 4)
        p.r("Shin_" + s, -6)
    p.r("Head", 4, 0, 10)
    p.arms((0.12, 0.0, -1), (0.06, 0.3, -1))
    return p, False


def P_sleep_side(d):
    p = Pose()
    p.r("Hips", 90, 90, 0)
    p.ladd("Hips", 0, 0, (d["tw"] * 0.5 - d["hipz"]) / d["H"])
    for s in "RL":
        p.r("Thigh_" + s, 55)
        p.r("Shin_" + s, -95)
    p.r("Spine", -10)
    p.r("Chest", -8)
    p.r("Head", -6)
    p.arms((0.2, 0.35, -0.9), (0.1, 0.8, -0.5))
    return p, False


POSTURES = {"SIT": P_sit, "SIT_GROUND": P_sit_ground, "KNEEL": P_kneel, "CROUCH": P_crouch,
            "BOW": P_bow, "SLEEP_BACK": P_sleep_back, "SLEEP_SIDE": P_sleep_side}


# ==========================================================================
# 3. UPPER-BODY GESTURES (arms defined by upper-arm / forearm directions) -> Pose
# ==========================================================================
def G_wave(t, s):
    p = Pose()
    sw = math.sin(t * 2 * math.pi * 2.4)
    p.arm("R", (1, 0.15, 0.25), (0.15 + 0.5 * sw, 0.15, 1))
    return p


def G_point(t, s):
    return Pose().arm("R", (0.25, 0.95, 0.2), (0.25, 0.98, 0.1))


def G_handshake(t, s):
    return Pose().arm("R", (0.3, 0.75, -0.6), (0.05, 1, 0.0))


def G_crossed(t, s):
    p = Pose()
    p.arm("R", (0.12, 0.2, -1), (-0.9, 0.45, 0.1))
    p.arm("L", (-0.12, 0.2, -1), (0.9, 0.45, -0.1))
    return p


def G_hips(t, s):
    return Pose().arms((0.6, -0.3, -0.75), (-0.35, 0.15, -0.95))


def G_think(t, s):
    p = Pose()
    p.arm("R", (0.1, 0.35, -0.93), (-0.25, 0.55, 0.8))
    p.arm("L", (-0.1, 0.25, -0.95), (0.7, 0.7, 0.0))
    p.r("Head", -6, -8, 10)
    return p


def G_cheer(t, s):
    w = 0.15 * math.sin(t * 2 * math.pi * 1.6)
    return Pose().arms((0.55, 0.1, 0.85), (0.15 + w, 0.15, 1))


def G_clap(t, s):
    k = 0.5 + 0.5 * math.sin(t * 2 * math.pi * 3.2)
    return Pose().arms((0.25, 0.45, -0.85), (-0.15 - 0.35 * k, 0.95, 0.25))


def G_salute(t, s):
    return Pose().arm("R", (0.85, 0.35, 0.0), (-0.25, 0.35, 0.55))


def G_namaste(t, s):
    p = Pose().arms((0.18, 0.35, -0.9), (-0.45, 0.8, 0.55))
    p.r("Head", -6)
    return p


def G_typing(t, s):
    a = 0.05 * math.sin(t * 2 * math.pi * 5.0)
    b = 0.05 * math.sin(t * 2 * math.pi * 4.3 + 1.0)
    p = Pose()
    p.arm("R", (0.12, 0.4, -0.9), (-0.03, 0.95, -0.25 + a))
    p.arm("L", (-0.12, 0.4, -0.9), (0.03, 0.95, -0.25 + b))
    p.r("Head", -18)
    p.r("Spine", -6)
    return p


GESTURES = {"WAVE": G_wave, "POINT": G_point, "HANDSHAKE": G_handshake, "CROSSED": G_crossed,
            "HIPS": G_hips, "THINK": G_think, "CHEER": G_cheer, "CLAP": G_clap,
            "SALUTE": G_salute, "NAMASTE": G_namaste, "TYPING": G_typing}


def head_pose(k, t, s):
    p = Pose()
    if k == "LOOK_AROUND":
        yaw = 38 * math.sin(2 * math.pi * 0.13 * t + s) + 18 * math.sin(2 * math.pi * 0.31 * t + 2 * s)
        pit = 6 * math.sin(2 * math.pi * 0.17 * t + 3 * s)
        p.r("Neck", pit * 0.3, 0, yaw * 0.4)
        p.r("Head", pit * 0.7, 0, yaw * 0.6)
    elif k == "NOD":
        p.r("Head", -7 - 7 * math.sin(2 * math.pi * 1.5 * t))
    elif k == "SHAKE":
        p.r("Head", 0, 0, 28 * math.sin(2 * math.pi * 1.6 * t))
    elif k == "TILT":
        p.r("Head", -2, -14, 6)
    elif k == "LOOK_UP":
        p.r("Neck", 6)
        p.r("Head", 18)
    return p


def talk_env(t, s):
    syl = abs(math.sin(2 * math.pi * (2.3 * t + 0.8 * math.sin(1.7 * t + s))))
    gate = clamp((0.5 + 0.5 * math.sin(2 * math.pi * 0.42 * t + s * 1.7) - 0.25) * 2.2, 0, 1)
    return syl * gate


def talk_head(t, s):
    p = Pose()
    p.r("Head", 4 * math.sin(2 * math.pi * 1.1 * t + s), 2 * math.sin(2 * math.pi * 0.5 * t), 5 * math.sin(2 * math.pi * 0.37 * t + 2 * s))
    return p


def talk_arms(t, s):
    a = 2 * math.pi * 0.8 * t + s
    b = 2 * math.pi * 1.15 * t + 2 * s
    p = Pose()
    p.arm("R", (0.4, 0.3, -0.85), (0.15 + 0.4 * math.sin(a), 0.85, 0.1 + 0.5 * math.sin(b)))
    p.arm("L", (-0.38, 0.28, -0.87), (-0.1 - 0.3 * math.sin(b + 1), 0.85, 0.4 * math.sin(a + 2)))
    return p


def blink(t, s):
    n = int(t / 3.1)
    best = 0.0
    for k in (n - 1, n):
        c = k * 3.1 + 0.4 + 2.0 * ((math.sin(k * 12.9898 + s) * 43758.5453) % 1.0)
        dd = abs(t - c)
        if dd < 0.09:
            best = max(best, 1 - dd / 0.09)
    return best


# face channels: cz/cx mouth-corner up/out (body-height units), tilt brow tilt (deg, + = angry),
# lift brow lift, esz/esx eye scale, mcsz/mcsx mouth open/width, hrx head pitch, wink left-eye close
EXPR = {
    "NEUTRAL": {},
    "SMILE": dict(cz=0.010, cx=0.006, esz=-0.15, lift=0.002),
    "LAUGH": dict(cz=0.016, cx=0.010, mcsz=2.6, mcsx=0.7, esz=-0.45, lift=0.004, hrx=6),
    "SAD": dict(cz=-0.010, cx=-0.003, tilt=-22, esz=-0.18, mcsx=-0.3, hrx=-8),
    "ANGRY": dict(cz=-0.006, tilt=26, esz=-0.25, mcsx=-0.2, lift=-0.004),
    "SURPRISED": dict(lift=0.014, esz=0.35, esx=0.25, mcsz=3.2, mcsx=-0.4),
    "SCARED": dict(lift=0.010, tilt=-15, esz=0.3, esx=0.2, mcsz=1.6, cz=-0.006, mcsx=0.3),
    "SLEEPY": dict(esz=-0.92),
    "WINK": dict(cz=0.010, cx=0.006, wink=-0.92),
}
FACE_KEYS = ("cz", "cx", "tilt", "lift", "esz", "esx", "mcsz", "mcsx", "hrx", "wink")


def face_pose(wf, open_, blk, emph):
    f = dict.fromkeys(FACE_KEYS, 0.0)
    for k, w in wf.items():
        for key, val in EXPR.get(k, {}).items():
            f[key] += val * w
    p = Pose()
    p.sadd("MouthC", f["mcsx"], 0, f["mcsz"] + open_ * 3.0)
    p.ladd("Mouth_R", f["cx"], 0, f["cz"])
    p.ladd("Mouth_L", -f["cx"], 0, f["cz"])
    p.r("Brow_R", 0, -f["tilt"], 0)
    p.r("Brow_L", 0, f["tilt"], 0)
    lift = f["lift"] + 0.004 * emph
    p.ladd("Brow_R", 0, 0, lift)
    p.ladd("Brow_L", 0, 0, lift)
    sz = (1 + f["esz"]) * (1 - 0.95 * blk)
    szl = (1 + f["esz"] + f["wink"]) * (1 - 0.95 * blk)
    p.sadd("Eye_R", f["esx"], 0, max(0.05, sz) - 1)
    p.sadd("Eye_L", f["esx"], 0, max(0.05, szl) - 1)
    if abs(f["hrx"]) > 1e-4:
        p.radd("Head", f["hrx"], 0, 0)
    return p


# ==========================================================================
# 4. DIMENSIONS
# ==========================================================================
def dims(p):
    H = p.height
    hipz = p.leg_ratio * H
    foot_h = 0.045 * H
    d = dict(H=H, hipz=hipz, foot_h=foot_h, thigh=(hipz - foot_h) * 0.52, shin=(hipz - foot_h) * 0.48)
    d["tl"] = p.torso_ratio * H
    d["shz"] = hipz + d["tl"]
    d["neck"] = 0.03 * H
    d["hs"] = p.head_size * H
    d["hcz"] = d["shz"] + d["neck"] + d["hs"] / 2
    d["tw"] = 0.24 * H * p.bulk
    d["td"] = 0.12 * H * p.bulk
    d["lt"] = 0.07 * H * p.limb
    hand = 0.045 * H
    arm = p.arm_ratio * H - hand
    d["hand"] = hand
    d["upper"] = arm * 0.52
    d["fore"] = arm * 0.48
    d["sx"] = d["tw"] / 2 + d["lt"] / 2
    d["hx"] = d["tw"] * 0.27
    d["foot_len"] = 0.14 * H
    return d


# ==========================================================================
# 5. PERFORMER: the layered animation engine (pure maths, no Blender calls)
#    posture blend -> ground solve -> mood/energy style -> gesture override
#    -> head action -> talking -> face / blink.  Everything cross-fades.
# ==========================================================================
def ramp(cur, target, step):
    return cur + clamp(target - cur, -step, step)


class Performer:
    def __init__(self, d, seed):
        self.d = d
        self.s = (seed % 1000) * 0.731 + 0.3
        self.phase = 0.0
        self.first = True
        self.wp, self.wg, self.wh, self.wf = {}, {}, {}, {}
        self.wt = 0.0
        self.hop = 0.0
        self.lib = lib_load()

    # -- weight helpers
    def _one_hot(self, wd, tgt, stp):
        if self.first:
            wd.clear()
            wd[tgt] = 1.0
            return
        for k in set(wd) | {tgt}:
            cur = wd.get(k, 0.0)
            wd[k] = cur + clamp((1.0 if k == tgt else 0.0) - cur, -stp, stp)
        for k in [k for k, v in wd.items() if v <= 1e-4 and k != tgt]:
            del wd[k]

    # -- building blocks
    def idle(self, t):
        s = self.s
        b = math.sin(2 * math.pi * 0.23 * t + s)
        p = Pose()
        p.radd("Chest", 1.4 * b)
        p.radd("Spine", 0.6 * b)
        p.radd("Head", -0.8 * b + 1.5 * math.sin(2 * math.pi * 0.07 * t + 2 * s), 0, 3 * math.sin(2 * math.pi * 0.05 * t + 3 * s))
        p.radd("Hips", 0, 2 * math.sin(2 * math.pi * 0.06 * t + 4 * s), 0)
        p.radd("UpperArm_R", 0, -1.5 - 0.8 * b, 0)
        p.radd("UpperArm_L", 0, 1.5 + 0.8 * b, 0)
        return p

    def gait(self, c, dt):
        d = self.d
        sp = c["speed"]
        sn = abs(sp) / (d["H"] / 1.8)
        w = clamp((sn - 2.3) / 1.7, 0, 1)
        w = smooth(w)
        e, m = c["energy"], c["mood"]
        hap, sad = max(0.0, m), max(0.0, -m)
        amp = (0.75 + 0.5 * e) * (1 + 0.15 * hap) * (1 - 0.2 * sad)
        A = clamp(((12 + 16 * clamp((sn - 0.2) / 1.4, 0, 1)) * (1 - w) + 48 * w) * amp, 6, 60)
        stance = 0.6 - 0.25 * w
        L = d["thigh"] + d["shin"]
        stride = max(0.25 * L, 2 * L * math.sin(A * D2R) / stance)
        self.phase += 2 * math.pi * sp * dt / stride
        th0 = self.phase
        p = Pose()
        kst = 4 + 6 * w
        kpk = (38 + 57 * w) * (0.8 + 0.2 * amp)
        Aarm = (18 + 34 * w) * amp * (1 + 0.3 * hap) * (1 - 0.3 * sad)
        elb = 6 + 74 * w
        for side, ph in (("R", 0.0), ("L", math.pi)):
            th = th0 + ph
            sn_, cs_ = math.sin(th), math.cos(th)
            thigh = A * sn_
            knee = -(kst + kpk * max(0.0, cs_) ** 2)
            foot = -(thigh + knee) - (8 + 8 * w) * max(0.0, -sn_) ** 2 + 8 * max(0.0, cs_)
            p.r("Thigh_" + side, thigh)
            p.r("Shin_" + side, knee)
            p.r("Foot_" + side, foot)
            a = -Aarm * sn_
            p.r("UpperArm_" + side, a, (-3 if side == "R" else 3), 0)
            p.r("Forearm_" + side, elb + 0.35 * max(0.0, a))
        T = 5 + 5 * w
        sw = math.sin(th0)
        lean = 3 + 15 * w + (0.5 - e) * 6
        p.r("Hips", 0, 0, T * sw)
        p.r("Spine", -lean * 0.5, 0, -T * sw)
        p.r("Chest", -lean * 0.5, 0, -T * sw)
        p.r("Head", 0, 0, 0.9 * T * sw)
        self.hop = 0.06 * w * max(0.0, math.cos(2 * th0))
        return p

    def stand_pose(self, t, c, dt):
        idle = self.idle(t)
        g = smooth((abs(c["speed"]) - 0.05) / 0.45)
        if g <= 0:
            return idle
        gp = self.gait(c, dt)
        return blend([(1 - g, idle), (g, gp)])

    def posture_pose(self, k, t, c, dt):
        if k == "STAND":
            return self.stand_pose(t, c, dt), True
        if k in POSTURES:
            p, gr = POSTURES[k](self.d)
            add_pose(p, self.idle(t), 0.6)
            return p, gr
        if k in self.lib:  # custom slot
            return pose_from_data(self.lib[k]), False
        return Pose(), True

    def ground_lz(self, base):
        d = self.d
        hs = []
        for s in "RL":
            a1 = base.rot.get("Thigh_" + s, IDQ).to_euler("XYZ").x
            k = base.rot.get("Shin_" + s, IDQ).to_euler("XYZ").x
            hs.append(d["thigh"] * math.cos(a1) + d["shin"] * math.cos(a1 + k) + d["foot_h"])
        return (max(hs) - d["hipz"]) / d["H"]

    def style(self, c):
        m, e = c["mood"], c["energy"]
        sad, hap = max(0.0, -m), max(0.0, m)
        tired, hype = max(0.0, 0.5 - e) * 2, max(0.0, e - 0.5) * 2
        lean = 8 * sad + 6 * tired
        p = Pose()
        p.radd("Spine", -lean * 0.5)
        p.radd("Chest", -lean * 0.5 + 4 * hap + 3 * hype)
        p.radd("Head", -(14 * sad + 8 * tired) + 4 * hap + 3 * hype)
        p.radd("UpperArm_R", 8 * sad)
        p.radd("UpperArm_L", 8 * sad)
        return p

    # -- the frame step
    def step(self, c, t, dt):
        d = self.d
        stp = 1.0 / max(1, c["bf"])
        self.hop = 0.0
        self._one_hot(self.wp, c["posture"] or "STAND", stp)
        ew = {k: smooth(v) for k, v in self.wp.items()}
        tot = sum(ew.values()) or 1.0
        ew = {k: v / tot for k, v in ew.items()}
        entries, gw = [], 0.0
        for k, w in ew.items():
            if w < 1e-4:
                continue
            pp, gr = self.posture_pose(k, t, c, dt)
            entries.append((w, pp))
            gw += w * (1.0 if gr else 0.0)
        base = blend(entries)
        wst = ew.get("STAND", 0.0)
        sleepw = ew.get("SLEEP_BACK", 0.0) + ew.get("SLEEP_SIDE", 0.0)
        base.ladd("Hips", 0, 0, self.ground_lz(base) * gw + self.hop * wst)

        sf = (wst + 0.7 * ew.get("SIT", 0.0) + 0.5 * (ew.get("SIT_GROUND", 0.0) + ew.get("CROUCH", 0.0) + ew.get("KNEEL", 0.0))
              + 0.3 * ew.get("BOW", 0.0))
        add_pose(base, self.style(c), sf)

        # gesture layer (upper body override)
        self._one_hot(self.wg, c["gesture"] or "NONE", stp)
        ga = c["gamt"] * (1 - sleepw)
        gover = 0.0
        for k, w in self.wg.items():
            if k == "NONE":
                continue
            ww = smooth(w) * ga
            if ww < 1e-3:
                continue
            gp = GESTURES[k](t, self.s) if k in GESTURES else (pose_from_data(self.lib[k]) if k in self.lib else Pose())
            override(base, gp, ww, is_upper)
            gover += ww
        hs_w = smooth(self.wg.get("HANDSHAKE", 0.0)) * ga

        # head action layer
        self._one_hot(self.wh, c["head"] or "NONE", stp)
        for k, w in self.wh.items():
            if k != "NONE":
                add_pose(base, head_pose(k, t, self.s), smooth(w) * c["hamt"] * (1 - sleepw))

        # talking layer
        tgt = c["talk"] * (1 - sleepw)
        self.wt = tgt if self.first else ramp(self.wt, tgt, stp * 2)
        env = 0.0
        if self.wt > 1e-3:
            env = talk_env(t, self.s) * self.wt
            add_pose(base, talk_head(t, self.s), self.wt)
            override(base, talk_arms(t, self.s), self.wt * c["gest"] * max(0.0, 1 - gover), is_upper)

        # face layer
        targets = {}
        ex = c["expr"] or "AUTO"
        if ex == "AUTO":
            m = c["mood"]
            if m > 0.02:
                targets["SMILE"] = m
            if m < -0.02:
                targets["SAD"] = -m
        else:
            targets[ex] = 1.0
        if sleepw > 0.01:
            targets["SLEEPY"] = max(targets.get("SLEEPY", 0.0), sleepw)
        for k in set(self.wf) | set(targets):
            cur = self.wf.get(k, 0.0)
            tv = targets.get(k, 0.0)
            self.wf[k] = tv if self.first else ramp(cur, tv, stp * 1.5)
        for k in [k for k, v in self.wf.items() if v <= 1e-4]:
            del self.wf[k]
        add_pose(base, face_pose(self.wf, env, blink(t, self.s), env), 1.0)
        self.first = False
        return base, {"hs_w": hs_w}


# ==========================================================================
# 6. POSE LIBRARY (stored as JSON in a text datablock inside the .blend)
# ==========================================================================
LIB_NAME = "CubeHuman_Poses"


def lib_load():
    t = bpy.data.texts.get(LIB_NAME)
    if not t:
        return {}
    try:
        return json.loads(t.as_string() or "{}")
    except Exception:
        return {}


def lib_save(lib):
    t = bpy.data.texts.get(LIB_NAME) or bpy.data.texts.new(LIB_NAME)
    t.clear()
    t.write(json.dumps(lib, indent=1))


def pose_from_data(entry):
    data = entry.get("pose", entry)
    p = Pose()
    for b, v in data.get("rot", {}).items():
        p.rot[b] = E(*v)
    for b, v in data.get("loc", {}).items():
        p.loc[b] = Vector(v)
    for b, v in data.get("scl", {}).items():
        p.scl[b] = Vector(v)
    return p


def swap_name(n):
    if n.endswith("_R"):
        return n[:-2] + "_L"
    if n.endswith("_L"):
        return n[:-2] + "_R"
    return n


def mirror_data(data):
    out = {"rot": {}, "loc": {}, "scl": {}}
    for b, v in data["rot"].items():
        out["rot"][swap_name(b)] = [v[0], -v[1], -v[2]]
    for b, v in data["loc"].items():
        out["loc"][swap_name(b)] = [-v[0], v[1], v[2]]
    for b, v in data["scl"].items():
        out["scl"][swap_name(b)] = list(v)
    return out


def bone_mats(arm):
    return {b.name: b.matrix_local.to_3x3() for b in arm.data.bones}


def capture_pose(arm, bm, H):
    data = {"rot": {}, "loc": {}, "scl": {}}
    for pb in arm.pose.bones:
        B = bm[pb.name]
        q = pb.rotation_quaternion.copy()
        R = B @ q.to_matrix() @ B.transposed()
        v = [math.degrees(a) for a in R.to_euler("XYZ")]
        if any(abs(x) > 0.01 for x in v):
            data["rot"][pb.name] = v
        loc = (B @ pb.location) / H
        if loc.length > 1e-5:
            data["loc"][pb.name] = list(loc)
        sc = pb.scale - Vector((1, 1, 1))
        if sc.length > 1e-5:
            data["scl"][pb.name] = list(sc)
    return data


def apply_pose(arm, bm, H, pose):
    for pb in arm.pose.bones:
        n = pb.name
        B = bm[n]
        Bt = B.transposed()
        pb.rotation_mode = "QUATERNION"
        q = pose.rot.get(n)
        pb.rotation_quaternion = (1, 0, 0, 0) if q is None else (Bt @ q.to_matrix() @ B).to_quaternion()
        v = pose.loc.get(n)
        pb.location = (0, 0, 0) if v is None else Bt @ (v * H)
        s = pose.scl.get(n)
        pb.scale = (1, 1, 1) if s is None else (1 + s.x, 1 + s.y, 1 + s.z)


NO_ROT = {"Eye_R", "Eye_L", "MouthC", "Mouth_R", "Mouth_L"}
LOC_BONES = {"Hips", "Mouth_R", "Mouth_L", "Brow_R", "Brow_L"}
SCL_BONES = {"Eye_R", "Eye_L", "MouthC"}


def key_pose(arm, f):
    for pb in arm.pose.bones:
        n = pb.name
        if n not in NO_ROT:
            pb.keyframe_insert("rotation_quaternion", frame=f)
        if n in LOC_BONES:
            pb.keyframe_insert("location", frame=f)
        if n in SCL_BONES:
            pb.keyframe_insert("scale", frame=f)


# ==========================================================================
# 7. IK helpers (look-at, reach / handshake) using Blender's evaluated pose
# ==========================================================================
def frame_Q(arm, bm, name):
    return arm.pose.bones[name].matrix.to_3x3() @ bm[name].transposed()


def look_pose(arm, bm, target_world):
    Q = frame_Q(arm, bm, "Chest")
    head = arm.pose.bones["Neck"].head
    v = Q.transposed() @ ((arm.matrix_world.inverted() @ target_world) - head)
    yaw = clamp(math.degrees(math.atan2(-v.x, v.y)), -80, 80)
    pit = clamp(math.degrees(math.atan2(v.z, math.hypot(v.x, v.y))), -40, 45)
    p = Pose()
    p.r("Neck", pit * 0.35, 0, yaw * 0.4)
    p.r("Head", pit * 0.65, 0, yaw * 0.6)
    return p


def reach_pose(arm, bm, d, side, target_world):
    Q = frame_Q(arm, bm, "Chest")
    S = arm.pose.bones["UpperArm_" + side].head
    v = Q.transposed() @ ((arm.matrix_world.inverted() @ target_world) - S)
    L1, L2 = d["upper"], d["fore"] + d["hand"] * 0.6
    dist = clamp(v.length, abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3)
    if v.length < 1e-6:
        v = Vector((0, 1, 0))
    vh = v.normalized()
    delta = math.acos(clamp((L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist), -1, 1))
    pole = Vector((0.35 if side == "R" else -0.35, -0.25, -1))
    ph = pole - vh * pole.dot(vh)
    ph.normalize()
    u = vh * math.cos(delta) + ph * math.sin(delta)
    f = vh * dist - u * L1
    return Pose().arm(side, u, f)


def get_arm(root):
    return next((c for c in root.children if c.type == "ARMATURE"), None)


def post_ik(root, arm, bm, d, pose, info, p, ctx):
    hs_w = info.get("hs_w", 0.0)
    parm = get_arm(p.partner) if p.partner else None
    need_hs = hs_w > 0.01 and parm is not None
    need_look = p.look_target is not None and p.look_weight > 0.01
    if not (need_hs or need_look):
        return
    apply_pose(arm, bm, d["H"], pose)
    ctx.view_layer.update()
    if need_hs:
        mine = arm.matrix_world @ arm.pose.bones["UpperArm_R"].head
        theirs = parm.matrix_world @ parm.pose.bones["UpperArm_R"].head
        M = (mine + theirs) / 2
        M.z = mine.z - 0.2 * d["H"]
        override(pose, reach_pose(arm, bm, d, "R", M), hs_w)
    if need_look:
        override(pose, look_pose(arm, bm, p.look_target.matrix_world.translation), p.look_weight)


# ==========================================================================
# 8. PATH
# ==========================================================================
def make_path(coll, name, loc, length):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.resolution_u = 24
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(3)
    for bp, (x, y) in zip(sp.bezier_points, [(0, 0), (-0.25, 0.3), (0.2, 0.65), (0, 1.0)]):
        bp.co = (x * length, y * length, 0)
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    o = bpy.data.objects.new(name, cu)
    o.location = loc
    coll.objects.link(o)
    return o


class PathSampler:
    def __init__(self, pts):
        self.pts = pts
        self.cum = [0.0]
        for a, c in zip(pts, pts[1:]):
            self.cum.append(self.cum[-1] + (c - a).length)
        self.total = self.cum[-1]

    @staticmethod
    def from_obj(ctx, o):
        ev = o.evaluated_get(ctx.evaluated_depsgraph_get())
        me = ev.to_mesh()
        mw = o.matrix_world
        raw = [mw @ v.co for v in me.vertices]
        ev.to_mesh_clear()
        pts = []
        for q in raw:
            if not pts or (q - pts[-1]).length > 1e-6:
                pts.append(q.copy())
        try:
            if pts and o.data.splines[0].use_cyclic:
                pts.append(pts[0].copy())
        except Exception:
            pass
        if len(pts) < 2:
            return None
        ps = PathSampler(pts)
        return ps if ps.total > 1e-6 else None

    def at(self, dd):
        i = max(0, min(bisect.bisect_right(self.cum, dd) - 1, len(self.pts) - 2))
        a, c = self.pts[i], self.pts[i + 1]
        seg = self.cum[i + 1] - self.cum[i]
        t = 0.0 if seg < 1e-9 else (dd - self.cum[i]) / seg
        tan = c - a
        return a.lerp(c, t), math.atan2(-tan.x, tan.y)


# ==========================================================================
# 9. PROPERTIES
# ==========================================================================
POSTURE_BASE = [
    ("STAND", "Stand / Walk / Run (auto)", "Standing; walks or runs by itself when Speed > 0"),
    ("SIT", "Sit on chair", ""), ("SIT_GROUND", "Sit on ground", ""), ("KNEEL", "Kneel", ""),
    ("CROUCH", "Crouch / squat", ""), ("BOW", "Bow", ""),
    ("SLEEP_BACK", "Sleep on back", ""), ("SLEEP_SIDE", "Sleep on side (curled)", ""),
]
GESTURE_BASE = [
    ("NONE", "None", ""), ("WAVE", "Wave hello", ""), ("POINT", "Point", ""),
    ("HANDSHAKE", "Handshake (set a Partner)", ""), ("CROSSED", "Arms crossed", ""),
    ("HIPS", "Hands on hips", ""), ("THINK", "Thinking", ""), ("CHEER", "Cheer / hands up", ""),
    ("CLAP", "Clap", ""), ("SALUTE", "Salute", ""), ("NAMASTE", "Namaste", ""),
    ("TYPING", "Typing / working", ""),
]
HEAD_ITEMS = [("NONE", "None", ""), ("LOOK_AROUND", "Look around", ""), ("NOD", "Nod yes", ""),
              ("SHAKE", "Shake no", ""), ("TILT", "Curious tilt", ""), ("LOOK_UP", "Look up (thinking)", "")]
EXPR_ITEMS = [("AUTO", "Auto (from Mood)", ""), ("NEUTRAL", "Neutral", ""), ("SMILE", "Smile", ""),
              ("LAUGH", "Laugh", ""), ("SAD", "Sad", ""), ("ANGRY", "Angry", ""),
              ("SURPRISED", "Surprised", ""), ("SCARED", "Scared", ""), ("SLEEPY", "Eyes closed", ""),
              ("WINK", "Wink", "")]
HAIR_ITEMS = [("NONE", "Bald", ""), ("CAP", "Short", ""), ("BOWL", "Bowl", ""),
              ("MOHAWK", "Mohawk", ""), ("PONY", "Ponytail", "")]
_CACHE = {}


def custom_items():
    lib = lib_load()
    out = []
    for i in range(1, 7):
        k = "C%d" % i
        nm = lib.get(k, {}).get("name")
        out.append((k, ("Custom %d: %s" % (i, nm)) if nm else "Custom %d (empty)" % i, "Saved pose slot"))
    return out


def posture_items(self, ctx):
    _CACHE["p"] = POSTURE_BASE + custom_items()
    return _CACHE["p"]


def gesture_items(self, ctx):
    _CACHE["g"] = GESTURE_BASE + custom_items()
    return _CACHE["g"]


def read_ctrl(p):
    return dict(speed=p.speed, posture=p.posture, gesture=p.gesture, gamt=p.gesture_amount,
                head=p.head_action, hamt=p.head_amount, expr=p.expression, mood=p.mood,
                energy=p.energy, talk=p.talk, gest=p.gesturing, bf=p.blend_frames)


def preview(root):
    arm = get_arm(root)
    if arm is None:
        return
    p = root.cubeh
    d = dims(p)
    perf = Performer(d, p.seed)
    pose, _ = perf.step(read_ctrl(p), 1.0, 1.0 / 24)
    apply_pose(arm, bone_mats(arm), d["H"], pose)


def _upd(self, ctx):
    if _BUSY or not isinstance(self.id_data, bpy.types.Object):
        return
    try:
        preview(self.id_data)
    except Exception:
        pass


def _col(default):
    return FloatVectorProperty(subtype="COLOR", size=3, min=0.0, max=1.0, default=default)


class CubeHumanProps(bpy.types.PropertyGroup):
    # ---- structure (used on Build / Rebuild)
    height: FloatProperty(name="Height", default=1.8, min=0.5, max=4.0)
    bulk: FloatProperty(name="Body bulk", default=1.0, min=0.5, max=2.0)
    limb: FloatProperty(name="Limb thickness", default=1.0, min=0.5, max=2.0)
    head_size: FloatProperty(name="Head size", default=0.2, min=0.12, max=0.4)
    leg_ratio: FloatProperty(name="Leg length", default=0.47, min=0.3, max=0.6)
    torso_ratio: FloatProperty(name="Torso length", default=0.28, min=0.18, max=0.4)
    arm_ratio: FloatProperty(name="Arm length", default=0.33, min=0.2, max=0.45)
    hair_style: EnumProperty(name="Hair", items=HAIR_ITEMS, default="CAP")
    nose: BoolProperty(name="Nose", default=True)
    ears: BoolProperty(name="Ears", default=True)
    brows: BoolProperty(name="Eyebrows", default=True)
    seed: IntProperty(name="Personality seed", default=1, min=0, max=9999,
                      description="Changes idle / talking / look-around timing so characters feel different")
    make_path: BoolProperty(name="Create editable path", default=True)
    path_length: FloatProperty(name="Path length", default=40.0, min=3.0)
    # ---- colours (live, keyframable)
    col_skin: _col((0.80, 0.55, 0.40))
    col_hair: _col((0.05, 0.03, 0.02))
    col_eyes: _col((0.01, 0.01, 0.01))
    col_torso: _col((0.10, 0.25, 0.70))
    col_upper_arms: _col((0.10, 0.25, 0.70))
    col_lower_arms: _col((0.80, 0.55, 0.40))
    col_upper_legs: _col((0.08, 0.08, 0.12))
    col_lower_legs: _col((0.08, 0.08, 0.12))
    col_feet: _col((0.02, 0.02, 0.02))
    # ---- controls (all keyframable)
    speed: FloatProperty(name="Speed", default=0.0, min=-10.0, max=40.0, update=_upd,
                         description="Speed along the path (units/second). Walk ~1.4, run ~5 for a 1.8 tall human")
    direction: FloatProperty(name="Direction", default=0.0, min=-180.0, max=180.0,
                             description="Turn the body away from the walking direction (degrees)")
    posture: EnumProperty(name="Posture", items=posture_items, update=_upd)
    gesture: EnumProperty(name="Gesture", items=gesture_items, update=_upd)
    gesture_amount: FloatProperty(name="Gesture amount", default=1.0, min=0.0, max=1.0, update=_upd)
    head_action: EnumProperty(name="Head action", items=HEAD_ITEMS, update=_upd)
    head_amount: FloatProperty(name="Head amount", default=1.0, min=0.0, max=1.0, update=_upd)
    expression: EnumProperty(name="Expression", items=EXPR_ITEMS, update=_upd)
    mood: FloatProperty(name="Mood", default=0.0, min=-1.0, max=1.0, update=_upd,
                        description="-1 very sad ... +1 very happy. Changes face, posture and walk style")
    energy: FloatProperty(name="Energy", default=0.5, min=0.0, max=1.0, update=_upd,
                          description="0 exhausted ... 1 hyper. Changes stride, arm swing, posture")
    talk: FloatProperty(name="Talk", default=0.0, min=0.0, max=1.0, update=_upd,
                        description="Mouth, head nods and hand gestures while talking")
    gesturing: FloatProperty(name="Talk hand gestures", default=0.6, min=0.0, max=1.0, update=_upd)
    look_target: PointerProperty(name="Look at", type=bpy.types.Object)
    look_weight: FloatProperty(name="Look weight", default=0.0, min=0.0, max=1.0)
    partner: PointerProperty(name="Partner", type=bpy.types.Object,
                             poll=lambda self, o: "CubeHuman" in o)
    blend_frames: IntProperty(name="Blend frames", default=12, min=1, max=90,
                              description="How many frames a change of posture / gesture / face takes")
    loop: BoolProperty(name="Loop path", default=False)
    follow: BoolProperty(name="Follow path on Bake", default=True)


# ==========================================================================
# 10. BUILDING
# ==========================================================================
def box_mesh(name, size):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size[0]
        v.co.y *= size[1]
        v.co.z *= size[2]
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


BASE = 'nodes["Principled BSDF"].inputs[0].default_value'
GROUPS = ["skin", "hair", "eyes", "torso", "upper_arms", "lower_arms", "upper_legs", "lower_legs", "feet"]


def make_mat(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = 0.65
    m.diffuse_color = (*color, 1.0)
    return m


def bind_color(root, mat, group):
    for i in range(3):
        for idb, path in ((mat, "diffuse_color"), (mat.node_tree, BASE)):
            fc = idb.driver_add(path, i)
            for m in list(fc.modifiers):
                fc.modifiers.remove(m)
            dr = fc.driver
            dr.type = "AVERAGE"
            v = dr.variables.new()
            v.name = "c"
            v.type = "SINGLE_PROP"
            t = v.targets[0]
            t.id_type = "OBJECT"
            t.id = root
            t.data_path = "cubeh.col_%s[%d]" % (group, i)


def copy_props(src, dst):
    for pr in src.bl_rna.properties:
        k = pr.identifier
        if k in ("rna_type", "name") or pr.type == "POINTER" or pr.is_readonly:
            continue
        v = getattr(src, k)
        try:
            setattr(dst, k, tuple(v) if getattr(pr, "is_array", False) else v)
        except Exception:
            pass


def build_human(ctx, root=None):
    global _BUSY
    _BUSY = True
    try:
        return _build(ctx, root)
    finally:
        _BUSY = False


def _build(ctx, root):
    sc = ctx.scene
    if root is None:
        coll = bpy.data.collections.new("Human")
        sc.collection.children.link(coll)
        root = bpy.data.objects.new("Human_CTRL", None)
        root.empty_display_type = "ARROWS"
        root.empty_display_size = 1.2
        root.location = sc.cursor.location.copy()
        coll.objects.link(root)
        root["CubeHuman"] = 1
        copy_props(sc.cubeh_new, root.cubeh)
        root["_sx"], root["_sy"], root["_sz"] = root.location
        root["_syaw"] = 0.0
        root["PathName"] = ""
        fresh = True
    else:
        coll = root.users_collection[0]
        for o in list(root.children_recursive):
            bpy.data.objects.remove(o, do_unlink=True)
        fresh = False

    p = root.cubeh
    d = dims(p)
    H, hipz, shz, hs, hcz = d["H"], d["hipz"], d["shz"], d["hs"], d["hcz"]
    tw, td, lt, foot_h = d["tw"], d["td"], d["lt"], d["foot_h"]
    thigh, shin, upper, fore, hand = d["thigh"], d["shin"], d["upper"], d["fore"], d["hand"]
    sx, hx, tl = d["sx"], d["hx"], d["tl"]
    jz = shz - lt / 2
    pre = root.name.replace("_CTRL", "")

    # ---- armature (needs edit mode)
    adata = bpy.data.armatures.new(pre + "_Rig")
    adata.display_type = "STICK"
    arm = bpy.data.objects.new(pre + "_Rig", adata)
    arm.show_in_front = True
    coll.objects.link(arm)
    ctx.view_layer.update()
    if ctx.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for o in list(ctx.selected_objects):
        o.select_set(False)
    ctx.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bones = [("Hips", (0, 0, hipz), (0, 0, hipz + 0.05 * H), None),
             ("Spine", (0, 0, hipz + 0.05 * H), (0, 0, hipz + tl * 0.5), "Hips"),
             ("Chest", (0, 0, hipz + tl * 0.5), (0, 0, shz), "Spine"),
             ("Neck", (0, 0, shz), (0, 0, shz + d["neck"]), "Chest"),
             ("Head", (0, 0, shz + d["neck"]), (0, 0, shz + d["neck"] + hs), "Neck")]
    for s, sg in (("R", 1), ("L", -1)):
        bones += [
            ("UpperArm_" + s, (sg * sx, 0, jz), (sg * sx, 0, jz - upper), "Chest"),
            ("Forearm_" + s, (sg * sx, 0, jz - upper), (sg * sx, 0, jz - upper - fore), "UpperArm_" + s),
            ("Hand_" + s, (sg * sx, 0, jz - upper - fore), (sg * sx, 0, jz - upper - fore - hand), "Forearm_" + s),
            ("Thigh_" + s, (sg * hx, 0, hipz), (sg * hx, 0, hipz - thigh), "Hips"),
            ("Shin_" + s, (sg * hx, 0, hipz - thigh), (sg * hx, 0, foot_h), "Thigh_" + s),
            ("Foot_" + s, (sg * hx, 0, foot_h), (sg * hx, 0.08 * H, foot_h), "Shin_" + s),
        ]
    fy = hs / 2
    ez = hcz + 0.08 * hs
    mz = hcz - 0.28 * hs
    fb = 0.02 * H
    for s, sg in (("R", 1), ("L", -1)):
        bones += [("Eye_" + s, (sg * 0.22 * hs, fy, ez), (sg * 0.22 * hs, fy + fb, ez), "Head"),
                  ("Brow_" + s, (sg * 0.22 * hs, fy, ez + 0.2 * hs), (sg * 0.22 * hs, fy + fb, ez + 0.2 * hs), "Head"),
                  ("Mouth_" + s, (sg * 0.16 * hs, fy, mz), (sg * 0.16 * hs, fy + fb, mz), "Head")]
    bones.append(("MouthC", (0, fy, mz), (0, fy + fb, mz), "Head"))
    eb = adata.edit_bones
    for n, h, t, par in bones:
        b = eb.new(n)
        b.head = Vector(h)
        b.tail = Vector(t)
        if par:
            b.parent = eb[par]
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.parent = root
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    bm = bone_mats(arm)

    # Direction control turns the whole body (live driver)
    fc = arm.driver_add("rotation_euler", 2)
    for m in list(fc.modifiers):
        fc.modifiers.remove(m)
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = "dirn*0.0174533"
    v = fc.driver.variables.new()
    v.name = "dirn"
    v.type = "SINGLE_PROP"
    v.targets[0].id_type = "OBJECT"
    v.targets[0].id = root
    v.targets[0].data_path = "cubeh.direction"

    # ---- materials (live colour drivers)
    mats = {}
    for g in GROUPS:
        mats[g] = make_mat("%s_%s" % (pre, g), tuple(getattr(p, "col_" + g)))
        bind_color(root, mats[g], g)
    mats["mouth"] = make_mat(pre + "_mouth", (0.25, 0.03, 0.03))

    def part(name, bone, size, center, grp):
        me = box_mesh("%s_%s" % (pre, name), size)
        me.materials.append(mats[grp])
        o = bpy.data.objects.new("%s_%s" % (pre, name), me)
        coll.objects.link(o)
        o.parent = arm
        o.parent_type = "BONE"
        o.parent_bone = bone
        bn = adata.bones[bone]
        m = bn.matrix_local.copy()
        m.translation = bn.tail_local
        o.matrix_parent_inverse = m.inverted()
        o.location = center
        return o

    part("Pelvis", "Hips", (tw, td, 0.09 * H), (0, 0, hipz + 0.02 * H), "upper_legs")
    z0 = hipz + 0.065 * H
    h1 = max(0.03 * H, hipz + tl * 0.5 - z0)
    part("Abdomen", "Spine", (tw, td, h1), (0, 0, z0 + h1 / 2), "torso")
    h2 = max(0.03 * H, shz - (z0 + h1))
    part("Chest", "Chest", (tw, td, h2), (0, 0, z0 + h1 + h2 / 2), "torso")
    part("Neck", "Neck", (0.07 * H, 0.07 * H, d["neck"]), (0, 0, shz + d["neck"] / 2), "skin")
    part("Head", "Head", (hs, hs, hs), (0, 0, hcz), "skin")
    for s, sg in (("R", 1), ("L", -1)):
        part("UpperArm_" + s, "UpperArm_" + s, (lt, lt, upper), (sg * sx, 0, jz - upper / 2), "upper_arms")
        part("Forearm_" + s, "Forearm_" + s, (lt * 0.95, lt * 0.95, fore), (sg * sx, 0, jz - upper - fore / 2), "lower_arms")
        part("Hand_" + s, "Hand_" + s, (lt, lt * 1.1, hand), (sg * sx, 0, jz - upper - fore - hand / 2), "skin")
        part("Thigh_" + s, "Thigh_" + s, (lt * 1.3, lt * 1.3, thigh), (sg * hx, 0, hipz - thigh / 2), "upper_legs")
        part("Shin_" + s, "Shin_" + s, (lt * 1.2, lt * 1.2, shin), (sg * hx, 0, hipz - thigh - shin / 2), "lower_legs")
        part("Foot_" + s, "Foot_" + s, (lt * 1.3, d["foot_len"], foot_h), (sg * hx, d["foot_len"] * 0.3, foot_h / 2), "feet")
        part("Eye_" + s, "Eye_" + s, (0.17 * hs, 0.03 * hs, 0.2 * hs), (sg * 0.22 * hs, fy, ez), "eyes")
        if p.brows:
            part("Brow_" + s, "Brow_" + s, (0.22 * hs, 0.03 * hs, 0.05 * hs), (sg * 0.22 * hs, fy, ez + 0.2 * hs), "hair")
        part("MouthCorner_" + s, "Mouth_" + s, (0.07 * hs, 0.03 * hs, 0.07 * hs), (sg * 0.16 * hs, fy, mz), "mouth")
        if p.ears:
            part("Ear_" + s, "Head", (0.1 * hs, 0.18 * hs, 0.22 * hs), (sg * (hs / 2 + 0.05 * hs), 0, hcz), "skin")
    part("Mouth", "MouthC", (0.22 * hs, 0.03 * hs, 0.03 * hs), (0, fy, mz), "mouth")
    if p.nose:
        part("Nose", "Head", (0.1 * hs, 0.1 * hs, 0.12 * hs), (0, fy + 0.03 * hs, hcz - 0.05 * hs), "skin")
    top = hcz + hs / 2
    hair = p.hair_style
    if hair in ("CAP", "BOWL", "PONY"):
        part("Hair", "Head", (hs * 1.08, hs * 1.08, hs * 0.25), (0, -hs * 0.02, top + hs * 0.05), "hair")
    if hair == "BOWL":
        part("HairBack", "Head", (hs * 1.08, hs * 0.3, hs * 0.7), (0, -hs * 0.45, hcz + hs * 0.1), "hair")
        for sg in (1, -1):
            part("HairSide", "Head", (hs * 0.12, hs * 0.8, hs * 0.5), (sg * hs * 0.52, -hs * 0.1, hcz + hs * 0.2), "hair")
    if hair == "MOHAWK":
        part("Hair", "Head", (hs * 0.16, hs * 0.95, hs * 0.35), (0, -hs * 0.02, top + hs * 0.12), "hair")
    if hair == "PONY":
        part("Pony", "Head", (hs * 0.22, hs * 0.22, hs * 0.7), (0, -hs * 0.62, hcz - hs * 0.05), "hair")

    # ---- path
    path = bpy.data.objects.get(root.get("PathName", ""))
    if path is None and (fresh and p.make_path):
        path = make_path(coll, pre + "_Path", Vector((root["_sx"], root["_sy"], root["_sz"])), p.path_length)
    if path is not None:
        path["HumanRoot"] = root.name
        root["PathName"] = path.name
    root["_wheelbase"] = 1.0

    for o in list(ctx.selected_objects):
        o.select_set(False)
    root.select_set(True)
    ctx.view_layer.objects.active = root
    apply_pose(arm, bm, H, Performer(d, p.seed).step(read_ctrl(p), 1.0, 1 / 24)[0])
    return root


def find_root(ctx):
    o = ctx.active_object
    while o:
        if "CubeHuman" in o:
            return o
        if "HumanRoot" in o:
            return bpy.data.objects.get(o["HumanRoot"])
        o = o.parent
    return None


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)


def clear_bake(root, arm, sc):
    if root.animation_data:
        for f in range(sc.frame_start, sc.frame_end + 1):
            for pth in ("location", "rotation_euler"):
                try:
                    root.keyframe_delete(pth, frame=f)
                except Exception:
                    pass
    if arm is not None and arm.animation_data and arm.animation_data.action:
        act = arm.animation_data.action
        arm.animation_data.action = None
        if act.users == 0:
            try:
                bpy.data.actions.remove(act)
            except Exception:
                pass
    if arm is not None:
        reset_pose(arm)
    root.location = (root["_sx"], root["_sy"], root["_sz"])
    root.rotation_euler = (0, 0, root["_syaw"])


# ==========================================================================
# 11. OPERATORS
# ==========================================================================
class CUBEH_OT_build(bpy.types.Operator):
    bl_idname = "cubeh.build"
    bl_label = "Build New Human"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        build_human(ctx)
        return {"FINISHED"}


class CUBEH_OT_rebuild(bpy.types.Operator):
    bl_idname = "cubeh.rebuild"
    bl_label = "Rebuild Selected"
    bl_description = "Rebuild the selected human with the structure settings (keeps path, colours and keyed controls; bake again afterwards)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        if not root:
            self.report({"ERROR"}, "Select a human first")
            return {"CANCELLED"}
        build_human(ctx, root)
        return {"FINISHED"}


PALETTE_SKIN = [(0.88, 0.62, 0.48), (0.80, 0.55, 0.40), (0.60, 0.38, 0.26), (0.40, 0.24, 0.16), (0.25, 0.14, 0.10)]
PALETTE_HAIR = [(0.02, 0.02, 0.02), (0.15, 0.08, 0.03), (0.40, 0.22, 0.08), (0.75, 0.6, 0.25), (0.5, 0.5, 0.5), (0.5, 0.05, 0.05)]


class CUBEH_OT_randomize(bpy.types.Operator):
    bl_idname = "cubeh.randomize"
    bl_label = "Random Variation"
    bl_description = "Randomise body proportions, hair and colours (press Build / Rebuild to apply the shape)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        p = root.cubeh if root else ctx.scene.cubeh_new
        r = random.Random()
        p.height = r.uniform(1.5, 2.05)
        p.bulk = r.uniform(0.8, 1.35)
        p.limb = r.uniform(0.8, 1.3)
        p.head_size = r.uniform(0.17, 0.27)
        p.leg_ratio = r.uniform(0.42, 0.52)
        p.torso_ratio = r.uniform(0.24, 0.32)
        p.arm_ratio = r.uniform(0.28, 0.37)
        p.hair_style = r.choice([h[0] for h in HAIR_ITEMS])
        p.nose, p.ears = r.random() < 0.8, r.random() < 0.8
        p.seed = r.randint(0, 9999)
        p.col_skin = r.choice(PALETTE_SKIN)
        p.col_lower_arms = p.col_skin
        p.col_hair = r.choice(PALETTE_HAIR)
        shirt = tuple(r.uniform(0.05, 0.9) for _ in range(3))
        p.col_torso = shirt
        p.col_upper_arms = shirt if r.random() < 0.6 else p.col_skin
        pants = tuple(r.uniform(0.02, 0.5) for _ in range(3))
        p.col_upper_legs = p.col_lower_legs = pants
        p.col_feet = tuple(r.uniform(0.02, 0.3) for _ in range(3))
        return {"FINISHED"}


class CUBEH_OT_preview(bpy.types.Operator):
    bl_idname = "cubeh.preview"
    bl_label = "Refresh Pose"
    bl_description = "Show the current Posture / Gesture / Expression / Mood on the rig right now"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        if root:
            preview(root)
        return {"FINISHED"}


class CUBEH_OT_pose_reset(bpy.types.Operator):
    bl_idname = "cubeh.pose_reset"
    bl_label = "Reset Pose"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        arm = get_arm(root) if root else None
        if arm:
            reset_pose(arm)
        return {"FINISHED"}


class CUBEH_OT_pose_mirror(bpy.types.Operator):
    bl_idname = "cubeh.pose_mirror"
    bl_label = "Mirror Pose"
    bl_description = "Swap left and right of the current pose"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        arm = get_arm(root) if root else None
        if arm:
            bm = bone_mats(arm)
            data = mirror_data(capture_pose(arm, bm, root.cubeh.height))
            apply_pose(arm, bm, root.cubeh.height, pose_from_data({"pose": data}))
        return {"FINISHED"}


class CUBEH_OT_pose_key(bpy.types.Operator):
    bl_idname = "cubeh.pose_key"
    bl_label = "Key Current Pose"
    bl_description = "Keyframe every bone at the current frame (for hand-made poses; Bake would overwrite these)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        arm = get_arm(root) if root else None
        if arm:
            key_pose(arm, ctx.scene.frame_current)
        return {"FINISHED"}


class CUBEH_OT_pose_save(bpy.types.Operator):
    bl_idname = "cubeh.pose_save"
    bl_label = "Save Pose to Library"
    bl_description = "Store the rig's current pose in a custom slot. It then appears in the Posture and Gesture lists"
    bl_options = {"REGISTER", "UNDO"}
    slot: EnumProperty(name="Slot", items=[("C%d" % i, "Slot %d" % i, "") for i in range(1, 7)])
    pose_name: StringProperty(name="Name", default="My pose")

    def invoke(self, ctx, event):
        return ctx.window_manager.invoke_props_dialog(self)

    def execute(self, ctx):
        root = find_root(ctx)
        arm = get_arm(root) if root else None
        if not arm:
            return {"CANCELLED"}
        lib = lib_load()
        lib[self.slot] = {"name": self.pose_name,
                          "pose": capture_pose(arm, bone_mats(arm), root.cubeh.height)}
        lib_save(lib)
        self.report({"INFO"}, "Saved as Custom %s" % self.slot[1:])
        return {"FINISHED"}


class CUBEH_OT_key_prop(bpy.types.Operator):
    bl_idname = "cubeh.key_prop"
    bl_label = "Keyframe"
    bl_description = "Keyframe this control at the current frame"
    bl_options = {"REGISTER", "UNDO"}
    path: StringProperty()

    def execute(self, ctx):
        root = find_root(ctx)
        if root:
            root.keyframe_insert(self.path)
        return {"FINISHED"}


class CUBEH_OT_unkey_prop(bpy.types.Operator):
    bl_idname = "cubeh.unkey_prop"
    bl_label = "Delete Keyframe"
    bl_options = {"REGISTER", "UNDO"}
    path: StringProperty()

    def execute(self, ctx):
        root = find_root(ctx)
        if root:
            try:
                root.keyframe_delete(self.path)
            except Exception:
                pass
        return {"FINISHED"}


class CUBEH_OT_key_all(bpy.types.Operator):
    bl_idname = "cubeh.key_all"
    bl_label = "Key All Controls"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        if root:
            for n in CONTROL_PROPS:
                root.keyframe_insert("cubeh." + n)
        return {"FINISHED"}


class CUBEH_OT_bake(bpy.types.Operator):
    bl_idname = "cubeh.bake"
    bl_label = "Bake Animation"
    bl_description = ("Run the animation engine over the frame range using your keyed controls: "
                      "moves along the path, walks/runs with no foot sliding, and keys every bone")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        global _BUSY
        root = find_root(ctx)
        arm = get_arm(root) if root else None
        if not arm:
            self.report({"ERROR"}, "Select a human first")
            return {"CANCELLED"}
        sc = ctx.scene
        p = root.cubeh
        d = dims(p)
        bm = bone_mats(arm)
        dt = 1.0 / (sc.render.fps / sc.render.fps_base)
        cur = sc.frame_current
        clear_bake(root, arm, sc)
        ps = None
        pobj = bpy.data.objects.get(root.get("PathName", ""))
        if pobj is not None and pobj.type == "CURVE":
            ps = PathSampler.from_obj(ctx, pobj)
        start = Vector((root["_sx"], root["_sy"], root["_sz"]))
        syaw = root["_syaw"]
        perf = Performer(d, p.seed)
        dist, prev_d, n = 0.0, None, 0
        _BUSY = True
        try:
            for f in range(sc.frame_start, sc.frame_end + 1):
                sc.frame_set(f)
                c = read_ctrl(p)
                if f > sc.frame_start:
                    dist += c["speed"] * dt
                eff = c["speed"]
                if p.follow:
                    if ps:
                        dd = dist % ps.total if p.loop else clamp(dist, 0.0, ps.total)
                        pos, yaw = ps.at(dd)
                        if prev_d is not None:
                            ds = dd - prev_d
                            if p.loop and abs(ds) > ps.total / 2:
                                ds -= math.copysign(ps.total, ds)
                            eff = ds / dt
                        prev_d = dd
                    else:
                        pos = start + Vector((-math.sin(syaw), math.cos(syaw), 0)) * dist
                        yaw = syaw
                    root.location = pos
                    root.rotation_euler = (0, 0, yaw)
                c["speed"] = eff
                pose, info = perf.step(c, (f - sc.frame_start) * dt, dt)
                post_ik(root, arm, bm, d, pose, info, p, ctx)
                apply_pose(arm, bm, d["H"], pose)
                key_pose(arm, f)
                if p.follow:
                    root.keyframe_insert("location", frame=f)
                    root.keyframe_insert("rotation_euler", frame=f)
                n += 1
        finally:
            _BUSY = False
            sc.frame_set(cur)
        self.report({"INFO"}, "Baked %d frames%s" % (n, "" if ps else " (no path: straight line)"))
        return {"FINISHED"}


class CUBEH_OT_clear(bpy.types.Operator):
    bl_idname = "cubeh.clear_bake"
    bl_label = "Clear Bake"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        if root:
            clear_bake(root, get_arm(root), ctx.scene)
        return {"FINISHED"}


class CUBEH_OT_edit_path(bpy.types.Operator):
    bl_idname = "cubeh.edit_path"
    bl_label = "Edit Path"
    bl_description = "Select the path curve and enter Edit Mode (move points / handles, Ctrl+right-click adds points). Bake again afterwards"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        pth = bpy.data.objects.get(root.get("PathName", "")) if root else None
        if not pth:
            self.report({"ERROR"}, "No path yet: use New Path or Use Selected Curve")
            return {"CANCELLED"}
        if ctx.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for o in list(ctx.selected_objects):
            o.select_set(False)
        pth.select_set(True)
        ctx.view_layer.objects.active = pth
        bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}


class CUBEH_OT_new_path(bpy.types.Operator):
    bl_idname = "cubeh.new_path"
    bl_label = "New Path"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        if not root:
            return {"CANCELLED"}
        pth = make_path(root.users_collection[0], root.name.replace("_CTRL", "_Path"),
                        Vector((root["_sx"], root["_sy"], root["_sz"])), root.cubeh.path_length)
        pth["HumanRoot"] = root.name
        root["PathName"] = pth.name
        return {"FINISHED"}


class CUBEH_OT_set_path(bpy.types.Operator):
    bl_idname = "cubeh.set_path"
    bl_label = "Use Selected Curve"
    bl_description = "Select the human, then Ctrl+click your own curve so it is active, then press this"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        roots = [o for o in ctx.selected_objects if "CubeHuman" in o]
        cu = ctx.active_object
        if not roots or cu is None or cu.type != "CURVE":
            self.report({"ERROR"}, "Select the human, then make a curve the active object")
            return {"CANCELLED"}
        roots[0]["PathName"] = cu.name
        cu["HumanRoot"] = roots[0].name
        return {"FINISHED"}


class CUBEH_OT_face_partner(bpy.types.Operator):
    bl_idname = "cubeh.face_partner"
    bl_label = "Face Partner / Look Target"
    bl_description = "Set Direction so the body faces the Partner (or Look-at target) from where the human stands now"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, ctx):
        root = find_root(ctx)
        p = root.cubeh if root else None
        tgt = (p.partner or p.look_target) if p else None
        if not tgt:
            self.report({"ERROR"}, "Set a Partner or Look-at target first")
            return {"CANCELLED"}
        a = root.matrix_world.translation
        b = tgt.matrix_world.translation
        want = math.degrees(math.atan2(-(b.x - a.x), b.y - a.y))
        have = math.degrees(root.matrix_world.to_euler().z)
        p.direction = (want - have + 180) % 360 - 180
        return {"FINISHED"}


# ==========================================================================
# 12. UI
# ==========================================================================
CONTROL_PROPS = ["speed", "direction", "posture", "gesture", "gesture_amount", "head_action", "head_amount",
                 "expression", "mood", "energy", "talk", "gesturing", "look_weight"]


def draw_ctl(layout, root, p, name):
    row = layout.row(align=True)
    row.prop(p, name)
    if name in CONTROL_PROPS:
        row.operator("cubeh.key_prop", text="", icon="KEY_HLT").path = "cubeh." + name
        row.operator("cubeh.unkey_prop", text="", icon="KEY_DEHLT").path = "cubeh." + name


class CUBEH_PT_main(bpy.types.Panel):
    bl_label = "Cube Human"
    bl_idname = "CUBEH_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cube Human"

    def draw(self, ctx):
        l = self.layout
        root = find_root(ctx)
        p = root.cubeh if root else ctx.scene.cubeh_new

        b = l.box()
        b.label(text="1. Build / Structure" + ("" if root else "  (new human)"), icon="MOD_BUILD")
        col = b.column(align=True)
        for n in ("height", "bulk", "limb", "head_size", "leg_ratio", "torso_ratio", "arm_ratio"):
            col.prop(p, n)
        b.prop(p, "hair_style")
        row = b.row()
        row.prop(p, "nose")
        row.prop(p, "ears")
        row.prop(p, "brows")
        b.prop(p, "seed")
        if not root:
            b.prop(p, "make_path")
            if p.make_path:
                b.prop(p, "path_length")
        b.operator("cubeh.randomize", icon="FILE_REFRESH")
        row = b.row(align=True)
        row.operator("cubeh.build", icon="ADD")
        r2 = row.row(align=True)
        r2.enabled = root is not None
        r2.operator("cubeh.rebuild", icon="FILE_REFRESH")

        c = l.box()
        c.label(text="2. Colours (live, keyframable)", icon="COLOR")
        g = c.grid_flow(columns=2, align=True)
        for gname in GROUPS:
            g.prop(p, "col_" + gname, text=gname.replace("_", " ").title())

        if not root:
            l.label(text="Select a human to see its controls")
            return

        s = l.box()
        s.label(text="3. Motion & Body", icon="ARMATURE_DATA")
        for n in ("speed", "direction", "posture", "blend_frames"):
            draw_ctl(s, root, p, n)
        s = l.box()
        s.label(text="4. Gesture / Head / Face", icon="HAND")
        for n in ("gesture", "gesture_amount", "head_action", "head_amount", "expression", "mood", "energy"):
            draw_ctl(s, root, p, n)
        s = l.box()
        s.label(text="5. Talking & Social", icon="OUTLINER_OB_SPEAKER")
        for n in ("talk", "gesturing"):
            draw_ctl(s, root, p, n)
        s.prop(p, "look_target")
        draw_ctl(s, root, p, "look_weight")
        s.prop(p, "partner")
        s.operator("cubeh.face_partner", icon="ORIENTATION_VIEW")

        t = l.box()
        t.label(text="6. Pose Tools", icon="POSE_HLT")
        row = t.row(align=True)
        row.operator("cubeh.preview", icon="FILE_REFRESH")
        row.operator("cubeh.pose_reset", icon="LOOP_BACK")
        row = t.row(align=True)
        row.operator("cubeh.pose_mirror", icon="MOD_MIRROR")
        row.operator("cubeh.pose_key", icon="KEY_HLT")
        t.operator("cubeh.pose_save", icon="BOOKMARKS")

        pa = l.box()
        pa.label(text="7. Path (editable)", icon="CURVE_BEZCURVE")
        pa.label(text="Path: %s" % (root.get("PathName") or "none"))
        pa.operator("cubeh.edit_path", icon="EDITMODE_HLT")
        row = pa.row(align=True)
        row.operator("cubeh.new_path", icon="ADD")
        row.operator("cubeh.set_path", icon="CURVE_DATA")

        a = l.box()
        a.label(text="8. Animate", icon="ACTION")
        a.operator("cubeh.key_all", icon="KEY_HLT")
        row = a.row()
        row.prop(p, "follow")
        row.prop(p, "loop")
        a.operator("cubeh.bake", icon="PHYSICS")
        a.operator("cubeh.clear_bake", icon="X")


classes = (CubeHumanProps, CUBEH_OT_build, CUBEH_OT_rebuild, CUBEH_OT_randomize, CUBEH_OT_preview,
           CUBEH_OT_pose_reset, CUBEH_OT_pose_mirror, CUBEH_OT_pose_key, CUBEH_OT_pose_save,
           CUBEH_OT_key_prop, CUBEH_OT_unkey_prop, CUBEH_OT_key_all, CUBEH_OT_bake, CUBEH_OT_clear,
           CUBEH_OT_edit_path, CUBEH_OT_new_path, CUBEH_OT_set_path, CUBEH_OT_face_partner, CUBEH_PT_main)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Object.cubeh = PointerProperty(type=CubeHumanProps)
    bpy.types.Scene.cubeh_new = PointerProperty(type=CubeHumanProps)


def unregister():
    del bpy.types.Scene.cubeh_new
    del bpy.types.Object.cubeh
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
