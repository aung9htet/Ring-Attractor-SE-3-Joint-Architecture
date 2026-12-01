"""Checks the equations of the Supplement's section "Why the circuit works, step by step" with numbers: the
project's own kinematics and cascade (exact arithmetic, no neurons) at random poses. Prints one block per check.

    docker/run.bash nest -- 'python3 -B experiments/supplementary/derivations/verify.py'      # about 3 min
"""
import numpy as np
from benchmark.geometry import kinematics as K
from benchmark.geometry.chains import CHAINS, get_chain, workspace
from benchmark.geometry.rotations import from_lift_pitch_yaw, lift_pitch_yaw, rotation_angle, turn_between
from benchmark.limits import limit_room, step_joints, TURN_BOUND, bounded
from benchmark.task import default_task
from rak_training.model.config import IkDesign
from rak_training.model.rules.cascade_rule import levers, normalisers, pose_cascade, share_caps

def rot(n, a):
    S = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(a) * S + (1 - np.cos(a)) * S @ S

rng = np.random.default_rng(20261130)
def unit(): v = rng.normal(size=3); return v / np.linalg.norm(v)

w = 0.
for _ in range(5000):
    R, n, D = rot(unit(), rng.uniform(0, np.pi)), unit(), rng.uniform(0, np.pi)
    w = max(w, np.abs(turn_between(R, rot(n, D) @ R) - np.sin(D) * n).max())
print("1 comparator e = sin(D) n, for D in 0-180 deg: largest difference %.1e" % w)

w = 0.
for _ in range(5000):
    c, x = rng.uniform(-1, 1, (2, 2)); g, b = 8., 32.
    w = max(w, abs((b - g / 2 * np.sum((c - x) ** 2)) - ((b - g / 2 * c @ c) + g * c @ x - g / 2 * x @ x)))
print("2 sheet anchor expansion: largest difference %.1e; positive within %.2f cells" % (w, np.sqrt(2 * 32. / 8.)))

w = []
for _ in range(5000):
    a, b, c = rng.uniform(-np.pi, np.pi), rng.uniform(-1.4, 1.4), rng.uniform(-np.pi, np.pi)
    d = rng.normal(size=3); d *= np.radians(1.) / np.linalg.norm(d)
    th = rotation_angle(from_lift_pitch_yaw(a, b, c), from_lift_pitch_yaw(a + d[0], b + d[1], c + d[2]))
    w.append(abs(th - np.sqrt(max(d @ d - 2 * np.sin(b) * d[0] * d[2], 0.))))
print("3 angle formula, 1 deg changes: largest difference %.4f deg" % np.degrees(max(w)))

names = [n for n in ("tiago4", "tiago7", "generic7", "fr3", "ur5e", "kangaroo_left4") if n in CHAINS]
print("arms available:", names, "| others known:", [n for n in CHAINS if not n.startswith(("generic", "tiago"))])

def setup(name):
    ch = get_chain(name); de = IkDesign(task="pose" if name.startswith("kangaroo") else default_task(ch.n))
    return ch, de, levers(ch), share_caps(ch, de)

def errors(ch, q, G, pg):
    return turn_between(ch.rotation(q), G), (pg - K.position(ch, q)) / workspace(ch).radius

def V(ch, de, q, G, pg):
    e, d = errors(ch, q, G, pg)
    c = (np.trace(ch.rotation(q).T @ G) - 1) / 2
    return (de.turn_weight * (1 - c)) + 0.5 * de.move_weight * d @ d

print("\n4-8: per arm, 4000 random poses (goals made as the paper's: each joint moved by up to 0.8 rad)")
for name in names:
    ch, de, lv, caps = setup(name); lim = ch.limits(); circ = ch.circular_mask()
    al, be = de.turn_weight, de.move_weight
    fd = 0.; slack = np.inf; ysmin = np.inf; pos = tot = 0; om = np.zeros(ch.n); over = 0; small = 0
    disc = 0.; stay = dict((k, [0, 0]) for k in (1., 1.5, 2.)); Nk = normalisers(de, lv, None)
    sq = []
    for i in range(4000):
        q = ch.random_pose(rng); qg = step_joints(ch, q, rng.uniform(-.8, .8, ch.n), 1.)
        G, pg = ch.rotation(qg), K.position(ch, qg)
        e, d = errors(ch, q, G, pg); a, m = K.joint_axes(ch, q), K.moves(ch, q)
        H = np.concatenate([np.sqrt(al) * a, np.sqrt(be) * m], axis=1)          # rows h_k
        E = np.concatenate([np.sqrt(al) * e, np.sqrt(be) * d])
        y = H @ E; hh = np.sum(H ** 2, axis=1); o = hh / Nk; om = np.maximum(om, o); over += bool((o >= 2).any())
        if i < 400:                                                             # dV/dt = -y.qdot, against a central difference
            v = rng.normal(size=ch.n); h = 1e-6
            num = (V(ch, de, q + h * v, G, pg) - V(ch, de, q - h * v, G, pg)) / (2 * h)
            fd = max(fd, abs(num + y @ v) / max(1., abs(num)))
        s, _ = pose_cascade(a, m, e, d, de, lv, caps, limit_room(ch, q, de))    # the code's own caps and joint-limit fade
        ys = y @ s; bound = .5 * np.sum((H.T @ s) ** 2) + np.sum((Nk - .5 * hh) * s ** 2)
        slack = min(slack, ys - bound)
        if np.abs(s).max() > 1e-9:
            tot += 1; pos += ys > 0
        A = np.eye(6)
        for k in range(ch.n):
            A = (np.eye(6) - np.outer(H[k], H[k]) / Nk[k]) @ A
        if (o < 2).all():
            disc = max(disc, np.linalg.norm(A, 2))
        bounded_ok = np.abs(e).max() <= TURN_BOUND and np.abs(d).max() <= 1 / de.position_scale and rotation_angle(ch.rotation(q), G) < np.pi / 2
        if (bounded_ok or not al) and np.abs(s).max() > 1e-9 and (o < 2).all():
            small += 1
            for kap in stay:
                stay[kap][1] += 1
                stay[kap][0] += V(ch, de, step_joints(ch, q, kap * s, .05), G, pg) < V(ch, de, q, G, pg)
    print("%-15s n=%d %-8s max omega %.2f (>=2 in %d of 4000 poses)" % (name, ch.n, de.task, om.max(), over))
    print("    dV/dt = -y.qdot (rel. error) %.1e | bound: smallest slack %.1e | y.s > 0 in %d of %d | largest |G| where omega<2: %.6f" % (fd, slack, pos, tot, disc))
    print("    V falls in one 50 ms tick (%d poses with every omega < 2; pose task: only inside the comparator range): %s" % (small, ", ".join("kappa %g: %d/%d" % (k, *v) for k, v in stay.items())))

print("\n9 delay: for |1-lambda|<=1, the smallest limit on kappa*tau over the disc (theory: 1/2 is always enough)")
best = np.inf
for phi in np.linspace(0, np.pi / 2 - 1e-4, 20001):
    best = min(best, (np.pi / 2 - phi) / (2 * np.cos(phi)))
print("   smallest (pi/2 - phi)/(2 cos phi) = %.5f" % best)

print("\n10 stuck joint (tiago7): cascade run to rest with one joint unable to move, error of the other joints' gradient")
ch, de, lv, caps = setup("tiago7")
Nk = normalisers(de, lv, None)
for j in (0, 1, 5, 6):
    res = {"uninformed": [], "informed": []}; dif = []
    for t in range(25):
        q0 = ch.random_pose(rng); qg = step_joints(ch, q0, rng.uniform(-.8, .8, 7), 1.)
        G, pg = ch.rotation(qg), K.position(ch, qg); Vs = {}
        for mode in res:
            q = q0.copy()
            for _ in range(1500):
                e, d = errors(ch, q, G, pg); a, m = K.joint_axes(ch, q), K.moves(ch, q)
                room = limit_room(ch, q, de)
                if mode == "informed": room[j] = 0.
                s, _ = pose_cascade(a, m, bounded(e, TURN_BOUND), bounded(d, 1 / de.position_scale), de, lv, caps, room)
                v = s.copy(); v[j] = 0.
                q = step_joints(ch, q, v, .05)
            Vs[mode] = V(ch, de, q, G, pg)
            res[mode].append(Vs[mode])
        dif.append(Vs["uninformed"] - Vs["informed"])
    print("   joint %d: final V, median: uninformed %.4f, informed %.4f; largest difference %.1e" % (j + 1, np.median(res["uninformed"]), np.median(res["informed"]), np.abs(dif).max()))

print("\n11 largest eigenvalue of the error update (2000 poses): with the cascade at most 2 in size where every omega < 2; every joint at once = sum of omega_k P_k")
for name in names:
    ch, de, lv, caps = setup(name); Nk = normalisers(de, lv, None); al, be = de.turn_weight, de.move_weight
    with_, without = [], []
    for _ in range(2000):
        q = ch.random_pose(rng); H = np.concatenate([np.sqrt(al) * K.joint_axes(ch, q), np.sqrt(be) * K.moves(ch, q)], axis=1)
        if (np.sum(H ** 2, axis=1) / Nk >= 2).any():
            continue
        G = np.eye(6)
        for k in range(ch.n):
            G = (np.eye(6) - np.outer(H[k], H[k]) / Nk[k]) @ G
        with_.append(np.abs(np.linalg.eigvals(np.eye(6) - G)).max())
        without.append(np.linalg.eigvalsh(sum(np.outer(h, h) / n for h, n in zip(H, Nk))).max())
    print("   %-9s %4d poses: cascade max %.2f (median %.2f) | all at once max %.2f (median %.2f), stable up to kappa*tau = pi/2/max = %.2f" % (
        name, len(with_), max(with_), np.median(with_), max(without), np.median(without), np.pi / 2 / max(without)))

print("\n12 h_6 . h_7 on tiago7 (zero: joint 7 cannot be affected by joint 6's share)")
ch, de, lv, caps = setup("tiago7"); w = 0.
for _ in range(1000):
    q = ch.random_pose(rng); a, m = K.joint_axes(ch, q), K.moves(ch, q)
    w = max(w, abs(a[5] @ a[6] + de.move_weight * m[5] @ m[6]), np.abs(m[6]).max())
print("   largest |h_6 . h_7| and |m_7|: %.1e" % w)
