"""Synthetic COCO-17 skeletons in pixels, for action-learning tests. Each movement is a function of time."""

import math

import numpy as np

# A standing person, in torso lengths from the mid-hip, y down: nose, eyes, ears, shoulders, elbows, wrists, hips,
# knees, ankles.
STANDING = np.array([
    (0, -1.45), (-.05, -1.5), (.05, -1.5), (-.1, -1.45), (.1, -1.45),
    (-.25, -1.0), (.25, -1.0), (-.3, -.55), (.3, -.55), (-.32, -.1), (.32, -.1),
    (-.15, 0), (.15, 0), (-.16, .55), (.16, .55), (-.17, 1.1), (.17, 1.1)], dtype=float)
LEFT_WRIST, RIGHT_WRIST, RIGHT_ELBOW = 9, 10, 8


def pose(points, x=320.0, y=300.0, torso=100.0, confidence=.9):
    """Pixels of body-relative points placed with the mid-hip at (x, y)."""
    joints = np.empty((17, 3))
    joints[:, 0] = x + points[:, 0] * torso
    joints[:, 1] = y + points[:, 1] * torso
    joints[:, 2] = confidence
    return joints


def wave(t, speed=1.0, **placement):
    """The right hand raised above the head, swinging side to side."""
    points = STANDING.copy()
    points[RIGHT_ELBOW] = (.45, -1.3)
    points[RIGHT_WRIST] = (.45 + .25 * math.sin(2 * math.pi * 1.2 * speed * t), -1.75)
    return pose(points, **placement)


def squat(t, speed=1.0, **placement):
    """Knees bending and straightening: the upper body goes down and up."""
    depth = .35 * (1 - math.cos(2 * math.pi * speed * t)) / 2
    points = STANDING.copy()
    points[:13, 1] += depth  # everything above the knees drops
    points[[13, 14], 0] += np.array([-.2, .2]) * depth / .35
    return pose(points, **placement)


def sit_down(t, at=2.0, seconds=.8, depth=.5, **placement):
    """Standing until `at`, then lowering onto a seat over `seconds` and staying there: one short posture change."""
    progress = min(1.0, max(0.0, (t - at) / seconds))
    lowered = depth * (1 - math.cos(math.pi * progress)) / 2
    points = STANDING.copy()
    points[:13, 1] += lowered  # everything above the knees drops
    points[[13, 14], 0] += np.array([-.2, .2]) * lowered / depth
    points[:11, 0] += .3 * lowered  # and the trunk leans forward
    return pose(points, **placement)


def reach(t, speed=1.0, **placement):
    """Both arms pushed forward and back at shoulder height, as when reaching to a shelf."""
    extend = (1 - math.cos(2 * math.pi * 1.2 * speed * t)) / 2
    points = STANDING.copy()
    points[[7, 8], 1] = -1.0
    points[[9, 10], 1] = -1.0
    points[[7, 8], 0] = np.array([-.45, .45]) * (.6 + .4 * extend)
    points[[9, 10], 0] = np.array([-.7, .7]) * (.5 + .5 * extend)
    return pose(points, **placement)


def still(t, **placement):
    rng = np.random.default_rng(int(t * 1000))
    return pose(STANDING + rng.normal(0, .005, STANDING.shape), **placement)


def box_of(joints, margin=None):
    xs, ys = joints[:, 0], joints[:, 1]
    margin = .1 * (ys.max() - ys.min()) if margin is None else margin
    return [float(xs.min() - margin), float(ys.min() - margin), float(xs.max() + margin), float(ys.max() + margin)]


def window(movement, seconds, hz=10.0, start=0.0, frame_size=(640, 480), drop=(), **options):
    """A motion.Window of movement sampled at hz; times in drop (start, end) have no pose."""
    from home_tower import motion
    times = start + np.arange(int(seconds * hz + 1e-9)) / hz
    joints = np.array([movement(t - start, **options) for t in times])
    boxes = np.array([box_of(row) for row in joints])
    for begin, end in drop:
        joints[(times >= begin) & (times < end)] = np.nan
    return motion.Window(times, boxes, joints, frame_size)
