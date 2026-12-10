"""Conventions.

A turn k in {0, 1, 2, 3} is k clockwise quarter turns of an image. A photo's stored orientation s is the turn that maps the upright
photo to the stored one, so turning the stored photo by (4 - s) % 4 makes it upright. Cameras are world-to-camera rotations R with
OpenCV axes (x right, y down, z forward). Turning an image clockwise once moves pixel (u, v) to (H-1-v, u), which changes the camera
frame by RZ (x' = -y, y' = x, z' = z).
"""
import numpy as np
from PIL import Image

RZ = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
EX = np.array([1.0, 0.0, 0.0])
EY = np.array([0.0, 1.0, 0.0])


def rotate_cw(im, k):
    """PIL image turned clockwise by k quarter turns."""
    return {0: im, 1: im.transpose(Image.ROTATE_270), 2: im.transpose(Image.ROTATE_180), 3: im.transpose(Image.ROTATE_90)}[int(k) % 4]


def rot_cw(arr, k):
    """H x W (x C) array turned clockwise by k quarter turns (the same pixels as rotate_cw)."""
    return np.rot90(arr, k=-(int(k) % 4), axes=(0, 1))


def map_back(R_pred, net):
    """Predicted cameras of turned photos -> cameras of the photos as in the dataset: R_i = (RZ^net_i)^T R'_i."""
    return np.stack([np.linalg.matrix_power(RZ, int(k)).T @ R for R, k in zip(np.asarray(R_pred), net)])


# ------------------------------------------------------------------------------------------- orientation from the true cameras
def corrected_up(R, s):
    """World direction that is image-up once a photo with stored orientation s is turned upright."""
    return {0: -R.T @ EY, 1: R.T @ EX, 2: R.T @ EY, 3: -R.T @ EX}[int(s) % 4]


def roll_labels(Rs, u):
    """Clockwise angle (degrees) of the world direction u in each image, measured from image-up; its nearest quarter turn s; and
    the length of u projected on the image plane (small when the camera looks almost straight up or down)."""
    uc = np.einsum("nij,j->ni", np.asarray(Rs, float), np.asarray(u, float))
    theta = np.degrees(np.arctan2(uc[:, 0], -uc[:, 1]))          # 0 up, 90 right, 180 down, -90 left
    s = np.mod(np.round(theta / 90.0).astype(int), 4)
    return theta, s, np.linalg.norm(uc[:, :2], axis=1)


def fit_up(Rs, iters=20):
    """Scene up from the cameras alone. Start: among the 4N quarter-turned image-up vectors of all cameras, the one with the largest
    summed best alignment over the cameras; then label every camera with its nearest quarter turn and refit up from the corrected
    image-up vectors (weighted by their projection on the image plane), until the labels stop changing."""
    Rs = np.asarray(Rs, float)
    cand = np.array([corrected_up(R, k) for R in Rs for k in range(4)])          # (4N, 3)
    per_cam = cand.reshape(len(Rs), 4, 3)
    support = np.einsum("cd,nkd->cnk", cand, per_cam).max(2).sum(1)
    u = cand[int(np.argmax(support))]
    s = None
    for _ in range(iters):
        _, s_new, mag = roll_labels(Rs, u)
        if s is not None and np.array_equal(s, s_new):
            break
        s = s_new
        u = np.sum([m * corrected_up(R, k) for R, k, m in zip(Rs, s, mag)], axis=0)
        u /= max(np.linalg.norm(u), 1e-12)
    return u
