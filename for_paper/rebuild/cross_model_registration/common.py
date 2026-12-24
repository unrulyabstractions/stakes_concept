"""Shared loaders and Procrustes helpers for the correspondence-free shape analysis."""

import os as _rb_os
import pathlib as _rb_pl  # repo root from this file; paper and scratch folders from the environment

RB_REPO = _rb_pl.Path(__file__).resolve().parents[3]
RB_PAPER = _rb_pl.Path(_rb_os.environ.get('STAKES_PAPER', str(RB_REPO.parent / 'papers' / 'stakes')))
RB_SCRATCH = _rb_pl.Path(_rb_os.environ.get('STAKES_SCRATCH', str(RB_REPO / 'out' / 'rebuild_scratch')))
import glob
import os

import numpy as np

from stakes_score.fitting.bcpc import Bcpc

ROOT = str(RB_REPO)
OUT = os.path.join(ROOT, 'out/cross_model_registration/shape_correspondence_free')
LEVELS = ['very_low', 'low', 'medium_low', 'medium_high', 'high', 'very_high', 'catastrophic']
KEYS = ['register', 'source_row', 'template_id', 'task']


def model_dirs():
    paths = sorted(glob.glob(os.path.join(ROOT, 'out/paper_tables/**/bcpc/model.npz'), recursive=True))
    dirs = [os.path.dirname(os.path.dirname(p)) for p in paths]
    assert len({os.path.basename(d) for d in dirs}) == len(dirs), f'two fits of one model: {dirs}'
    return {os.path.basename(d): d for d in dirs}


SHORT = {
    'Inkling-2-Mini': 'Inkling',
    'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 'Nemotron',
    'Olmo-3.1-32B-Instruct': 'Olmo',
    'Qwen4-35B-A3B': 'Qwen4',
    'Mistral-Small-3.2-24B-Instruct-2506': 'Mistral',
    'Muse-Glimmer-30B': 'Muse',
    'Qwen3.8-27B': 'Qwen3.8',
    'gemma-4-31B-it': 'Gemma',
    'Llama-3.3-70B-Instruct': 'Llama',
}


def load_bcpc(d):
    return Bcpc.from_arrays(dict(np.load(os.path.join(d, 'bcpc/model.npz'))))


def preshape(X):
    X = np.asarray(X, float)
    X = X - np.full(len(X), 1 / len(X)) @ X
    return X / np.linalg.norm(X)


def procrustes(A, B, reflection=True):
    """A, B preshapes (n, m). Returns (full Procrustes distance, Riemannian distance rho,
    rotation R, scale b) with b * B @ R closest to A."""
    U, s, Vt = np.linalg.svd(B.T @ A)
    if not reflection and np.linalg.det(U @ Vt) < 0:
        s = s.copy()
        s[-1] = -s[-1]
        U = U.copy()
        U[:, -1] = -U[:, -1]
    R = U @ Vt
    c = float(np.clip(s.sum(), -1.0, 1.0))
    return np.sqrt(max(0.0, 1 - c * c)), float(np.arccos(c)), R, c


def pad(X, m):
    return np.hstack([X, np.zeros((len(X), m - X.shape[1]))]) if X.shape[1] < m else X


def random_orthogonal(m, rng):
    Q, R = np.linalg.qr(rng.standard_normal((m, m)))
    return Q * np.where(np.diag(R) < 0, -1.0, 1.0)
