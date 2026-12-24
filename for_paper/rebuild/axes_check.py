"""Refuse a figure that hides data: every plotted value and interval end must lie inside the axes."""

import numpy as np


def check_range(values, low, high, name='axis'):
    """Raise ValueError if a finite value lies outside [low, high]."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    slack = 1e-9 * (high - low)
    outside = v[(v < low - slack) | (v > high + slack)]
    if len(outside):
        raise ValueError(
            f'{name}: {len(outside)} of {len(v)} values lie outside [{low:g}, {high:g}] '
            f'(from {outside.min():.4g} to {outside.max():.4g})'
        )


def _data(artist, ax):
    """The points of a line, scatter or band in data coordinates, or None if it is not drawn in them."""
    if hasattr(artist, 'get_xydata'):
        return artist.get_xydata() if artist.get_transform() == ax.transData else None
    if artist.get_offset_transform() == ax.transData and len(artist.get_offsets()):
        return np.ma.filled(np.ma.asarray(artist.get_offsets(), dtype=float), np.nan)
    if artist.get_transform() == ax.transData:
        return np.concatenate([p.vertices for p in artist.get_paths()] or [np.empty((0, 2))])
    return None


def check_inside(*axes):
    """Raise ValueError if a line, marker, bar end or band of `axes` lies outside the axis limits.

    Call it after the limits are set. Reference lines and spans (axvline, axhspan) use axes coordinates and are
    skipped.
    """
    for ax in axes:
        for artist in [*ax.lines, *ax.collections]:
            points = _data(artist, ax)
            if points is None or not len(points):
                continue
            name = ax.get_title(loc='left') or ax.get_title() or 'panel'
            for k, (axis, limits) in enumerate((('x', ax.get_xlim()), ('y', ax.get_ylim()))):
                check_range(points[:, k], min(limits), max(limits), f'{name}, {axis} axis')
