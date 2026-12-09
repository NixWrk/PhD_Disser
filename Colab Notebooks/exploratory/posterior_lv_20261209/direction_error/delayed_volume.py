"""Forward impedance increment from volume and one delayed, volume-driven tissue component."""
import numpy as np


def forward_step(history_t, history_h, endpoint_t, endpoint_h, lag_ms, gain, volume_grid, signal_grid):
    """Evaluate the next arm contrast, in mOhm, for one or more candidate volumes.

    The known history ends at the starting CT frame. Times are in ms, volumes
    in mL relative to a common anchor, and the gain in mOhm/mL. The volume and
    signal grids give an increasing-volume FEM curve with its original sign.
    No value from a reference future frame enters this function.
    """
    times, volumes = np.asarray(history_t, dtype=float), np.asarray(history_h, dtype=float)
    if times.ndim != 1 or not times.size or times.shape != volumes.shape or not np.all(np.diff(times) > 0):
        raise ValueError("Expected paired, increasing history times and known volumes")
    if not np.isfinite(times).all() or not np.isfinite(volumes).all():
        raise ValueError("The history contains a nonfinite value")
    start_t, start_h = times[-1], volumes[-1]
    span = endpoint_t - start_t
    if not np.isfinite([span,lag_ms,gain]).all() or span <= 0 or lag_ms < 0 or start_t-lag_ms < times[0]:
        raise ValueError("Noncausal transition or insufficient volume history")
    grid = np.asarray(volume_grid, dtype=float)
    signal = np.asarray(signal_grid, dtype=float)
    if (grid.ndim != 1 or len(grid)<2 or grid.shape!=signal.shape or not np.isfinite(signal).all()
            or not np.isfinite(grid).all() or not np.all(np.diff(grid)>0)):
        raise ValueError("Expected one finite electrical ordinate per increasing volume node")
    endpoint_h = np.asarray(endpoint_h, dtype=float)
    start_delayed = np.interp(start_t-lag_ms, times, volumes)
    if endpoint_t-lag_ms <= start_t:
        end_delayed = np.interp(endpoint_t-lag_ms, times, volumes)
    else:
        end_delayed = start_h + (1-lag_ms/span)*(endpoint_h-start_h)
    start_z = np.interp(start_h, grid, signal, left=np.nan, right=np.nan)
    end_z = np.interp(endpoint_h, grid, signal, left=np.nan, right=np.nan)
    return end_z-start_z + gain*(end_delayed-start_delayed)
