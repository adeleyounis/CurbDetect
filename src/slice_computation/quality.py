"""
Quality flags for a measured slice: catch fits that are plainly wrong.

    flags(slice)  ->  list of strings, empty if the slice looks fine

Works on a record from measure.py and on a slice loaded with slices_io.load (both have step_cm,
ramp_width_cm, fit["c"], s and lab), so flags are computed when needed and never stored: change a
threshold below and every saved .npz is re-judged, no recomputation.

The flags:
    negative_step   step_cm < 0: the sidewalk fit ends up below the road
    tall_step       step_cm > MAX_STEP_CM: taller than any normal curb
    max_ramp        ramp at the widest width the fit can choose (100 cm): the fit bridged
                    something, usually because something taller than the curb is in the window
    off_boundary    the ramp centre is more than MAX_OFFSET_M across the curb from where the road and
                    sidewalk labels meet: the fit is describing something else (a wall, a step)
"""
import numpy as np

from .points import ROAD_ID

MAX_STEP_CM = 30.0
MAX_RAMP_CM = 99.0      # the fit's widest ramp is 100 cm
MAX_OFFSET_M = 0.4


def label_boundary(s, lab):
    """Across-curb position (m) that best splits road labels (lower s) from sidewalk labels (higher s):
    the cut with the fewest road points above it plus sidewalk points below it."""
    order = np.argsort(s)
    s, is_road = np.asarray(s)[order], (np.asarray(lab)[order] == ROAD_ID)
    # wrong[i] = cut just before point i: road points at i and after + sidewalk points before i
    road_after = is_road[::-1].cumsum()[::-1]
    side_before = np.r_[0, (~is_road).cumsum()[:-1]]
    i = int(np.argmin(road_after + side_before))
    return float(s[i] if i == 0 else 0.5 * (s[i - 1] + s[i]))


def flags(sl):
    out = []
    if sl["step_cm"] < 0:
        out.append("negative_step")
    if sl["step_cm"] > MAX_STEP_CM:
        out.append("tall_step")
    if sl["ramp_width_cm"] >= MAX_RAMP_CM:
        out.append("max_ramp")
    if abs(float(sl["fit"]["c"]) - label_boundary(sl["s"], sl["lab"])) > MAX_OFFSET_M:
        out.append("off_boundary")
    return out