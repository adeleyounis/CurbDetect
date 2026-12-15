"""
Stage 0 - settings: the fitting options shared by the compute/check tools, and their validation.

    add_fitting_arguments(parser)      the shared command-line options
    config = fitting_kwargs(args)      -> the fixed vertical-step fitting configuration (a dict)
    candidate_budget(...), acceptance_policy(config)
"""
import numpy as np

from slice_computation import boundary_fit
from slice_computation import rgb_refinement

BALANCED_ACCEPTANCE_POLICY = "geometry_and_rgb_balanced_v3"
DEFAULT_ACROSS_HALF_WIDTH_M = 3.0
_PIPELINE_ONLY_OPTIONS = {"band_halfwidth", "min_depth_m", "max_depth_m", "refine_curb", "validation_mode"}


def _require_balanced(mode):
    """Retain old keyword calls without accepting a second validation policy."""
    if mode != "balanced":
        raise ValueError("Only balanced validation is supported; omit validation_mode "
                         "or use validation_mode='balanced'")


def add_fitting_arguments(parser):
    """Share the vertical-height workflow between the compute/check tools."""
    parser.add_argument("--min-depth", type=float, default=None,
                        help="minimum curb-candidate camera depth in metres (inclusive; default: no limit)")
    parser.add_argument("--max-depth", type=float, default=None,
                        help="maximum curb-candidate camera depth in metres (inclusive; default: no limit)")
    parser.add_argument("--band-halfwidth", type=float, default=2.0,
                        help="camera-depth band half-width in metres (default: 2)")
    parser.add_argument("--window-width", type=float, default=6.0,
                        help="XY context window full width in metres (default: 6)")
    parser.add_argument("--slice-half-width", type=float, default=0.5,
                        help="along-curb slice half-width in metres (default: 0.5; total 1 m)")
    parser.add_argument("--refine-curb", action="store_true",
                        help="refit interior road/sidewalk surfaces, validate the RGB boundary, and reject "
                             "unsupported candidates using balanced validation; may make a small height "
                             "correction (default: off)")
    rgb = parser.add_argument_group(
        "RGB check thresholds (only with --refine-curb; the defaults are the values used so far)",
        "Relaxing them accepts more slices. With non-default values every attempt also records what the default rules "
        "would have decided, so rescued slices can be found and audited afterwards.")
    d = rgb_refinement.DEFAULT_RGB_RULES
    rgb.add_argument("--rgb-rival-frac", type=float, default=None,
                     help=f"ambiguous_parallel_edges: reject when another edge is at least this fraction of the top edge's "
                          f"strength (default {d['rival_frac']}; 1.0 = reject only rivals as strong as the top edge)")
    rgb.add_argument("--rgb-rival-floor", type=float, default=None,
                     help=f"ambiguous_parallel_edges: ... and at least this strong in absolute terms (default {d['rival_floor']})")
    rgb.add_argument("--rgb-rival-min-offset", type=float, default=None,
                     help=f"ambiguous_parallel_edges: edges closer than this many px to the top edge are not rivals (default {d['rival_min_offset']})")
    rgb.add_argument("--rgb-rival-corridor", type=float, default=None,
                     help=f"ambiguous_parallel_edges: px around the predicted curb base ignored as rivals (default {d['rival_corridor_px']}; "
                          f"larger = ignore more of the curb's own base edge)")
    rgb.add_argument("--rgb-contrast", type=float, default=None,
                     help=f"no_local_edge_contrast: required peak minus flank gradient (default {d['contrast']})")
    rgb.add_argument("--rgb-ratio", type=float, default=None,
                     help=f"no_local_edge_contrast: required peak / flank ratio (default {d['ratio']})")
    rgb.add_argument("--rgb-ratio-add", type=float, default=None,
                     help=f"no_local_edge_contrast: constant added in 'peak >= ratio * flank + this' (default {d['ratio_add']})")
    # Existing compute/check entry points read this field; it is fixed metadata,
    # not a command-line selector. This preserves their local settings/defaults.
    parser.set_defaults(validation_mode="balanced")
    note = ("Fits use a vertical step. Across-curb support is fixed internally at +/-3 m; "
            "the visible curb ribbon is not the full support area. Use --slice-half-width "
            "to change the amount of curb pooled along its length. --refine-curb always "
            "uses balanced validation. Omit it for a geometry-only baseline.")
    parser.epilog = (parser.epilog + "\n\n" if parser.epilog else "") + note


def _validate_fitting_kwargs(config):
    _require_balanced(config.get("validation_mode", "balanced"))
    band = config["band_halfwidth"]
    if not np.isfinite(band) or band <= 0:
        raise ValueError("band_halfwidth must be finite and greater than zero")
    minimum, maximum = config.get("min_depth_m"), config.get("max_depth_m")
    if minimum is not None and (not np.isfinite(minimum) or minimum < 0):
        raise ValueError("min_depth_m must be finite and nonnegative")
    if maximum is not None and (not np.isfinite(maximum) or maximum <= 0):
        raise ValueError("max_depth_m must be finite and greater than zero")
    if minimum is not None and maximum is not None and minimum >= maximum:
        raise ValueError("min_depth_m must be smaller than max_depth_m")
    if config.get("refine_curb") and not config["include_vertical_step"]:
        raise ValueError("refine_curb=True requires include_vertical_step=True for a vertical facade")
    boundary_fit.validate_fit_parameters(
        **{k: v for k, v in config.items() if k not in _PIPELINE_ONLY_OPTIONS})


def fitting_kwargs(args):
    """Translate shared CLI controls into the fixed vertical fitting configuration."""
    _require_balanced(getattr(args, "validation_mode", "balanced"))
    config = dict(band_halfwidth=args.band_halfwidth, window_width=args.window_width,
                  slice_half_width_m=args.slice_half_width,
                  across_half_width_m=DEFAULT_ACROSS_HALF_WIDTH_M,
                  max_ramp_width_m=0.0, include_vertical_step=True,
                  min_depth_m=args.min_depth, max_depth_m=args.max_depth,
                  refine_curb=args.refine_curb, validation_mode="balanced")
    _validate_fitting_kwargs(config)
    rgb_refinement.configure_rules(
        rival_frac=getattr(args, "rgb_rival_frac", None), rival_floor=getattr(args, "rgb_rival_floor", None),
        rival_min_offset=getattr(args, "rgb_rival_min_offset", None),
        rival_corridor_px=getattr(args, "rgb_rival_corridor", None), contrast=getattr(args, "rgb_contrast", None),
        ratio=getattr(args, "rgb_ratio", None), ratio_add=getattr(args, "rgb_ratio_add", None))
    return config


def acceptance_policy(config):
    _require_balanced(config.get("validation_mode", "balanced"))
    if not config.get("refine_curb"):
        return "geometry_only"
    return BALANCED_ACCEPTANCE_POLICY


def candidate_budget(candidate_num, refine_curb=False, validation_mode="balanced"):
    """Use 12 proposals for refinement, or 5 for the geometry-only baseline."""
    _require_balanced(validation_mode)
    if candidate_num is None:
        return 12 if refine_curb else 5
    if isinstance(candidate_num, bool) or not isinstance(candidate_num, (int, np.integer)) or candidate_num <= 0:
        raise ValueError("candidate_num must be a positive integer")
    return int(candidate_num)