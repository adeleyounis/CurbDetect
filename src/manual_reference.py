"""Blinded manual references for saved curb slices, plus offline evaluation.

The browser payload is an explicit allowlist of raw points and source labels.
Predictions remain private until evaluation. Saved NPZs contain only successful
pipeline slices, so this population cannot measure missed-curb recall. Manual
readings from the same LiDAR are reference measurements, not independent survey
ground truth. No training split or automatic exclusion of source files is made.
"""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading

import numpy as np

try:
    import fcntl
except ImportError:  # Atomic replacement and in-process locking still work on Windows.
    fcntl = None


SCHEMA_VERSION = 1
MEASUREMENT_PROTOCOL = "same_station_two_click_v1"
POPULATION_SCOPE = "saved_pipeline_successful_slices_only"
DECISIONS = {"keep", "reject", "uncertain"}
CONFIDENCES = {"high", "medium", "low", "unset"}
STATION_TOLERANCE_M = 1e-6
SPATIAL_REVIEW_CELL_M = 10.0
SCOPE_NOTES = [
    "Only successful slices present in the supplied NPZ files can be reviewed. "
    "Rejected candidate JSON records lack raw slice point clouds; detector recall is not measurable here.",
    "Manual readings use the same source LiDAR and are not independent surveyed ground truth.",
    "Sequence and spatial-cell IDs are review aids, not an automatic leakage-safe split. "
    "Neighbouring frames/cells and accumulated chunks can overlap. Keep a sequence together, "
    "then review geographic overlap between different drives before defining train/test groups.",
    "No examples are pruned by prediction error. Define any pruning or tuning rules on development data; "
    "do not select examples or thresholds by inspecting held-out test errors.",
]
_STORE_LOCKS = {}
_STORE_LOCKS_GUARD = threading.Lock()


class AnnotationConflictError(ValueError):
    """A saved revision changed after the annotator loaded it."""


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite_float(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _optional_float(value):
    try:
        return _finite_float(value, "value")
    except ValueError:
        return None


def _raw_fingerprint(raw, road_id, sidewalk_id):
    # Point order is incidental, but multiplicity, labels and local coordinates matter.
    table = np.column_stack((raw["xyz"], raw["s_m"], raw["z_world_m"], raw["lab"]))
    order = np.lexsort(tuple(table[:, index] for index in reversed(range(table.shape[1]))))
    digest = hashlib.sha256()
    digest.update(b"curb-manual-raw-v1\0")
    for array in (table[order], raw["mean_xy"], raw["normal_xy"]):
        canonical = np.ascontiguousarray(array, dtype="<f8")
        digest.update(_json_bytes(list(canonical.shape)))
        digest.update(canonical.tobytes())
    digest.update(_json_bytes([int(road_id), int(sidewalk_id)]))
    return digest.hexdigest()


def _model_signature(sample):
    model = sample["model"]
    # None marks missing/nonfinite predictions; raw annotation can still proceed.
    return _json_bytes({key: value for key, value in model.items()})


def load_samples(paths):
    """Load private samples from files or directories of ``*_slices.npz``.

    Sample IDs depend on frame/band identity and raw geometry, never a file path
    or fitted height. Identical copies are deduplicated; conflicting predictions
    for the same raw sample raise instead of silently choosing one model run.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files.extend(sorted(path.glob("*_slices.npz")))
        elif path.is_file() and path.suffix.lower() == ".npz":
            files.append(path)
        else:
            raise ValueError(f"Reference input is not an NPZ file or directory: {path}")
    files = sorted({path.resolve() for path in files}, key=str)
    if not files:
        raise ValueError("No saved *_slices.npz files found; rejected candidate JSON is not a raw-point archive")
    by_id = {}
    for path in files:
        file_hash = _sha256_file(path)
        try:
            with np.load(path, allow_pickle=False) as data:
                seq, frame, cam = str(data["seq"]), int(data["frame"]), int(data["cam_id"])
                road_id, sidewalk_id = int(data["road_id"]), int(data["sidewalk_id"])
                count = int(data["n_slices"])
                image_path = Path(str(data["image_path"]))
                if not image_path.is_absolute():
                    beside_archive = path.parent / image_path
                    if beside_archive.is_file():
                        image_path = beside_archive
                for index in range(count):
                    prefix = f"slice_{index}_"
                    raw = dict(
                        s_m=np.asarray(data[prefix + "s"], dtype=float),
                        z_world_m=np.asarray(data[prefix + "z"], dtype=float),
                        lab=np.asarray(data[prefix + "lab"], dtype=np.int64),
                        xyz=np.asarray(data[prefix + "xyz"], dtype=float),
                        mean_xy=np.asarray(data["means_xy"][index], dtype=float),
                        normal_xy=np.asarray(data["normals_xy"][index], dtype=float),
                    )
                    size = len(raw["s_m"])
                    if (size == 0 or raw["s_m"].shape != (size,) or raw["z_world_m"].shape != (size,)
                            or raw["lab"].shape != (size,) or raw["xyz"].shape != (size, 3)
                            or raw["mean_xy"].shape != (2,) or raw["normal_xy"].shape != (2,)
                            or not all(np.isfinite(array).all() for array in raw.values())):
                        raise ValueError(f"slice {index} has invalid or nonfinite raw point arrays")
                    if not np.isclose(np.linalg.norm(raw["normal_xy"]), 1.0, rtol=1e-5, atol=1e-8):
                        raise ValueError(f"slice {index} has an invalid across-curb coordinate direction")
                    band = int(data["band_index"][index]) if "band_index" in data else index
                    side = str(data["sides"][index]) if "sides" in data else "unknown"
                    fingerprint = _raw_fingerprint(raw, road_id, sidewalk_id)
                    identity = dict(seq=seq, cam_id=cam, frame=frame, band_index=band)
                    sample_id = hashlib.sha256(_json_bytes(dict(identity, fingerprint=fingerprint))).hexdigest()[:32]
                    beta = np.asarray(data["betas"][index], dtype=float) if "betas" in data else np.array([])
                    model = dict(
                        c_m=_optional_float(data["fit_c"][index]) if "fit_c" in data else None,
                        width_m=_optional_float(data["fit_width"][index]) if "fit_width" in data else None,
                        beta=[_optional_float(value) for value in beta.ravel()],
                        reported_height_cm=_optional_float(data["steps_cm"][index]) if "steps_cm" in data else None,
                    )
                    sample = dict(
                        sample_id=sample_id, fingerprint=fingerprint,
                        source=dict(identity, slice_index=index, side=side, path=str(path), sha256=file_hash),
                        image_path=str(image_path), road_id=road_id, sidewalk_id=sidewalk_id,
                        depth_m=_optional_float(data["distances"][index]) if "distances" in data else None,
                        raw=raw, model=model, population_scope=POPULATION_SCOPE,
                        model_acceptance_policy=str(data["acceptance_policy"]) if "acceptance_policy" in data else "legacy_unspecified",
                    )
                    previous = by_id.get(sample_id)
                    if previous is not None:
                        if _model_signature(previous) != _model_signature(sample):
                            raise ValueError(f"Conflicting predictions for raw sample {sample_id}: "
                                             f"{previous['source']['path']} and {path}; evaluate model runs separately")
                        continue
                    by_id[sample_id] = sample
        except (KeyError, TypeError, IndexError, OSError, ValueError) as error:
            raise ValueError(f"Cannot load manual-reference source {path}: {error}") from error
    return sorted(by_id.values(), key=lambda sample: (
        sample["source"]["seq"], sample["source"]["cam_id"], sample["source"]["frame"],
        sample["source"]["band_index"], sample["sample_id"]))


def _safe_manual_record(record):
    if record is None:
        return None
    keys = ("measurement_protocol", "decision", "reason", "confidence", "note", "road", "sidewalk", "height_cm",
            "station_s_m", "measurement_comparable", "revision", "created_at", "updated_at")
    result = {key: record[key] for key in keys if key in record}
    # Preserve only the two manual coordinates inside point objects as well.
    for key in ("road", "sidewalk"):
        if key in result:
            result[key] = _point(result[key], key)
    return result


def blinded_sample(sample, annotation=None):
    """Return only raw display data and optional manual annotation, as plain JSON.

    In particular, no model breakpoint, fitted curve, predicted height, selected
    fitting support, confidence score, or raw source-file path enters this payload.
    Local s is unchanged; it is never shifted to the model's fitted breakpoint.
    """
    if annotation is not None:
        _, problem = _checked_record(sample, annotation)
        if problem is not None:
            raise ValueError(f"Cannot display {problem.replace('_', ' ')} for sample {sample['sample_id']}")
    source, raw = sample["source"], sample["raw"]
    result = {key: source[key] for key in ("seq", "cam_id", "frame", "band_index", "slice_index", "side")}
    result.update(
        sample_id=sample["sample_id"], fingerprint=sample["fingerprint"], depth_m=sample["depth_m"],
        road_id=sample["road_id"], sidewalk_id=sample["sidewalk_id"],
        s_m=raw["s_m"].tolist(), z_world_m=raw["z_world_m"].tolist(), lab=raw["lab"].tolist(),
        n_points=len(raw["s_m"]), image_available=Path(sample["image_path"]).is_file(),
        annotation=_safe_manual_record(annotation),
    )
    _json_bytes(result)
    return result


def _point(value, name):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain s_m and z_world_m")
    return dict(s_m=_finite_float(value.get("s_m"), f"{name}.s_m"),
                z_world_m=_finite_float(value.get("z_world_m"), f"{name}.z_world_m"))


def _measurement(sample, decision, road, sidewalk):
    if decision not in DECISIONS:
        raise ValueError("decision must be keep, reject, or uncertain")
    road, sidewalk = _point(road, "road"), _point(sidewalk, "sidewalk")
    if decision == "keep" and (road is None or sidewalk is None):
        raise ValueError("A kept reference needs both road and sidewalk points at the same across-curb station")
    height = station = world_xy = None
    if road is not None and sidewalk is not None:
        if abs(road["s_m"] - sidewalk["s_m"]) > STATION_TOLERANCE_M:
            raise ValueError("Road and sidewalk points must use the same s_m; choose the two elevations at one station")
        station = road["s_m"]
        sidewalk["s_m"] = station
        if station < float(np.min(sample["raw"]["s_m"])) - STATION_TOLERANCE_M or station > float(np.max(sample["raw"]["s_m"])) + STATION_TOLERANCE_M:
            raise ValueError("Manual station must lie within the displayed slice's across-curb point extent")
        height = _finite_float(100.0 * (sidewalk["z_world_m"] - road["z_world_m"]), "derived height_cm")
        world_xy = (sample["raw"]["mean_xy"] + station * sample["raw"]["normal_xy"]).tolist()
    return dict(road=road, sidewalk=sidewalk, height_cm=height, station_s_m=station,
                station_world_xy=world_xy, measurement_comparable=decision == "keep" and height is not None)


def _reject_json_constant(value):
    raise ValueError(f"Nonfinite JSON value {value} is not permitted")


def _validate_document(document):
    if (not isinstance(document, dict) or document.get("schema_version") != SCHEMA_VERSION
            or not isinstance(document.get("annotations"), dict)):
        raise ValueError("Expected annotation JSON with schema_version=1 and an annotations object")
    if not all(isinstance(key, str) and isinstance(record, dict)
               for key, record in document["annotations"].items()):
        raise ValueError("Each annotation must be an object keyed by sample_id")
    if document.get("measurement_protocol", MEASUREMENT_PROTOCOL) != MEASUREMENT_PROTOCOL:
        raise ValueError(f"Unsupported measurement protocol; expected {MEASUREMENT_PROTOCOL}")
    return document


def _read_document(path):
    path = Path(path)
    if not path.exists():
        return dict(schema_version=SCHEMA_VERSION, measurement_protocol=MEASUREMENT_PROTOCOL, annotations={})
    try:
        document = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        return _validate_document(document)
    except (OSError, UnicodeError, ValueError, TypeError) as error:
        raise ValueError(f"Cannot read annotation file {path}: {error}") from error


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


class AnnotationStore:
    """Resumable JSON with atomic replacement and optimistic record revisions.

    Saves reload the latest document under an in-process lock and, on POSIX,
    an advisory file lock. A new annotation expects revision 0; edits expect the
    revision previously returned to the browser. Malformed files are never reset.
    """
    def __init__(self, path):
        self.path = Path(path).resolve()
        with _STORE_LOCKS_GUARD:
            self._lock = _STORE_LOCKS.setdefault(str(self.path), threading.RLock())

    def load(self):
        return _read_document(self.path)

    @contextmanager
    def _saving(self):
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.with_name(self.path.name + ".lock").open("a+b") as lock_file:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if fcntl is not None:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def save(self, sample, decision, road=None, sidewalk=None, note="", *, reason="",
             confidence="unset", expected_revision=None):
        if confidence not in CONFIDENCES:
            raise ValueError("confidence must be high, medium, low, or unset")
        if not isinstance(note, str) or not isinstance(reason, str):
            raise ValueError("note and reason must be text")
        if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision < 0:
            raise ValueError("expected_revision must be a nonnegative integer (0 for a new annotation)")
        measurement = _measurement(sample, decision, road, sidewalk)
        with self._saving():
            document = self.load()
            previous = document["annotations"].get(sample["sample_id"])
            revision = previous.get("revision", 0) if previous is not None else 0
            if revision != expected_revision:
                raise AnnotationConflictError(f"Annotation changed: expected revision {expected_revision}, "
                                              f"current revision is {revision}; reload before saving")
            if previous is not None and previous.get("fingerprint") != sample["fingerprint"]:
                raise AnnotationConflictError("Raw sample fingerprint changed; do not overwrite a different reference")
            now = datetime.now(timezone.utc).isoformat()
            record = dict(
                sample_id=sample["sample_id"], fingerprint=sample["fingerprint"],
                measurement_protocol=MEASUREMENT_PROTOCOL,
                source=dict(sample["source"]), decision=decision, reason=reason.strip(),
                confidence=confidence, note=note.strip(), **measurement,
                revision=revision + 1, created_at=previous.get("created_at", now) if previous else now,
                updated_at=now,
            )
            document["annotations"][sample["sample_id"]] = record
            document["measurement_protocol"] = MEASUREMENT_PROTOCOL
            document["updated_at"] = now
            _atomic_text(self.path, json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return record


def _checked_record(sample, record):
    """Revalidate on import/evaluation instead of trusting edited derived values."""
    if record.get("sample_id") != sample["sample_id"] or record.get("fingerprint") != sample["fingerprint"]:
        return None, "stale_fingerprint"
    try:
        if record.get("measurement_protocol", MEASUREMENT_PROTOCOL) != MEASUREMENT_PROTOCOL:
            raise ValueError("Unsupported measurement protocol")
        measurement = _measurement(sample, record.get("decision"), record.get("road"), record.get("sidewalk"))
        if measurement["height_cm"] is not None:
            stored_height = _finite_float(record.get("height_cm"), "height_cm")
            if not np.isclose(stored_height, measurement["height_cm"], rtol=1e-10, atol=1e-8):
                raise ValueError("Stored height does not agree with the manual points")
            stored_station = _finite_float(record.get("station_s_m"), "station_s_m")
            if abs(stored_station - measurement["station_s_m"]) > STATION_TOLERANCE_M:
                raise ValueError("Stored station does not agree with the manual points")
        if record.get("confidence", "unset") not in CONFIDENCES:
            raise ValueError("Invalid manual confidence category")
        if not all(isinstance(record.get(key, ""), str) for key in ("reason", "note", "created_at", "updated_at")):
            raise ValueError("Annotation text fields must be strings")
        revision = record.get("revision")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise ValueError("Annotation revision must be a positive integer")
    except (TypeError, ValueError):
        return None, "invalid_annotation"
    return measurement, None


def _group_fields(sample, measurement):
    xy = measurement.get("station_world_xy")
    seq = sample["source"]["seq"]
    result = dict(sequence_group_id=seq, spatial_review_group_id=None,
                  station_world_x_m=None, station_world_y_m=None)
    if xy is not None:
        cell = np.floor(np.asarray(xy) / SPATIAL_REVIEW_CELL_M).astype(np.int64)
        result.update(station_world_x_m=float(xy[0]), station_world_y_m=float(xy[1]),
                      spatial_review_group_id=f"{seq}:cell_{SPATIAL_REVIEW_CELL_M:g}m:{cell[0]}:{cell[1]}")
    return result


def _reference_row(sample, record, measurement):
    source = sample["source"]
    row = {key: source[key] for key in ("seq", "cam_id", "frame", "band_index", "slice_index", "side")}
    row.update(
        sample_id=sample["sample_id"], fingerprint=sample["fingerprint"],
        measurement_protocol=MEASUREMENT_PROTOCOL,
        decision=record["decision"], confidence=record.get("confidence", "unset"),
        reason=record.get("reason", ""), note=record.get("note", ""),
        revision=record.get("revision"), station_s_m=measurement["station_s_m"],
        road_z_world_m=measurement["road"]["z_world_m"] if measurement["road"] is not None else None,
        sidewalk_z_world_m=measurement["sidewalk"]["z_world_m"] if measurement["sidewalk"] is not None else None,
        reference_height_cm=measurement["height_cm"], **_group_fields(sample, measurement),
    )
    return row


def reference_rows(samples, document, *, kept_only=False):
    """Prediction-free exports with station coordinates recomputed from trusted source geometry."""
    _validate_document(document)
    rows = []
    for sample in samples:
        record = document["annotations"].get(sample["sample_id"])
        if record is None or (kept_only and record.get("decision") != "keep"):
            continue
        measurement, problem = _checked_record(sample, record)
        if problem is None:
            rows.append(_reference_row(sample, record, measurement))
    return rows


def export_annotations(path, samples, document):
    """Write a self-contained, prediction-free manual reference JSON export."""
    result = dict(schema_version=SCHEMA_VERSION, measurement_protocol=MEASUREMENT_PROTOCOL,
                  population_scope=POPULATION_SCOPE,
                  scope_notes=SCOPE_NOTES, records=reference_rows(samples, document))
    return _atomic_text(path, json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _metrics(errors, thresholds):
    errors = np.asarray(errors, dtype=float)
    absolute = np.abs(errors)
    count = len(errors)
    return dict(
        n=count,
        mae_cm=float(np.mean(absolute)) if count else None,
        rmse_cm=float(np.sqrt(np.mean(errors**2))) if count else None,
        bias_cm=float(np.mean(errors)) if count else None,
        median_error_cm=float(np.median(errors)) if count else None,
        median_absolute_error_cm=float(np.median(absolute)) if count else None,
        p90_absolute_error_cm=float(np.percentile(absolute, 90)) if count else None,
        within_threshold_cm={f"{threshold:g}": dict(
            n=int(np.count_nonzero(absolute <= threshold)),
            fraction=float(np.mean(absolute <= threshold)) if count else None)
            for threshold in thresholds},
    )


def evaluate(samples, document, thresholds_cm=(1, 2, 3, 5)):
    """Evaluate kept, comparable references with prediction-minus-reference errors.

    Two separate error sets distinguish the fitted offset at the model's own
    breakpoint from the two fitted surface elevations at the manual station.
    Positive-width ramps are reported but excluded from vertical-point metrics.
    """
    _validate_document(document)
    thresholds = sorted({_finite_float(value, "threshold_cm") for value in thresholds_cm})
    if not thresholds or thresholds[0] <= 0:
        raise ValueError("thresholds_cm must contain finite positive distances")
    known_ids = {sample["sample_id"] for sample in samples}
    annotations = document["annotations"]
    counts = Counter(loaded_samples=len(samples), annotation_records=len(annotations),
                     orphan_annotations=len(set(annotations) - known_ids))
    exclusions = Counter()
    rows, own_errors, station_errors, offsets = [], [], [], []
    for sample in samples:
        source = sample["source"]
        row = dict(sample_id=sample["sample_id"], fingerprint=sample["fingerprint"],
                   seq=source["seq"], cam_id=source["cam_id"], frame=source["frame"],
                   band_index=source["band_index"], side=source["side"],
                   decision="missing", excluded_reason=None, reference_height_cm=None,
                   model_own_breakpoint_height_cm=None, model_at_manual_station_height_cm=None,
                   own_breakpoint_error_cm=None, manual_station_error_cm=None,
                   model_c_m=sample["model"].get("c_m"), manual_station_s_m=None,
                   station_offset_m=None, model_width_m=sample["model"].get("width_m"),
                   reported_height_cm=sample["model"].get("reported_height_cm"),
                   model_acceptance_policy=sample["model_acceptance_policy"])
        rows.append(row)
        record = annotations.get(sample["sample_id"])
        if record is None:
            counts["missing_annotations"] += 1
            row["excluded_reason"] = "missing_annotation"
        else:
            counts["matched_annotations"] += 1
            row["decision"] = record.get("decision", "invalid")
            measurement, problem = _checked_record(sample, record)
            if problem is not None:
                counts[problem] += 1
                row["excluded_reason"] = problem
            else:
                counts[record["decision"]] += 1
                row.update(reference_height_cm=measurement["height_cm"],
                           manual_station_s_m=measurement["station_s_m"],
                           **_group_fields(sample, measurement))
                if record["decision"] != "keep":
                    row["excluded_reason"] = "manual_" + record["decision"]
                else:
                    counts["kept_with_valid_measurement"] += 1
                    model = sample["model"]
                    values = [model.get("c_m"), model.get("width_m"), *model.get("beta", [])]
                    if len(model.get("beta", [])) != 5 or any(value is None for value in values):
                        row["excluded_reason"] = "invalid_model"
                    elif model["width_m"] < 0:
                        row["excluded_reason"] = "invalid_model"
                    elif model["width_m"] > 0:
                        row["excluded_reason"] = "ramp_not_comparable_to_vertical_points"
                    else:
                        b, road_slope, height, sidewalk_slope, road_curve = model["beta"]
                        dx = measurement["station_s_m"] - model["c_m"]
                        road_at_station = b + road_slope * dx + road_curve * dx**2
                        sidewalk_at_station = b + height + sidewalk_slope * dx
                        own_height = 100.0 * height
                        station_height = 100.0 * (sidewalk_at_station - road_at_station)
                        own_error = own_height - measurement["height_cm"]
                        station_error = station_height - measurement["height_cm"]
                        if not np.isfinite([own_height, station_height, own_error, station_error, dx]).all():
                            row["excluded_reason"] = "invalid_model"
                        else:
                            row.update(model_own_breakpoint_height_cm=own_height,
                                       model_at_manual_station_height_cm=station_height,
                                       own_breakpoint_error_cm=own_error, manual_station_error_cm=station_error,
                                       station_offset_m=dx)
                            own_errors.append(own_error)
                            station_errors.append(station_error)
                            offsets.append(dx)
                            counts["evaluated_vertical"] += 1
        if row["excluded_reason"] is not None:
            exclusions[row["excluded_reason"]] += 1
    count_keys = ("loaded_samples", "annotation_records", "orphan_annotations", "matched_annotations",
                  "missing_annotations", "keep", "reject", "uncertain", "stale_fingerprint",
                  "invalid_annotation", "kept_with_valid_measurement", "evaluated_vertical")
    coverage = {key: int(counts[key]) for key in count_keys}
    coverage["valid_annotations"] = coverage["keep"] + coverage["reject"] + coverage["uncertain"]
    coverage["reviewed_fraction"] = coverage["valid_annotations"] / len(samples) if samples else None
    coverage["exclusions"] = dict(exclusions)
    offset_values = np.asarray(offsets)
    report = dict(
        schema_version=SCHEMA_VERSION, measurement_protocol=MEASUREMENT_PROTOCOL, population_scope=POPULATION_SCOPE,
        source_model_acceptance_policies=dict(Counter(sample["model_acceptance_policy"] for sample in samples)),
        scope_notes=SCOPE_NOTES,
        error_definition="prediction_cm - manual_reference_cm; positive bias means overprediction",
        comparison_definition={
            "own_breakpoint": "100 * h at the model's fitted breakpoint c",
            "manual_station": "100 * [h + (sidewalk_slope-road_slope)*(s_manual-c) - road_curve*(s_manual-c)^2]",
            "station_offset": "s_manual - c; a localization diagnostic, not a height error",
        },
        thresholds_cm=thresholds, coverage=coverage,
        own_breakpoint=_metrics(own_errors, thresholds),
        manual_station=_metrics(station_errors, thresholds),
        station_offset=dict(n=len(offsets), mean_signed_m=float(np.mean(offset_values)) if offsets else None,
                            mean_absolute_m=float(np.mean(np.abs(offset_values))) if offsets else None,
                            median_absolute_m=float(np.median(np.abs(offset_values))) if offsets else None,
                            p90_absolute_m=float(np.percentile(np.abs(offset_values), 90)) if offsets else None),
        comparisons=rows,
    )
    _json_bytes(report)
    return report


def _csv_text(rows, fieldnames):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _summary_text(report):
    coverage = report["coverage"]
    lines = [
        "Manual reference evaluation",
        f"Reviewed: {coverage['valid_annotations']}/{coverage['loaded_samples']} supplied saved slices; "
        f"keep={coverage['keep']}, reject={coverage['reject']}, uncertain={coverage['uncertain']}",
        f"Missing={coverage['missing_annotations']}, stale={coverage['stale_fingerprint']}, "
        f"invalid annotations={coverage['invalid_annotation']}, orphan annotations={coverage['orphan_annotations']}",
        f"Comparable kept vertical references: {coverage['evaluated_vertical']}",
        "Errors are in cm; prediction minus manual reference.",
    ]
    for key, label in (("own_breakpoint", "Model breakpoint"), ("manual_station", "Manual station")):
        metrics = report[key]
        values = [f"{name}={'n/a' if metrics[field] is None else format(metrics[field], '.2f')}"
                  for name, field in (("MAE", "mae_cm"), ("RMSE", "rmse_cm"),
                                      ("bias", "bias_cm"), ("P90 absolute", "p90_absolute_error_cm"))]
        line = f"{label}: n={metrics['n']}, " + ", ".join(values)
        threshold = metrics["within_threshold_cm"].get("2")
        if threshold is not None:
            value = "n/a" if threshold["fraction"] is None else f"{100 * threshold['fraction']:.1f}%"
            line += f", within 2 cm={value} ({threshold['n']}/{metrics['n']})"
        lines.append(line)
    if coverage["exclusions"]:
        lines.append("Metric exclusions: " + ", ".join(
            f"{reason}={count}" for reason, count in sorted(coverage["exclusions"].items())))
    lines.append("Scope: saved pipeline-successful slices only; this does not measure detector recall.")
    return "\n".join(lines) + "\n"


def write_evaluation(out_dir, samples, document, thresholds_cm=(1, 2, 3, 5), *, print_summary=False):
    """Write metrics, all comparisons, prediction-free labels and a readable summary."""
    report = evaluate(samples, document, thresholds_cm=thresholds_cm)
    out_dir = Path(out_dir)
    # Prepare every serialization before replacing any output.
    metrics = {key: value for key, value in report.items() if key != "comparisons"}
    metrics_text = json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n"
    comparison_fields = ("sample_id", "seq", "cam_id", "frame", "band_index", "side", "decision",
                         "excluded_reason", "reference_height_cm", "model_own_breakpoint_height_cm",
                         "model_at_manual_station_height_cm", "own_breakpoint_error_cm", "manual_station_error_cm",
                         "model_c_m", "manual_station_s_m", "station_offset_m", "model_width_m", "reported_height_cm",
                         "model_acceptance_policy", "fingerprint", "sequence_group_id", "spatial_review_group_id",
                         "station_world_x_m", "station_world_y_m")
    label_fields = ("sample_id", "fingerprint", "measurement_protocol", "seq", "cam_id", "frame", "band_index", "slice_index", "side",
                    "decision", "confidence", "reason", "note", "revision", "reference_height_cm", "station_s_m",
                    "road_z_world_m", "sidewalk_z_world_m", "station_world_x_m", "station_world_y_m",
                    "sequence_group_id", "spatial_review_group_id")
    comparisons_text = _csv_text(report["comparisons"], comparison_fields)
    labels_text = _csv_text(reference_rows(samples, document, kept_only=True), label_fields)
    compact_summary = _summary_text(report)
    summary = (compact_summary + "\nDefinitions\n"
               + "\n".join(f"{name}: {definition}" for name, definition in report["comparison_definition"].items())
               + "\nPositive bias means overprediction. P90 is the 90th percentile of absolute error.\n"
               + "\nScope and grouping\n" + "\n".join(f"- {note}" for note in report["scope_notes"]) + "\n")
    paths = dict(metrics=out_dir / "metrics.json", comparisons=out_dir / "comparisons.csv",
                 kept_labels=out_dir / "kept_labels.csv", summary=out_dir / "summary.txt")
    for key, content in (("metrics", metrics_text), ("comparisons", comparisons_text),
                         ("kept_labels", labels_text), ("summary", summary)):
        _atomic_text(paths[key], content)
    if print_summary:
        print(compact_summary, end="")
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("evaluate", help="compare blinded manual references with saved fits")
    command.add_argument("paths", type=Path, nargs="+", help="NPZ files or folders containing *_slices.npz")
    command.add_argument("--annotations", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--thresholds-cm", type=float, nargs="+", default=[1, 2, 3, 5])
    args = parser.parse_args(argv)
    try:
        samples = load_samples(args.paths)
        if not args.annotations.is_file():
            raise ValueError(f"Annotation file does not exist: {args.annotations}")
        document = AnnotationStore(args.annotations).load()
        paths = write_evaluation(args.out, samples, document, args.thresholds_cm, print_summary=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for kind, path in paths.items():
        print(f"{kind}: {path}")
    print("Evaluation covers supplied saved slices only; see metrics.json scope_notes and exclusions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
