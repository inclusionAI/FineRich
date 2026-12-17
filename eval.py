#!/usr/bin/env python3
"""Evaluate FineRichBench (FRBench) predictions against Parquet ground truth.

Required inputs: --prediction ID-to-raw-response JSON, --gt Parquet file,
and --save_dir output directory.
Five tasks: understanding, grounding, recognition, referring and parsing.
Matching, metric definitions and aggregation follow the benchmark evaluator.
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import re
import shutil
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any
import pyarrow.parquet as pq
import unicodedata
from Levenshtein import distance as levenshtein_distance
from parsing_eval_utils import parsing_eval_dataset as _parsing_dataset
from parsing_eval_utils import parsing_eval_metrics as _parsing_metrics
from parsing_eval_utils.parsing_eval_chart import weighted_chart_score


def cal_anls_em(gt, pred, threshold=0.5):
    normalized_pred = normalize_text(pred)
    distances = [
        levenshtein_distance(normalize_text(answer), normalized_pred)
        / max(len(answer.upper()), len(pred.upper()))
        if answer or pred else 0.0
        for answer in gt
    ]
    similarity = 1.0 - min(distances)
    return (
        similarity if similarity >= threshold else 0.0,
        int(any(normalize_text(answer) == normalized_pred for answer in gt)),
    )


def bbox_iou(a, b):
    intersection = (
        max(0, min(a[2], b[2]) - max(a[0], b[0]))
        * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    )
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def normalize_text(text) -> str:
    text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\\n", "\n")
    text = re.sub("\\s+", " ", text).strip()
    return text.lower()


def _valid_bbox(box):
    return (
        isinstance(box, list) and len(box) == 4
        and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                and math.isfinite(x) and x >= 0 for x in box)
        and box[2] > box[0] and box[3] > box[1]
    )


def parse_grounding_boxes(text):
    """Parse Qwen3827B's <box>x0, y0, x1, y1</box> responses."""
    boxes = []
    for payload in re.findall(
        r"<box\s*>\s*(.*?)(?=</box\s*>|<box\s*>|$)", text, re.I | re.S
    ):
        if not re.fullmatch(r"[\s0-9.,+\-\[\]()<>]*", payload):
            continue
        numbers = [float(x) for x in re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", payload)]
        if len(numbers) % 4:
            continue
        for offset in range(0, len(numbers), 4):
            box = numbers[offset:offset + 4]
            if _valid_bbox(box):
                boxes.append(box)
    return boxes


PARSING_METRICS = (
    "text_edit_distance",
    "table_teds",
    "chart_teds",
    "reading_order_edit_distance",
    "evidence_exact_contain",
    "evidence_sequence_match_score",
    "evidence_reading_order_distance",
)
TASKS = ("understanding", "grounding", "recognition", "referring", "parsing")
IMAGE_TYPES = ("Document", "Infographics", "Chart", "Table", "Slide", "WebPage")
GRANULARITY_LEVELS = ("super fine-grained", "fine-grained", "coarse-grained")
OVERALL_COMPONENTS = (
    ("understanding", "anls"),
    ("grounding", "iou"),
    ("recognition", "anls"),
    ("referring", "anls"),
    ("parsing", "text_edit_distance"),
    ("parsing", "table_teds"),
    ("parsing", "chart_teds"),
    ("parsing", "evidence_sequence_match_score"),
)
GROUP_TASK_METRICS = {
    "understanding": "anls",
    "grounding": "iou",
    "recognition": "anls",
    "referring": "anls",
    "parsing": "Avg",
}


class _DirectMarkdownDataset(_parsing_dataset.End2EndDataset):
    """Reuse matching algorithms while taking the prediction path explicitly."""

    def __init__(self, cfg_task, pred_md_path):
        self._prediction_md_path = Path(pred_md_path)
        super().__init__(cfg_task)

    def _collect_gt_pages_by_element(self, gt_samples):
        pages = {"display_formula": set(), "table": set(), "chart": set()}
        category_map = {
            "equation_isolated": "display_formula",
            "table": "table",
            "chart": "chart",
        }
        for sample in gt_samples:
            for item in sample.get("layout_dets", []):
                if item.get("ignore", False):
                    continue
                kind = category_map.get(item.get("category_type"))
                if kind is not None:
                    pages[kind].add(self._prediction_md_path.name)
        return pages

    def _match_single_page(self, index, sample, pred_folder):
        pred_path = str(self._prediction_md_path)
        page_name = self._prediction_md_path.name
        with _parsing_dataset.latex_timeout_context(
            img_name=page_name, pred_path=pred_path
        ):
            pred_content = _parsing_dataset.read_md_file(pred_path)
            result = self.process_get_matched_elements(
                sample, pred_content, page_name
            )
        return {
            "index": index,
            "img_name": page_name,
            "pred_path": pred_path,
            "result": result,
        }


def _new_parsing_workdir():
    """Create a case directory inside the current temporary workspace."""
    root = Path(os.environ["PARSING_EVAL_WORK_DIR"])
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="case_", dir=str(root)))


def evaluate_parsing_page(page, prediction, *, is_chart=False):
    """Score one GT page against a raw Markdown prediction.

    Only layout_dets and extra are required. Existing per-page image metadata,
    when present in older GT, is ignored. Intermediate files stay inside the evaluation workspace and are removed
    when the enclosing evaluation finishes.
    """
    if not isinstance(page, dict):
        raise ValueError("the GT page must be a JSON object")
    for key, expected_type in (("layout_dets", list), ("extra", dict)):
        if not isinstance(page.get(key), expected_type):
            raise ValueError(f"GT page field {key!r} must be {expected_type.__name__}")
    content_page = {
        "layout_dets": page["layout_dets"],
        "extra": page["extra"],
    }
    work_dir = _new_parsing_workdir()
    gt_json = work_dir / "gt.json"
    pred_dir = work_dir / "prediction"
    pred_dir.mkdir()
    gt_json.write_text(json.dumps([content_page], ensure_ascii=False), encoding="utf-8")
    pred_md_path = pred_dir / "prediction.md"
    with pred_md_path.open("x", encoding="utf-8") as output:
        output.write(prediction)
    result = _evaluate_parsing_files(gt_json, pred_dir, work_dir, pred_md_path)
    result["chart_teds"] = (
        _weighted_chart_teds(page, prediction) if is_chart else float("nan")
    )
    return result


def _evaluate_parsing_files(gt_json, pred_dir, work_dir, pred_md_path):
    cfg_task = {
        "dataset": {
            "ground_truth": {"data_path": str(gt_json)},
            "prediction": {"data_path": str(pred_dir)},
            "match_method": "quick_match",
            "match_workers": 1,
            "show_progress": False,
            "quick_match_truncated_timeout_sec": 300,
            "timeout_fallback_max_chunk_span": 10,
            "timeout_fallback_order_penalty": 0.1,
        }
    }
    previous_cwd = Path.cwd()
    os.chdir(work_dir)
    try:
        category_samples = _DirectMarkdownDataset(cfg_task, pred_md_path).samples
        output = _parsing_metrics._gt_presence_flags(gt_json, category_samples)
        edit_specs = {
            "text_edit_distance": "text_block",
            "reading_order_edit_distance": "reading_order",
        }
        for public_name, category in edit_specs.items():
            if public_name == "reading_order_edit_distance" and (
                not output["gt_has_reading_order"]
            ):
                output[public_name] = float("nan")
                continue
            samples = copy.deepcopy(category_samples[category])
            if not samples.samples:
                output[public_name] = float("nan")
                continue
            _, result = _parsing_metrics.call_Edit_dist(samples, {}).evaluate(
                [], public_name
            )
            output[public_name] = _parsing_metrics._scalar_metric_result(
                result, "Edit_dist", ("edit_whole", "ALL_page_avg", "edit_sample_avg")
            )
        samples = copy.deepcopy(category_samples["table"])
        if not samples.samples:
            output["table_teds"] = float("nan")
        else:
            _, result = _parsing_metrics.call_TEDS(
                samples, {"workers": 1, "show_progress": False}
            ).evaluate([], "table_teds")
            output["table_teds"] = _parsing_metrics._scalar_metric_result(
                result, "TEDS", ("all",)
            )
        (
            output["evidence_sequence_match_score"],
            output["evidence_reading_order_distance"],
            output["evidence_exact_contain"],
            evidence_details,
        ) = _parsing_metrics._evidence_metrics(gt_json, category_samples, pred_dir)
        output["gt_has_evidence_reading_order"] = bool(evidence_details) and all(
            item["gt_has_evidence_reading_order"] for item in evidence_details
        )
        output["evidence_details"] = evidence_details
        return output
    finally:
        os.chdir(previous_cwd)


def _weighted_chart_teds(gt_page, prediction):
    chart = next(
        (block["python_dict"] for block in gt_page["layout_dets"]
         if block["category_type"] == "chart"),
        None,
    )
    return weighted_chart_score(prediction, chart)[0] if chart is not None else float("nan")


def _parsing_metric_is_available(name: str, result: dict[str, Any]) -> bool:
    if name == "text_edit_distance":
        return bool(result["gt_has_text_block"])
    if name == "table_teds":
        return bool(result["gt_has_table"])
    if name == "chart_teds":
        return bool(result["gt_has_chart"])
    if name == "reading_order_edit_distance":
        return bool(result["gt_has_reading_order"])
    if name == "evidence_reading_order_distance":
        details = result.get("evidence_details", [])
        return (
            bool(result["gt_has_evidence_reading_order"])
            and bool(details)
            and all((item.get("gt_reading_order_count", 0) > 1 for item in details))
        )
    if "evidence" in name:
        return bool(result["gt_has_evidence"])
    return True


def add_parsing_avg(summary: dict[str, Any], *, allow_partial=False) -> None:
    """Average the four aggregate metrics using the requested scaling."""
    names = (
        "text_edit_distance",
        "table_teds",
        "chart_teds",
        "evidence_sequence_match_score",
    )
    missing = [
        name
        for name in names
        if not summary[name]["count"]
        or summary[name]["mean"] is None
        or (not math.isfinite(summary[name]["mean"]))
    ]
    mean = None
    values = [
        1 - summary[name]["mean"]
        if name == "text_edit_distance"
        else summary[name]["mean"]
        for name in names
        if name not in missing
    ]
    if values and (allow_partial or not missing):
        mean = sum(values) * 100 / len(values)
    summary["Avg"] = {"mean": mean}


def load_gt_parquet(path: Path) -> dict[str, dict[str, Any]]:
    """Load the current FRBench schema without decoding image bytes."""
    parquet = pq.ParquetFile(path.expanduser().resolve())
    columns = ["ID", "answer", "task_type", "image_type", "granularity_level"]
    missing = set(columns) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Parquet missing columns: {sorted(missing)}")
    result = {}
    for batch in parquet.iter_batches(batch_size=256, columns=columns):
        for row in batch.to_pylist():
            key = str(row["ID"])
            if key in result:
                raise ValueError(f"Duplicate Parquet ID: {key}")
            if row["task_type"] not in TASKS:
                raise ValueError(f"ID {key}: invalid task_type {row['task_type']!r}")
            if row["image_type"] not in IMAGE_TYPES:
                raise ValueError(f"ID {key}: invalid image_type {row['image_type']!r}")
            answer = json.loads(row["answer"])
            if row["task_type"] == "parsing":
                if not isinstance(answer, dict) or not {"layout_dets", "extra"} <= answer.keys():
                    raise ValueError(f"ID {key}: parsing requires layout_dets/extra")
            elif row["task_type"] == "grounding" and not _valid_bbox(answer):
                raise ValueError(f"ID {key}: invalid grounding GT bbox")
            result[key] = {**row, "answer": answer}
    if not result:
        raise ValueError("Parquet contains no samples")
    return result


def load_predictions(path: Path) -> dict[str, str]:
    """Read an ID-to-raw-response JSON object without changing its strings."""
    path = Path(path).expanduser().resolve()

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate prediction ID: {key}")
            result[key] = value
        return result

    with path.open(encoding="utf-8") as source:
        payload = json.load(source, object_pairs_hook=unique_object)
    if not isinstance(payload, dict) or not payload:
        raise ValueError(
            "Predictions must be a nonempty JSON object: {ID: raw_response}"
        )
    for key, value in payload.items():
        if not isinstance(value, str):
            raise ValueError(
                f"ID {key}: raw response must be a string, including an empty string for a blank result"
            )
    return payload


def _prediction_value(value):
    """Retain the established evaluator's last-answer-tag extraction rule."""
    tags = re.findall("<answer\\s*>(.*?)</answer\\s*>", value, re.I | re.S)
    return tags[-1].strip() if tags else value


def evaluate_row(gt, prediction):
    task = gt["task_type"]
    prediction = _prediction_value(prediction)
    if task in {"understanding", "recognition", "referring"}:
        anls, em = cal_anls_em(gt["answer"], prediction)
        return ({"anls": anls, "em": em}, None)
    if task == "grounding":
        boxes = parse_grounding_boxes(prediction)
        return (
            {
                "iou": max(
                    (bbox_iou(gt["answer"], box) for box in boxes), default=0.0
                )
            },
            None,
        )
    result = evaluate_parsing_page(
        gt["answer"], prediction, is_chart=gt["image_type"] == "Chart"
    )
    scores = {name: result[name] for name in PARSING_METRICS}
    return (
        scores,
        {name: _parsing_metric_is_available(name, result) for name in PARSING_METRICS},
    )


def _metric_summary_from_records(records, *, allow_partial=False):
    sums = defaultdict(float)
    counts = defaultdict(int)
    for row in records:
        is_chart = row["task_type"] == "parsing" and row["image_type"] == "Chart"
        for name, value in row["scores"].items():
            sums[name] += 0.0
            if row["task_type"] == "parsing":
                allowed = (
                    {
                        "chart_teds",
                        "evidence_exact_contain",
                        "evidence_sequence_match_score",
                    }
                    if is_chart
                    else set(PARSING_METRICS) - {"chart_teds"}
                )
                if name not in allowed or not row["availability"][name]:
                    continue
            if value is not None and math.isfinite(value):
                sums[name] += value
                counts[name] += 1
    summary = {
        k: {"mean": sums[k] / counts[k] if counts[k] else None, "count": counts[k]}
        for k in sums
    }
    if records and records[0]["task_type"] == "parsing":
        add_parsing_avg(summary, allow_partial=allow_partial)
    return summary


def _task_summaries(records, *, allow_partial=False):
    return {
        task: _metric_summary_from_records(subset, allow_partial=allow_partial)
        for task in TASKS
        if (subset := [row for row in records if row["task_type"] == task])
    }


def _overall_score(summaries, *, allow_partial=False):
    values = []
    for task, metric in OVERALL_COMPONENTS:
        value = summaries.get(task, {}).get(metric, {}).get("mean")
        if value is None:
            if not allow_partial:
                return None
            continue
        values.append(100 * (1 - value if metric == "text_edit_distance" else value))
    return sum(values) / len(values) if values else None


def _group_results(records, field, preferred_order):
    groups = {}
    present = {row[field] for row in records}
    order = [value for value in preferred_order if value in present]
    order.extend(sorted(present - set(order)))
    for value in order:
        summaries = _task_summaries(
            [row for row in records if row[field] == value], allow_partial=True
        )
        groups[value] = {
            "overall": _overall_score(summaries, allow_partial=True),
            "task_types": {
                task: {
                    GROUP_TASK_METRICS[task]: summary.get(
                        GROUP_TASK_METRICS[task], {}
                    ).get("mean")
                }
                for task, summary in summaries.items()
            },
        }
    return groups


def _build_report(records):
    summaries = _task_summaries(records)
    return {
        "overall": _overall_score(summaries),
        "task_types": {
            task: {name: item["mean"] for name, item in summary.items()}
            for task, summary in summaries.items()
        },
        "image_types": _group_results(records, "image_type", IMAGE_TYPES),
        "granularity_levels": _group_results(
            records, "granularity_level", GRANULARITY_LEVELS
        ),
    }


@contextmanager
def _temporary_parsing_workspace():
    """Clean only the fresh workspace created for this evaluation."""
    previous_root = os.environ.get("PARSING_EVAL_WORK_DIR")
    try:
        with tempfile.TemporaryDirectory(prefix="frbench_eval_") as directory:
            work_dir = Path(directory)
            os.environ["PARSING_EVAL_WORK_DIR"] = str(work_dir / "parsing")
            yield work_dir
    finally:
        if previous_root is None:
            os.environ.pop("PARSING_EVAL_WORK_DIR", None)
        else:
            os.environ["PARSING_EVAL_WORK_DIR"] = previous_root


def evaluate(args):
    gt = load_gt_parquet(args.gt)
    predictions = load_predictions(args.prediction)
    unknown = sorted(set(predictions) - set(gt))
    if unknown:
        raise ValueError(f"Prediction IDs absent from Parquet: {unknown[:20]}")
    missing = sorted(set(gt) - set(predictions), key=lambda k: (len(k), k))
    if not set(gt) & set(predictions):
        raise ValueError("No prediction IDs match the Parquet ground truth")
    latex_ids = [
        key
        for key in gt
        if key in predictions
        and gt[key]["task_type"] == "parsing"
        and re.search(
            "\\\\begin\\{(?:tabular\\*?|table\\*?|longtable)\\}",
            predictions[key],
        )
    ]
    if latex_ids and shutil.which("latexmlc") is None:
        raise RuntimeError(
            "LaTeX tables require LaTeXML (latexmlc on PATH). Install it before scoring these parsing predictions: "
            + ", ".join(latex_ids[:10])
        )
    save_dir = Path(args.save_dir).expanduser().resolve()
    output = save_dir / "metrics.json"
    if output.exists():
        raise FileExistsError(
            f"Report already exists: {output}; choose a new --save_dir"
        )
    with _temporary_parsing_workspace():
        records = []
        for key, sample in gt.items():
            if key not in predictions:
                continue
            scores, availability = evaluate_row(sample, predictions[key])
            records.append(
                {
                    "image_type": sample["image_type"],
                    "granularity_level": sample["granularity_level"],
                    "task_type": sample["task_type"],
                    "scores": {
                        k: v if math.isfinite(v) else None for k, v in scores.items()
                    },
                    "availability": availability,
                }
            )
    report = _build_report(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
    _print_summary(report, output, len(gt), len(records), missing)
    return report


def _print_summary(report, output, selected_rows, evaluated_rows, missing):
    print(f"Evaluated {evaluated_rows} / {selected_rows} rows")
    if missing:
        print(f"Partial evaluation: {len(missing)} missing IDs excluded")

    def score(task, name, percent=True):
        value = report["task_types"].get(task, {}).get(name)
        return "N/A" if value is None else f"{value * (100 if percent else 1):.4f}"

    print("\nTask                 ANLS      EM        IoU   (0-100)")
    for task in ("understanding", "grounding", "recognition", "referring"):
        if task in report["task_types"]:
            print(
                f"{task:<20} {score(task, 'anls'):>8} {score(task, 'em'):>9} {score(task, 'iou'):>10}"
            )
    if "parsing" in report["task_types"]:
        print("\nParsing metrics (0-1):")
        for name in PARSING_METRICS:
            print(f"  {name}: {score('parsing', name, False)}")
        print(f"Parsing AVG (0-100): {score('parsing', 'Avg', False)}")
    overall = report["overall"]
    print("Overall (0-100): " + ("N/A" if overall is None else f"{overall:.4f}"))
    print(f"Saved report: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction",
        required=True,
        type=Path,
        help="JSON object mapping Parquet IDs to raw response strings",
    )
    parser.add_argument(
        "--gt", required=True, type=Path, help="Ground-truth Parquet file"
    )
    parser.add_argument(
        "--save_dir",
        required=True,
        type=Path,
        help="Output directory for metrics.json",
    )
    args = parser.parse_args()
    for label, path in (("prediction", args.prediction), ("Parquet GT", args.gt)):
        if not path.expanduser().is_file():
            parser.error(f"{label} file does not exist: {path}")
    if args.save_dir.expanduser().exists() and not args.save_dir.expanduser().is_dir():
        parser.error("--save_dir must be a directory")
    if (args.save_dir.expanduser() / "metrics.json").exists():
        parser.error("metrics.json already exists; choose a new --save_dir")
    evaluate(args)


if __name__ == "__main__":
    main()
