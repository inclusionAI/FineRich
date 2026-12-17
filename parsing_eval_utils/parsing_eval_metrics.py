# TEDS: Copyright 2020 IBM. Licensed under Apache-2.0.
"""FRBench parsing evaluation utilities, adapted from OmniDocBench.

Upstream: opendatalab/OmniDocBench @ 193627ae9e97d89188468ed1ee3b7a856ff76044.
Modified for standalone Parquet evaluation: retained only benchmark dependencies,
removed unused metrics/visualization/legacy entrypoints, retained work artifacts.
See ../LICENSE and ../THIRD_PARTY_NOTICES.md for attribution and modifications.
"""

from __future__ import annotations
import Levenshtein
from apted import APTED, Config
from apted.helpers import Tree
from lxml import etree, html
from collections import deque
from tqdm import tqdm
import json
import multiprocessing
import os
import queue
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from parsing_eval_utils.parsing_eval_common import METRIC_REGISTRY, resolve_teds_workers
import re
import unicodedata
from pathlib import Path
from parsing_eval_utils.parsing_eval_preprocess import md_tex_filter
from parsing_eval_utils.parsing_eval_chart import chart_visible_text


class TableTree(Tree):
    def __init__(self, tag, colspan=None, rowspan=None, content=None, *children):
        self.tag = tag
        self.colspan = colspan
        self.rowspan = rowspan
        self.content = content
        self.children = list(children)

    def bracket(self):
        """Show tree using brackets notation"""
        if self.tag == "td":
            result = '"tag": %s, "colspan": %d, "rowspan": %d, "text": %s' % (
                self.tag,
                self.colspan,
                self.rowspan,
                self.content,
            )
        else:
            result = '"tag": %s' % self.tag
        for child in self.children:
            result += child.bracket()
        return "{{{}}}".format(result)


class CustomConfig(Config):
    @staticmethod
    def maximum(*sequences):
        """Get maximum possible value"""
        return max(map(len, sequences))

    def normalized_distance(self, *sequences):
        """Get distance from 0 to 1"""
        return float(Levenshtein.distance(*sequences)) / self.maximum(*sequences)

    def rename(self, node1, node2):
        """Compares attributes of trees"""
        if (
            node1.tag != node2.tag
            or node1.colspan != node2.colspan
            or node1.rowspan != node2.rowspan
        ):
            return 1.0
        if node1.tag == "td":
            if node1.content or node2.content:
                return self.normalized_distance(node1.content, node2.content)
        return 0.0


class TEDS(object):
    """Tree Edit Distance basead Similarity"""

    def __init__(self, structure_only=False, n_jobs=1, ignore_nodes=None):
        assert isinstance(n_jobs, int) and n_jobs >= 1, (
            "n_jobs must be an integer greather than 1"
        )
        self.structure_only = structure_only
        self.n_jobs = n_jobs
        self.ignore_nodes = ignore_nodes
        self.__tokens__ = []

    def tokenize(self, node):
        """Tokenizes table cells"""
        self.__tokens__.append("<%s>" % node.tag)
        if node.text is not None:
            self.__tokens__ += list(node.text)
        for n in node.getchildren():
            self.tokenize(n)
        if node.tag != "unk":
            self.__tokens__.append("</%s>" % node.tag)
        if node.tag != "td" and node.tail is not None:
            self.__tokens__ += list(node.tail)

    def load_html_tree(self, node, parent=None):
        """Converts HTML tree to the format required by apted"""
        global __tokens__
        if node.tag == "td":
            if self.structure_only:
                cell = []
            else:
                self.__tokens__ = []
                self.tokenize(node)
                cell = self.__tokens__[1:-1].copy()
            new_node = TableTree(
                node.tag,
                int(node.attrib.get("colspan", "1")),
                int(node.attrib.get("rowspan", "1")),
                cell,
                *deque(),
            )
        else:
            new_node = TableTree(node.tag, None, None, None, *deque())
        if parent is not None:
            parent.children.append(new_node)
        if node.tag != "td":
            for n in node.getchildren():
                self.load_html_tree(n, new_node)
        if parent is None:
            return new_node

    def evaluate(self, pred, true):
        """Computes TEDS score between the prediction and the ground truth of a
        given sample
        """
        if not pred or not true:
            return 0.0
        parser = html.HTMLParser(remove_comments=True, encoding="utf-8")
        pred = html.fromstring(pred, parser=parser)
        true = html.fromstring(true, parser=parser)
        if pred.xpath("body/table") and true.xpath("body/table"):
            pred = pred.xpath("body/table")[0]
            true = true.xpath("body/table")[0]
            if self.ignore_nodes:
                etree.strip_tags(pred, *self.ignore_nodes)
                etree.strip_tags(true, *self.ignore_nodes)
            n_nodes_pred = len(pred.xpath(".//*"))
            n_nodes_true = len(true.xpath(".//*"))
            n_nodes = max(n_nodes_pred, n_nodes_true)
            tree_pred = self.load_html_tree(pred)
            tree_true = self.load_html_tree(true)
            distance = APTED(
                tree_pred, tree_true, CustomConfig()
            ).compute_edit_distance()
            return 1.0 - float(distance) / n_nodes
        else:
            return 0.0

    def batch_evaluate(self, pred_json, true_json):
        """Computes TEDS score between the prediction and the ground truth of
        a batch of samples
        @params pred_json: {'FILENAME': 'HTML CODE', ...}
        @params true_json: {'FILENAME': {'html': 'HTML CODE'}, ...}
        @output: {'FILENAME': 'TEDS SCORE', ...}
        """
        samples = true_json.keys()
        scores = [
            self.evaluate(pred_json.get(filename, ""), true_json[filename]["html"])
            for filename in tqdm(samples)
        ]
        scores = dict(zip(samples, scores))
        return scores


def _as_sample_list(samples):
    if isinstance(samples, list):
        return samples
    return samples.samples


def _sample_matches_group(sample, group):
    select_flag = True
    for k, v in group.items():
        for gt_attribute in sample["gt_attribute"]:
            if not gt_attribute:
                select_flag = False
            elif gt_attribute[k] != v:
                select_flag = False
    return select_flag


def _safe_average(scores):
    if len(scores) > 0:
        return sum(scores) / len(scores)
    return "NaN"


def _format_case_name(sample):
    img_id = str(sample.get("img_id") or "")
    parts = []
    gt_idx = sample.get("gt_idx")
    pred_idx = sample.get("pred_idx")
    if gt_idx not in (None, "", []):
        parts.append(f"gt={gt_idx}")
    if pred_idx not in (None, "", []):
        parts.append(f"pred={pred_idx}")
    if parts:
        return f"{img_id}[{', '.join(parts)}]"
    return img_id


def _build_case_record(sample, reason=None, **extra):
    record = {"case_name": _format_case_name(sample), "img_id": sample.get("img_id")}
    if sample.get("gt_idx") not in (None, "", []):
        record["gt_idx"] = sample.get("gt_idx")
    if sample.get("pred_idx") not in (None, "", []):
        record["pred_idx"] = sample.get("pred_idx")
    if reason not in (None, ""):
        record["reason"] = str(reason)
    for key, value in extra.items():
        if value not in (None, "", []):
            record[key] = value
    return record


def _sort_case_records(records):
    return sorted(
        records,
        key=lambda item: (
            str(item.get("img_id", "")),
            str(item.get("gt_idx", "")),
            str(item.get("pred_idx", "")),
            str(item.get("reason", "")),
            str(item.get("case_name", "")),
        ),
    )


def _resolve_metric_timeout(metric_cfg, env_name, default):
    metric_cfg = metric_cfg or {}
    value = metric_cfg.get("timeout_sec", metric_cfg.get("teds_timeout_sec"))
    if value is None:
        value = os.getenv(env_name, default)
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = float(default)
    if value <= 0:
        return None
    return value


def _resolve_timeout_input_dir():
    return os.getenv(
        "PARSING_EVAL_TIMEOUT_INPUT_DIR",
        os.path.join(os.getcwd(), "logs", "timeout_inputs"),
    )


def _dump_timeout_input(prefix, payload):
    # Timeout diagnostics are printed; no extra report files are written.
    return ""


def _teds_pair_worker(pred, gt, result_queue):
    try:
        score = TEDS(structure_only=False).evaluate(pred, gt)
        score_structure_only = TEDS(structure_only=True).evaluate(pred, gt)
        result_queue.put(("success", (score, score_structure_only)))
    except Exception as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _evaluate_teds_pair_with_timeout(pred, gt, timeout_sec):
    if timeout_sec is None:
        score = TEDS(structure_only=False).evaluate(pred, gt)
        score_structure_only = TEDS(structure_only=True).evaluate(pred, gt)
        return (score, score_structure_only, None)
    result_queue = multiprocessing.Queue()
    result_queue.cancel_join_thread()
    process = multiprocessing.Process(
        target=_teds_pair_worker, args=(pred, gt, result_queue)
    )
    process.daemon = True
    try:
        process.start()
        status, payload = result_queue.get(timeout=timeout_sec)
        if status == "success":
            score, score_structure_only = payload
            return (score, score_structure_only, None)
        return (0.0, 0.0, payload)
    except queue.Empty:
        return (0.0, 0.0, f"timeout:{timeout_sec}")
    finally:
        process.join(timeout=1)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
        try:
            result_queue.close()
        except Exception:
            pass


def _log_teds_timeout(sample, gt, pred, timeout_sec, reason):
    payload = {
        "stage": "TEDS",
        "reason": reason,
        "timeout_sec": timeout_sec,
        "img_id": sample.get("img_id"),
        "gt_idx": sample.get("gt_idx"),
        "pred_idx": sample.get("pred_idx"),
        "gt_length": len(gt),
        "pred_length": len(pred),
        "gt_html": gt,
        "pred_html": pred,
    }
    dump_path = _dump_timeout_input("teds_timeout", payload)
    print(
        f"[TEDS-timeout] img_id={sample.get('img_id')} gt_idx={sample.get('gt_idx')} pred_idx={sample.get('pred_idx')} timeout={timeout_sec} reason={reason} path={dump_path} gt_len={len(gt)} pred_len={len(pred)}",
        flush=True,
    )


@METRIC_REGISTRY.register("TEDS")
class call_TEDS:
    def __init__(self, samples, metric_cfg=None):
        self.samples = samples
        self.metric_cfg = metric_cfg or {}
        self.max_workers = resolve_teds_workers(self.metric_cfg)
        self.show_progress = self.metric_cfg.get("show_progress", True)
        self.timeout_sec = _resolve_metric_timeout(
            self.metric_cfg, "PARSING_EVAL_TEDS_TIMEOUT_SEC", 120
        )
        self.debug_info = {
            "stage": "TEDS",
            "workers": self.max_workers,
            "timeout_sec": self.timeout_sec,
            "sample_count": 0,
            "timeout_case_count": 0,
            "timeout_cases": [],
            "error_case_count": 0,
            "error_cases": [],
        }

    def evaluate(self, group_info=[], save_name="default"):
        samples = _as_sample_list(self.samples)
        group_scores = defaultdict(list)
        group_scores_structure_only = defaultdict(list)
        per_table_score = {}
        results = []
        worker_args = [
            (idx, sample, self.timeout_sec) for idx, sample in enumerate(samples)
        ]
        self.debug_info["sample_count"] = len(worker_args)
        if self.max_workers <= 1 or len(worker_args) <= 1:
            progress_bar = tqdm(
                worker_args,
                total=len(worker_args),
                ascii=True,
                ncols=140,
                desc="TEDS",
                disable=not self.show_progress,
            )
            results = [_score_single_teds_sample(args) for args in progress_bar]
            progress_bar.close()
        else:
            print(
                f"[TEDS] workers={self.max_workers} samples={len(worker_args)} timeout={self.timeout_sec}",
                flush=True,
            )
            progress_bar = tqdm(
                total=len(worker_args),
                ascii=True,
                ncols=140,
                desc="TEDS",
                disable=not self.show_progress,
            )
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_idx = {
                    executor.submit(_score_single_teds_sample, args): args[0]
                    for args in worker_args
                }
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        sample = samples[idx]
                        print(
                            f"TEDS score error for table {sample.get('gt_idx')} in {sample.get('img_id')}: {exc}. The score is set to 0.",
                            flush=True,
                        )
                        error_record = _build_case_record(
                            sample, reason=f"{type(exc).__name__}: {exc}"
                        )
                        results.append(
                            {
                                "original_index": idx,
                                "score": 0.0,
                                "score_structure_only": 0.0,
                                "status": "error",
                                "case_record": error_record,
                            }
                        )
                    finally:
                        progress_bar.update(1)
            progress_bar.close()
        results.sort(key=lambda item: item["original_index"])
        timeout_cases = []
        error_cases = []
        for result in results:
            if result.get("status") == "timeout" and result.get("case_record"):
                timeout_cases.append(result["case_record"])
            elif result.get("status") == "error" and result.get("case_record"):
                error_cases.append(result["case_record"])
            sample = samples[result["original_index"]]
            score = result["score"]
            score_structure_only = result["score_structure_only"]
            group_scores["all"].append(score)
            group_scores_structure_only["all"].append(score_structure_only)
            if not sample.get("metric"):
                sample["metric"] = {}
            sample["metric"]["TEDS"] = score
            sample["metric"]["TEDS_structure_only"] = score_structure_only
            per_table_score[sample["img_id"] + "_" + str(sample["gt_idx"])] = {
                "TEDS": score,
                "TEDS_structure_only": score_structure_only,
            }
            for group in group_info:
                if _sample_matches_group(sample, group):
                    group_scores[str(group)].append(score)
                    group_scores_structure_only[str(group)].append(score_structure_only)
        result = {}
        for group_name, scores in group_scores.items():
            result[group_name] = _safe_average(scores)
            if result[group_name] == "NaN":
                print(f"Warning: Empyty matched samples for {group_name}.")
        structure_only_result = {}
        for group_name, scores in group_scores_structure_only.items():
            structure_only_result[group_name] = _safe_average(scores)
            if structure_only_result[group_name] == "NaN":
                print(f"Warning: Empyty matched samples for {group_name}.")
        self.debug_info = {
            "stage": "TEDS",
            "workers": self.max_workers,
            "timeout_sec": self.timeout_sec,
            "sample_count": len(worker_args),
            "timeout_case_count": len(timeout_cases),
            "timeout_cases": _sort_case_records(timeout_cases),
            "error_case_count": len(error_cases),
            "error_cases": _sort_case_records(error_cases),
        }
        return (
            self.samples,
            {"TEDS": result, "TEDS_structure_only": structure_only_result},
        )


@METRIC_REGISTRY.register("Edit_dist")
class call_Edit_dist:
    def __init__(self, samples, metric_cfg=None):
        self.samples = samples
        self.metric_cfg = metric_cfg or {}

    def evaluate(self, group_info=[], save_name="default"):
        samples = self.samples
        for sample in samples:
            img_name = (
                sample["img_id"]
                if sample["img_id"].endswith(".jpg")
                or sample["img_id"].endswith(".png")
                else "_".join(sample["img_id"].split("_")[:-1])
            )
            sample["image_name"] = img_name
            gt = sample["norm_gt"] if sample.get("norm_gt") else sample["gt"]
            pred = sample["norm_pred"] if sample.get("norm_pred") else sample["pred"]
            upper_len = max(len(pred), len(gt))
            sample["upper_len"] = upper_len
            if len(pred) > 0 or len(gt) > 0:
                edit_dist = Levenshtein.distance(pred, gt)
                if not sample.get("metric"):
                    sample["metric"] = {}
                sample["metric"]["Edit_dist"] = edit_dist / upper_len
                sample["Edit_num"] = edit_dist
        saved_samples = _as_sample_list(samples)
        if not saved_samples:
            return (samples, {"Edit_dist": {"ALL_page_avg": "NaN"}})
        df = pd.DataFrame(saved_samples)
        per_image_totals = df.groupby("image_name")[["Edit_num", "upper_len"]].sum()
        up_total_avg = per_image_totals["Edit_num"] / per_image_totals["upper_len"]
        all_total_avg = df["Edit_num"].sum() / df["upper_len"].sum()
        per_img_score = up_total_avg.to_dict()
        edit_whole = all_total_avg
        df["ratio"] = df["Edit_num"] / df["upper_len"]
        edit_sample_avg = df["ratio"].mean()
        return (
            samples,
            {
                "Edit_dist": {
                    "ALL_page_avg": up_total_avg.mean(),
                    "edit_whole": edit_whole,
                    "edit_sample_avg": edit_sample_avg,
                }
            },
        )


def _score_single_teds_sample(args):
    idx, sample, timeout_sec = args
    gt = sample["norm_gt"] if sample.get("norm_gt") else sample["gt"]
    pred = sample["norm_pred"] if sample.get("norm_pred") else sample["pred"]
    score = 0.0
    score_structure_only = 0.0
    reason = None
    status = "ok"
    case_record = None
    try:
        score, score_structure_only, reason = _evaluate_teds_pair_with_timeout(
            pred, gt, timeout_sec
        )
        if reason and str(reason).startswith("timeout:"):
            _log_teds_timeout(sample, gt, pred, timeout_sec, reason)
            status = "timeout"
            case_record = _build_case_record(
                sample,
                reason=reason,
                timeout_sec=timeout_sec,
                gt_length=len(gt),
                pred_length=len(pred),
            )
        elif reason:
            print(
                f"TEDS score error for table {sample.get('gt_idx')} in {sample.get('img_id')}: {reason}. The score is set to 0.",
                flush=True,
            )
            status = "error"
            case_record = _build_case_record(sample, reason=reason)
    except Exception as exc:
        print(
            f"TEDS score error for table {sample.get('gt_idx')} in {sample.get('img_id')}: {exc}. The score is set to 0.",
            flush=True,
        )
        status = "error"
        case_record = _build_case_record(sample, reason=f"{type(exc).__name__}: {exc}")
    return {
        "original_index": idx,
        "score": score,
        "score_structure_only": score_structure_only,
        "status": status,
        "case_record": case_record,
    }


SUPPORTED_MARKDOWN_METRICS = (
    "text_edit_distance",
    "table_teds",
    "chart_teds",
    "reading_order_edit_distance",
    "evidence_exact_contain",
    "evidence_sequence_match_score",
    "evidence_reading_order_distance",
)


def _markdown_file(path):
    result = Path(path).expanduser().resolve()
    if not result.is_file():
        raise FileNotFoundError(result)
    if result.suffix.lower() != ".md":
        raise ValueError(f"expected a .md file: {result}")
    return result


def _scalar_metric_result(result, metric, preferred):
    values = result.get(metric, {})
    for key in preferred:
        value = values.get(key)
        if value is not None and value != "NaN":
            return float(value)
    return float("nan")


def _match_position_values(value):
    if not isinstance(value, list):
        value = [value]
    result = []
    for item in value:
        if isinstance(item, (int, float)):
            result.append(item)
        elif isinstance(item, (list, tuple)):
            result.extend(
                (number for number in item if isinstance(number, (int, float)))
            )
    return result


def _prediction_visible_text(value, category=None):
    if category == "chart":
        return chart_visible_text(value)
    text = str(value or "")
    if "<table" in text.lower():
        try:
            return " ".join(html.fromstring(text).text_content().split())
        except Exception:
            pass
    return text


def _item_position(item):
    position = item.get("position", [float("inf")])
    if isinstance(position, (list, tuple)) and position:
        position = position[0]
    return position if isinstance(position, (int, float)) else float("inf")


def _prediction_order_context(pred_dir):
    pred_paths = sorted(Path(pred_dir).glob("*.md")) + sorted(
        Path(pred_dir).glob("*.mmd")
    )
    if not pred_paths:
        return {
            "count": 0,
            "text_ranks": [],
            "table_ranks": [],
            "chart_ranks": [],
            "positions": [],
            "records": [],
        }
    parsed = md_tex_filter(pred_paths[0].read_text(encoding="utf-8"))
    text_pool = []
    for category, items in parsed.items():
        if category not in {
            "html_table",
            "latex_table",
            "md2html_table",
            "formula_rescue",
            "chart",
        }:
            text_pool.extend(items)
    text_pool.sort(key=_item_position)
    table_pool = list(parsed.get("html_table", []))
    table_pool.extend(parsed.get("latex_table", []))
    table_pool.extend(parsed.get("md2html_table", []))
    chart_pool = list(parsed.get("chart", []))
    tagged = [("text", index, item) for index, item in enumerate(text_pool)]
    tagged.extend((("table", index, item) for index, item in enumerate(table_pool)))
    tagged.extend((("chart", index, item) for index, item in enumerate(chart_pool)))
    tagged.sort(key=lambda value: (_item_position(value[2]), value[0], value[1]))
    text_ranks = [None] * len(text_pool)
    table_ranks = [None] * len(table_pool)
    chart_ranks = [None] * len(chart_pool)
    rank_pools = {"text": text_ranks, "table": table_ranks, "chart": chart_ranks}
    positions = []
    records = []
    for rank, (kind, local_index, item) in enumerate(tagged):
        rank_pools[kind][local_index] = rank
        positions.append((_item_position(item), rank))
        records.append(
            {
                "category": kind,
                "record": {
                    "pred": item.get("content", "")
                    if kind == "chart"
                    else _prediction_visible_text(item.get("content", "")),
                    "pred_idx": [local_index],
                },
                "ranks": [rank],
            }
        )
    return {
        "count": len(tagged),
        "text_ranks": text_ranks,
        "table_ranks": table_ranks,
        "chart_ranks": chart_ranks,
        "positions": positions,
        "records": records,
    }


def _record_prediction_ranks(record, category, order_context):
    pool = order_context[
        f"{category}_ranks" if category in {"table", "chart"} else "text_ranks"
    ]
    indices = record.get("pred_idx", [])
    if not isinstance(indices, list):
        indices = [indices]
    ranks = [
        pool[index]
        for index in indices
        if isinstance(index, int)
        and 0 <= index < len(pool)
        and (pool[index] is not None)
    ]
    if ranks:
        return sorted(set(ranks))
    pred_positions = _match_position_values(record.get("pred_position"))
    for position in pred_positions:
        if order_context["positions"]:
            ranks.append(
                min(
                    order_context["positions"],
                    key=lambda value: abs(value[0] - position),
                )[1]
            )
    return sorted(set(ranks))


def _longest_common_substring_length(first, second):
    """Compute longest common contiguous substring length in linear time."""
    transitions = [{}]
    links = [-1]
    lengths = [0]
    last = 0
    for char in first:
        current = len(transitions)
        transitions.append({})
        lengths.append(lengths[last] + 1)
        links.append(0)
        parent = last
        while parent >= 0 and char not in transitions[parent]:
            transitions[parent][char] = current
            parent = links[parent]
        if parent >= 0:
            target = transitions[parent][char]
            if lengths[parent] + 1 == lengths[target]:
                links[current] = target
            else:
                clone = len(transitions)
                transitions.append(transitions[target].copy())
                lengths.append(lengths[parent] + 1)
                links.append(links[target])
                while parent >= 0 and transitions[parent].get(char) == target:
                    transitions[parent][char] = clone
                    parent = links[parent]
                links[target] = links[current] = clone
        last = current
    state = matched = longest = 0
    for char in second:
        while state and char not in transitions[state]:
            state = links[state]
            matched = lengths[state]
        if char in transitions[state]:
            state = transitions[state][char]
            matched += 1
            longest = max(longest, matched)
        else:
            state = matched = 0
    return longest


def _evidence_contiguous_recall(norm_evidence, norm_candidate):
    """Fraction of normalized evidence covered by one contiguous candidate span."""
    norm_evidence = str(norm_evidence or "")
    norm_candidate = str(norm_candidate or "")
    if not norm_evidence or not norm_candidate:
        return 0.0
    return _longest_common_substring_length(norm_evidence, norm_candidate) / len(
        norm_evidence
    )


def _normalize_evidence_match_text(value):
    """Normalize evidence with the same Unicode convention as task scoring."""
    text = str(value)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\\n", "\n")
    text = re.sub("\\s+", " ", text).strip()
    return text.lower()


def _evidence_metrics(gt_json, category_samples, pred_dir):
    pages = json.loads(Path(gt_json).read_text(encoding="utf-8"))
    if not isinstance(pages, list):
        raise ValueError("OmniDocBench GT must be a top-level list of pages")
    matched_records = []
    for category in ("text_block", "display_formula", "table", "chart"):
        samples = category_samples.get(category)
        if samples is not None:
            matched_records.extend(
                ({"category": category, "record": record} for record in samples.samples)
            )
    order_context = _prediction_order_context(pred_dir)
    reading_order_samples = category_samples.get("reading_order")
    gt_order = (
        reading_order_samples.samples[0].get("gt", [])
        if reading_order_samples is not None and reading_order_samples.samples
        else []
    )
    pred_order = (
        reading_order_samples.samples[0].get("pred", [])
        if reading_order_samples is not None and reading_order_samples.samples
        else []
    )
    details = []
    for page in pages:
        blocks = {
            item.get("anno_id"): item
            for item in page.get("layout_dets", [])
            if isinstance(item, dict)
        }
        for evidence in page.get("extra", {}).get("evidence", []):
            anno_ids = evidence.get("anno_ids") or [evidence.get("anno_id")]
            anno_ids = [anno_id for anno_id in anno_ids if anno_id in blocks]
            evidence_blocks = [blocks[anno_id] for anno_id in anno_ids]
            target_orders = sorted(
                (
                    block["order"]
                    for block in evidence_blocks
                    if isinstance(block.get("order"), (int, float))
                )
            )
            records = []
            for tagged_record in matched_records:
                record = tagged_record["record"]
                record_orders = _match_position_values(record.get("gt_position"))
                if not set(target_orders).intersection(record_orders):
                    continue
                ranks = _record_prediction_ranks(
                    record, tagged_record["category"], order_context
                )
                records.append({**tagged_record, "ranks": ranks})
            records.sort(key=lambda tagged: min(tagged["ranks"] or [float("inf")]))
            matched_parts = [
                _prediction_visible_text(
                    tagged["record"].get("pred", ""), tagged["category"]
                )
                for tagged in records
                if tagged["record"].get("pred")
            ]
            matched_text = " ".join((part for part in matched_parts if part))
            evidence_text = str(evidence.get("text", ""))
            norm_evidence = _normalize_evidence_match_text(evidence_text)
            norm_prediction = _normalize_evidence_match_text(matched_text)
            exact_contain = float(
                bool(norm_evidence) and norm_evidence in norm_prediction
            )
            score = _evidence_contiguous_recall(norm_evidence, norm_prediction)
            gt_span_ranks = sorted(
                (gt_order.index(order) for order in target_orders if order in gt_order)
            )
            evidence_order_distances = []
            evidence_pred_ranks = []
            order_count = len(gt_order)
            gt_evidence_order_usable = (
                bool(evidence_blocks)
                and len(target_orders) == len(evidence_blocks)
                and bool(order_count)
                and all(
                    (
                        evidence_block_id in gt_order
                        for evidence_block_id in target_orders
                    )
                )
            )
            if gt_evidence_order_usable:
                for evidence_block_id in target_orders:
                    if not score > 0.3 or evidence_block_id not in pred_order:
                        evidence_order_distances.append(1.0)
                        evidence_pred_ranks.append(None)
                        continue
                    gt_rank = gt_order.index(evidence_block_id)
                    pred_rank = pred_order.index(evidence_block_id)
                    evidence_pred_ranks.append(pred_rank)
                    evidence_order_distances.append(
                        abs(pred_rank - gt_rank) / order_count
                    )
            reading_order_distance = (
                sum(evidence_order_distances) / len(evidence_order_distances)
                if evidence_order_distances
                else float("nan")
            )
            valid_pred_ranks = [
                rank for rank in evidence_pred_ranks if rank is not None
            ]
            gt_center = (
                sum(gt_span_ranks) / len(gt_span_ranks) if gt_span_ranks else None
            )
            pred_center = (
                sum(valid_pred_ranks) / len(valid_pred_ranks)
                if valid_pred_ranks
                else None
            )
            gt_relative = (
                gt_center / order_count
                if gt_center is not None and order_count
                else None
            )
            pred_relative = (
                pred_center / order_count
                if pred_center is not None and order_count
                else None
            )
            details.append(
                {
                    "evidence_idx": evidence.get("evidence_idx"),
                    "evidence_dom_idx": evidence.get("evidence_dom_idx"),
                    "gt_anno_id": anno_ids[0] if anno_ids else None,
                    "gt_anno_ids": anno_ids,
                    "gt_order": target_orders[0] if target_orders else None,
                    "gt_orders": target_orders,
                    "gt_category_type": evidence_blocks[0].get("category_type")
                    if evidence_blocks
                    else None,
                    "gt_category_types": [
                        block.get("category_type") for block in evidence_blocks
                    ],
                    "evidence_text": evidence_text,
                    "matched_pred_indices": [
                        tagged["record"].get("pred_idx", []) for tagged in records
                    ],
                    "matched_pred_categories": [
                        tagged["category"] for tagged in records
                    ],
                    "matched_pred_text": matched_text,
                    "normalized_evidence_text": norm_evidence,
                    "normalized_matched_pred_text": norm_prediction,
                    "exact_contain": exact_contain,
                    "best_sequence_matched_text": matched_text,
                    "normalized_best_sequence_matched_text": norm_prediction,
                    "sequence_match_scope": "matched_gt_blocks",
                    "sequence_match_score": score,
                    "contiguous_recall": score,
                    "gt_reading_order_rank": gt_center,
                    "gt_reading_order_span_ranks": gt_span_ranks,
                    "gt_reading_order_count": len(gt_order),
                    "gt_has_evidence_reading_order": gt_evidence_order_usable,
                    "gt_relative_position": gt_relative,
                    "evidence_pred_span_ranks": evidence_pred_ranks,
                    "pred_reading_order_count": len(pred_order),
                    "pred_span_center": pred_center,
                    "pred_relative_position": pred_relative,
                    "per_block_reading_order_distances": evidence_order_distances,
                    "reading_order_distance": reading_order_distance,
                }
            )
    average = (
        sum((item["sequence_match_score"] for item in details)) / len(details)
        if details
        else float("nan")
    )
    all_evidence_orders_usable = bool(details) and all(
        (item["gt_has_evidence_reading_order"] for item in details)
    )
    reading_order_distance_average = (
        sum((item["reading_order_distance"] for item in details)) / len(details)
        if all_evidence_orders_usable
        else float("nan")
    )
    exact_contain_average = (
        sum((item["exact_contain"] for item in details)) / len(details)
        if details
        else float("nan")
    )
    return (average, reading_order_distance_average, exact_contain_average, details)


def _requested_pair_metrics(metric_names):
    requested = list(metric_names or SUPPORTED_MARKDOWN_METRICS)
    unknown = sorted(set(requested) - set(SUPPORTED_MARKDOWN_METRICS))
    if unknown:
        raise ValueError(f"unsupported Markdown metrics: {', '.join(unknown)}")
    return requested


def _gt_presence_flags(gt_json, category_samples):
    """Return GT-side availability flags for optional metric groups."""
    text_samples = category_samples.get("text_block")
    table_samples = category_samples.get("table")
    chart_samples = category_samples.get("chart")
    reading_order_samples = category_samples.get("reading_order")
    reading_order_rows = (
        reading_order_samples.samples if reading_order_samples is not None else []
    )
    gt_reading_order_block_count = max(
        (
            len(sample.get("gt") or [])
            for sample in reading_order_rows
            if isinstance(sample, dict)
        ),
        default=0,
    )
    pages = json.loads(Path(gt_json).read_text(encoding="utf-8"))
    if isinstance(pages, dict):
        pages = [pages]
    return {
        "gt_has_text_block": bool(text_samples is not None and text_samples.samples),
        "gt_has_table": bool(table_samples is not None and table_samples.samples),
        "gt_has_chart": bool(chart_samples is not None and chart_samples.samples),
        "gt_has_reading_order": gt_reading_order_block_count >= 2,
        "gt_has_evidence": any(
            (
                isinstance(page, dict) and bool(page.get("extra", {}).get("evidence"))
                for page in pages
            )
        ),
    }
