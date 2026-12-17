# TEDS: Copyright 2020 IBM. Licensed under Apache-2.0.
"""FRBench parsing evaluation utilities, adapted from OmniDocBench.

Upstream: opendatalab/OmniDocBench @ 193627ae9e97d89188468ed1ee3b7a856ff76044.
Modified for standalone Parquet evaluation: retained only benchmark dependencies,
removed unused metrics/visualization/legacy entrypoints, retained work artifacts.
See ../LICENSE and ../THIRD_PARTY_NOTICES.md for attribution and modifications.
"""

from __future__ import annotations
import ast
import json
import re


class ChartPairs(list):
    """Ordered key-value pairs; unlike dict, duplicate keys are retained."""

    def __repr__(self):
        return "{" + ", ".join((f"{key!r}: {value!r}" for key, value in self)) + "}"

    __str__ = __repr__


def _pairs_items(value):
    return list(value) if isinstance(value, ChartPairs) else list(value.items())


def _ast_pairs(node):
    if isinstance(node, ast.Dict):
        return ChartPairs(
            [(_ast_pairs(k), _ast_pairs(v)) for k, v in zip(node.keys, node.values)]
        )
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_ast_pairs(v) for v in node.elts]
    if isinstance(node, ast.Constant):
        return node.value
    return ast.literal_eval(node)


def parse_chart_pairs(value):
    """Parse chart literals while retaining duplicate keys and order."""
    if isinstance(value, ChartPairs):
        return value
    if isinstance(value, dict):
        return ChartPairs([(k, parse_chart_pairs(v)) for k, v in value.items()])
    if not isinstance(value, str):
        return None
    value = value.strip()
    fence = re.fullmatch(
        "```(?:python|py|json|chart)?\\s*\\n(.*?)\\n?```", value, re.S | re.I
    )
    if fence:
        value = fence.group(1).strip()
    value = re.sub("^\\w+\\s*=\\s*", "", value, count=1)
    try:
        result = _ast_pairs(ast.parse(value, mode="eval").body)
        return result if isinstance(result, ChartPairs) else None
    except (ValueError, SyntaxError, TypeError, RecursionError):
        try:
            result = json.loads(value, object_pairs_hook=ChartPairs)
            return result if isinstance(result, ChartPairs) else None
        except (ValueError, TypeError, RecursionError):
            return None


def parse_chart_dict(value):
    """Parse a literal dictionary, never execute prediction code."""
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    value = value.strip()
    fence = re.fullmatch(
        "```(?:python|py|json|chart)?\\s*\\n(.*?)\\n?```", value, re.S | re.I
    )
    if fence:
        value = fence.group(1).strip()
    value = re.sub("^\\w+\\s*=\\s*", "", value, count=1)
    for parser in (ast.literal_eval, json.loads):
        try:
            result = parser(value)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            continue
        if isinstance(result, dict):
            return result
    return None


def chart_dict_to_html(data):
    """Byte-for-byte equivalent to OCRBench v2's ``dict_to_html``."""
    result = "<html><body><table>\n"
    for key, value in _pairs_items(data):
        if not isinstance(value, str):
            value = str(value)
        result += f"  <tr><td>{key}</td><td>{' '.join(value)}</td></tr>\n"
    return result + "</table></body></html>"


def _chart_value_node_count(value):
    """Count every values leaf, including leaves whose value is None."""
    if isinstance(value, (dict, ChartPairs)):
        return sum((_chart_value_node_count(item) for _, item in _pairs_items(value)))
    if isinstance(value, (list, tuple)):
        return sum((_chart_value_node_count(item) for item in value))
    return 1


def _chart_value_text(value):
    text = value if isinstance(value, str) else str(value)
    return text.replace("None", "")


def _chart_text_similarity(first, second):
    import Levenshtein

    first = _chart_value_text(first)
    second = _chart_value_text(second)
    return 1.0 - Levenshtein.distance(first, second) / max(len(first), len(second), 1)


def _chart_row_alignment(gt_rows, pred_rows):
    """Align top-level rows in order, allowing missing/extra rows."""
    n, m = (len(gt_rows), len(pred_rows))
    gap = 3.0
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0], back[i][0] = (dp[i - 1][0] + gap, "D")
    for j in range(1, m + 1):
        dp[0][j], back[0][j] = (dp[0][j - 1] + gap, "I")
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            substitute = (
                dp[i - 1][j - 1]
                + (1.0 - _chart_text_similarity(gt_rows[i - 1][0], pred_rows[j - 1][0]))
                + (1.0 - _chart_text_similarity(gt_rows[i - 1][1], pred_rows[j - 1][1]))
            )
            options = [
                (substitute, "M"),
                (dp[i - 1][j] + gap, "D"),
                (dp[i][j - 1] + gap, "I"),
            ]
            dp[i][j], back[i][j] = min(options, key=lambda item: item[0])
    aligned = []
    i, j = (n, m)
    while i or j:
        if back[i][j] == "M":
            aligned.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif back[i][j] == "D":
            aligned.append((i - 1, None))
            i -= 1
        else:
            aligned.append((None, j - 1))
            j -= 1
    return list(reversed(aligned))


def weighted_chart_score(pred, gt):
    """GT-node-weighted chart score requested for MY parsing.

    Metadata fields always contribute one node, including when their GT value
    is ``None``.
    Every leaf under ``values`` contributes one node, including ``None``.
    Node similarity uses value text only; key-name similarity is excluded.
    """
    gt_data, pred_data = (parse_chart_pairs(gt), parse_chart_pairs(pred))
    if not gt_data or not pred_data:
        return (0.0, "missing_or_invalid_prediction")
    gt_rows, pred_rows = (_pairs_items(gt_data), _pairs_items(pred_data))
    pred_for_gt = {
        i: j
        for i, j in _chart_row_alignment(gt_rows, pred_rows)
        if i is not None and j is not None
    }
    total = score_sum = 0.0
    for index, (key, value) in enumerate(gt_rows):
        weight = _chart_value_node_count(value) if key == "values" else 1
        total += weight
        pred_index = pred_for_gt.get(index)
        node_score = (
            _chart_text_similarity(value, pred_rows[pred_index][1])
            if pred_index is not None
            else 0.0
        )
        score_sum += weight * node_score
    return (score_sum / total if total else 0.0, None)


def chart_visible_text(value):
    """Read dictionary keys/values in order, without Python punctuation.

    This is the chart equivalent of stripping a table's HTML for evidence.
    Schema field names are not image text; real labels/series names are.
    """
    data = parse_chart_pairs(value)
    if not data:
        return ""
    parts = []

    def visit(obj):
        if isinstance(obj, (dict, ChartPairs)):
            for key, val in _pairs_items(obj):
                if str(key) != "None":
                    parts.append(str(key))
                visit(val)
        elif isinstance(obj, (list, tuple)):
            for val in obj:
                visit(val)
        elif obj is not None and str(obj) != "None":
            parts.append(str(obj))

    for key, val in _pairs_items(data):
        if key not in {"title", "source", "x_title", "y_title", "values"}:
            if str(key) != "None":
                parts.append(str(key))
        visit(val)
    return " ".join(parts)


def chart_from_block(block):
    for field in ("python_dict", "chart_data", "text", "content"):
        data = parse_chart_pairs(block.get(field))
        if data:
            return data
    raise ValueError(f"Invalid chart GT dictionary: anno_id={block.get('anno_id')}")


def _looks_like_chart(data, raw):
    if isinstance(data, dict):
        if {
            "values",
            "x_title",
            "y_title",
            "chart_type",
            "series",
            "xAxis",
            "yAxis",
        } & data.keys():
            return True
        if isinstance(data.get("data"), list) and any(
            (isinstance(v, dict) for v in data["data"])
        ):
            return True
        return any((isinstance(v, dict) for v in data.values()))
    return bool(re.search("[\"'](?:values|x_title|y_title)[\"']\\s*:", raw))


def _dict_spans(text):
    """Outermost balanced braces, respecting quotes, escapes and comments."""
    start = None
    depth = 0
    quote = None
    comment = False
    i = 0
    while i < len(text):
        char = text[i]
        if start is None:
            if char == "{":
                start, depth = (i, 1)
            i += 1
            continue
        if comment:
            comment = char != "\n"
        elif quote:
            if char == "\\":
                i += 2
                continue
            if text.startswith(quote, i):
                i += len(quote)
                quote = None
                continue
        elif char in "\"'":
            quote = char * 3 if text.startswith(char * 3, i) else char
            i += len(quote)
            continue
        elif char == "#":
            comment = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                yield (start, i + 1)
                start = None
        i += 1
    if start is not None:
        yield (start, len(text))


def protect_chart_blocks(content):
    """Extract charts before Markdown cleanup can change literal contents.

    Temporary markers survive the preprocessor's fence/space cleanup. Positions
    are resolved afterwards, in exactly the same coordinate system as tables.
    Invalid chart-looking dictionaries are masked too, and score zero.
    """
    outer_markdown = re.fullmatch(
        "\\s*```markdown[^\\n]*\\n(.*)\\n```\\s*", content, re.S | re.I
    )
    if outer_markdown:
        content = outer_markdown.group(1)
    spans = []
    fence_re = re.compile(
        "^```([^\\n]*)\\n(.*?)(?:^```[ \\t]*(?=\\n|$)|\\Z)", re.M | re.S
    )
    fenced = []
    for match in fence_re.finditer(content):
        fenced.append(match.span())
        language, body = (match.group(1).strip().lower(), match.group(2).strip())
        data = parse_chart_dict(body)
        if language in {"", "python", "py", "json", "chart"} and (
            _looks_like_chart(data, body) or language == "chart" or data == {}
        ):
            spans.append((match.start(), match.end(), body, data))
    exclusions = fenced + [
        m.span() for m in re.finditer("<table\\b.*?</table\\s*>", content, re.I | re.S)
    ]
    scan = list(content)
    for start, end in exclusions:
        scan[start:end] = " " * (end - start)
    scan = "".join(scan)
    for start, end in _dict_spans(scan):
        raw = content[start:end]
        data = parse_chart_dict(raw)
        if not _looks_like_chart(data, raw):
            continue
        prefix = re.search("(?:^|\\n)[ \\t]*\\w+[ \\t]*=[ \\t]*$", content[:start])
        if prefix:
            start = prefix.start() + (
                1 if content[prefix.start() :].startswith("\n") else 0
            )
        spans.append((start, end, raw, data))
    spans.sort()
    prefix = "\x00CHART_BLOCK_"
    while prefix in content:
        prefix += "_"
    charts, pieces, cursor = ([], [], 0)
    for index, (start, end, raw, data) in enumerate(spans):
        token = f"{prefix}{index}\x00"
        pieces.extend((content[cursor:start], token))
        charts.append(
            {
                "category_type": "chart",
                "content": raw,
                "chart_data": data,
                "_token": token,
            }
        )
        cursor = end
    pieces.append(content[cursor:])
    return ("".join(pieces), charts)


def resolve_chart_positions(content, charts):
    result = []
    for original in charts:
        item = dict(original)
        token = item.pop("_token")
        start = content.index(token)
        end = start + len(token)
        item["position"] = [start, end]
        result.append(item)
        content = content[:start] + " " * len(token) + content[end:]
    return (content, result)


def match_chart_blocks(gt_items, pred_items, img_name):
    """Like tables: one-to-one minimum edit-cost matching, GT-side averaging."""
    import Levenshtein
    from scipy.optimize import linear_sum_assignment

    gt_data = [chart_from_block(b) for b in gt_items]
    pred_data = [parse_chart_pairs(b.get("content", "")) for b in pred_items]
    gt_text = [chart_visible_text(d) for d in gt_data]
    pred_text = [chart_visible_text(d) for d in pred_data]
    costs = [
        [Levenshtein.distance(g, p) / max(len(g), len(p), 1) for p in pred_text]
        for g in gt_text
    ]
    assignment = {}
    if gt_items and pred_items:
        rows, cols = linear_sum_assignment(costs)
        assignment = dict(zip(map(int, rows), map(int, cols)))
    matches = []
    for gi, block in enumerate(gt_items):
        pi = assignment.get(gi)
        order = block.get("order")
        if order is None:
            position = block.get("position", [""])
            order = (
                position[0]
                if isinstance(position, (list, tuple)) and position
                else position
            )
        matches.append(
            {
                "gt_idx": [gi],
                "pred_idx": [pi if pi is not None else ""],
                "gt": repr(gt_data[gi]),
                "pred": pred_items[pi]["content"] if pi is not None else "",
                "gt_chart": gt_data[gi],
                "pred_chart": pred_data[pi] if pi is not None else None,
                "gt_position": [order],
                "pred_position": pred_items[pi]["position"][0]
                if pi is not None
                else "",
                "gt_category_type": "chart",
                "pred_category_type": "chart" if pi is not None else "",
                "gt_attribute": [block.get("attribute", {})],
                "edit": costs[gi][pi] if pi is not None else 1.0,
                "img_id": img_name,
            }
        )
    return matches


def chart_teds(pred, gt, timeout_sec=None):
    """Return the original OCRBench-v2 dict-to-HTML TEDS score."""
    from parsing_eval_utils.parsing_eval_metrics import _evaluate_teds_pair_with_timeout

    try:
        gt_data, pred_data = (parse_chart_pairs(gt), parse_chart_pairs(pred))
        if not gt_data:
            raise ValueError("chart_teds requires a non-empty GT dictionary")
        if not pred_data:
            return (0.0, "missing_or_invalid_prediction")
        score, _, error = _evaluate_teds_pair_with_timeout(
            chart_dict_to_html(pred_data), chart_dict_to_html(gt_data), timeout_sec
        )
        return (score, error)
    except Exception as exc:
        return (0.0, f"{type(exc).__name__}: {exc}")


def evaluate_chart_matches(samples, timeout_sec=None):
    details = []
    for sample in samples:
        score, error = chart_teds(
            sample.get("pred_chart"), sample["gt_chart"], timeout_sec
        )
        details.append(
            {
                "img_id": sample["img_id"],
                "gt_idx": sample["gt_idx"],
                "pred_idx": sample["pred_idx"],
                "chart_teds": score,
                "error": error,
            }
        )
    return (
        sum((x["chart_teds"] for x in details)) / len(details)
        if details
        else float("nan"),
        details,
    )
