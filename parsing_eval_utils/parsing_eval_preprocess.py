"""FRBench parsing evaluation utilities, adapted from OmniDocBench.

Upstream: opendatalab/OmniDocBench @ 193627ae9e97d89188468ed1ee3b7a856ff76044.
Modified for standalone Parquet evaluation: retained only benchmark dependencies,
removed unused metrics/visualization/legacy entrypoints, retained work artifacts.
See ../LICENSE and ../THIRD_PARTY_NOTICES.md for attribution and modifications.
"""

from __future__ import annotations
import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from parsing_eval_utils.parsing_eval_chart import (
    protect_chart_blocks,
    resolve_chart_positions,
)
import html
import shutil
import subprocess
import tempfile
import unicodedata
from bs4 import BeautifulSoup, NavigableString
from collections import defaultdict

formula_pattern = re.compile(
    "\\\\\\[.*?\\\\\\]|\\\\\\(.*?\\\\\\)|\\$\\$.*?\\$\\$|\\$.*?\\$", re.DOTALL
)
_ENV_RE = re.compile("\\\\(begin|end)\\{([^{}]+)\\}")
_LEFT_RE = re.compile("\\\\left\\b")
_RIGHT_RE = re.compile("\\\\right\\b")
_INLINE_OPEN_RE = re.compile("\\\\\\(")
_INLINE_CLOSE_RE = re.compile("\\\\\\)")
_DISPLAY_OPEN_RE = re.compile("\\\\\\[")
_DISPLAY_CLOSE_RE = re.compile("\\\\\\]")
_UNESCAPED_DOLLAR_RE = re.compile("(?<!\\\\)\\$")
_LATEX_SIGNAL_RE = re.compile("\\\\[A-Za-z]+|[_^{}$]|\\\\[\\[\\]()]]|&|%|#")
_NATURAL_WORD_RE = re.compile("[A-Za-z]{3,}")
_LATEX_COMMAND_RE = re.compile("\\\\[A-Za-z]+")
_LATEX_TIMEOUT_CONTEXT = ContextVar("latex_timeout_context", default=None)


def _get_latex_timeout_context():
    context = _LATEX_TIMEOUT_CONTEXT.get()
    if not context:
        return {}
    return dict(context)


@contextmanager
def latex_timeout_context(img_name=None, pred_path=None):
    current = _get_latex_timeout_context()
    if img_name is not None:
        current["img_name"] = img_name
    if pred_path is not None:
        current["pred_path"] = pred_path
    token = _LATEX_TIMEOUT_CONTEXT.set(current)
    try:
        yield
    finally:
        _LATEX_TIMEOUT_CONTEXT.reset(token)


def looks_like_plaintext_formula_noise(line):
    stripped = str(line or "").strip()
    if len(stripped) < 32:
        return False
    signal_count = len(_LATEX_SIGNAL_RE.findall(stripped))
    word_count = len(_NATURAL_WORD_RE.findall(stripped))
    if signal_count > 2:
        return False
    if (
        "{" in stripped
        or "}" in stripped
        or "$" in stripped
        or ("^" in stripped)
        or ("_" in stripped)
    ):
        return False
    if any(
        (
            token in stripped
            for token in [
                "\\frac",
                "\\sqrt",
                "\\left",
                "\\right",
                "\\begin",
                "\\end",
                "\\sum",
                "\\int",
                "\\alpha",
                "\\beta",
            ]
        )
    ):
        return False
    return word_count >= 6 and stripped.count(" ") >= 5


def looks_like_weak_latex_input(line, latex_type="formula"):
    stripped = str(line or "").strip()
    if not stripped:
        return True
    if stripped in {"\\", "\\\\"}:
        return True
    command_hits = len(_LATEX_COMMAND_RE.findall(stripped))
    word_hits = len(_NATURAL_WORD_RE.findall(stripped))
    backslash_hits = stripped.count("\\")
    math_signal_hits = sum((ch in "{}$^_=&%#" for ch in stripped))
    if (
        stripped.endswith("\\")
        and (not stripped.endswith("\\\\"))
        and (command_hits == 0)
    ):
        return True
    if backslash_hits > 0 and command_hits == 0 and (math_signal_hits == 0):
        return True
    if (
        latex_type in {"formula", "inline", "display"}
        and word_hits >= 2
        and (command_hits == 0)
        and (math_signal_hits <= 1)
    ):
        return True
    if (
        latex_type in {"formula", "inline", "display"}
        and word_hits >= 4
        and (command_hits <= 1)
        and (math_signal_hits <= 2)
    ):
        return True
    return False


def _read_int_env(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return int(default)


def braces_balanced(line):
    depth = 0
    idx = 0
    while idx < len(line):
        ch = line[idx]
        if ch == "\\" and idx + 1 < len(line) and (line[idx + 1] in "{}[]()"):
            idx += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        idx += 1
    return depth == 0


def env_balanced(line):
    stack = []
    for match in _ENV_RE.finditer(line):
        kind, name = (match.group(1), match.group(2))
        if kind == "begin":
            stack.append(name)
            continue
        if not stack or stack[-1] != name:
            return False
        stack.pop()
    return not stack


def _math_delims_balanced(line):
    if len(_INLINE_OPEN_RE.findall(line)) != len(_INLINE_CLOSE_RE.findall(line)):
        return False
    if len(_DISPLAY_OPEN_RE.findall(line)) != len(_DISPLAY_CLOSE_RE.findall(line)):
        return False
    dollar_count = len(_UNESCAPED_DOLLAR_RE.findall(line))
    if dollar_count % 2 != 0:
        return False
    return True


def _left_right_balanced(line):
    return len(_LEFT_RE.findall(line)) == len(_RIGHT_RE.findall(line))


def likely_bad_latex(line, latex_type="formula"):
    stripped = str(line or "").strip()
    if not stripped:
        return (False, "")
    max_len = _read_int_env("PARSING_EVAL_MAX_LATEX_INPUT_LEN", 8000)
    if max_len > 0 and len(stripped) > max_len:
        return (True, f"too_long:{len(stripped)}")
    if not braces_balanced(stripped):
        return (True, "unbalanced_braces")
    if not env_balanced(stripped):
        return (True, "unbalanced_env")
    if latex_type in {"formula", "inline", "display"}:
        if not _left_right_balanced(stripped):
            return (True, "unbalanced_left_right")
        if not _math_delims_balanced(stripped):
            return (True, "unbalanced_math_delims")
    return (False, "")


def _text_clean_string(input_string):
    input_string = str(input_string or "")
    input_string = (
        input_string.replace("\\t", "")
        .replace("\\n", "")
        .replace("\t", "")
        .replace("\n", "")
        .replace("/t", "")
        .replace("/n", "")
        .replace(" ", "")
        .replace("✓", "✔")
        .replace("√", "✔")
        .replace("-", "—")
        .replace("∼", "～")
        .replace("Ø", "∅")
    )
    input_string = re.sub("_{4,}", "____", input_string)
    input_string = re.sub(" {4,}", "    ", input_string)
    return input_string


def remove_math_font(latex):
    filter_list = [
        "\\mathbf",
        "\\mathrm",
        "\\mathnormal",
        "\\mathit",
        "\\mathbb",
        "\\mathcal",
        "\\mathscr",
        "\\mathfrak",
        "\\mathsf",
        "\\mathtt",
        "\\textbf",
        "\\textit",
    ]
    for filter_text in filter_list:
        latex = latex.replace(filter_text, "")
    return latex


_RULE_UNWRAP_COMMANDS = (
    "text",
    "textrm",
    "textnormal",
    "textbf",
    "textit",
    "mathrm",
    "mathbf",
    "mathnormal",
    "mathit",
    "mathbb",
    "mathcal",
    "mathscr",
    "mathfrak",
    "mathsf",
    "mathtt",
    "operatorname",
    "boxed",
)
_RULE_SYMBOL_COMMANDS = {
    "checkmark": "✔",
    "rightarrow": "→",
    "leftarrow": "←",
    "leftrightarrow": "↔",
    "times": "×",
    "cdot": "·",
    "pm": "±",
    "leq": "≤",
    "geq": "≥",
    "neq": "≠",
    "approx": "≈",
    "infty": "∞",
}


def _rule_based_latex_to_text(latex):
    """Convert lightweight OCR LaTeX deterministically, without subprocesses."""
    text = str(latex or "").strip()
    delimiter_pairs = (("\\[", "\\]"), ("\\(", "\\)"), ("$$", "$$"), ("$", "$"))
    changed = True
    while changed:
        changed = False
        stripped = text.strip()
        for opening, closing in delimiter_pairs:
            if (
                len(stripped) >= len(opening) + len(closing)
                and stripped.startswith(opening)
                and stripped.endswith(closing)
            ):
                text = stripped[len(opening) : -len(closing)].strip()
                changed = True
                break
    text = re.sub("\\\\(?:left|right)\\b", "", text)
    text = re.sub("\\\\hline\\b", " ", text)
    text = re.sub("\\\\rule\\s*\\{[^{}]*\\}\\s*\\{[^{}]*\\}", " ", text)
    unwrap_pattern = re.compile(
        "\\\\(?:" + "|".join(_RULE_UNWRAP_COMMANDS) + ")\\s*\\{([^{}]*)\\}"
    )
    for _ in range(16):
        updated = unwrap_pattern.sub("\\1", text)
        if updated == text:
            break
        text = updated
    fraction_pattern = re.compile("\\\\(?:d?frac)\\s*\\{([^{}]*)\\}\\s*\\{([^{}]*)\\}")
    sqrt_pattern = re.compile("\\\\sqrt\\s*\\{([^{}]*)\\}")
    for _ in range(8):
        updated = fraction_pattern.sub("\\1/\\2", text)
        updated = sqrt_pattern.sub("√(\\1)", updated)
        if updated == text:
            break
        text = updated
    text = re.sub("[_^]\\s*\\{\\s*([^{}]*?)\\s*\\}", "\\1", text)
    text = re.sub("[_^]\\s*([A-Za-z0-9+\\-])", "\\1", text)
    escaped_symbols = {
        "\\%": "%",
        "\\&": "&",
        "\\#": "#",
        "\\_": "_",
        "\\$": "$",
        "\\{": "{",
        "\\}": "}",
    }
    for source, replacement in escaped_symbols.items():
        text = text.replace(source, replacement)
    for command, replacement in _RULE_SYMBOL_COMMANDS.items():
        text = re.sub(f"\\\\{command}\\b", replacement, text)
    text = re.sub("\\\\(?:,|;|:|!|quad\\b|qquad\\b)", " ", text)
    text = re.sub("\\\\(?:begin|end)\\s*\\{[^{}]+\\}", " ", text)
    text = re.sub("\\s+", " ", text).strip()
    return re.sub("\\s+([%,.;:!?])", "\\1", text)


def _latex_to_text_with_timeout(latex, timeout=None):
    return _rule_based_latex_to_text(latex)


def safe_latex_to_text(latex, timeout=None, fallback=None, latex_type="formula"):
    stripped = str(latex or "").strip()
    if not stripped:
        return "" if fallback is None else fallback
    disable_flag = (
        str(os.getenv("PARSING_EVAL_DISABLE_LATEX_TO_TEXT", "")).strip().lower()
    )
    if disable_flag in {"1", "true", "yes", "on"}:
        return stripped if fallback is None else fallback
    if (
        "\\" not in stripped
        and "{" not in stripped
        and ("}" not in stripped)
        and ("$" not in stripped)
    ):
        return stripped
    if looks_like_plaintext_formula_noise(stripped):
        return stripped if fallback is None else fallback
    if looks_like_weak_latex_input(stripped, latex_type=latex_type):
        return stripped if fallback is None else fallback
    is_bad, _ = likely_bad_latex(stripped, latex_type=latex_type)
    if is_bad:
        return stripped if fallback is None else fallback
    text = _latex_to_text_with_timeout(stripped, timeout=timeout)
    if text is None:
        return stripped if fallback is None else fallback
    return text


def latex2unicode(latex):
    latex = str(latex or "").strip()
    if latex.startswith(("\\(", "\\[")):
        latex = latex[2:]
    if latex.endswith(("\\)", "\\]")):
        latex = latex[:-2]
    latex = latex.strip("$")
    latex = remove_math_font(latex)
    latex = (
        latex.replace("\\checkmark", "✔")
        .replace("\\pm", "±")
        .replace("\\alpha", "α")
        .replace("\\beta", "β")
        .replace("\\gama", "γ")
        .replace("\\gamma", "γ")
        .replace("\\mu", "μ")
        .replace("\\lambda", "λ")
        .replace("\\theta", "θ")
        .replace("\\eta", "η")
        .replace("\\pi", "π")
        .replace("\\rho", "ρ")
        .replace("\\sigma", "σ")
        .replace("\\omega", "ω")
        .replace("\\delta", "δ")
        .replace("∼", "～")
        .replace("-", "—")
        .replace("Ø", "∅")
    )
    unicode_text = safe_latex_to_text(latex, fallback=latex, latex_type="formula")
    unicode_text = unicode_text.replace(" ", "")
    unicode_text = unicode_text.replace("\xa0", "")
    return unicode_text


def text_post_process(text):
    text = str(text or "")
    parts = []
    last_end = 0
    for match in formula_pattern.finditer(text):
        parts.append(_text_clean_string(text[last_end : match.start()]))
        parts.append(latex2unicode(text[match.start() : match.end()]))
        last_end = match.end()
    parts.append(_text_clean_string(text[last_end:]))
    return "".join(parts)


def remove_markdown_fences(content):
    content = re.sub("^```markdown\\n?", "", content, flags=re.MULTILINE)
    content = re.sub("^```html\\n?", "", content, flags=re.MULTILINE)
    content = re.sub("^```latex\\n?", "", content, flags=re.MULTILINE)
    content = re.sub("```\\n?$", "", content, flags=re.MULTILINE)
    return content


def replace_repeated_chars(input_str):
    input_str = re.sub("_{4,}", "____", input_str)
    input_str = re.sub(" {4,}", "    ", input_str)
    return input_str


CIRCLED_UNICODE_MAP = {chr(9312 + i): str(i + 1) for i in range(20)}
TEXTCIRCLED_CMD_RE = re.compile("\\\\textcircled\\s*\\{\\s*([^{}]+?)\\s*\\}")


def _data_read_float_env(name, default):
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return float(default)


def replace_textcircle(text):
    """将圆圈数字/字母和 	extcircled{...} 统一归一化为其内部字符，避免文本匹配时一边变成普通字符、一边保留圈号。"""
    if text is None:
        return text
    text = str(text)
    text = TEXTCIRCLED_CMD_RE.sub(lambda m: m.group(1).strip(), text)
    return "".join((CIRCLED_UNICODE_MAP.get(char, char) for char in text))


def _should_skip_inline_textblock_formula(latex_text):
    latex_text = str(latex_text or "").strip()
    if not latex_text:
        return False
    if len(latex_text) > 128:
        return True
    complex_tokens = (
        "\\begin{",
        "\\end{",
        "\\array",
        "\\matrix",
        "\\tabular",
        "\\cases",
        "\\align",
        "\\\\",
        "&",
    )
    if any((token in latex_text for token in complex_tokens)):
        return True
    if latex_text.count("{") != latex_text.count("}"):
        return True
    return False


def textblock2unicode(text):
    text = replace_textcircle(text)
    inline_matches = inline_reg.finditer(text)
    removal_positions = []
    for match in inline_matches:
        position = [match.start(), match.end()]
        content = match.group(1) if match.group(1) is not None else match.group(2)
        clean_content = re.sub("\\\\([\\\\_&%^])", "", content)
        try:
            if any((char in clean_content for char in "\\^_")):
                if clean_content.endswith("\\"):
                    clean_content += " "
                if _should_skip_inline_textblock_formula(clean_content):
                    continue
                unicode_content = safe_latex_to_text(
                    clean_content, fallback=clean_content, latex_type="formula"
                )
                removal_positions.append((position[0], position[1], unicode_content))
        except:
            continue
    for start, end, unicode_content in sorted(removal_positions, reverse=True):
        text = text[:start] + unicode_content.strip() + text[end:]
    return text


def strip_formula_delimiters(text):
    if not isinstance(text, str):
        return ""
    text = text.strip().strip("\n")
    delimiter_pairs = [("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")]
    changed = True
    while text and changed:
        changed = False
        for left, right in delimiter_pairs:
            if (
                text.startswith(left)
                and text.endswith(right)
                and (len(text) >= len(left) + len(right))
            ):
                text = text[len(left) : len(text) - len(right)].strip()
                changed = True
                break
    return text


def _strip_command_with_balanced_group(text, command):
    text = str(text or "")
    token = f"{command}" + "{"
    while True:
        start = text.find(token)
        if start < 0:
            break
        index = start + len(token)
        depth = 1
        while index < len(text) and depth > 0:
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
            index += 1
        if depth == 0:
            text = text[:start] + text[index:]
        else:
            text = text[:start] + text[start + len(command) :]
            break
    return text


def _strip_command_with_optional_star_and_balanced_group(text, command):
    text = str(text or "")
    search_from = 0
    while True:
        start = text.find(command, search_from)
        if start < 0:
            break
        index = start + len(command)
        if index < len(text) and text[index].isalpha():
            search_from = index
            continue
        while index < len(text) and text[index].isspace():
            index += 1
        if index < len(text) and text[index] == "*":
            index += 1
            while index < len(text) and text[index].isspace():
                index += 1
        if index >= len(text) or text[index] != "{":
            search_from = start + len(command)
            continue
        index += 1
        depth = 1
        while index < len(text) and depth > 0:
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
            index += 1
        if depth == 0:
            text = text[:start] + text[index:]
            search_from = start
        else:
            text = text[:start] + text[start + len(command) :]
            search_from = start
    return text


def strip_formula_tags(text):
    text = str(text or "")
    if not text:
        return ""
    text = _strip_command_with_optional_star_and_balanced_group(text, "\\tag")
    text = text.replace("\\notag", "")
    text = text.replace("\\nonumber", "")
    return text


def formula_to_text(text):
    text = replace_textcircle(text)
    text = strip_formula_delimiters(text)
    text = strip_formula_tags(text)
    try:
        return safe_latex_to_text(text, fallback=text, latex_type="formula")
    except Exception:
        return text


def normalized_formula(text):
    text = replace_textcircle(text)
    filter_list = [
        "\\mathbf",
        "\\mathrm",
        "\\mathnormal",
        "\\mathit",
        "\\mathbb",
        "\\mathcal",
        "\\mathscr",
        "\\mathfrak",
        "\\mathsf",
        "\\mathtt",
        "\\textbf",
        "\\text",
        "\\boldmath",
        "\\boldsymbol",
        "\\operatorname",
        "\\bm",
        "\\symbfit",
        "\\mathbfcal",
        "\\symbf",
        "\\scriptscriptstyle",
        "\\notag",
        "\\setlength",
        "\\coloneqq",
        "\\space",
        "\\thickspace",
        "\\thinspace",
        "\\medspace",
        "\\nobreakspace",
        "\\negmedspace",
        "\\quad",
        "\\qquad",
        "\\enspace",
        "\\substackw",
        " ",
        "$$",
        "\\left",
        "\\right",
        "\\displaystyle",
        "\\text",
    ]
    text = strip_formula_delimiters(text)
    text = strip_formula_tags(text)
    pattern = re.compile("\\\\\\[(.+?)(?<!\\\\)\\\\\\]|\\\\\\((.+?)(?<!\\\\)\\\\\\)")
    match = pattern.search(text)
    if match:
        text = (match.group(1) or match.group(2) or "").strip()
    text = _strip_command_with_balanced_group(text, "\\phantom")
    text = re.sub("\\\\[!,;:]", "", text)
    text = re.sub("(?<!\\\\)&", "", text)
    text = text.replace("\\mid", "|")
    text = text.replace("\\vert", "|")
    text = text.replace("\\{", "")
    text = text.replace("\\}", "")
    text = text.replace("~", "")
    hspace_pattern = re.compile("\\\\hspace\\{.*?\\}")
    text = hspace_pattern.sub("", text)
    begin_pattern = re.compile("\\\\begin\\{.*?\\}")
    text = begin_pattern.sub("", text)
    end_pattern = re.compile("\\\\end\\{.*?\\}")
    text = end_pattern.sub("", text)
    col_sep = re.compile("\\\\arraycolsep.*?\\}")
    text = col_sep.sub("", text)
    text = re.sub("\\{[lcr| ]+\\}", "", text)
    text = text.strip(".")
    for filter_text in filter_list:
        text = text.replace(filter_text, "")
    simple_group_pattern = re.compile("\\{([A-Za-z0-9.+\\-]+)\\}")
    previous_text = None
    while text != previous_text:
        previous_text = text
        text = simple_group_pattern.sub("\\1", text)
        text = text.replace("{}", "")
        text = re.sub("\\{\\{+", "{", text)
        text = re.sub("}}+", "}", text)
        text = re.sub(
            "\\{([^{}]{1,160})\\}",
            lambda m: (
                m.group(1)
                if any(
                    (
                        token in m.group(1)
                        for token in [
                            "=",
                            "+",
                            "-",
                            "\\\\",
                            "^",
                            "_",
                            "[",
                            "]",
                            "(",
                            ")",
                        ]
                    )
                )
                else m.group(0)
            ),
            text,
        )
    text = text.lower()
    text = re.sub("\\s+", "", text)
    return text


TABLE_LATEX_TEXT_REPLACEMENTS = [
    ("\\checkmark", "√"),
    ("\\checked", "√"),
    ("\\surd", "√"),
    ("\\times", "×"),
    ("\\xmark", "×"),
    ("\\crossmark", "×"),
    ("\\pm", "±"),
    ("\\mp", "∓"),
    ("\\alpha", "α"),
    ("\\beta", "β"),
    ("\\gamma", "γ"),
    ("\\gama", "γ"),
    ("\\mu", "μ"),
    ("\\lambda", "λ"),
    ("\\theta", "θ"),
    ("\\eta", "η"),
    ("\\pi", "π"),
    ("\\rho", "ρ"),
    ("\\sigma", "σ"),
    ("\\omega", "ω"),
    ("\\delta", "δ"),
    ("\\Delta", "Δ"),
    ("\\epsilon", "ε"),
    ("\\varepsilon", "ε"),
    ("\\phi", "φ"),
    ("\\varphi", "φ"),
    ("\\tau", "τ"),
    ("\\partial", "∂"),
    ("\\varnothing", "∅"),
    ("\\emptyset", "∅"),
    ("\\sim", "～"),
]
TABLE_DIRECT_TEXT_REPLACEMENTS = {
    "✓": "√",
    "✔": "√",
    "☑": "√",
    "✅": "√",
    "🗸": "√",
    "✗": "×",
    "✘": "×",
    "✕": "×",
    "✖": "×",
    "☒": "×",
    "❌": "×",
    "╳": "×",
    "⨯": "×",
    "Ø": "∅",
    "∼": "～",
    "〜": "～",
}
TABLE_STANDALONE_TEXT_REPLACEMENTS = {"-": "—", "–": "—", "−": "—", "－": "—", "—": "—"}
TABLE_MATH_WRAPPERS = [("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")]


def _apply_table_symbol_replacements(text):
    text = str(text or "")
    for src, dst in TABLE_LATEX_TEXT_REPLACEMENTS:
        text = text.replace(src, dst)
    for src, dst in TABLE_DIRECT_TEXT_REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = text.replace("\\%", "%")
    text = text.replace("\\#", "#")
    text = text.replace("\\&", "&")
    text = text.replace("\\_", "_")
    return text


def _strip_simple_table_math_wrappers(text):
    text = str(text or "").strip()
    changed = True
    while text and changed:
        changed = False
        for left, right in TABLE_MATH_WRAPPERS:
            if (
                text.startswith(left)
                and text.endswith(right)
                and (len(text) >= len(left) + len(right))
            ):
                inner = text[len(left) : len(text) - len(right)].strip()
                if not inner or len(inner) > 128:
                    continue
                if "<" in inner or ">" in inner:
                    continue
                if inner.count("$") > 0:
                    continue
                text = inner
                changed = True
                break
    return text


def normalize_table_cell_text(text):
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = _apply_table_symbol_replacements(text)
    text = _strip_simple_table_math_wrappers(text)
    text = _apply_table_symbol_replacements(text)
    stripped = text.strip()
    if stripped in TABLE_STANDALONE_TEXT_REPLACEMENTS:
        text = TABLE_STANDALONE_TEXT_REPLACEMENTS[stripped]
    text = re.sub("\\s+", " ", text)
    return text.strip()


def normalize_table_html_cell_text(html_content):
    soup = BeautifulSoup(str(html_content or ""), "html.parser")
    for cell in soup.find_all(["td", "th"]):
        for node in list(cell.descendants):
            if isinstance(node, NavigableString):
                normalized_text = normalize_table_cell_text(str(node))
                if normalized_text != str(node):
                    node.replace_with(normalized_text)
    return str(soup)


def normalized_html_table(text):

    def process_table_html(md_i):

        def _process_table_dom(html_content):
            soup = BeautifulSoup(html_content, "html.parser")
            th_tags = soup.find_all("th")
            for th in th_tags:
                th.name = "td"
            thead_tags = soup.find_all("thead")
            for thead in thead_tags:
                thead.unwrap()
            tbody_tags = soup.find_all("tbody")
            for tbody in tbody_tags:
                tbody.unwrap()
            math_tags = soup.find_all("math")
            for math_tag in math_tags:
                alttext = math_tag.get("alttext", "")
                alttext = f"${alttext}$"
                if alttext:
                    math_tag.replace_with(alttext)
            span_tags = soup.find_all("span")
            for span in span_tags:
                span.unwrap()
            return normalize_table_html_cell_text(str(soup))

        table_res = ""
        table_res_no_space = ""
        if "<table" in md_i.replace(" ", "").replace("'", '"'):
            md_i = _process_table_dom(md_i)
            table_res = html.unescape(md_i).replace("\n", "")
            table_res = unicodedata.normalize("NFKC", table_res).strip()
            pattern = "<table\\b[^>]*>(.*)</table>"
            tables = re.findall(pattern, table_res, re.DOTALL | re.IGNORECASE)
            table_res = "".join(tables)
            table_res = re.sub('( style=".*?")', "", table_res)
            table_res = re.sub('( height=".*?")', "", table_res)
            table_res = re.sub('( width=".*?")', "", table_res)
            table_res = re.sub('( align=".*?")', "", table_res)
            table_res = re.sub('( class=".*?")', "", table_res)
            table_res = re.sub("</?tbody>", "", table_res)
            table_res = re.sub("\\s+", " ", table_res)
            table_res_no_space = (
                '<html><body><table border="1" >'
                + table_res.replace(" ", "")
                + "</table></body></html>"
            )
            table_res_no_space = re.sub('colspan="', ' colspan="', table_res_no_space)
            table_res_no_space = re.sub('rowspan="', ' rowspan="', table_res_no_space)
            table_res_no_space = re.sub('border="', ' border="', table_res_no_space)
            table_res = (
                '<html><body><table border="1" >' + table_res + "</table></body></html>"
            )
        return (table_res, table_res_no_space)

    def clean_table(input_str, flag=True):
        if flag:
            input_str = input_str.replace("<sup>", "").replace("</sup>", "")
            input_str = input_str.replace("<sub>", "").replace("</sub>", "")
            input_str = input_str.replace("<span>", "").replace("</span>", "")
            input_str = input_str.replace("<div>", "").replace("</div>", "")
            input_str = input_str.replace("<p>", "").replace("</p>", "")
            input_str = input_str.replace('<spandata-span-identity="">', "")
            input_str = re.sub("<colgroup>.*?</colgroup>", "", input_str)
        return input_str

    norm_text, _ = process_table_html(text)
    norm_text = clean_table(norm_text)
    return norm_text


def normalized_latex_table(text):

    def latex_template(latex_code):
        template = (
            "\n        \\documentclass[border=20pt]{article}\n        \\usepackage{subcaption}\n        \\usepackage{url}\n        \\usepackage{graphicx}\n        \\usepackage{caption}\n        \\usepackage{multirow}\n        \\usepackage{booktabs}\n        \\usepackage{color}\n        \\usepackage{colortbl}\n        \\usepackage{xcolor,soul,framed}\n        \\usepackage{fontspec}\n        \\usepackage{amsmath,amssymb,mathtools,bm,mathrsfs,textcomp}\n        \\setlength{\\parindent}{0pt}"
            + "\n        \\begin{document}\n        "
            + latex_code
            + "\n        \\end{document}"
        )
        return template

    def process_table_latex(latex_code):
        SPECIAL_STRINGS = [
            ["\\\\vspace\\{.*?\\}", ""],
            ["\\\\hspace\\{.*?\\}", ""],
            ["\\\\rule\\{.*?\\}\\{.*?\\}", ""],
            ["\\\\addlinespace\\[.*?\\]", ""],
            ["\\\\addlinespace", ""],
            ["\\\\renewcommand\\{\\\\arraystretch\\}\\{.*?\\}", ""],
            ["\\\\arraystretch\\{.*?\\}", ""],
            ["\\\\(row|column)?colors?\\{[^}]*\\}(\\{[^}]*\\}){0,2}", ""],
            ["\\\\color\\{.*?\\}", ""],
            ["\\\\textcolor\\{.*?\\}", ""],
            ["\\\\rowcolor(\\[.*?\\])?\\{.*?\\}", ""],
            ["\\\\columncolor(\\[.*?\\])?\\{.*?\\}", ""],
            ["\\\\cellcolor(\\[.*?\\])?\\{.*?\\}", ""],
            ["\\\\colorbox\\{.*?\\}", ""],
            [
                "\\\\(tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge)",
                "",
            ],
            ["\\s+", " "],
            ["\\\\centering", ""],
            ["\\\\begin\\{table\\}\\[.*?\\]", "\\\\begin{table}"],
            ["\t", ""],
            ["@{}", ""],
            ["\\\\toprule(\\[.*?\\])?", "\\\\hline"],
            ["\\\\bottomrule(\\[.*?\\])?", "\\\\hline"],
            ["\\\\midrule(\\[.*?\\])?", "\\\\hline"],
            ["p\\{[^}]*\\}", "l"],
            ["m\\{[^}]*\\}", "c"],
            ["\\\\scalebox\\{[^}]*\\}\\{([^}]*)\\}", "\\1"],
            ["\\\\textbf\\{([^}]*)\\}", "\\1"],
            ["\\\\textit\\{([^}]*)\\}", "\\1"],
            ["\\\\cmidrule(\\[.*?\\])?\\(.*?\\)\\{([0-9]-[0-9])\\}", "\\\\cline{\\2}"],
            ["\\\\hline", ""],
            [
                "\\\\multicolumn\\{1\\}\\{[^}]*\\}\\{((?:[^{}]|(?:\\{[^{}]*\\}))*)\\}",
                "\\1",
            ],
        ]
        pattern = "\\\\begin\\{tabular\\}.*\\\\end\\{tabular\\}"
        matches = re.findall(pattern, latex_code, re.DOTALL)
        latex_code = " ".join(matches)
        for special_str in SPECIAL_STRINGS:
            latex_code = re.sub(f"{special_str[0]}", f"{special_str[1]}", latex_code)
        return latex_code

    def convert_latex_to_html(latex_content):
        latex_content = str(latex_content or "")
        if shutil.which("latexmlc") is None:
            return ""
        is_bad, _ = likely_bad_latex(latex_content, latex_type="table")
        if is_bad:
            return ""
        timeout_sec = _data_read_float_env("PARSING_EVAL_LATEXMLC_TIMEOUT_SEC", 60.0)
        timeout_sec = timeout_sec if timeout_sec > 0 else None
        cache_dir = tempfile.mkdtemp(prefix="omnidoc_latexml_", dir=_latex_work_root())
        tex_path = os.path.join(cache_dir, "table.tex")
        html_path = os.path.join(cache_dir, "table.html")
        log_path = os.path.join(cache_dir, "table.log")
        with open(tex_path, "w") as f:
            f.write(latex_template(latex_content))
        cmd = [
            "latexmlc",
            "--quiet",
            "--nocomments",
            f"--log={log_path}",
            tex_path,
            f"--dest={html_path}",
            "--expire=-1",
            "--whatsin=document",
            "--whatsout=document",
        ]
        try:
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_sec,
            )
            with open(html_path, "r") as f:
                html_content = f.read()
            pattern = "<table\\b[^>]*>(.*)</table>"
            tables = re.findall(pattern, html_content, re.DOTALL | re.IGNORECASE)
            tables = [f"<table>{table}</table>" for table in tables]
            html_content = "\n".join(tables)
        except subprocess.TimeoutExpired:
            logging.warning(
                f"latexmlc exceeded {timeout_sec}s, >>>{latex_content[:120]}...<<<"
            )
            html_content = ""
        except Exception as exc:
            logging.warning(f"latexmlc failed: {exc}, >>>{latex_content[:120]}...<<<")
            html_content = ""
        finally:
            _retain_latex_workdir(cache_dir, ignore_errors=True)
        return html_content

    html_text = convert_latex_to_html(text)
    normlized_tables = normalized_html_table(html_text)
    return normlized_tables


def normalized_table(text, format="html"):
    if format not in ["html", "latex"]:
        raise ValueError("Invalid format: {}".format(format))
    else:
        return globals()["normalized_{}_table".format(format)](text)


def normalized_text(text):
    """Normalize text consistently for matching and edit-distance scoring."""
    text = str(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\\n", "\n")
    text = re.sub("\\s+", " ", text).strip()
    return text.lower()


def textblock_with_norm_formula(text):
    inline_matches = inline_reg.finditer(text)
    removal_positions = []
    for match in inline_matches:
        position = [match.start(), match.end()]
        content = match.group(1) if match.group(1) is not None else match.group(2)
        norm_content = normalized_formula(content)
        removal_positions.append((position[0], position[1], norm_content))
    for start, end, norm_content in sorted(removal_positions, reverse=True):
        text = text[:start] + norm_content.strip() + text[end:]
    return text


def markdown_to_html(markdown_table):
    rows = [row.strip() for row in markdown_table.strip().split("\n")]
    num_columns = len(rows[0].split("|")) - 2
    html_table = "<table>\n  <thead>\n    <tr>\n"
    header_cells = [cell.strip() for cell in rows[0].split("|")[1:-1]]
    for cell in header_cells:
        html_table += f"      <th>{cell}</th>\n"
    html_table += "    </tr>\n  </thead>\n  <tbody>\n"
    for row in rows[2:]:
        cells = [cell.strip() for cell in row.split("|")[1:-1]]
        html_table += "    <tr>\n"
        for cell in cells:
            html_table += f"      <td>{cell}</td>\n"
        html_table += "    </tr>\n"
    html_table += "  </tbody>\n</table>\n"
    return html_table


def find_md_table_mode(line):
    if re.search("-*?:", line) or re.search("---", line) or re.search(":-*?", line):
        return True
    return False


def delete_table_and_body(input_list):
    res = []
    for line in input_list:
        if not re.search("</?t(able|head|body)>", line):
            res.append(line)
    return res


def merge_tables(input_str):
    input_str = re.sub("<!--[\\s\\S]*?-->", "", input_str)
    table_blocks = re.findall("<table>[\\s\\S]*?</table>", input_str)
    output_lines = []
    for block in table_blocks:
        block_lines = block.split("\n")
        for i, line in enumerate(block_lines):
            if "<th>" in line:
                block_lines[i] = line.replace("<th>", "<td>").replace("</th>", "</td>")
        final_tr = delete_table_and_body(block_lines)
        if len(final_tr) > 2:
            output_lines.extend(final_tr)
    merged_output = "<table>\n{}\n</table>".format("\n".join(output_lines))
    return "\n\n" + merged_output + "\n\n"


def replace_table_with_placeholder(input_string):
    lines = input_string.split("\n")
    output_lines = []
    in_table_block = False
    temp_block = ""
    last_line = ""
    org_table_list = []
    in_org_table = False
    for idx, line in enumerate(lines):
        if "<table>" in line:
            in_table_block = True
            temp_block += last_line
        elif in_table_block:
            if not find_md_table_mode(last_line) and "</thead>" not in last_line:
                temp_block += "\n" + last_line
            if "</table>" in last_line:
                if "<table>" not in line:
                    in_table_block = False
                    output_lines.append(merge_tables(temp_block))
                    temp_block = ""
        else:
            output_lines.append(last_line)
        last_line = line
    if last_line:
        if in_table_block or "</table>" in last_line:
            temp_block += "\n" + last_line
            output_lines.append(merge_tables(temp_block))
        else:
            output_lines.append(last_line)
    return "\n".join(output_lines)


def convert_table(input_str):
    output_str = input_str.replace("<table>", '<table border="1" >')
    output_str = output_str.replace("<td>", '<td colspan="1" rowspan="1">')
    return output_str


def convert_markdown_to_html(markdown_content):
    markdown_content = markdown_content.replace("\r", "") + "\n"
    pattern = re.compile("\\|\\s*.*?\\s*\\|\\n", re.DOTALL)
    matches = pattern.findall(markdown_content)
    for match in matches:
        html_table = markdown_to_html(match)
        markdown_content = markdown_content.replace(match, html_table, 1)
    res_html = convert_table(replace_table_with_placeholder(markdown_content))
    return res_html


def _normalize_table_dom(html_content):
    soup = BeautifulSoup(html_content, "html.parser")
    for th in soup.find_all("th"):
        th.name = "td"
    for thead in soup.find_all("thead"):
        thead.unwrap()
    for tbody in soup.find_all("tbody"):
        tbody.unwrap()
    for math_tag in soup.find_all("math"):
        alttext = math_tag.get("alttext", "")
        if alttext:
            math_tag.replace_with(f"${alttext}$")
    for span in soup.find_all("span"):
        span.unwrap()
    return str(soup)


def _clean_table_tags(input_str, flag=True):
    if flag:
        input_str = input_str.replace("<sup>", "").replace("</sup>", "")
        input_str = input_str.replace("<sub>", "").replace("</sub>", "")
        input_str = input_str.replace("<span>", "").replace("</span>", "")
        input_str = input_str.replace("<div>", "").replace("</div>", "")
        input_str = input_str.replace("<p>", "").replace("</p>", "")
        input_str = input_str.replace('<spandata-span-identity="">', "")
        input_str = re.sub("<colgroup>.*?</colgroup>", "", input_str)
    return input_str


def table_structure_post_process(text):
    table_text = str(text or "")
    if "<table" not in table_text.replace(" ", "").replace("'", '"'):
        return ""
    table_text = _normalize_table_dom(table_text)
    table_text = html.unescape(table_text).replace("\n", "")
    table_text = unicodedata.normalize("NFKC", table_text).strip()
    pattern = "<table\\b[^>]*>(.*)</table>"
    tables = re.findall(pattern, table_text, re.DOTALL | re.IGNORECASE)
    table_text = "".join(tables)
    table_text = re.sub('( style=".*?")', "", table_text)
    table_text = re.sub('( height=".*?")', "", table_text)
    table_text = re.sub('( width=".*?")', "", table_text)
    table_text = re.sub('( align=".*?")', "", table_text)
    table_text = re.sub('( class=".*?")', "", table_text)
    table_text = re.sub("</?tbody>", "", table_text)
    table_text = re.sub("\\s+", " ", table_text)
    table_text = (
        '<html><body><table border="1" >' + table_text + "</table></body></html>"
    )
    table_text = _clean_table_tags(table_text)
    return table_text.replace("> ", ">").replace(" </td>", "</td>")


def table_content_post_process(html_text):
    html_text = str(html_text or "")
    if not html_text:
        return html_text
    pattern = "(<td[^>]*>)(.*?)(</td>)"

    def replace_func(match):
        start_tag = match.group(1)
        content = match.group(2)
        end_tag = match.group(3)
        return (
            start_tag + normalize_table_cell_text(text_post_process(content)) + end_tag
        )

    return re.sub(pattern, replace_func, html_text, flags=re.DOTALL)


def table_post_process(table_str):
    table_str = table_structure_post_process(table_str)
    table_str = table_content_post_process(table_str)
    return table_str


def table_to_text_lines(table_str):
    table_html = table_post_process(table_str)
    if not table_html:
        return []
    soup = BeautifulSoup(table_html, "html.parser")
    text_lines = []
    for row in soup.find_all("tr"):
        row_cells = []
        for cell in row.find_all("td"):
            cell_text = normalize_table_cell_text(
                text_post_process(cell.get_text(" ", strip=True))
            )
            if cell_text:
                row_cells.append(cell_text)
        if row_cells:
            text_lines.append(" ".join(row_cells))
    if text_lines:
        return text_lines
    fallback_cells = []
    for cell in soup.find_all("td"):
        cell_text = normalize_table_cell_text(
            text_post_process(cell.get_text(" ", strip=True))
        )
        if cell_text:
            fallback_cells.append(cell_text)
    if fallback_cells:
        return fallback_cells
    fallback_text = normalize_table_cell_text(
        text_post_process(soup.get_text(" ", strip=True))
    )
    return [fallback_text] if fallback_text else []


def extract_tabular(text):
    begin_pattern = "\\\\begin{tabular}"
    end_pattern = "\\\\end{tabular}"
    tabulars = []
    positions = []
    current_pos = 0
    stack = []
    while current_pos < len(text):
        begin_match = re.search(begin_pattern, text[current_pos:])
        end_match = re.search(end_pattern, text[current_pos:])
        if not begin_match and (not end_match):
            break
        if begin_match and (not end_match or begin_match.start() < end_match.start()):
            stack.append(current_pos + begin_match.start())
            current_pos += begin_match.start() + len(end_pattern)
        elif end_match:
            if stack:
                start_pos = stack.pop()
                if not stack:
                    end_pos = current_pos + end_match.start() + len(end_pattern)
                    tabular_code = text[start_pos:end_pos]
                    tabulars.append(tabular_code)
                    positions.append((start_pos, end_pos))
            current_pos += end_match.start() + len(end_pattern)
        else:
            current_pos += 1
    if stack:
        new_start = stack[0] + len(begin_pattern)
        new_tabulars, new_positions = extract_tabular(text[new_start:])
        new_positions = [
            (start + new_start, end + new_start) for start, end in new_positions
        ]
        tabulars.extend(new_tabulars)
        positions.extend(new_positions)
    return (tabulars, positions)


display_reg = re.compile(
    "\\$\\$(.*?)\\$\\$|\\\\\\[(.*?)\\\\\\]|\\$(.*?)\\$|\\\\\\((.*?)\\\\\\)", re.DOTALL
)
inline_reg = re.compile("\\$(.*?)\\$|\\\\\\((.*?)\\\\\\)")
md_table_reg = re.compile("\\|\\s*.*?\\s*\\|\\n", re.DOTALL)
html_table_reg = re.compile("(<table.*?</table>)", re.DOTALL)
img_pattern = "!\\[.*?\\]\\(.*?\\)"
image_reg = re.compile("!\\[(.*?)\\]\\((.*?)\\)")
code_block_reg = re.compile("```(\\w+)\\n(.*?)```", re.DOTALL)
formula_token_reg = re.compile(
    "(\\\\frac|\\\\sqrt|\\\\sum|\\\\int|\\\\prod|\\\\times|\\\\div|\\\\square|\\\\cdots|\\\\left|\\\\right|\\\\approx|\\\\xrightarrow|\\\\rightarrow|\\\\longrightarrow|=|<|>|≤|≥|≈|÷|×|±|∑|∫|√|→|\\^|_|□|△|…|%|/|\\+|-)"
)
cjk_reg = re.compile("[\\u4e00-\\u9fff]")
alpha_word_reg = re.compile("[A-Za-z]{4,}")


def _strip_formula_wrappers_keep_content(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(
        "\\$\\$(.*?)\\$\\$", lambda m: f" {m.group(1)} ", text, flags=re.DOTALL
    )
    text = re.sub(
        "\\\\\\[(.*?)\\\\\\]", lambda m: f" {m.group(1)} ", text, flags=re.DOTALL
    )
    text = re.sub(
        "\\\\\\((.*?)\\\\\\)", lambda m: f" {m.group(1)} ", text, flags=re.DOTALL
    )
    text = re.sub("\\$(.*?)\\$", lambda m: f" {m.group(1)} ", text, flags=re.DOTALL)
    return text


def _formula_like_text(text):
    text = " ".join(str(text or "").split())
    if not text or len(text) > 220:
        return False
    bare_text = _strip_formula_wrappers_keep_content(text)
    compact = re.sub("\\s+", "", bare_text)
    if not compact:
        return False
    operator_hits = len(formula_token_reg.findall(bare_text))
    digit_hits = len(re.findall("\\d", bare_text))
    inline_hits = len(list(inline_reg.finditer(text))) + len(
        list(re.finditer("\\$\\$(.*?)\\$\\$|\\\\\\[(.*?)\\\\\\]", text, re.DOTALL))
    )
    cjk_hits = len(cjk_reg.findall(bare_text))
    alpha_hits = len(alpha_word_reg.findall(bare_text))
    residual = _strip_formula_wrappers_keep_content(text)
    residual = re.sub("(\\\\[A-Za-z]+|[=<>≤≥÷×±∑∫√\\^_□△…%/()+\\-])", " ", residual)
    residual = re.sub("\\d", " ", residual)
    residual = re.sub("\\s+", "", residual)
    if inline_hits > 0 and len(residual) <= 18 and (operator_hits >= 1):
        return True
    if (
        ("□" in bare_text or "\\square" in bare_text)
        and operator_hits >= 1
        and (alpha_hits <= 1)
        and (len(compact) <= 80)
    ):
        return True
    if (
        (
            "\\xrightarrow" in bare_text
            or "\\longrightarrow" in bare_text
            or "→" in bare_text
        )
        and cjk_hits <= 24
        and (len(compact) <= 120)
    ):
        return True
    if (
        operator_hits >= 2
        and digit_hits >= 1
        and (alpha_hits <= 2)
        and (cjk_hits <= 12)
        and (len(compact) <= 100)
    ):
        return True
    if (
        operator_hits >= 3
        and alpha_hits == 0
        and (cjk_hits <= 18)
        and (len(compact) <= 80)
    ):
        return True
    return False


def _sanitize_formula_candidate(text):
    text = " ".join(str(text or "").replace("\u3000", " ").split())
    if not text:
        return ""
    text = _strip_formula_wrappers_keep_content(text)
    replacements = [
        ("……", " \\cdots \\cdots "),
        ("…", " \\cdots "),
        ("×", " \\times "),
        ("÷", " \\div "),
        ("≤", " \\leq "),
        ("≥", " \\geq "),
        ("≠", " \\neq "),
        ("≈", " \\approx "),
        ("□", " \\square "),
        ("△", " \\triangle "),
        ("（", "("),
        ("）", ")"),
        ("［", "["),
        ("］", "]"),
        ("｛", "{"),
        ("｝", "}"),
    ]
    for src, dst in replacements:
        text = text.replace(src, dst)
    arrow_match = re.search(
        "(?P<lhs>.*?)\\\\xrightarrow\\s*\\{(?P<label>[^{}]+)\\}(?P<rhs>.*)", text
    )
    if arrow_match:
        lhs = arrow_match.group("lhs").strip()
        arrow_label = arrow_match.group("label").strip()
        rhs = arrow_match.group("rhs").strip()
        if arrow_label and "\\" not in arrow_label:
            arrow_label = f"\\text{{{arrow_label}}}"
        if rhs.endswith("氧化还原反应"):
            rhs_main = rhs[: -len("氧化还原反应")].strip()
            text = f"{lhs} \\underset{{氧化还原反应}}{{\\xrightarrow{{{arrow_label}}}}} {rhs_main}".strip()
        else:
            text = f"{lhs} \\xrightarrow{{{arrow_label}}} {rhs}".strip()
    text = re.sub("(?<!\\\\)%", "\\\\%", text)
    text = re.sub("(?<!\\\\)&", "\\\\&", text)
    text = re.sub("\\s+", " ", text).strip()
    if not text:
        return ""
    if text.startswith("\\begin{") or text.startswith("$$") or text.startswith("\\["):
        return text
    return "\\[ " + text + " \\]"


def _looks_like_table_formula_cell(text):
    compact_text = " ".join(str(text or "").split())
    if not compact_text or len(compact_text) > 120:
        return False
    if not _formula_like_text(compact_text):
        return False
    digit_hits = len(re.findall("\\d", compact_text))
    fraction_hits = "\\frac" in compact_text or bool(
        re.search("\\d+\\s*/\\s*\\d+", compact_text)
    )
    operator_hits = sum(
        (
            token in compact_text
            for token in [
                "=",
                "+",
                "-",
                "×",
                "÷",
                "/",
                "≈",
                "\\times",
                "\\div",
                "\\approx",
            ]
        )
    )
    if operator_hits < 1:
        return False
    if digit_hits >= 2:
        return True
    return fraction_hits and operator_hits >= 1


def _build_html_table_formula_rescue_items(html_table, table_position):
    rescue_items = []
    try:
        soup = BeautifulSoup(str(html_table or ""), "html.parser")
    except Exception:
        return rescue_items
    pseudo_cursor = max(int(table_position[0]), 0)
    for cell in soup.find_all(["td", "th"]):
        cell_text = " ".join(cell.get_text(separator=" ").split())
        if not _looks_like_table_formula_cell(cell_text):
            continue
        formula_content = _sanitize_formula_candidate(cell_text)
        if not formula_content:
            continue
        cell_start = pseudo_cursor
        cell_end = cell_start + max(len(cell_text), 1)
        rescue_items.append(
            {
                "category_type": "equation_isolated",
                "position": [cell_start, cell_end],
                "content": formula_content,
                "fine_category_type": "table_formula_rescue",
            }
        )
        pseudo_cursor = cell_end + 1
    return rescue_items


def _append_formula_rescue_candidate(pred_all, text, position, fine_category_type):
    if not _formula_like_text(text):
        return
    formula_content = _sanitize_formula_candidate(text)
    if not formula_content:
        return
    category_type = "formula_rescue"
    if "\\xrightarrow" in formula_content or "\\longrightarrow" in formula_content:
        category_type = "equation_isolated"
    pred_all.append(
        {
            "category_type": category_type,
            "position": position,
            "content": formula_content,
            "fine_category_type": fine_category_type,
        }
    )


def _unwrap_formula_envelope(text):
    text = " ".join(str(text or "").split())
    wrappers = (("\\[", "\\]"), ("\\(", "\\)"), ("$$", "$$"), ("$", "$"))
    for left, right in wrappers:
        if (
            text.startswith(left)
            and text.endswith(right)
            and (len(text) >= len(left) + len(right))
        ):
            return (left, right, text[len(left) : len(text) - len(right)].strip())
    return ("", "", text)


def _wrap_formula_envelope(inner_text, left_wrapper, right_wrapper):
    inner_text = str(inner_text or "").strip()
    if not inner_text:
        return ""
    if left_wrapper and right_wrapper:
        return f"{left_wrapper} {inner_text} {right_wrapper}"
    return inner_text


def _latex_fragment_to_plain_text(text):
    text = str(text or "").strip()
    if not text:
        return ""
    try:
        plain_text = safe_latex_to_text(text, fallback=text, latex_type="formula")
    except Exception:
        plain_text = text
    plain_text = plain_text.replace("\xa0", " ")
    plain_text = re.sub("\\s+", " ", plain_text)
    return plain_text.strip()


def _looks_like_equation_caption(text):
    raw_text = str(text or "").strip()
    if not raw_text:
        return False
    plain_text = _latex_fragment_to_plain_text(raw_text)
    if not plain_text:
        return False
    letter_hits = len(re.findall("[A-Za-z]", plain_text))
    word_hits = re.findall("[A-Za-z]{2,}", plain_text)
    math_hits = len(re.findall("(\\\\[A-Za-z]+|[=<>≤≥÷×±∑∫√_^{}])", raw_text))
    digit_hits = len(re.findall("\\d", plain_text))
    if plain_text.startswith("(") and plain_text.endswith(")"):
        plain_core = plain_text[1:-1].strip()
    else:
        plain_core = plain_text
    if re.fullmatch("[0-9IVXivx]+", plain_core.replace(" ", "")):
        return False
    if letter_hits >= 10 and len(word_hits) >= 2 and (math_hits <= 6):
        return True
    if letter_hits >= 14 and digit_hits == 0 and (math_hits <= 3):
        return True
    return False


def _make_equation_margin_text_item(text, position):
    plain_text = _latex_fragment_to_plain_text(text)
    plain_text = plain_text.strip() if plain_text else ""
    if not plain_text:
        return None
    return {
        "category_type": "text_all",
        "position": position,
        "content": plain_text,
        "fine_category_type": "equation_caption",
    }


def _split_display_formula_margin_text(formula_text, position):
    compact_text = " ".join(str(formula_text or "").split())
    if not compact_text:
        return (compact_text, [])
    left_wrapper, right_wrapper, inner_text = _unwrap_formula_envelope(compact_text)
    if not inner_text:
        return (compact_text, [])
    extra_items = []
    working_text = inner_text
    leading_number_pattern = re.compile(
        "^\\s*(?P<prefix>(?:\\\\left\\(\\s*[0-9IVXivx]+\\s*\\\\right\\)|\\(\\s*[0-9IVXivx]+\\s*\\)))\\s*(?:(?:\\\\qquad|\\\\quad|\\\\enspace|\\\\,|\\\\;|\\\\:)\\s*)*"
    )
    leading_match = leading_number_pattern.match(working_text)
    if leading_match:
        prefix_raw = leading_match.group("prefix").strip()
        prefix_end = min(position[1], position[0] + max(len(prefix_raw), 1))
        prefix_item = _make_equation_margin_text_item(
            prefix_raw, [position[0], prefix_end]
        )
        if prefix_item:
            extra_items.append(prefix_item)
        working_text = working_text[leading_match.end() :].strip()
    trailing_patterns = [
        re.compile(
            "(?P<sep>(?:\\\\qquad|\\\\quad|\\\\enspace|\\\\,|\\\\;|\\\\:)\\s*)(?P<caption>\\\\text\\s*\\{[^{}]*\\}\\.?)\\s*$"
        ),
        re.compile(
            "(?P<sep>(?:\\\\qquad|\\\\quad|\\\\enspace|\\\\,|\\\\;|\\\\:)\\s*)(?P<caption>\\([^)]*[A-Za-z][^)]*\\)\\.?)\\s*$"
        ),
    ]
    while working_text:
        matched = False
        for trailing_pattern in trailing_patterns:
            trailing_match = trailing_pattern.search(working_text)
            if not trailing_match:
                continue
            caption_raw = trailing_match.group("caption").strip()
            if not _looks_like_equation_caption(caption_raw):
                continue
            caption_start = max(position[0], position[1] - max(len(caption_raw), 1))
            caption_item = _make_equation_margin_text_item(
                caption_raw, [caption_start, position[1]]
            )
            if caption_item:
                extra_items.append(caption_item)
            working_text = working_text[: trailing_match.start("sep")].rstrip()
            matched = True
            break
        if not matched:
            break
    working_text = re.sub(
        "(?:(?:\\\\qquad|\\\\quad|\\\\enspace|\\\\,|\\\\;|\\\\:)\\s*)+$",
        "",
        working_text,
    ).strip()
    if not working_text:
        return (compact_text, [])
    return (
        _wrap_formula_envelope(working_text, left_wrapper, right_wrapper),
        extra_items,
    )


def _should_split_display_formula_margin_text():
    flag = (
        str(
            os.environ.get(
                "PARSING_EVAL_FORMULA_MARGIN_SPLIT",
                os.environ.get("FORMULA_MARGIN_SPLIT", "0"),
            )
        )
        .strip()
        .lower()
    )
    return flag not in {"0", "false", "off", "no"}


def _has_display_formula_margin_text(single_line):
    compact_text = " ".join(str(single_line or "").split())
    if not compact_text:
        return False
    _, _, inner_text = _unwrap_formula_envelope(compact_text)
    if not inner_text:
        return False
    leading_number_pattern = re.compile(
        "^\\s*(?:\\\\left\\(\\s*[0-9IVXivx]+\\s*\\\\right\\)|\\(\\s*[0-9IVXivx]+\\s*\\))\\s*(?:(?:\\\\qquad|\\\\quad|\\\\enspace|\\\\,|\\\\;|\\\\:)\\s*)*"
    )
    if leading_number_pattern.match(inner_text):
        return True
    trailing_patterns = [
        re.compile(
            "(?P<sep>(?:\\\\qquad|\\\\quad|\\\\enspace|\\\\,|\\\\;|\\\\:)\\s*)(?P<caption>\\\\text\\s*\\{[^{}]*\\}\\.?)\\s*$"
        ),
        re.compile(
            "(?P<sep>(?:\\\\qquad|\\\\quad|\\\\enspace|\\\\,|\\\\;|\\\\:)\\s*)(?P<caption>\\([^)]*[A-Za-z][^)]*\\)\\.?)\\s*$"
        ),
    ]
    for trailing_pattern in trailing_patterns:
        trailing_match = trailing_pattern.search(inner_text)
        if trailing_match and _looks_like_equation_caption(
            trailing_match.group("caption")
        ):
            return True
    return False


def _looks_like_compound_arithmetic_formula(segment_text):
    compact_text = " ".join(str(segment_text or "").split())
    if not compact_text or len(compact_text) > 160:
        return False
    if "\\begin{" in compact_text or "\\end{" in compact_text:
        return False
    if re.search(
        "\\\\(mathbf|left|right|cdot|lambda|Gamma|varGamma|text|matrix|pmatrix|bmatrix)",
        compact_text,
    ):
        return False
    digit_hits = len(re.findall("\\d", compact_text))
    fraction_hits = "\\frac" in compact_text or bool(
        re.search("\\d+\\s*/\\s*\\d+", compact_text)
    )
    relation_hits = sum(
        (
            token in compact_text
            for token in [
                "=",
                "\\approx",
                "≈",
                "\\neq",
                "≠",
                "\\leq",
                "≤",
                "\\geq",
                "≥",
            ]
        )
    )
    if relation_hits < 1:
        return False
    if digit_hits >= 2:
        return True
    return fraction_hits and relation_hits >= 1


def _split_compound_display_formula(single_line, position):
    compact_text = " ".join(str(single_line or "").split())
    if not compact_text:
        return []
    left_wrapper, right_wrapper, inner_text = _unwrap_formula_envelope(compact_text)
    if not inner_text or ("\\quad" not in inner_text and "\\qquad" not in inner_text):
        return []
    segments = [
        segment.strip()
        for segment in re.split("\\s*(?:\\\\qquad|\\\\quad)\\s*", inner_text)
        if segment.strip()
    ]
    if len(segments) <= 1:
        return []
    if not all(
        (_looks_like_compound_arithmetic_formula(segment) for segment in segments)
    ):
        return []
    items = []
    total_span = max(position[1] - position[0], len(segments))
    per_span = max(total_span // len(segments), 1)
    for idx, segment in enumerate(segments):
        segment_start = position[0] + idx * per_span
        segment_end = (
            position[1]
            if idx == len(segments) - 1
            else min(position[1], segment_start + per_span)
        )
        items.append(
            {
                "category_type": "equation_isolated",
                "position": [segment_start, segment_end],
                "content": _wrap_formula_envelope(segment, left_wrapper, right_wrapper),
            }
        )
    return items


def _append_display_formula_item(
    pred_all, single_line, position, fine_category_type=None
):
    if _should_split_display_formula_margin_text() or _has_display_formula_margin_text(
        single_line
    ):
        normalized_formula, extra_items = _split_display_formula_margin_text(
            single_line, position
        )
    else:
        normalized_formula, extra_items = (single_line, [])
    split_items = _split_compound_display_formula(normalized_formula, position)
    if split_items:
        for split_item in split_items:
            if fine_category_type:
                split_item["fine_category_type"] = fine_category_type
            pred_all.append(split_item)
    else:
        formula_item = {
            "category_type": "equation_isolated",
            "position": position,
            "content": normalized_formula,
        }
        if fine_category_type:
            formula_item["fine_category_type"] = fine_category_type
        pred_all.append(formula_item)
    pred_all.extend(extra_items)


def _normalize_html_text_fragment(text):
    if not isinstance(text, str):
        return text
    stripped_text = text.strip()
    if not stripped_text:
        return stripped_text
    lowered_text = stripped_text.lower()
    if "<table" in lowered_text:
        return stripped_text
    if not re.match("^<(div|dir)\\b", stripped_text, flags=re.IGNORECASE):
        return stripped_text
    soup = BeautifulSoup(stripped_text, "html.parser")
    for removable_tag in soup.find_all(["style", "script"]):
        removable_tag.decompose()
    for inline_tag in soup.find_all(
        ["span", "font", "b", "strong", "i", "em", "u", "a", "sup", "sub"]
    ):
        inline_tag.unwrap()
    for br_tag in soup.find_all("br"):
        br_tag.replace_with("\n")
    for block_tag in soup.find_all(["div", "dir", "p", "li"]):
        if not block_tag.contents or block_tag.contents[-1] != "\n":
            block_tag.append("\n")
    extracted_text = soup.get_text(separator="")
    extracted_text = extracted_text.replace("\xa0", " ")
    extracted_text = re.sub("[ \t]*\\n[ \t]*", "\n", extracted_text)
    extracted_lines = [
        line.strip() for line in extracted_text.split("\n") if line.strip()
    ]
    normalized_text = "\n".join(extracted_lines).strip()
    return normalized_text or stripped_text


def _looks_like_image_description_block(text):
    compact_text = " ".join(str(text or "").split()).strip().lower()
    if len(compact_text) < 24:
        return False
    prefixes = (
        "the image ",
        "the image displays",
        "the figure ",
        "the figure shows",
        "the diagram ",
        "diagram:",
        "[diagram:",
        "[image:",
        "qr code ",
    )
    return any((compact_text.startswith(prefix) for prefix in prefixes))


def _strip_inline_formula_delimiters(text):
    text = re.sub(
        "\\\\\\((.*?)\\\\\\)", lambda m: m.group(1), str(text or ""), flags=re.DOTALL
    )
    text = re.sub("\\$(.*?)\\$", lambda m: m.group(1), text, flags=re.DOTALL)
    return text


def _suppress_formula_delimiters_in_image_descriptions(content):
    blocks = re.split("(\\n\\s*\\n)", str(content or ""))
    for idx in range(0, len(blocks), 2):
        block = blocks[idx]
        if not _looks_like_image_description_block(block):
            continue
        blocks[idx] = _strip_inline_formula_delimiters(block)
    return "".join(blocks)


def _should_drop_short_inline_formula_item(item):
    if item.get("category_type") != "equation_isolated":
        return False
    if item.get("fine_category_type") != "equation_inline":
        return False
    raw_formula = str(item.get("content", "") or "").strip()
    if not raw_formula:
        return False
    core_text = _strip_formula_wrappers_keep_content(raw_formula)
    compact_text = re.sub("\\s+", "", core_text)
    if compact_text.startswith("\\xrightarrow") or compact_text.startswith(
        "\\longrightarrow"
    ):
        return True
    if not compact_text or len(compact_text) > 24:
        return False
    strong_math_tokens = [
        "=",
        "<",
        ">",
        "≤",
        "≥",
        "≈",
        "≠",
        "^",
        "+",
        "-",
        "/",
        "\\cdot",
        "\\frac",
        "\\sqrt",
        "\\sum",
        "\\int",
        "\\times",
        "\\div",
        "\\approx",
        "\\neq",
        "\\leq",
        "\\geq",
        "\\xrightarrow",
        "\\longrightarrow",
    ]
    if any((token in core_text for token in strong_math_tokens)):
        return False
    plain_text = _latex_fragment_to_plain_text(raw_formula)
    plain_compact = re.sub("\\s+", "", plain_text)
    label_text = compact_text if compact_text else plain_compact
    if not label_text:
        return False
    if re.fullmatch("[A-Za-z0-9._,-]+", label_text):
        return True
    if re.fullmatch("[A-Za-z][A-Za-z0-9_.,-]*", label_text):
        return True
    if re.fullmatch("[A-Za-z0-9]+Oy", label_text):
        return True
    if re.fullmatch("[ΓγλμνxyzuvwMNOabcABC0-9._,-]+", label_text):
        return True
    return False


def md_tex_filter(content):
    """
    Input: 1 page md or tex content - String
    Output: text, display, inline, table, title, code - list
    """
    content, chart_candidates = protect_chart_blocks(content)
    image_formula_rescue = []
    for match in image_reg.finditer(content):
        alt_text = (match.group(1) or "").strip()
        _append_formula_rescue_candidate(
            image_formula_rescue,
            alt_text,
            [match.start(), match.end()],
            "image_formula",
        )
    content = re.sub(img_pattern, lambda m: " " * len(m.group(0)), content)
    content = remove_markdown_fences(content)
    content = replace_repeated_chars(content)
    content = (
        content.replace("<html>", "")
        .replace("</html>", "")
        .replace("<body>", "")
        .replace("</body>", "")
    )
    content = _suppress_formula_delimiters_in_image_descriptions(content)
    content, chart_items = resolve_chart_positions(content, chart_candidates)
    pred_all = list(chart_items)
    pred_all.extend(image_formula_rescue)
    latex_table_array, table_positions = extract_tex_table(content)
    for latex_table, position in zip(latex_table_array, table_positions):
        position = [position[0], position[0] + len(latex_table)]
        if shutil.which("latexmlc") is None:
            content = (
                content[: position[0]]
                + " " * (position[1] - position[0])
                + content[position[1] :]
            )
            continue
        normalized_html = normalized_latex_table(latex_table)
        pred_all.append(
            {
                "category_type": "html_table" if normalized_html else "latex_table",
                "position": position,
                "content": normalized_html if normalized_html else latex_table,
                "fine_category_type": "latex2html_table"
                if normalized_html
                else "latex_table",
            }
        )
        content = (
            content[: position[0]]
            + " " * (position[1] - position[0])
            + content[position[1] :]
        )
    html_table_array, table_positions = extract_html_table(content)
    for html_table, position in zip(html_table_array, table_positions):
        position = [position[0], position[0] + len(html_table)]
        pred_all.append(
            {"category_type": "html_table", "position": position, "content": html_table}
        )
        pred_all.extend(_build_html_table_formula_rescue_items(html_table, position))
        content = (
            content[: position[0]]
            + " " * (position[1] - position[0])
            + content[position[1] :]
        )
    display_matches = display_reg.finditer(content)
    content_copy = content
    for match in display_matches:
        matched = match.group(0)
        if matched:
            single_line = " ".join(matched.strip().split("\n"))
            position = [match.start(), match.end()]
            dollar_pattern = re.compile(
                "\\$\\$(.*?)\\$\\$|\\$(.*?)\\$|\\\\\\((.*?)\\\\\\)", re.DOTALL
            )
            sub_match = dollar_pattern.search(single_line)
            if sub_match is None:
                content = (
                    content[: position[0]]
                    + " " * (position[1] - position[0])
                    + content[position[1] :]
                )
                _append_display_formula_item(pred_all, single_line, position)
            elif sub_match.group(1):
                single_line = re.sub(dollar_pattern, "\\\\[\\1\\\\]", single_line)
                content = (
                    content[: position[0]]
                    + " " * (position[1] - position[0])
                    + content[position[1] :]
                )
                _append_display_formula_item(pred_all, single_line, position)
            else:
                single_line = re.sub(dollar_pattern, "\\\\[\\2\\3\\\\]", single_line)
                _append_display_formula_item(
                    pred_all,
                    single_line,
                    position,
                    fine_category_type="equation_inline",
                )
    md_table_mathces = md_table_reg.findall(content + "\n")
    if len(md_table_mathces) >= 2:
        content = convert_markdown_to_html(content)
        html_table_matches = html_table_reg.finditer(content)
        if html_table_matches:
            for match in html_table_matches:
                matched = match.group(0)
                position = [match.start(), match.end()]
                content = (
                    content[: position[0]]
                    + " " * (position[1] - position[0])
                    + content[position[1] :]
                )
                pred_all.append(
                    {
                        "category_type": "html_table",
                        "position": position,
                        "content": matched.strip(),
                        "fine_category_type": "md2html_table",
                    }
                )
                pred_all.extend(
                    _build_html_table_formula_rescue_items(matched.strip(), position)
                )
    code_matches = code_block_reg.finditer(content)
    if code_matches:
        for match in code_matches:
            position = [match.start(), match.end()]
            language = match.group(1)
            code = match.group(2).strip()
            content = (
                content[: position[0]]
                + " " * (position[1] - position[0])
                + content[position[1] :]
            )
            pred_all.append(
                {
                    "category_type": "text_all",
                    "position": position,
                    "content": code,
                    "language": language,
                    "fine_category_type": "code",
                }
            )
    content = re.sub("\\\\title\\{(.*?)\\}", "\\1", content)
    content = re.sub(
        "\\\\title\\s*\\{\\s*(.*?)\\s*\\}", "\\1", content, flags=re.DOTALL
    )
    content = re.sub("\\\\text\\s*\\{\\s*(.*?)\\s*\\}", "\\1", content, flags=re.DOTALL)
    content = re.sub("\\\\section\\*?\\{(.*?)\\}", "\\1", content)
    content = re.sub(
        "\\\\section\\*?\\{\\s*(.*?)\\s*\\}", "\\1", content, flags=re.DOTALL
    )
    delimiter = "\n\n" if "\n\n" in content else "\n"
    res = content.split(delimiter)
    content_position = 0
    for text in res:
        leading_space = len(text) - len(text.lstrip()) if chart_items else 0
        position = [content_position + leading_space, content_position + len(text)]
        content_position += len(text) + (len(delimiter) if chart_items else 0)
        text = text.strip()
        text = text.strip("\n")
        text = "\n".join([_.strip() for _ in text.split("\n") if _.strip()])
        text = _normalize_html_text_fragment(text)
        if text:
            text = text.strip()
            if text:
                pred_all.append(
                    {
                        "category_type": "text_all",
                        "position": position,
                        "content": text,
                        "fine_category_type": "text_block",
                    }
                )
                _append_formula_rescue_candidate(
                    pred_all, text, position, "text_formula"
                )
    pred_dataset = defaultdict(list)
    pred_all = sorted(pred_all, key=lambda x: x["position"][0])
    for item in pred_all:
        if _should_drop_short_inline_formula_item(item):
            continue
        pred_dataset[item["category_type"]].append(item)
    return pred_dataset


def extract_tex_table(content):
    tables = []
    tables_positions = []
    pattern = "\\\\begin{table}(.*?)\\\\end{table}"
    for match in re.finditer(pattern, content, re.DOTALL):
        start_pos = match.start()
        end_pos = match.end()
        table_content = match.group(0)
        tables.append(table_content)
        tables_positions.append((start_pos, end_pos))
        content = content[:start_pos] + " " * (end_pos - start_pos) + content[end_pos:]
    tabulars, tabular_positions = extract_tabular(content)
    all_tables = tables + tabulars
    all_positions = tables_positions + tabular_positions
    all_result = sorted(
        [[pos, table] for pos, table in zip(all_positions, all_tables)],
        key=lambda x: x[0][0],
    )
    all_tables = [x[1] for x in all_result]
    all_positions = [x[0] for x in all_result]
    return (all_tables, all_positions)


def extract_html_table(text):
    begin_pattern = "<table(?:[^>]*)>"
    end_pattern = "</table>"
    tabulars = []
    positions = []
    current_pos = 0
    stack = []
    while current_pos < len(text):
        begin_match = re.search(begin_pattern, text[current_pos:])
        end_match = re.search(end_pattern, text[current_pos:])
        if not begin_match and (not end_match):
            break
        if begin_match and (not end_match or begin_match.start() < end_match.start()):
            stack.append(current_pos + begin_match.start())
            current_pos += begin_match.start() + len(end_pattern)
        elif end_match:
            if stack:
                start_pos = stack.pop()
                if not stack:
                    end_pos = current_pos + end_match.start() + len(end_pattern)
                    tabular_code = text[start_pos:end_pos]
                    tabulars.append(tabular_code)
                    positions.append((start_pos, end_pos))
            current_pos += end_match.start() + len(end_pattern)
        else:
            current_pos += 1
    if stack:
        new_start = stack[0] + len(begin_pattern)
        new_tabulars, new_positions = extract_html_table(text[new_start:])
        new_positions = [
            (start + new_start, end + new_start) for start, end in new_positions
        ]
        tabulars.extend(new_tabulars)
        positions.extend(new_positions)
    return (tabulars, positions)


def read_md_file(filepath):
    with open(filepath, "r", encoding="utf-8") as file:
        content = file.read()
    return content


def _latex_work_root():
    root = os.path.join(
        os.environ.get("PARSING_EVAL_WORK_DIR", "eval_parquet_work"), "latex"
    )
    os.makedirs(root, exist_ok=True)
    return root


def _retain_latex_workdir(path, **kwargs):
    """Retain conversion inputs and diagnostics alongside parsing intermediates."""
    return None
