#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Corpus ReWriter v2.29 — Black-box structural rewrite core.

Design contract:
- one generation call per semantic block;
- no candidate tournament, style scoring, "humanize" pass or repair rewrite;
- structural rewrite is requested directly in the generation call;
- only hard factual invariants are checked after generation;
- a failed invariant never triggers another rewrite: source text is returned unchanged.

The generation backend is intentionally injected as a callable:
    generate(system_prompt: str, user_text: str) -> str
This keeps the core independent of a specific LLM/vendor and lets the existing
job runner provide whichever backend it already owns.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Callable, Dict, Iterable, List, Tuple


GenerateFn = Callable[[str, str], str]

SYSTEM_PROMPT = """Ты выполняешь один законченный рерайт переданного фрагмента.

Цель — сохранить фактический и логический каркас, но выразить его через другой
синтаксический и композиционный маршрут. Работай с фрагментом целиком, а не
переписывай каждое предложение по отдельности.

Основная механика:
1. Сначала мысленно выдели факты, роли, условия, отрицания, причинность,
   ограничения и последовательности, которые нельзя исказить.
2. Затем выбери ОДИН заметно другой каркас изложения. Предпочтительные операции:
   смена грамматического субъекта; перенос обстоятельства или результата в начало;
   активная/пассивная/безличная перестройка; объединение однотипных коротких
   предложений; разделение перегруженного предложения; устранение повторов через
   новую конструкцию; превращение канцелярской номинализации в действие;
   перестановка независимых фактов.
3. Только после смены каркаса подбирай лексику. Не делай пословную замену
   синонимами и не пытайся заменить каждое слово.

Обязательные ограничения:
- не добавляй факты, причины, оценки, объекты, временные отметки, доступность,
  назначения или объяснения, которых нет в исходнике;
- не меняй числовые значения, даты, проценты, суммы, коды, ссылки, официальные
  названия, специальные термины в кавычках, роли и статусы;
- не меняй смысл отрицаний, "только", "либо...либо", "если", "до/после",
  необходимости, возможности, запрета, исключений и причинно-следственных связей;
- зависимую последовательность действий сохраняй. Независимые факты можно
  переставлять;
- исходный функциональный регистр сохраняй: не делай текст литературным,
  рекламным, разговорным или нарочито академическим;
- не добавляй нейросетевые вводные и общие фразы вроде "следует отметить",
  "важно понимать", "в современном мире", "таким образом", если такой мысли не
  было в исходнике;
- не увеличивай текст ради объема. Умеренное увеличение допустимо только как
  следствие естественной перестройки;
- если фрагмент настолько короткий, что содержательный рерайт потребует
  выдуманных деталей, оставь его без изменений.

Не объясняй преобразования, не давай вариантов, не добавляй заголовок или
комментарий. Верни только готовый переписанный фрагмент."""


@dataclass(frozen=True)
class RewritePolicy:
    # Very small fragments are deliberately allowed to pass through unchanged (T081 behavior).
    minimal_word_count: int = 3
    # On a hard invariant failure we never ask the model to "fix" its own answer.
    invariant_failure_mode: str = "source"  # "source" or "raise"


@dataclass(frozen=True)
class InvariantReport:
    ok: bool
    missing_numbers: Tuple[str, ...] = ()
    added_numbers: Tuple[str, ...] = ()
    missing_quoted_terms: Tuple[str, ...] = ()
    missing_references: Tuple[str, ...] = ()
    missing_codes: Tuple[str, ...] = ()


# Quoted expressions are treated as exact semantic anchors in the diagnostic corpus.
_QUOTED_RE = re.compile(r'«[^»\n]{1,160}»|"[^"\n]{1,160}"')
_REF_RE = re.compile(r'\[\s*\d+\s*\]')
# Codes such as R-17/4, 2.3.1 and status-like technical identifiers.
_CODE_RE = re.compile(
    r'(?<![\wА-Яа-яЁё])(?:[A-ZА-ЯЁ]{1,8}-\d+(?:[./-]\d+)+|\d+(?:\.\d+){2,})(?![\wА-Яа-яЁё])'
)

_NUMBER_WORD_FORMS = {
    'ноль':'0','нуля':'0','нулю':'0','нулем':'0','нулём':'0',
    'один':'1','одна':'1','одно':'1','одного':'1','одной':'1','одному':'1','одним':'1','одну':'1',
    'два':'2','две':'2','двух':'2','двум':'2','двумя':'2',
    'три':'3','трех':'3','трёх':'3','трем':'3','трём':'3','тремя':'3',
    'четыре':'4','четырех':'4','четырёх':'4','четырем':'4','четырём':'4','четырьмя':'4',
    'пять':'5','пяти':'5','пятью':'5',
    'шесть':'6','шести':'6','шестью':'6',
    'семь':'7','семи':'7','семью':'7',
    'восемь':'8','восьми':'8','восемью':'8',
    'девять':'9','девяти':'9','девятью':'9',
    'десять':'10','десяти':'10','десятью':'10',
    'одиннадцать':'11','одиннадцати':'11',
    'двенадцать':'12','двенадцати':'12',
    'тринадцать':'13','тринадцати':'13',
    'четырнадцать':'14','четырнадцати':'14',
    'пятнадцать':'15','пятнадцати':'15',
    'шестнадцать':'16','шестнадцати':'16',
    'семнадцать':'17','семнадцати':'17',
    'восемнадцать':'18','восемнадцати':'18',
    'девятнадцать':'19','девятнадцати':'19',
    'двадцать':'20','двадцати':'20',
}
_NUMBER_WORD_RE = re.compile(
    r'(?<![A-Za-zА-Яа-яЁё])(?:' +
    '|'.join(sorted((re.escape(k) for k in _NUMBER_WORD_FORMS), key=len, reverse=True)) +
    r')(?![A-Za-zА-Яа-яЁё])',
    re.I,
)

# Numeric atoms; punctuation formatting may change (09:00 -> 09,00, 17,6 -> 17.6).
_NUMBER_RE = re.compile(r'(?<![\w])\d+(?:[ \u00A0\u202F]\d{3})*(?:[.,:]\d+)?%?(?![\w])')


def _norm_space(text: str) -> str:
    return re.sub(r'\s+', ' ', text or '').strip()


def _number_signature(token: str) -> str:
    t = token.replace('\u00a0', ' ').replace('\u202f', ' ').strip()
    percent = t.endswith('%')
    if percent:
        t = t[:-1]
    t = t.replace(' ', '')
    # Decimal/time punctuation is allowed to vary in the reference output.
    t = t.replace(',', '.').replace(':', '.')
    # Normalize leading zeroes per numeric component without changing the grouping.
    parts = t.split('.')
    norm_parts = []
    for p in parts:
        if p.isdigit():
            norm_parts.append(str(int(p)) if p else '0')
        else:
            norm_parts.append(p)
    return '.'.join(norm_parts) + ('%' if percent else '')


def extract_invariants(text: str) -> Dict[str, Counter]:
    quoted = Counter(_norm_space(x) for x in _QUOTED_RE.findall(text or ''))
    refs = Counter(re.sub(r'\s+', '', x) for x in _REF_RE.findall(text or ''))
    codes = Counter(x for x in _CODE_RE.findall(text or ''))
    numbers = Counter(_number_signature(x) for x in _NUMBER_RE.findall(text or ''))
    for word in _NUMBER_WORD_RE.findall(text or ''):
        numbers[_NUMBER_WORD_FORMS[word.lower()]] += 1
    return {
        'numbers': numbers,
        'quoted_terms': quoted,
        'references': refs,
        'codes': codes,
    }


def _counter_delta(required: Counter, actual: Counter) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    missing = tuple(sorted((required - actual).elements()))
    added = tuple(sorted((actual - required).elements()))
    return missing, added


def validate_invariants(source: str, candidate: str) -> InvariantReport:
    src = extract_invariants(source)
    dst = extract_invariants(candidate)

    missing_numbers, added_numbers = _counter_delta(src['numbers'], dst['numbers'])
    missing_quoted, _ = _counter_delta(src['quoted_terms'], dst['quoted_terms'])
    missing_refs, _ = _counter_delta(src['references'], dst['references'])
    missing_codes, _ = _counter_delta(src['codes'], dst['codes'])

    # New numeric facts are also a hard failure. We intentionally do not treat new ordinary
    # words as a machine-checkable fact: that decision stays inside the one generation call.
    ok = not (
        missing_numbers or added_numbers or missing_quoted or missing_refs or missing_codes
    )
    return InvariantReport(
        ok=ok,
        missing_numbers=missing_numbers,
        added_numbers=added_numbers,
        missing_quoted_terms=missing_quoted,
        missing_references=missing_refs,
        missing_codes=missing_codes,
    )


def _word_count(text: str) -> int:
    return len(re.findall(r'[A-Za-zА-Яа-яЁё0-9]+', text or ''))


def _clean_model_output(text: str) -> str:
    out = (text or '').strip()
    # Remove only common accidental wrappers; do not run a stylistic cleanup pass.
    if out.startswith('```') and out.endswith('```'):
        lines = out.splitlines()
        if len(lines) >= 3:
            out = '\n'.join(lines[1:-1]).strip()
    for prefix in ('Рерайт:', 'Переписанный текст:', 'Результат:'):
        if out.lower().startswith(prefix.lower()):
            out = out[len(prefix):].lstrip()
            break
    return out.strip()


def rewrite_once(
    source: str,
    generate: GenerateFn,
    policy: RewritePolicy = RewritePolicy(),
) -> str:
    """Rewrite exactly once.

    This function contains no candidate loop and no corrective second call.
    Hard-invariant failure falls back to the source (or raises) immediately.
    """
    source = (source or '').strip()
    if not source:
        return source
    if _word_count(source) <= policy.minimal_word_count:
        return source

    candidate = _clean_model_output(generate(SYSTEM_PROMPT, source))
    if not candidate:
        return source

    report = validate_invariants(source, candidate)
    if not report.ok:
        if policy.invariant_failure_mode == 'raise':
            raise ValueError(f'hard invariant mismatch: {report}')
        return source

    return candidate


def rewrite_blocks(
    blocks: Iterable[str],
    generate: GenerateFn,
    policy: RewritePolicy = RewritePolicy(),
) -> List[str]:
    """Rewrite source blocks independently, once each, preserving their outer order."""
    return [rewrite_once(block, generate, policy) for block in blocks]


def rewrite_docx(
    input_path: str,
    output_path: str,
    generate: GenerateFn,
    policy: RewritePolicy = RewritePolicy(),
) -> str:
    """Minimal DOCX adapter.

    It rewrites complete paragraphs and table-cell paragraphs. Existing paragraph/run
    formatting is retained as far as python-docx allows by putting the rewritten text
    into the first run and clearing the remaining runs. The rewrite decision itself
    remains a single call per non-empty paragraph.
    """
    try:
        from docx import Document
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise RuntimeError('python-docx is required for rewrite_docx()') from exc

    doc = Document(input_path)

    def replace_text(paragraph, value: str) -> None:
        if paragraph.runs:
            paragraph.runs[0].text = value
            for run in paragraph.runs[1:]:
                run.text = ''
        else:
            paragraph.add_run(value)

    seen = set()

    def process_paragraph(paragraph) -> None:
        # python-docx may expose the same paragraph through nested traversal; guard by XML id.
        key = id(paragraph._p)
        if key in seen:
            return
        seen.add(key)
        original = paragraph.text
        if original and original.strip():
            replace_text(paragraph, rewrite_once(original, generate, policy))

    for paragraph in doc.paragraphs:
        process_paragraph(paragraph)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    process_paragraph(paragraph)

    doc.save(output_path)
    return output_path


__all__ = [
    'SYSTEM_PROMPT',
    'RewritePolicy',
    'InvariantReport',
    'extract_invariants',
    'validate_invariants',
    'rewrite_once',
    'rewrite_blocks',
    'rewrite_docx',
]
