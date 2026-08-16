#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal v2.29 DOCX runner.

The generator process receives one JSON object on stdin:
    {"system": "...", "user": "..."}

It may return either plain rewritten text or JSON:
    {"text": "..."}

The process is started exactly once for every block that rewrite_once() chooses to rewrite.
No retry/candidate loop is implemented here.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from blackbox_rewrite_core import RewritePolicy, rewrite_docx


class SubprocessGenerator:
    def __init__(self, command: str):
        self.argv = shlex.split(command)
        if not self.argv:
            raise ValueError('empty generator command')

    def __call__(self, system_prompt: str, user_text: str) -> str:
        payload = json.dumps(
            {'system': system_prompt, 'user': user_text},
            ensure_ascii=False,
        )
        proc = subprocess.run(
            self.argv,
            input=payload,
            text=True,
            encoding='utf-8',
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f'generator exited with {proc.returncode}: {proc.stderr.strip()}'
            )
        raw = proc.stdout.strip()
        if not raw:
            return ''
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        if isinstance(obj, dict) and isinstance(obj.get('text'), str):
            return obj['text']
        raise RuntimeError('generator JSON response must contain string field "text"')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='Corpus ReWriter v2.29 — one-pass structural DOCX rewrite'
    )
    parser.add_argument('input_docx')
    parser.add_argument('output_docx')
    parser.add_argument(
        '--generator-command',
        required=True,
        help='Command that accepts {system,user} JSON on stdin and prints rewritten text',
    )
    parser.add_argument(
        '--fail-on-invariant',
        action='store_true',
        help='Raise instead of returning source when a hard factual invariant changes',
    )
    args = parser.parse_args(argv)

    source = Path(args.input_docx)
    if not source.is_file():
        parser.error(f'input file not found: {source}')

    policy = RewritePolicy(
        invariant_failure_mode='raise' if args.fail_on_invariant else 'source'
    )
    generator = SubprocessGenerator(args.generator_command)
    rewrite_docx(
        str(source),
        args.output_docx,
        generator,
        policy,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
