"""ArgoCD's Go templating versus every downstream `{{ }}` engine.

An ApplicationSet with `goTemplate: true` renders the whole embedded manifest
as a Go template before External Secrets, Prometheus, Grafana or KServe ever
see it. A `{{ .password }}` meant for External Secrets is, to ArgoCD, a
missing key - and under `goTemplateOptions: ["missingkey=error"]` the
Application is never generated at all.

The escape is a backtick raw string. These tests cover the two ways it goes
wrong: forgetting it, and nesting it. Nesting is the subtle one - it reads as
balanced but Go rejects the template outright with `unexpected "{" in
operand`, which is a *parse* failure, so the whole ApplicationSet dies rather
than one field.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def actions():
    """The lexer out of scripts/verify.py (a hyphen-free import is impossible)."""
    spec = importlib.util.spec_from_file_location("verify", ROOT / "scripts" / "verify.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify"] = module
    spec.loader.exec_module(module)
    return module._go_template_actions


def lex(actions, text):
    return [(action, error) for _, action, error in actions(text)]


def test_plain_action_is_lexed_whole(actions):
    assert lex(actions, "image: {{ .values.image }}") == [("{{ .values.image }}", None)]


def test_raw_string_swallows_its_braces(actions):
    """The whole escape is ONE action - the inner braces are not actions."""
    assert lex(actions, "p: {{ `{{ .password }}` }}") == [("{{ `{{ .password }}` }}", None)]


def test_one_raw_string_may_hold_several_expressions(actions):
    text = "d: {{ `{{ .Name }}-{{ .Namespace }}.{{ .IngressDomain }}` }}"
    assert lex(actions, text) == [("{{ `{{ .Name }}-{{ .Namespace }}.{{ .IngressDomain }}` }}", None)]


def test_nested_escape_is_a_parse_error(actions):
    """Go: `template: base:1: unexpected "{" in operand`."""
    text = "d: {{ `{{ .Name }}-{{ `{{ .Namespace }}` }}` }}"
    errors = [error for _, error in lex(actions, text) if error]
    assert errors == ['unexpected "{" in operand']


def test_unclosed_action_is_reported(actions):
    assert lex(actions, 'p: {{ .password "')[-1][1] == "unclosed action"


def test_double_quoted_string_inside_an_action_is_not_a_raw_string(actions):
    text = '{{ `{{ printf "%.0f" $value }}` }}'
    assert lex(actions, text) == [(text, None)]


def test_adjacent_escapes_stay_separate(actions):
    text = "{{ `{{ a }}` }}{{ `{{ b }}` }}"
    assert lex(actions, text) == [("{{ `{{ a }}` }}", None), ("{{ `{{ b }}` }}", None)]


def test_line_numbers_point_at_the_offending_line(actions):
    text = "a\nb\nd: {{ `{{ .x }}-{{ `{{ .y }}` }}` }}\n"
    assert [line for line, _, error in actions(text) if error] == [3]


def test_every_applicationset_in_the_repo_is_clean(actions):
    """The invariant itself, over the real manifests."""
    offenders = []
    for path in sorted((ROOT / "gitops").rglob("*.yaml")):
        text = path.read_text()
        if "kind: ApplicationSet" not in text:
            continue
        for line, _, error in actions(text):
            if error:
                offenders.append(f"{path.relative_to(ROOT)}:{line} {error}")
    assert offenders == []
