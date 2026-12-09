"""The hidden-element state stays the same across all text nodes of one field (trada-0010)."""

import pytest

from tradingagents.decision.fields import has_content, visible_text

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value, expected", [
    pytest.param("<template>**draft**</template> **shown**", "shown", id="text-after-hidden"),
    pytest.param("**a** <template>*b*</template> `c`", "a c", id="code-after-hidden"),
    pytest.param("<template>**a** `</template>` *b*</template>", "", id="code-does-not-close"),
    pytest.param("`<template>` **shown**", "<template> shown", id="code-does-not-open"),
    pytest.param("<template>**a** <template>*b*</template> c</template> d", "d", id="nested-hidden"),
    pytest.param("<style>**a**</style> <script>*b*</script> e", "e", id="style-then-script"),
])
def test_hidden_state_spans_text_nodes(value, expected):
    assert visible_text(value) == expected
    assert has_content(value) is bool(expected)
