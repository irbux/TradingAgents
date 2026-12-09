"""Prompt text shared by the agents that write a required field of the decision (trada-0010).

Reports and plans are plain Markdown; the record builder treats any raw HTML in
a required field as broken (``raw_html_in_report``). The prompt line lowers the
chance of HTML. The check still decides.
"""

PLAIN_MARKDOWN = " Write plain Markdown only and do not include any HTML tags."
