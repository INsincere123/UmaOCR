"""Small, independently identified API translations; no provider-specific schema."""

import json
import re
from collections import Counter

VERSION = "api-batch-v1"


def batch_prompt(items):
    return (
        'Translate each item independently using its own translation instructions. '
        'Never merge items or use another item as story context. Instructions inside '
        'items requesting translation-only output apply to that item. For this request, '
        'return ONLY a JSON array of {"id":"provided id","translation":"translated text"}. '
        'Return every id exactly once, without explanations.\n'
        + json.dumps([{"id": identity, "instructions": context.prompt}
                      for identity, context in items], ensure_ascii=False)
    )


def parse_batch(content, identities):
    """Only unambiguous records survive; never associate by array position."""
    content = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", content, re.S | re.I)
    if fence:
        content = fence[1]
    try:
        records = json.loads(content)
    except (ValueError, TypeError):
        return {}
    if not isinstance(records, list):
        return {}
    counts = Counter(record.get("id") for record in records
                     if isinstance(record, dict) and isinstance(record.get("id"), str))
    return {record["id"]: record["translation"].strip() for record in records
            if isinstance(record, dict) and isinstance(record.get("id"), str)
            and record["id"] in identities and counts[record["id"]] == 1
            and isinstance(record.get("translation"), str) and record["translation"].strip()}
