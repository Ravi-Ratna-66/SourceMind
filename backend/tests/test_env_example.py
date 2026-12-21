""".env.example is copied verbatim into production (.env), so its syntax matters."""
from __future__ import annotations

import re
from pathlib import Path

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"


def test_no_inline_comment_after_an_empty_value():
    # Docker Compose reads `KEY=    # comment` as KEY="# comment": with an empty
    # value the comment becomes the value (it's only stripped after a real
    # value). That turned BACKUP_S3_BUCKET into "# empty = local backups only".
    bad = [
        f"line {n}: {line.strip()}"
        for n, line in enumerate(ENV_EXAMPLE.read_text(encoding="utf-8").splitlines(), 1)
        if re.match(r"^[A-Z_][A-Z0-9_]*=\s+#", line)
    ]
    assert not bad, "put the comment on the line above instead:\n" + "\n".join(bad)
