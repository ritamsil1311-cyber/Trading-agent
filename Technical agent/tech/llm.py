"""Optional LLM write-up. The model sees only the computed report, with the role prompt as system text,
and is told not to add any price, OI or volume figure that is not in the report."""
from __future__ import annotations

import os
from pathlib import Path

GUARD = ("\n\nYou are given a computed analysis report. Use ONLY numbers that appear in it; do not add prices, "
         "volumes, OI, news or order-flow claims that are not there. Where the report says data is missing, say so. "
         "Keep the report's final decision unless you point out a specific inconsistency inside the report. "
         "Write in the A-H format, concise.")


def write_up(report_md: str, cfg: dict, root: Path) -> str:
    from dotenv import load_dotenv
    for p in (root / ".env", root.parent / "News agent" / ".env"):
        if p.exists():
            load_dotenv(p)
            break
    if not os.environ.get("OPENAI_API_KEY"):
        return "(skipped: OPENAI_API_KEY not found in Technical agent/.env or News agent/.env)"
    from openai import OpenAI
    role = (root / "prompts" / "role.md").read_text()
    r = OpenAI().responses.create(model=cfg["llm"]["openai_model"], instructions=role + GUARD, input=report_md,
                                  max_output_tokens=cfg["llm"]["max_output_tokens"])
    return r.output_text
