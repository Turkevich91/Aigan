"""Request-local evidence and user-visible status for interrupted conversation turns."""

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from provenance import PUBLIC_TEXT_TOOLS, ToolProvenance, canonical_tool_kind, public_tool_text_blocks


@dataclass
class ConversationReply:
    request: str
    exhausted: bool = False
    mutation_attempted: bool = False
    reminder_receipts: list[dict[str, Any]] = field(default_factory=list)
    observations: list[ToolProvenance] = field(default_factory=list)
    evidence: list[dict[str, str]] = field(default_factory=list)

    def add_evidence(self, name: str, result: Any, classify_failure: Callable[[str], str | None]) -> None:
        # Only public text retrieval is suitable for a separate synthesis call.
        name = canonical_tool_kind(name)
        if name not in PUBLIC_TEXT_TOOLS:
            return
        parts = [text.strip()[:2000] for text in public_tool_text_blocks(result)
                 if text.strip() and not classify_failure(text)]
        if parts:
            item = {"tool": name, "text": "\n".join(parts)[:2000]}
            if item not in self.evidence:
                self.evidence.append(item)
                del self.evidence[:-8]

    def status(self, reason: str, confirmed: set[str]) -> str:
        english = re.search(
            r"(?i)\b(?:in english|англійською|англійську|на английском|по-английски)\b", self.request
        )
        if english:
            text = ("I reached the time limit" if reason == "deadline" else "I reached the step limit")
            text += " before I could finish the answer."
            labels = {"created": "Reminder created.", "updated": "Reminder updated.", "canceled": "Reminder canceled."}
            check = "Check the reminder list before trying the action again."
        else:
            text = ("Час на відповідь вичерпано." if reason == "deadline" else "Я вичерпав ліміт кроків.")
            text += " Не вдалося завершити відповідь."
            labels = {"created": "Нагадування створено.", "updated": "Нагадування оновлено.",
                      "canceled": "Нагадування скасовано."}
            check = "Перед повторною дією перевір список нагадувань."
        return " ".join([text, *(labels[a] for a in labels if a in confirmed),
                         *([check] if self.mutation_attempted else [])])
