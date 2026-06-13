"""Knowledge-base data types — pure dataclasses, zero business logic.

Moved from pipeline/knowledge_loader.py so that lower-layer modules
(e.g. services/offline/family_failures) can use these types without
depending on pipeline/.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class KBFailure:
    """A documented dead end in factor research.

    Schema extends the legacy 4-field form. New fields let the LLM
    skip exact directions that already failed under specific conditions
    instead of repeating them.
    """
    name: str = ""
    content: str = ""
    reason: str = ""
    date: str = ""

    operator_family: list[str] = field(default_factory=list)
    neutralization: str | None = None
    universe: str = "csi500"
    attempts: int = 1
    ic_observed: float | None = None
    failure_window: tuple[str, str] | None = None
    severity: str = "parametric"  # "structural" | "parametric"
