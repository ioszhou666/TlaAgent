from typing import Any, Dict, List


def plan(nl: str) -> Dict[str, Any]:
    return {
        "summary": nl.strip()[:200],
        "steps": [
            "Parse requirements",
            "Generate initial TLA+ spec",
            "Run TLC",
            "Repair spec on failure",
        ],
    }
