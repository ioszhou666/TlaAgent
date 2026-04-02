from typing import Any, Dict, List


REQUIRED_FIELDS = [
    "structured_requirements",
    "assumptions",
    "module_name",
    "constants",
    "invariants",
    "properties",
    "tla_spec",
]


def validate_output(data: Dict[str, Any]) -> List[str]:
    missing = []
    for key in REQUIRED_FIELDS:
        if key not in data:
            missing.append(key)
    return missing
