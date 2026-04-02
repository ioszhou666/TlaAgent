from typing import Any, Dict, List, Optional

from .spec_writer import generate_repair_spec
from tools.llm_client import LLMClient


def fix_spec(
    nl: str,
    structured: Dict[str, Any],
    prev_spec: str,
    tlc_error: Dict[str, Any],
    llm: LLMClient,
    liveness_required: bool = False,
    analysis_plan: Optional[Dict[str, Any]] = None,
    repair_plan: Optional[Dict[str, Any]] = None,
    memory_context: Optional[Dict[str, Any]] = None,
    iteration_log: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return generate_repair_spec(
        nl,
        structured,
        prev_spec,
        tlc_error,
        llm,
        liveness_required=liveness_required,
        analysis_plan=analysis_plan,
        repair_plan=repair_plan,
        memory_context=memory_context,
        iteration_log=iteration_log,
    )
