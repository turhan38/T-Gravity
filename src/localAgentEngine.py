# Backward-compatible facade re-exporting LocalAgentEngine and helpers from src/engine
from src.engine.loop import LocalAgentEngine
from src.engine.microStepPlanner import (
    MAX_MICRO_STEPS,
    MICRO_STEP_AUTO_MAX_PARAMS_B,
    MicroStepPlanner,
    estimateModelParamBillions,
    resolveMicroStepActive,
)
from src.engine.promptBuilder import (
    FILE_EDIT_PROMPT_KEYWORDS,
    POISON_RESPONSE_TOKENS,
    WORKSPACE_CODE_EXTENSIONS,
    PromptBuilder,
)
from src.engine.thinkingController import (
    CODING_TOP_P,
    MIN_THINKING_TEMPERATURE,
    THINKING_REPEAT_PENALTY,
    THINKING_TOP_P,
    ThinkingController,
)

__all__ = [
    "LocalAgentEngine",
    "PromptBuilder",
    "ThinkingController",
    "MicroStepPlanner",
    "estimateModelParamBillions",
    "resolveMicroStepActive",
    "MAX_MICRO_STEPS",
    "MICRO_STEP_AUTO_MAX_PARAMS_B",
    "WORKSPACE_CODE_EXTENSIONS",
    "FILE_EDIT_PROMPT_KEYWORDS",
    "POISON_RESPONSE_TOKENS",
    "MIN_THINKING_TEMPERATURE",
    "THINKING_TOP_P",
    "THINKING_REPEAT_PENALTY",
    "CODING_TOP_P",
]
