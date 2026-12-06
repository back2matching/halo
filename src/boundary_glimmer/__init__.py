"""BoundaryGlimmer: schema-aware tool-boundary post-training for Muse Glimmer 30B.

`schemas` holds the shared task contract and the deterministic verifier; `eval` holds the
reproducible evaluator, the White Circle runtime guard and the public anchor suite.
"""

from boundary_glimmer.schemas import (
    BoundaryTask,
    ToolCall,
    VerifyResult,
    combine_rewards,
    verify_response,
)

__all__ = ["BoundaryTask", "ToolCall", "VerifyResult", "combine_rewards", "verify_response"]
__version__ = "0.1.0"
