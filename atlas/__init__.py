"""Project Atlas research platform, spec V1.5.

EUR_USD is the only execution instrument. GBP_USD and EUR_GBP are research inputs.
The package does not place orders and does not classify market regimes.
"""

from atlas.atlas_core.version import EVALUATOR_VERSION, SPEC_VERSION

__version__ = EVALUATOR_VERSION

__all__ = ["EVALUATOR_VERSION", "SPEC_VERSION", "__version__"]
