"""RAN slicing environment package. The Gymnasium wrapper is imported lazily
so that the simulator and baselines work without Gymnasium installed."""
from .simulator import SLICES, SlicingSimulator, allocate_prb, load_config  # noqa: F401
