from .random import RandomGenerator
from .heuristic import HeuristicsVolumeGenerator, HeuristicsOutsidenessGenerator
try:
    from .learning import LearningBasedGenerator
    _learning_available = True
except ImportError:
    LearningBasedGenerator = None
    _learning_available = False


generators = {
    'rand': RandomGenerator,
    'heur-vol': HeuristicsVolumeGenerator,
    'heur-out': HeuristicsOutsidenessGenerator,
    'learn': LearningBasedGenerator,
}
