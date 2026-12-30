"""Local, revision-keyed model cache for the public diagnostic panel."""
import os
from pathlib import Path
from inventory import HERE, ROOT, write

cache = Path(os.environ["BC_DOLMA_CACHE"]).resolve()
repo = "allenai/DataDecide-dolma1_7-60M"
