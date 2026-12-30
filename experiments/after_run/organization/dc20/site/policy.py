"""Use the physical 60M head, including padding rows."""
import os
physical={os.environ.get("DC_WAVE_STAGE")}
observations=['observe'+str(i) for i in range(26)]
