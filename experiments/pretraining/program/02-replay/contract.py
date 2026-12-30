"""Import as contract. One rank, CUDA only. Callbacks in registration order."""
from dataclasses import dataclass
from typing import Any, Mapping

RUN = "rmp-strict-1797557479/Reference"

@dataclass(frozen=True)
class View:
    attempt: str
    update: int
    phase: str
    weight_step: int
    model: Any
    optimizer: Any
    batch: Mapping[str, Any] | None
    stream: Any
    trajectory_id: str = RUN

    @property
    def state_id(self):
        return f"{self.trajectory_id}/W{self.weight_step}"

def dispatch(callbacks, attempt, update, phase, model, optimizer, batch=None):
    import torch
    if phase not in ("pre_forward", "post_backward", "post_update", "anchor"):
        raise ValueError(phase)
    stream = torch.cuda.current_stream()
    view = View(attempt, update, phase, update - int(phase in ("pre_forward","post_backward")),
                model, optimizer, batch, stream)
    for callback in callbacks:
        with torch.cuda.stream(stream), torch.no_grad():
            done = callback(view)
            if done is not None:
                if not isinstance(done, torch.cuda.Event):
                    raise TypeError("return one recorded CUDA event or None")
                stream.wait_event(done)
