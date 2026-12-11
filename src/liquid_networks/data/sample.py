import torch as th
from pydantic import BaseModel, ConfigDict


class Sample[T](BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    input: T
    # (time,), nominal sampling periods
    delta_t: th.Tensor
    target: th.Tensor


class Batch[T](BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    input: T
    # (batch, time), nominal sampling periods
    delta_t: th.Tensor
    target: th.Tensor
