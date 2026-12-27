from collections import deque
from statistics import mean

import torch as th


class Metric:
    def __init__(self, window_size: int) -> None:
        self.__result: deque[float] = deque([0.0], maxlen=window_size)

    def add_result(self, res: th.Tensor | float) -> None:
        if isinstance(res, th.Tensor):
            res = res.mean()
            res_float = res.item()
        else:
            res_float = res

        self.__result.append(res_float)

    def get_smoothed_metric(self) -> float:
        return mean(self.__result)

    def get_last_metric(self) -> float:
        return self.__result[-1]
