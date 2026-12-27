from abc import ABC
from collections.abc import Callable


class MissingConfigException(Exception):
    def __init__(self, key: str) -> None:
        super().__init__(f"Missing config for '{key}'")


def parse_bool(value: str) -> bool:
    match value.lower():
        case "true":
            return True
        case "false":
            return False
        case _:
            raise ValueError(f"Invalid boolean '{value}': expected 'true' or 'false'")


class BaseFactory(ABC):
    def __init__(self, config: dict[str, str]) -> None:
        self.__config = config

    def _get_config[U](
        self, key: str, convert_fn: Callable[[str], U], default: U | None = None
    ) -> U:
        if key in self.__config:
            return convert_fn(self.__config[key])
        if default is not None:
            return default

        raise MissingConfigException(key)
