import pytest

from liquid_networks.factory import parse_bool


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), ("True", True), ("TRUE", True), ("false", False), ("False", False)],
)
def test_parse_bool(value: str, expected: bool) -> None:
    assert parse_bool(value) is expected


@pytest.mark.parametrize("value", ["", "0", "1", "yes", " false"])
def test_parse_bool_rejects_other_values(value: str) -> None:
    with pytest.raises(ValueError):
        parse_bool(value)
