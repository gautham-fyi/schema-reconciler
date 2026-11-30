import pytest

from schema_reconciler.transforms import (
    TransformError,
    infer_date_params,
    infer_number_params,
    t_boolean,
    t_date,
    t_email,
    t_enum,
    t_number,
    t_phone,
)


def test_email():
    assert t_email("  Alice@Example.COM ") == "alice@example.com"
    with pytest.raises(TransformError):
        t_email("carol@@example")


@pytest.mark.parametrize(
    "raw,cc,want",
    [
        ("(555) 123-4567", "1", "+15551234567"),
        ("+44 20 7946 0958", "1", "+442079460958"),
        ("0044 7700 900123", None, "+447700900123"),
        ("555-222-3333 ext 9", "1", "+15552223333"),
        ("1-555-222-3333", "1", "+15552223333"),
    ],
)
def test_phone(raw, cc, want):
    assert t_phone(raw, default_country_code=cc) == want


def test_date_formats():
    assert t_date("03/14/2023") == "2023-03-14"
    assert t_date("25/12/2022", dayfirst=True) == "2022-12-25"
    assert t_date("Jan 5 2024") == "2024-01-05"
    assert t_date("2023-07-04") == "2023-07-04"
    assert t_date("5th March 2024") == "2024-03-05"


def test_date_column_inference():
    assert infer_date_params(["03/14/2023", "01/02/2023"])[0] == {"dayfirst": False}
    assert infer_date_params(["25/12/2022", "01/02/2023"])[0] == {"dayfirst": True}
    params, warns = infer_date_params(["01/02/2023"])
    assert params == {"dayfirst": False} and warns
    assert infer_date_params(["03.11.2023"])[0] == {"dayfirst": True}


def test_numbers():
    assert t_number("$1,204.50") == 1204.5
    assert t_number("(15.00)") == -15.0
    assert t_number("1.234,50 €", decimal=",") == 1234.5
    assert infer_number_params(["1.234,50 €", "99,90 €"])[0] == {"decimal": ","}
    assert infer_number_params(["$1,204.50", "2,500"])[0] == {"decimal": "."}


def test_boolean_and_enum():
    assert t_boolean("Y") is True and t_boolean("0") is False
    vm = {"Active": "active", "Gone": None}
    assert t_enum("active ", value_map=vm) == "active"
    assert t_enum("Gone", value_map=vm) is None
    with pytest.raises(TransformError):
        t_enum("Paused", value_map=vm)
