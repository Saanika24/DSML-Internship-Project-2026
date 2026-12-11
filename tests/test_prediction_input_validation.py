import pandas as pd
import pytest

from src.prediction.predict import predict_new_purchase_orders


REQUIRED_COLUMNS = [
    "supplier_id",
    "sku_id",
    "warehouse",
    "order_date",
    "promised_delivery_date",
    "quantity_ordered",
    "unit_cost",
]


@pytest.fixture
def valid_new_orders():
    return pd.DataFrame([
        {
            "supplier_id": "SUP-001",
            "sku_id": "SKU-001",
            "warehouse": "Mumbai",
            "order_date": "2024-11-02",
            "promised_delivery_date": "2024-11-16",
            "quantity_ordered": 10,
            "unit_cost": 50.0,
        }
    ])


@pytest.fixture
def valid_historical_orders():
    return pd.DataFrame([
        {
            "supplier_id": "SUP-001",
            "sku_id": "SKU-001",
            "warehouse": "Mumbai",
            "order_date": "2024-10-01",
            "promised_delivery_date": "2024-10-10",
            "actual_delivery_date": "2024-10-09",
            "quantity_ordered": 10,
            "quantity_received": 10,
            "unit_cost": 50.0,
            "is_on_time": 1,
            "days_late": 0,
        }
    ])


def test_rejects_none_new_orders(valid_historical_orders):
    with pytest.raises(ValueError, match="New purchase orders"):
        predict_new_purchase_orders(
            None, valid_historical_orders
        )


def test_rejects_empty_new_orders(valid_historical_orders):
    with pytest.raises(ValueError, match="New purchase orders"):
        predict_new_purchase_orders(
            pd.DataFrame(), valid_historical_orders
        )


def test_rejects_none_historical_orders(valid_new_orders):
    with pytest.raises(ValueError, match="Historical purchase orders"):
        predict_new_purchase_orders(
            valid_new_orders, None
        )


def test_rejects_empty_historical_orders(valid_new_orders):
    with pytest.raises(ValueError, match="Historical purchase orders"):
        predict_new_purchase_orders(
            valid_new_orders, pd.DataFrame()
        )


@pytest.mark.parametrize(
    "missing_column",
    REQUIRED_COLUMNS,
)
def test_rejects_missing_required_columns(
    valid_new_orders,
    valid_historical_orders,
    missing_column,
):
    incomplete_orders = valid_new_orders.drop(
        columns=[missing_column]
    )

    with pytest.raises(ValueError, match="missing required columns"):
        predict_new_purchase_orders(
            incomplete_orders,
            valid_historical_orders,
        )


def test_validation_error_lists_missing_columns(
    valid_new_orders,
    valid_historical_orders,
):
    incomplete_orders = valid_new_orders.drop(
        columns=["supplier_id", "unit_cost"]
    )

    with pytest.raises(ValueError) as error:
        predict_new_purchase_orders(
            incomplete_orders,
            valid_historical_orders,
        )

    assert "supplier_id" in str(error.value)
    assert "unit_cost" in str(error.value)


def test_valid_input_contains_all_required_columns(valid_new_orders):
    assert set(REQUIRED_COLUMNS).issubset(
        set(valid_new_orders.columns)
    )
