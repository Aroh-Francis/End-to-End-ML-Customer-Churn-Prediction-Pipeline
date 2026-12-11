import pandas as pd

from churn.data.validation import validate_telco_data


def _valid_telco_data() -> pd.DataFrame:
    rows = []
    for index in range(21):
        rows.append(
            {
                "customerID": f"customer-{index}",
                "gender": "Female",
                "Partner": "Yes",
                "Dependents": "No",
                "PhoneService": "Yes",
                "InternetService": "DSL",
                "Contract": "Month-to-month",
                "tenure": 0 if index == 0 else 1,
                "MonthlyCharges": 10.0,
                "TotalCharges": " " if index == 0 else "10.0",
            }
        )
    return pd.DataFrame(rows)


def test_validate_accepts_blank_total_charges_for_zero_tenure() -> None:
    data = _valid_telco_data()

    is_valid, failed = validate_telco_data(data)

    assert is_valid
    assert failed == []
    assert data.loc[0, "TotalCharges"] == " "


def test_validate_rejects_non_numeric_total_charges() -> None:
    data = _valid_telco_data()
    data.loc[1, "TotalCharges"] = "not-a-number"

    is_valid, failed = validate_telco_data(data)

    assert not is_valid
    assert "expect_column_values_to_be_in_set" in failed
