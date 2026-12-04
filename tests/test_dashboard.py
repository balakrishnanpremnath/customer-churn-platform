
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "app" / "dashboard.py"


def launch_dashboard():
    return AppTest.from_file(
        DASHBOARD,
        default_timeout=20,
    ).run()


def test_overview_page():
    app = launch_dashboard()

    assert len(app.exception) == 0

    assert app.title[0].value == (
        "Customer Churn Intelligence Platform"
    )

    assert len(app.metric) == 4


def test_prediction_page():
    app = launch_dashboard()

    app.radio[0].set_value(
        "Customer Risk Prediction"
    ).run()

    assert len(app.exception) == 0
    assert app.title[0].value == (
        "Customer Risk Prediction"
    )

    assert len(app.number_input) == 15


def test_explainable_ai_page():
    app = launch_dashboard()

    app.radio[0].set_value(
        "Explainable AI"
    ).run()

    assert len(app.exception) == 0
    assert app.title[0].value == (
        "Explainable AI — SHAP Analysis"
    )



def test_historical_analytics_page():
    app = launch_dashboard()

    app.radio[0].set_value(
        "Historical Analytics"
    ).run()

    assert len(app.exception) == 0

    assert app.title[0].value == (
        "Historical Retail Analytics"
    )

    summary_path = (
        ROOT / "data" / "processed"
        / "analytics_summary.json"
    )

    if summary_path.is_file():
        historical_metrics = [
            metric for metric in app.metric
            if not metric.label.startswith("Selected Period ")
        ]

        assert len(historical_metrics) == 3

        assert {
            metric.label for metric in historical_metrics
        } == {
            "Historical Revenue",
            "Unique Customers",
            "Purchase Lines",
        }
    else:
        # Fresh GitHub clones may not contain
        # locally generated analytics reports.
        assert len(app.warning) >= 1

    
def test_historical_analytics_chart_sections():
    app = launch_dashboard()

    app.radio[0].set_value(
        "Historical Analytics"
    ).run()

    assert len(app.exception) == 0

    data_dir = ROOT / "data" / "processed"

    summary_path = data_dir / "analytics_summary.json"
    monthly_path = data_dir / "analytics_monthly.csv"
    country_path = data_dir / "analytics_countries.csv"

    if not summary_path.is_file():
        # Fresh clones may not include generated data.
        assert len(app.warning) >= 1
        return

    headings = {
        section.value
        for section in app.subheader
    }

    assert "Monthly Revenue Trend" in headings
    assert "Top 10 Countries by Revenue" in headings

    if monthly_path.is_file():
        assert "Monthly Purchasing Customers" in headings

    if country_path.is_file():
        assert len(app.exception) == 0



def test_country_revenue_uk_filter():
    import json
    import pandas as pd
    import pytest

    data_dir = ROOT / "data" / "processed"
    summary_path = data_dir / "analytics_summary.json"
    country_path = data_dir / "analytics_countries.csv"

    if not summary_path.is_file() or not country_path.is_file():
        pytest.skip("Generated analytics files are unavailable")

    country_data = pd.read_csv(country_path)

    app = launch_dashboard()
    app.radio[0].set_value("Historical Analytics").run()

    assert len(app.exception) == 0

    def chart_countries():
        for chart in app.get("plotly_chart"):
            spec = json.loads(chart.proto.spec)

            for trace in spec["data"]:
                if trace.get("orientation") == "h":
                    return list(trace["y"])

        raise AssertionError("Country revenue chart not found")

    def summary_metrics():
        return [
            (metric.label, metric.value)
            for metric in app.metric
        ]

    original_metrics = summary_metrics()

    expected_all = (
        country_data
        .nlargest(10, "revenue")
        .sort_values("revenue")["country"]
        .tolist()
    )

    assert chart_countries() == expected_all
    assert "United Kingdom" in chart_countries()

    app.checkbox(
        key="exclude_uk_country_revenue"
    ).set_value(True).run()

    assert len(app.exception) == 0

    expected_filtered = (
        country_data.loc[
            country_data["country"] != "United Kingdom"
        ]
        .nlargest(10, "revenue")
        .sort_values("revenue")["country"]
        .tolist()
    )

    assert chart_countries() == expected_filtered
    assert "United Kingdom" not in chart_countries()
    assert summary_metrics() == original_metrics

    app.checkbox(
        key="exclude_uk_country_revenue"
    ).set_value(False).run()

    assert len(app.exception) == 0
    assert chart_countries() == expected_all
    assert summary_metrics() == original_metrics



def test_analytics_csv_downloads(monkeypatch):
    from io import BytesIO

    import pandas as pd
    import pytest
    import streamlit as st

    data_dir = ROOT / "data" / "processed"

    required_files = [
        data_dir / "analytics_summary.json",
        data_dir / "analytics_monthly.csv",
        data_dir / "analytics_countries.csv",
    ]

    if not all(path.is_file() for path in required_files):
        pytest.skip("Generated analytics files are unavailable")

    monthly = pd.read_csv(required_files[1])
    countries = pd.read_csv(required_files[2])

    downloads = {}
    original_button = st.download_button

    def capture_download(*args, **kwargs):
        downloads[kwargs.get("key")] = kwargs
        return original_button(*args, **kwargs)

    monkeypatch.setattr(
        st, "download_button", capture_download
    )

    app = launch_dashboard()
    app.radio[0].set_value("Historical Analytics").run()

    assert len(app.exception) == 0

    monthly_export = downloads["download_monthly_analytics"]

    assert monthly_export["file_name"] == (
        "historical_monthly_analytics.csv"
    )
    assert monthly_export["mime"] == "text/csv"

    monthly_csv = pd.read_csv(
        BytesIO(monthly_export["data"])
    )

    expected_monthly = monthly.loc[
        monthly["month"] < "2011-12"
    ].sort_values("month").reset_index(drop=True)

    pd.testing.assert_frame_equal(
        monthly_csv, expected_monthly
    )

    def verify_country_export(expected):
        export = downloads["download_country_analytics"]

        assert export["file_name"] == (
            "historical_country_analytics.csv"
        )
        assert export["mime"] == "text/csv"
        assert export["on_click"] == "ignore"

        actual = pd.read_csv(BytesIO(export["data"]))

        expected = expected.sort_values(
            "revenue", ascending=False
        ).reset_index(drop=True)

        pd.testing.assert_frame_equal(actual, expected)

    verify_country_export(countries)

    downloads.clear()

    app.checkbox(
        key="exclude_uk_country_revenue"
    ).set_value(True).run()

    assert len(app.exception) == 0

    verify_country_export(
        countries.loc[
            countries["country"] != "United Kingdom"
        ]
    )

    downloads.clear()

    app.checkbox(
        key="exclude_uk_country_revenue"
    ).set_value(False).run()

    assert len(app.exception) == 0
    verify_country_export(countries)



def test_monthly_date_range_filter(monkeypatch):
    import json
    from io import BytesIO

    import pandas as pd
    import pytest
    import streamlit as st

    data_dir = ROOT / "data" / "processed"

    required_files = [
        data_dir / "analytics_summary.json",
        data_dir / "analytics_monthly.csv",
        data_dir / "analytics_countries.csv",
    ]

    if not all(path.is_file() for path in required_files):
        pytest.skip("Generated analytics files are unavailable")

    monthly = pd.read_csv(required_files[1])

    complete_months = monthly.loc[
        monthly["month"] < "2011-12"
    ].sort_values("month").reset_index(drop=True)

    downloads = {}
    original_button = st.download_button

    def capture_download(*args, **kwargs):
        downloads[kwargs.get("key")] = kwargs
        return original_button(*args, **kwargs)

    monkeypatch.setattr(
        st, "download_button", capture_download
    )

    app = launch_dashboard()
    app.radio[0].set_value("Historical Analytics").run()

    assert len(app.exception) == 0

    def get_metrics():
        return {
            metric.label: metric.value
            for metric in app.metric
        }

    def get_traces():
        traces = []

        for chart in app.get("plotly_chart"):
            spec = json.loads(chart.proto.spec)
            traces.extend(spec["data"])

        return traces

    def get_country_trace():
        return next(
            trace for trace in get_traces()
            if trace.get("orientation") == "h"
        )

    original_metrics = get_metrics()
    original_country_trace = get_country_trace()

    def verify_selection(expected):
        assert len(app.exception) == 0

        expected = expected.reset_index(drop=True)
        expected_months = expected["month"].tolist()

        traces = get_traces()

        revenue_trace = next(
            trace for trace in traces
            if trace.get("name") == "Monthly Revenue"
        )

        customer_trace = next(
            trace for trace in traces
            if trace.get("name") == "Purchasing Customers"
        )

        assert revenue_trace["x"] == expected_months
        assert customer_trace["x"] == expected_months

        export = downloads["download_monthly_analytics"]

        assert export["file_name"] == (
            "historical_monthly_analytics.csv"
        )
        assert export["mime"] == "text/csv"
        assert export["on_click"] == "ignore"

        actual = pd.read_csv(BytesIO(export["data"]))

        pd.testing.assert_frame_equal(actual, expected)

        expected_period_metrics = {
            "Selected Period Revenue": (
                f"{expected['revenue'].sum():,.2f}"
            ),
            "Selected Period Invoices": (
                f"{expected['invoices'].sum():,.0f}"
            ),
            "Selected Period Purchase Lines": (
                f"{expected['purchase_lines'].sum():,.0f}"
            ),
            "Selected Period Units": (
                f"{expected['units'].sum():,.0f}"
            ),
        }

        expected_metrics = {
            **original_metrics,
            **expected_period_metrics,
        }

        assert get_metrics() == expected_metrics
        assert get_country_trace() == original_country_trace

    slider_key = "historical_month_range"

    assert app.select_slider(key=slider_key).value == (
        "2009-12", "2011-11"
    )

    verify_selection(complete_months)

    downloads.clear()

    app.select_slider(key=slider_key).set_value(
        ("2010-01", "2010-12")
    ).run()

    verify_selection(
        complete_months.loc[
            complete_months["month"].between(
                "2010-01", "2010-12"
            )
        ]
    )

    downloads.clear()

    app.select_slider(key=slider_key).set_value(
        ("2010-06", "2010-06")
    ).run()

    verify_selection(
        complete_months.loc[
            complete_months["month"] == "2010-06"
        ]
    )

    downloads.clear()

    app.select_slider(key=slider_key).set_value(
        ("2009-12", "2011-11")
    ).run()

    verify_selection(complete_months)
