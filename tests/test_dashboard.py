
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from scripts.build_analytics import build_analytics

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "app" / "dashboard.py"



def isolated_dashboard_root(tmp_path):
    app_dir = tmp_path / "app"
    app_dir.mkdir(parents=True)

    shutil.copy2(
        DASHBOARD,
        app_dir / "dashboard.py",
    )

    return tmp_path


@pytest.fixture(
    params=[
        pytest.param("synthetic", id="synthetic"),
        pytest.param(
            "real",
            marks=pytest.mark.integration,
            id="real",
        ),
    ],
)
def analytics_root(request, tmp_path):
    filenames = [
        "analytics_summary.json",
        "analytics_monthly.csv",
        "analytics_countries.csv",
    ]

    if request.param == "real":
        data_dir = ROOT / "data" / "processed"

        for filename in filenames:
            assert (data_dir / filename).is_file(), (
                f"Required integration artifact missing: {filename}"
            )

        return ROOT

    root = isolated_dashboard_root(tmp_path)

    data_dir = root / "data" / "processed"
    data_dir.mkdir(parents=True)

    countries = [
        "France", "Germany", "Netherlands",
        "EIRE", "Spain", "Belgium",
        "Portugal", "Sweden", "Norway",
        "Italy", "Australia", "Switzerland",
    ]

    rows = []

    months = pd.period_range(
        "2009-12",
        "2011-12",
        freq="M",
    )

    for index, month in enumerate(months):
        day = "01" if index == 0 else "09"
        date = f"{month}-{day}"

        rows.extend([
            {
                "invoice": f"UK-{index}",
                "invoice_date": date,
                "customer_id": f"UK-C{index % 5}",
                "country": "United Kingdom",
                "quantity": 2 + index % 4,
                "line_revenue": float(
                    100 + (index % 4) * 30 + index
                ),
            },
            {
                "invoice": f"UK-{index}",
                "invoice_date": date,
                "customer_id": f"UK-C{index % 5}",
                "country": "United Kingdom",
                "quantity": 2,
                "line_revenue": 25.0,
            },
            {
                "invoice": f"OTHER-{index}",
                "invoice_date": date,
                "customer_id": f"OTHER-C{index % 12}",
                "country": countries[index % 12],
                "quantity": 1 + index % 3,
                "line_revenue": float(10 + index),
            },
        ])

    summary, monthly, country_data = build_analytics(
        pd.DataFrame(rows)
    )

    summary["data_source"] = "synthetic_test_purchases"

    (data_dir / filenames[0]).write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    monthly.to_csv(
        data_dir / filenames[1],
        index=False,
    )

    country_data.to_csv(
        data_dir / filenames[2],
        index=False,
    )

    return root


def launch_dashboard(root=ROOT):
    return AppTest.from_file(
        root / "app" / "dashboard.py",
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



def test_historical_analytics_page(analytics_root):
    app = launch_dashboard(analytics_root)

    app.radio[0].set_value(
        "Historical Analytics"
    ).run()

    assert len(app.exception) == 0

    assert app.title[0].value == (
        "Historical Retail Analytics"
    )

    summary_path = (
        analytics_root / "data" / "processed"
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

    
def test_historical_analytics_chart_sections(analytics_root):
    app = launch_dashboard(analytics_root)

    app.radio[0].set_value(
        "Historical Analytics"
    ).run()

    assert len(app.exception) == 0

    data_dir = analytics_root / "data" / "processed"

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
        assert "Monthly Average Invoice Revenue" in headings
        assert "Monthly Revenue Growth" in headings

    if country_path.is_file():
        assert len(app.exception) == 0



def test_country_revenue_uk_filter(analytics_root):
    import json
    import pandas as pd
    import pytest

    data_dir = analytics_root / "data" / "processed"
    summary_path = data_dir / "analytics_summary.json"
    country_path = data_dir / "analytics_countries.csv"

    if not summary_path.is_file() or not country_path.is_file():
        pytest.skip("Generated analytics files are unavailable")

    country_data = pd.read_csv(country_path)

    app = launch_dashboard(analytics_root)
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



def test_analytics_csv_downloads(monkeypatch, analytics_root):
    from io import BytesIO

    import pandas as pd
    import pytest
    import streamlit as st

    data_dir = analytics_root / "data" / "processed"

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

    app = launch_dashboard(analytics_root)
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



def test_monthly_date_range_filter(monkeypatch, analytics_root):
    import json
    from io import BytesIO

    import pandas as pd
    import pytest
    import streamlit as st

    data_dir = analytics_root / "data" / "processed"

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

    app = launch_dashboard(analytics_root)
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

        avg_invoice_trace = next(
            trace for trace in traces
            if trace.get("name") == "Average Invoice Revenue"
        )

        assert avg_invoice_trace["x"] == expected_months
        assert avg_invoice_trace["mode"] == "lines+markers"
        assert avg_invoice_trace["connectgaps"] is False

        expected_avg_values = [
            round(revenue / invoices, 2)
            if invoices > 0 else None
            for revenue, invoices in zip(
                expected["revenue"],
                expected["invoices"],
            )
        ]

        actual_avg_values = avg_invoice_trace["y"]

        assert len(actual_avg_values) == len(expected_avg_values)

        for actual_value, expected_value in zip(
            actual_avg_values, expected_avg_values
        ):
            if expected_value is None:
                assert actual_value is None
            else:
                assert actual_value == pytest.approx(
                    expected_value, rel=0, abs=1e-8
                )

        monthly_chart_names = {
            "Monthly Revenue",
            "Purchasing Customers",
            "Average Invoice Revenue",
            "Monthly Revenue Growth",
        }

        verified_chart_names = set()

        for chart in app.get("plotly_chart"):
            spec = json.loads(chart.proto.spec)

            for trace in spec["data"]:
                name = trace.get("name")

                if name in monthly_chart_names:
                    assert (
                        spec["layout"]["xaxis"]["type"]
                        == "category"
                    )
                    verified_chart_names.add(name)

        assert verified_chart_names == monthly_chart_names

        growth_trace = next(
            trace for trace in traces
            if trace.get("name") == "Monthly Revenue Growth"
        )

        assert growth_trace["type"] == "bar"
        assert growth_trace["x"] == expected_months

        revenue_lookup = dict(zip(
            complete_months["month"],
            complete_months["revenue"],
        ))

        expected_growth = []

        for month, revenue in zip(
            expected["month"],
            expected["revenue"],
        ):
            previous_month = str(
                pd.Period(month, freq="M") - 1
            )

            previous_revenue = revenue_lookup.get(
                previous_month
            )

            if (
                previous_revenue is None
                or pd.isna(previous_revenue)
                or previous_revenue <= 0
            ):
                expected_growth.append(None)
            else:
                expected_growth.append(
                    round(
                        (revenue - previous_revenue)
                        / previous_revenue * 100,
                        2,
                    )
                )

        actual_growth = growth_trace["y"]

        assert len(actual_growth) == len(expected_growth)

        for actual, expected_value in zip(
            actual_growth, expected_growth
        ):
            if expected_value is None:
                assert actual is None
            else:
                assert actual == pytest.approx(
                    expected_value, rel=0, abs=1e-8
                )

        expected_colors = [
            "#94a3b8" if value is None or value == 0
            else "#16a34a" if value > 0
            else "#dc2626"
            for value in expected_growth
        ]

        assert (
            growth_trace["marker"]["color"]
            == expected_colors
        )

        unavailable_count = expected_growth.count(None)

        assert any(
            f"Unavailable months: {unavailable_count}."
            in caption.value
            for caption in app.caption
        )

        growth_spec = next(
            spec
            for spec in [
                json.loads(chart.proto.spec)
                for chart in app.get("plotly_chart")
            ]
            if any(
                trace.get("name") == "Monthly Revenue Growth"
                for trace in spec["data"]
            )
        )

        assert any(
            shape.get("type") == "line"
            and shape.get("y0") == 0
            and shape.get("y1") == 0
            and shape.get("line", {}).get("dash") == "dash"
            for shape in growth_spec["layout"]["shapes"]
        )

        assert any(
            "all four monthly charts" in caption.value
            for caption in app.caption
        )

        export = downloads["download_monthly_analytics"]

        assert export["file_name"] == (
            "historical_monthly_analytics.csv"
        )
        assert export["mime"] == "text/csv"
        assert export["on_click"] == "ignore"

        actual = pd.read_csv(BytesIO(export["data"]))

        pd.testing.assert_frame_equal(actual, expected)

        total_revenue = expected["revenue"].sum()
        total_invoices = expected["invoices"].sum()

        expected_avg_invoice_revenue = (
            f"{total_revenue / total_invoices:,.2f}"
            if total_invoices > 0
            else "N/A"
        )

        expected_period_metrics = {
            "Selected Period Average Invoice Revenue": (
                expected_avg_invoice_revenue
            ),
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

def test_average_invoice_revenue_zero_invoices(monkeypatch, analytics_root):
    import json

    import pandas as pd
    import pytest

    data_dir = analytics_root / "data" / "processed"

    summary_path = data_dir / "analytics_summary.json"
    monthly_path = data_dir / "analytics_monthly.csv"

    if not summary_path.is_file() or not monthly_path.is_file():
        pytest.skip("Generated analytics files are unavailable")

    synthetic_monthly = pd.DataFrame({
        "month": ["2010-06", "2010-07", "2010-08"],
        "purchase_lines": [0, 4, 9],
        "invoices": [0, 2, 3],
        "customers": [0, 2, 3],
        "units": [0, 10, 30],
        "revenue": [0.0, 200.0, 900.0],
        "average_invoice_revenue": [None, 100.0, 300.0],
    })

    original_read_csv = pd.read_csv

    def mock_read_csv(filepath_or_buffer, *args, **kwargs):
        if isinstance(filepath_or_buffer, (str, Path)):
            if (
                Path(filepath_or_buffer).resolve()
                == monthly_path.resolve()
            ):
                return synthetic_monthly.copy(deep=True)

        return original_read_csv(
            filepath_or_buffer, *args, **kwargs
        )

    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    app = launch_dashboard(analytics_root)
    app.radio[0].set_value("Historical Analytics").run()

    def get_average_metric():
        return next(
            metric.value
            for metric in app.metric
            if metric.label
            == "Selected Period Average Invoice Revenue"
        )

    def get_average_trace():
        for chart in app.get("plotly_chart"):
            spec = json.loads(chart.proto.spec)

            for trace in spec["data"]:
                if trace.get("name") == "Average Invoice Revenue":
                    return trace

        raise AssertionError("Average invoice chart not found")

    assert len(app.exception) == 0
    assert get_average_metric() == "220.00"

    trace = get_average_trace()

    assert trace["x"] == [
        "2010-06", "2010-07", "2010-08"
    ]

    assert trace["y"] == [None, 100.0, 300.0]
    assert trace["connectgaps"] is False

    app.select_slider(
        key="historical_month_range"
    ).set_value(
        ("2010-06", "2010-06")
    ).run()

    assert len(app.exception) == 0
    assert get_average_metric() == "N/A"

    trace = get_average_trace()

    assert trace["x"] == ["2010-06"]
    assert trace["y"] == [None]

    app.select_slider(
        key="historical_month_range"
    ).set_value(
        ("2010-07", "2010-07")
    ).run()

    assert len(app.exception) == 0
    assert get_average_metric() == "100.00"
    assert get_average_trace()["y"] == [100.0]


def test_monthly_revenue_growth_edge_cases(monkeypatch, analytics_root):
    import json
    from pathlib import Path

    import pandas as pd
    import pytest

    data_dir = analytics_root / "data" / "processed"

    summary_path = data_dir / "analytics_summary.json"
    monthly_path = data_dir / "analytics_monthly.csv"

    if not summary_path.is_file() or not monthly_path.is_file():
        pytest.skip("Generated analytics files are unavailable")

    synthetic_monthly = pd.DataFrame({
        "month": [
            "2010-01", "2010-02", "2010-03",
            "2010-04", "2010-05", "2010-07",
            "2010-08",
        ],
        "purchase_lines": [2, 3, 3, 0, 2, 4, 2],
        "invoices": [1, 1, 1, 0, 1, 1, 1],
        "customers": [1, 1, 1, 0, 1, 1, 1],
        "units": [2, 3, 3, 0, 2, 4, 2],
        "revenue": [
            100.0, 150.0, 150.0, 0.0,
            100.0, 200.0, 100.0,
        ],
        "average_invoice_revenue": [
            100.0, 150.0, 150.0, None,
            100.0, 200.0, 100.0,
        ],
    })

    original_read_csv = pd.read_csv

    def mock_read_csv(filepath_or_buffer, *args, **kwargs):
        if isinstance(filepath_or_buffer, (str, Path)):
            if (
                Path(filepath_or_buffer).resolve()
                == monthly_path.resolve()
            ):
                return synthetic_monthly.copy(deep=True)

        return original_read_csv(
            filepath_or_buffer, *args, **kwargs
        )

    monkeypatch.setattr(pd, "read_csv", mock_read_csv)

    app = launch_dashboard(analytics_root)
    app.radio[0].set_value("Historical Analytics").run()

    def get_growth_trace():
        for chart in app.get("plotly_chart"):
            spec = json.loads(chart.proto.spec)

            for trace in spec["data"]:
                if trace.get("name") == "Monthly Revenue Growth":
                    return trace

        raise AssertionError("Revenue growth chart not found")

    def verify_growth(months, values, colors):
        assert len(app.exception) == 0

        trace = get_growth_trace()

        assert trace["x"] == months
        assert trace["y"] == values
        assert trace["marker"]["color"] == colors

        unavailable_count = values.count(None)

        assert any(
            f"Unavailable months: {unavailable_count}."
            in caption.value
            for caption in app.caption
        )

        unavailable_message = any(
            info.value
            == "Revenue growth is unavailable for the selected period."
            for info in app.info
        )

        assert unavailable_message == all(
            value is None for value in values
        )

    neutral = "#94a3b8"
    positive = "#16a34a"
    negative = "#dc2626"

    verify_growth(
        synthetic_monthly["month"].tolist(),
        [None, 50.0, 0.0, -100.0, None, None, -50.0],
        [
            neutral, positive, neutral, negative,
            neutral, neutral, negative,
        ],
    )

    single_month_cases = [
        ("2010-01", None, neutral),
        ("2010-02", 50.0, positive),
        ("2010-03", 0.0, neutral),
        ("2010-04", -100.0, negative),
        ("2010-05", None, neutral),
        ("2010-07", None, neutral),
        ("2010-08", -50.0, negative),
    ]

    for month, growth, color in single_month_cases:
        app.select_slider(
            key="historical_month_range"
        ).set_value(
            (month, month)
        ).run()

        verify_growth(
            [month],
            [growth],
            [color],
        )

    app.select_slider(
        key="historical_month_range"
    ).set_value(
        ("2010-01", "2010-08")
    ).run()

    verify_growth(
        synthetic_monthly["month"].tolist(),
        [None, 50.0, 0.0, -100.0, None, None, -50.0],
        [
            neutral, positive, neutral, negative,
            neutral, neutral, negative,
        ],
    )


def test_historical_analytics_missing_artifacts(tmp_path):
    root = isolated_dashboard_root(tmp_path)

    app = launch_dashboard(root)

    app.radio[0].set_value(
        "Historical Analytics"
    ).run()

    assert len(app.exception) == 0
    assert len(app.error) == 0
    assert len(app.metric) == 0

    assert any(
        "Analytics summary not found." in warning.value
        for warning in app.warning
    )
