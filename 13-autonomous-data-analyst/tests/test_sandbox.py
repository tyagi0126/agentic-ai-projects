import pandas as pd
import pytest

from analyst.guards import is_duplicate, ungrounded_numbers
from analyst.profile import profile
from analyst.sandbox import Sandbox
from analyst.sandbox_worker import check


@pytest.mark.parametrize("code", [
    "import os", "from subprocess import run", "open('/etc/passwd').read()", "().__class__.__bases__",
    "getattr(df, 'to_csv')('x')", "df.to_csv('out.csv')", "df.to_pickle('x')", "pd.read_csv('http://evil')",
    "df.query('revenue > 0')", "pd.eval('1+1')", "eval('1')", "exec('x=1')", "__import__('os')", "np.load('x.npy')",
])
def test_guard_refuses_dangerous_code(code):
    assert check(code) is not None


def test_guard_allows_ordinary_pandas():
    code = ("d = df.drop_duplicates()\nm = d.groupby(d.order_date.dt.to_period('M')).revenue.sum()\n"
            "result = {'months': m.to_dict(), 'top': m.idxmax()}")
    assert check(code) is None


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    path = tmp_path_factory.mktemp("sb") / "tiny.csv"
    pd.DataFrame({"order_date": pd.date_range("2026-01-01", periods=6, freq="D"), "revenue": [1.0, 2, 3, 4, 5, 6],
                  "region": list("ababab"), "app_version": [""] * 6, "promo_code": [""] * 6}).to_csv(path, index=False)
    sb = Sandbox(path, timeout_s=3)
    yield sb
    sb.close()


def test_runs_code_and_returns_result_and_chart(sandbox):
    r = sandbox.run("g = df.groupby('region').revenue.sum()\nresult = {'by_region': g, 'total': df.revenue.sum()}\n"
                    "chart = {'kind': 'bar', 'x': g.index.tolist(), 'y': g.tolist(), 'title': 'Revenue'}\nprint('hello')")
    assert r.ok and r.result == {"by_region": {"a": 9.0, "b": 12.0}, "total": 21.0}
    assert r.chart["y"] == [9.0, 12.0] and "hello" in r.stdout and 'result = {"by_region"' in r.for_llm()


def test_errors_come_back_as_text_for_the_model(sandbox):
    r = sandbox.run("df['nope'].sum()")
    assert not r.ok and "KeyError" in r.error and r.for_llm().startswith("ERROR")


def test_each_run_gets_a_fresh_dataframe(sandbox):
    sandbox.run("df.drop(columns=['revenue'], inplace=True)")
    assert sandbox.run("result = df.revenue.sum()").result == 21.0


def test_infinite_loop_times_out_and_the_sandbox_recovers(sandbox):
    r = sandbox.run("x = 0\nwhile True:\n    x += 1")
    assert not r.ok and "Timeout" in r.error
    assert sandbox.run("result = len(df)").result == 6


def test_profile_flags_quality_issues():
    df = pd.DataFrame({"order_id": ["a", "a", "b"], "units": [1, 1, -2], "revenue": [5.0, 5.0, 3.0]})
    text, warnings = profile(df)
    assert "Rows: 3" in text and any("duplicated rows" in w for w in warnings) and any("negative units" in w for w in warnings)


def test_grounding_and_duplicate_helpers():
    out = 'result = {"worst_change_pct": -14.2, "share": 0.873}'
    assert ungrounded_numbers({"worst_change_pct": -14.2, "share_pct": 87.3, "made_up": 55.0}, out) == ["made_up"]
    assert is_duplicate("Which categories lose money under SUMMER25?", ["Which categories lose money under SUMMER25"])
    assert not is_duplicate("Which suppliers drive Footwear returns?", ["Which categories lose money under SUMMER25?"])
