import pandas as pd
import pytest

from bijuli import calendar_np as cal
from bijuli.config import DATA_END, DATA_START


def test_dashain_and_tihar_2026_are_holidays():
    c = cal.calendar_frame(pd.DatetimeIndex(["2026-10-21", "2026-11-08", "2026-10-18", "2026-10-26"]))
    assert c.loc["2026-10-21", "days_to_dashami"] == 0
    assert c.loc["2026-10-21", "dashain_closure"] == 1  # Vijaya Dashami (Kartik 4, 2083)
    assert c.loc["2026-10-18", "dashain_closure"] == 1  # Phulpati
    assert c.loc["2026-10-26", "dashain_closure"] == 0  # back at work after Dashami + 4
    assert c.loc["2026-11-08", "days_to_laxmi_puja"] == 0 and c.loc["2026-11-08", "tihar"] == 1


@pytest.mark.parametrize("day", ["2027-09-01", "2027-10-10", "2027-12-10"])
def test_festival_season_of_an_uncovered_year_is_refused(day):
    with pytest.raises(ValueError, match=r"\[2027\]"):
        cal.calendar_frame(pd.DatetimeIndex(["2026-06-01", day]))


@pytest.mark.parametrize("day", ["2021-12-31", "2027-03-15", "2027-08-31", "2027-12-11"])
def test_dates_that_cannot_see_a_festival_still_work(day):
    c = cal.calendar_frame(pd.DatetimeIndex([day]))
    assert abs(c["days_to_dashami"].iloc[0]) == 20 and c["dashain_closure"].iloc[0] == 0


def test_history_features_are_unchanged_by_the_2026_entries(monkeypatch):
    """Adding a year must not move any existing training or backtest row."""
    days = pd.date_range(pd.Timestamp(DATA_START) - pd.Timedelta(days=8), DATA_END, freq="D")
    now = cal.festival_offsets(days)
    monkeypatch.setattr(cal, "DASHAMI", {y: d for y, d in cal.DASHAMI.items() if y <= 2025})
    monkeypatch.setattr(cal, "LAXMI_PUJA", {y: d for y, d in cal.LAXMI_PUJA.items() if y <= 2025})
    pd.testing.assert_frame_equal(now, cal.festival_offsets(days))


def test_every_festival_date_sits_inside_the_guarded_season():
    """If a table entry ever fell outside the season, the guard would let a missing year through."""
    (m0, d0), (m1, d1) = cal.FESTIVAL_SEASON
    for table in (cal.DASHAMI, cal.LAXMI_PUJA):
        for year, day in table.items():
            ts = pd.Timestamp(day)
            assert ts.year == year
            lo, hi = pd.Timestamp(year, m0, d0), pd.Timestamp(year, m1, d1)
            assert lo + pd.Timedelta(days=20) <= ts <= hi - pd.Timedelta(days=20)
