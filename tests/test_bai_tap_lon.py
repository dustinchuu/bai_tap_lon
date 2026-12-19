# -*- coding: utf-8 -*-
"""Kiểm thử tự động cho bài tập lớn (bộ tạo dữ liệu, toàn bộ quy trình phân tích, công cụ dựng notebook).

Chạy:   python -m unittest discover -s tests          (từ thư mục bai_tap_lon)
Bỏ qua các bài chạy lâu (dựng notebook):  set SKIP_SLOW=1   (Windows)  /  export SKIP_SLOW=1
"""
import contextlib
import importlib.util
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_SLOW = os.environ.get("SKIP_SLOW") == "1"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = load_module("tao_du_lieu", "tao_du_lieu.py")
builder = load_module("build_notebook", "build_notebook.py")

_STATE = {}


def setUpModule():
    """Tạo dữ liệu và chạy TOÀN BỘ chương trình phân tích đúng một lần; các lớp kiểm thử dùng chung kết quả."""
    os.environ.pop("BTL_NOTEBOOK", None)
    tmp = tempfile.mkdtemp(prefix="btl_test_")
    clean = gen.generate_all(os.path.join(tmp, "data"), n_brands=12, seed=42, dirty=0.03, verbose=False)
    os.environ["BTL_DIR"] = tmp
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ns = runpy.run_path(os.path.join(ROOT, "bai_tap_lon.py"), run_name="__main__")
    _STATE.update(tmp=tmp, clean=clean, ns=ns, stdout=out.getvalue())


def tearDownModule():
    os.environ.pop("BTL_DIR", None)
    shutil.rmtree(_STATE.get("tmp", ""), ignore_errors=True)


# ----------------------------------------------------------------------
class TestSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.posts, cls.brands, cls.campaigns, cls.cal = (_STATE["clean"][k] for k in ("posts", "brands", "campaigns", "calendar"))

    def test_deterministic_for_same_seed(self):
        a = gen.simulate_clean(3, 5)[0]
        b = gen.simulate_clean(3, 5)[0]
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse(a["likes"].equals(gen.simulate_clean(3, 6)[0]["likes"]))

    def test_structure_12_brands_5_platforms_36_months(self):
        self.assertEqual(self.posts["brand_id"].nunique(), 12)
        self.assertEqual(set(self.posts["platform"]), set(gen.PLATFORMS))
        months = self.posts["created_time"].dt.to_period("M")
        self.assertEqual(months.nunique(), 36)
        self.assertEqual(str(months.min()), "2023-12")
        self.assertEqual(str(months.max()), "2026-11")
        self.assertGreater(len(self.posts), 20000)

    def test_calendar_has_one_row_per_month_including_future(self):
        self.assertEqual(len(self.cal), 48)
        self.assertTrue(self.cal["month"].is_unique)
        self.assertEqual(self.cal["month"].iloc[0], "2023-12")
        self.assertEqual(self.cal["month"].iloc[-1], "2027-11")
        self.assertIn("Tết", self.cal.loc[self.cal["month"] == "2027-02", "event"].iloc[0])
        self.assertTrue((self.cal["event_multiplier"] >= 1).all())

    def test_campaign_keys_are_unique_and_complete(self):
        self.assertEqual(len(self.campaigns), 12 * 5 * 36)
        self.assertFalse(self.campaigns.duplicated(["brand_id", "platform", "month"]).any())
        self.assertTrue((self.campaigns["ad_budget_mvnd"] >= 0).all())
        self.assertAlmostEqual((self.campaigns["ad_budget_mvnd"] == 0).mean(), 0.08, delta=0.03)

    def test_youtube_has_no_share_column_but_others_do(self):
        self.assertNotIn("shares_count", gen.to_native(self.posts, "YouTube").columns)
        self.assertTrue(gen.to_native(self.posts, "YouTube").filter(like="share").empty)
        for pf, col in [("Facebook", "shares_count"), ("Instagram", "shares_count"), ("TikTok", "share_count"), ("X", "retweet_count")]:
            self.assertIn(col, gen.to_native(self.posts, pf).columns)

    def test_each_source_uses_its_own_time_format(self):
        fb = gen.to_native(self.posts, "Facebook")["published_at"].iloc[0]
        yt = gen.to_native(self.posts, "YouTube")["publishedAt"].iloc[0]
        tt = gen.to_native(self.posts, "TikTok")["create_time"].iloc[0]
        self.assertRegex(fb, r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
        self.assertTrue(yt.endswith("Z"))
        self.assertGreater(tt, 1.7e9)                                  # epoch giây

    def test_calibrated_to_published_benchmarks(self):
        er = (self.posts["likes"] + self.posts["comments"] + self.posts["shares"].fillna(0)) / self.posts["followers"] * 100
        med = er.groupby(self.posts["platform"]).median()
        for pf, target in {"TikTok": 3.0, "Instagram": 0.5, "Facebook": 0.15, "X": 0.10}.items():
            self.assertAlmostEqual(med[pf] / target, 1.0, delta=0.40, msg=f"{pf}: {med[pf]:.3f} so với mức neo {target}")

    def test_followers_trend_matches_assumed_growth(self):
        m = self.posts.groupby(["platform", self.posts["created_time"].dt.to_period("M")])["followers"].mean().unstack(0)
        growth = {pf: np.exp(np.polyfit(np.arange(len(m)), np.log(m[pf]), 1)[0]) - 1 for pf in m.columns}
        self.assertGreater(growth["TikTok"], 0.03)
        self.assertLess(abs(growth["Facebook"]), 0.005)
        self.assertLess(growth["X"], 0.0)

    def test_dirt_injected_and_zero_dirt_is_clean(self):
        clean_fb = gen.to_native(self.posts, "Facebook")
        dirty = gen.inject_dirt(clean_fb, "Facebook", seed=1, frac=0.03)
        self.assertGreater(len(dirty), len(clean_fb))                                     # có bản ghi trùng
        self.assertTrue(dirty["reactions"].apply(lambda v: isinstance(v, str)).any())      # dạng "1.2K"
        self.assertTrue(pd.to_numeric(dirty["reactions"], errors="coerce").lt(0).any())    # số âm
        self.assertTrue((dirty["published_at"] == "N/A").any())                            # ngày không hợp lệ
        self.assertTrue(dirty["comments_count"].isna().any())
        pd.testing.assert_frame_equal(gen.inject_dirt(clean_fb, "Facebook", seed=1, frac=0), clean_fb)

    def test_assumptions_file_warns_and_cites_sources(self):
        with open(os.path.join(_STATE["tmp"], "data", "simulation_assumptions.json"), encoding="utf-8") as f:
            info = json.load(f)
        self.assertIn("GIẢ LẬP", info["CANH_BAO"])
        self.assertTrue(info["nguon_hieu_chuan"])
        self.assertIn("Mức tương tác nền của YouTube", info["cac_gia_dinh_khong_co_benchmark"])


# ----------------------------------------------------------------------
class TestCleaningAndIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _STATE["ns"]
        cls.df = cls.ns["df"]
        cls.posts = _STATE["clean"]["posts"]

    def test_no_duplicates_missing_or_negative_values_remain(self):
        df = self.df
        self.assertFalse(df.duplicated(subset=["platform", "post_id"]).any())
        for col in ["created_time", "likes", "comments", "followers", "er_lc", "brand_id", "format_group"]:
            self.assertFalse(df[col].isna().any(), col)
        self.assertTrue((df[["likes", "comments"]] >= 0).all().all())
        self.assertTrue(np.isfinite(df["er_lc"]).all())

    def test_five_platforms_twelve_brands_and_known_formats(self):
        self.assertEqual(set(self.df["platform"]), {"Facebook", "Instagram", "TikTok", "YouTube", "X"})
        self.assertEqual(self.df["brand_id"].nunique(), 12)
        self.assertNotIn("khác", set(self.df["format_group"]))

    def test_keeps_almost_all_valid_rows(self):
        ratio = len(self.df) / len(self.posts)
        self.assertGreater(ratio, 0.96)
        self.assertLessEqual(ratio, 1.0)

    def test_timestamps_decoded_correctly_for_every_platform(self):
        """Mỗi nền tảng lưu giờ một kiểu (dd/mm/YYYY, ISO, epoch UTC, ISO có Z): sau chuẩn hoá phải khớp giờ gốc, kể cả múi giờ."""
        truth = self.posts[["platform", "post_id", "created_time"]].rename(columns={"created_time": "truth"})
        m = self.df[["platform", "post_id", "created_time"]].merge(truth, on=["platform", "post_id"], how="left")
        self.assertFalse(m["truth"].isna().any(), "có bài không tồn tại trong dữ liệu gốc")
        wrong = m[m["created_time"] != m["truth"]]
        self.assertEqual(len(wrong), 0, f"sai giờ ở {wrong['platform'].value_counts().to_dict()}")

    def test_brand_names_normalised_correctly(self):
        truth = self.posts[["platform", "post_id", "brand_id"]].rename(columns={"brand_id": "truth"})
        m = self.df[["platform", "post_id", "brand_id"]].merge(truth, on=["platform", "post_id"])
        self.assertTrue((m["brand_id"] == m["truth"]).all())

    def test_merges_did_not_change_row_count_and_keys_were_unique(self):
        self.assertEqual(self.ns["n_before"], len(self.df))
        self.assertFalse(self.ns["campaigns"].duplicated(["brand_id", "platform", "month"]).any())
        self.assertTrue(self.ns["calendar"]["month"].is_unique)
        for col in ["nganh_hang", "quy_mo", "event", "event_multiplier", "ad_budget_mvnd"]:
            self.assertFalse(self.df[col].isna().any(), f"merge để lại giá trị thiếu ở {col}")

    def test_budget_in_posts_matches_campaign_table(self):
        c = self.ns["campaigns"].set_index(["brand_id", "platform", "month"])["ad_budget_mvnd"]
        sample = self.df.sample(300, random_state=1)
        expected = [c.loc[(b, p, m)] for b, p, m in zip(sample["brand_id"], sample["platform"], sample["month"])]
        np.testing.assert_allclose(sample["ad_budget_mvnd"].to_numpy(), expected)

    def test_engagement_and_rate_are_consistent_after_outlier_handling(self):
        """Hồi quy: từng có lỗi cắt ngưỡng tỷ lệ nhưng giữ nguyên số like thô nên tổng theo tháng bị méo bởi vài bài nhập sai."""
        np.testing.assert_allclose(self.df["engagement"], self.df["likes"] + self.df["comments"])
        np.testing.assert_allclose(self.df["er_lc"], self.df["engagement"] / self.df["followers"] * 100)

    def test_data_entry_spikes_are_neutralised(self):
        raw_like_max = self.posts.groupby("platform")["likes"].max()
        clean_like_max = self.df.groupby("platform")["likes"].max()
        self.assertTrue((self.df["likes"] <= self.df["followers"]).all())
        self.assertTrue((clean_like_max <= raw_like_max).all())
        ts = self.ns["ts"]
        self.assertLess((ts.max() / ts.median()).max(), 3.0, "chuỗi theo tháng còn đỉnh bất thường")

    def test_engagement_rate_never_exceeds_platform_cap(self):
        cap = self.df.groupby("platform")["er_lc"].max()
        raw = (self.posts["likes"] + self.posts["comments"]) / self.posts["followers"] * 100
        self.assertTrue((cap <= raw.groupby(self.posts["platform"]).max()).all())

    def test_missing_shares_kept_as_nan_only_for_youtube(self):
        self.assertTrue(self.df.loc[self.df["platform"] == "YouTube", "shares"].isna().all())
        self.assertFalse(self.df.loc[self.df["platform"] != "YouTube", "shares"].isna().any())


class TestHelperFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _STATE["ns"]

    def test_to_number(self):
        f = self.ns["to_number"]
        self.assertEqual(f("1.2K"), 1200)
        self.assertEqual(f("3M"), 3_000_000)
        self.assertEqual(f("1,234"), 1234)
        self.assertEqual(f(42), 42)
        for bad in [np.nan, None, "N/A", "abc"]:
            self.assertTrue(np.isnan(f(bad)), bad)

    def test_to_brand_id(self):
        f = self.ns["to_brand_id"]
        for raw in ["Brand01 - Fanpage", "brand01.vn", "@brand01", "Brand01 Channel", "@Brand01_VN"]:
            self.assertEqual(f(raw), "Brand01", raw)
        self.assertEqual(f("Brand12 - Fanpage"), "Brand12")
        self.assertTrue(pd.isna(f("khong co so")))

    def test_parse_time_each_platform(self):
        f = self.ns["parse_time"]
        want = pd.Timestamp("2024-05-24 20:33:00")
        self.assertEqual(f("Facebook", pd.Series(["24/05/2024 20:33"])).iloc[0], want)
        self.assertEqual(f("Instagram", pd.Series(["2024-05-24T20:33:00"])).iloc[0], want)
        self.assertEqual(f("X", pd.Series(["2024-05-24 20:33:00"])).iloc[0], want)
        self.assertEqual(f("YouTube", pd.Series(["2024-05-24T13:33:00Z"])).iloc[0], want)           # UTC -> UTC+7
        epoch = int((want - pd.Timedelta(hours=7) - pd.Timestamp("1970-01-01")).total_seconds())
        self.assertEqual(f("TikTok", pd.Series([float(epoch)])).iloc[0], want)
        for pf in ["Facebook", "TikTok", "YouTube", "X"]:
            self.assertTrue(pd.isna(f(pf, pd.Series(["N/A"])).iloc[0]), pf)

    def test_evaluate_metrics(self):
        r = self.ns["evaluate"]([100, 200], [110, 180])
        self.assertAlmostEqual(r["MAE"], 15)
        self.assertAlmostEqual(r["MSE"], 250)
        self.assertAlmostEqual(r["RMSE"], np.sqrt(250))
        self.assertAlmostEqual(r["MAPE_%"], 10.0)

    def test_best_group_detects_difference_and_ignores_small_groups(self):
        f = self.ns["best_group"]
        rng = np.random.default_rng(0)
        d = pd.DataFrame({"g": ["a"] * 100 + ["b"] * 100 + ["c"] * 5, "rel_er": np.r_[rng.normal(2, .1, 100), rng.normal(1, .1, 100), [9] * 5]})
        r = f(d, "g")
        self.assertEqual(r["nhom_tot_nhat"], "a")
        self.assertEqual(r["nhom_thap_nhat"], "b")
        self.assertLess(r["p"], 1e-10)
        self.assertGreater(r["chenh_lech_pct"], 90)
        self.assertIsNone(f(d[d["g"] == "a"], "g"))              # chỉ còn 1 nhóm hợp lệ


class TestTimeSeries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _STATE["ns"]
        cls.ts = cls.ns["ts"]

    def test_series_is_complete_monthly(self):
        self.assertEqual(self.ts.shape, (36, 5))
        self.assertEqual(str(self.ts.index[0].date()), "2023-12-01")
        self.assertEqual(str(self.ts.index[-1].date()), "2026-11-01")
        self.assertTrue((self.ts.index.to_series().diff().dropna().dt.days.between(28, 31)).all())
        self.assertTrue((self.ts > 0).all().all())

    def test_features_use_only_past_information(self):
        y = pd.Series(np.arange(1.0, 25.0), index=pd.date_range("2024-01-01", periods=24, freq="MS"))
        f = self.ns["make_features"](y)
        self.assertTrue(np.isnan(f["lag_1"].iloc[0]))
        self.assertEqual(f["lag_1"].iloc[5], y.iloc[4])
        self.assertEqual(f["lag_3"].iloc[5], y.iloc[2])
        self.assertAlmostEqual(f["roll_3"].iloc[5], y.iloc[2:5].mean())          # trung bình của t-3..t-1, KHÔNG gồm chính t
        self.assertNotEqual(f["roll_3"].iloc[5], y.iloc[3:6].mean())
        self.assertEqual(list(f["t"].iloc[:3]), [0, 1, 2])

    def test_month_encoding_is_circular(self):
        cf = self.ns["calendar_features"](pd.DatetimeIndex(["2025-12-01", "2026-01-01", "2026-06-01"]))
        d_dec_jan = np.hypot(cf["month_sin"].iloc[0] - cf["month_sin"].iloc[1], cf["month_cos"].iloc[0] - cf["month_cos"].iloc[1])
        d_jan_jun = np.hypot(cf["month_sin"].iloc[1] - cf["month_sin"].iloc[2], cf["month_cos"].iloc[1] - cf["month_cos"].iloc[2])
        self.assertLess(d_dec_jan, d_jan_jun)                                    # tháng 12 gần tháng 1 hơn tháng 6

    def test_backtest_split_is_chronological(self):
        y_test, preds = self.ns["backtest"](self.ts["TikTok"])
        self.assertEqual(len(y_test), 7)
        self.assertEqual(list(y_test.index), list(self.ts.index[-7:]))          # tập kiểm tra là các tháng CUỐI
        self.assertEqual(set(preds), set(self.ns["M"]))
        for name, p in preds.items():
            self.assertEqual(len(p), 7, name)
            self.assertTrue(np.isfinite(p.to_numpy(float)).all(), name)

    def test_naive_baselines_are_defined_as_in_course(self):
        y_test, preds = self.ns["backtest"](self.ts["X"])
        s = self.ts["X"]
        pd.testing.assert_series_equal(preds[self.ns["M"][0]], s.shift(1).loc[y_test.index])
        np.testing.assert_allclose(preds[self.ns["M"][1]], s.shift(1).rolling(3).mean().loc[y_test.index])
        pd.testing.assert_series_equal(preds[self.ns["M"][2]], s.shift(12).loc[y_test.index])

    def test_metrics_table_complete_and_finite(self):
        m = self.ns["metrics"]
        self.assertEqual(len(m), 6 * 5)
        self.assertTrue(np.isfinite(m[["MAE", "MSE", "RMSE", "MAPE_%"]].to_numpy()).all())
        np.testing.assert_allclose(m["RMSE"], np.sqrt(m["MSE"]))
        self.assertLess(m["MAPE_%"].min(), 25)                                   # mô hình tốt nhất không quá tệ

    def test_regression_beats_naive_on_multi_step_check(self):
        """Dự báo 3 tháng liền (giống dự báo xa): hồi quy xu hướng + mùa vụ phải thắng hoặc hoà mốc đơn giản ở đa số nền tảng."""
        r = self.ns["roll_tbl"]
        m3 = r.loc["M3 Hồi quy: xu hướng + mùa vụ"]
        naive = r.drop(index="M3 Hồi quy: xu hướng + mùa vụ").min()
        self.assertGreaterEqual(int((m3 <= naive).sum()), 4)

    def test_forecast_is_sane(self):
        fc, summary = self.ns["forecast"], self.ns["fc_summary"]
        for pf, f in fc.items():
            self.assertEqual(len(f), 12, pf)
            self.assertEqual(str(f.index[0].date()), "2026-12-01", pf)
            self.assertEqual(str(f.index[-1].date()), "2027-11-01", pf)
            self.assertTrue((f["du_bao"] > 0).all(), pf)
            self.assertTrue(((f["can_duoi"] < f["du_bao"]) & (f["du_bao"] < f["can_tren"])).all(), pf)
            expected = f["du_bao"].sum() / self.ts[pf].iloc[-12:].sum() * 100 - 100
            self.assertAlmostEqual(summary.loc[pf, "tang_truong_%"], expected, places=0)
        self.assertEqual(summary["tang_truong_%"].idxmax(), "TikTok")            # nền tảng có xu hướng người theo dõi tăng nhanh nhất
        self.assertLess(summary.loc["X", "tang_truong_%"], summary.loc["TikTok", "tang_truong_%"])

    def test_seasonal_peak_is_year_end(self):
        peak = self.ns["seasonal_index"].mean().idxmax()
        self.assertIn(peak, (11, 12, 1, 2))                                       # cài đặt: cao điểm quanh 11/12/Tết

    def test_elasticity_recovered_and_raw_is_biased(self):
        e, lo, hi = self.ns["elasticity"], *self.ns["ci"]
        self.assertTrue(lo < 0.12 < hi, f"khoảng tin cậy [{lo:.3f}, {hi:.3f}] không chứa giá trị thật 0.12")
        self.assertGreater(self.ns["raw_slope"], 1.5 * e, "cách thô phải đánh giá quá cao so với cách đã kiểm soát")

    def test_budget_scenarios_are_monotonic(self):
        sc = self.ns["scenario"]
        for pf, g in sc.groupby("nen_tang"):
            g = g.set_index("doi_ngan_sach_%")["tuong_tac_thay_doi_%"]
            self.assertLess(g[-20], 0, pf)
            self.assertGreater(g[20], 0, pf)
            self.assertGreater(g[50], g[20], pf)
            self.assertLess(g[20], 10, pf)                                        # co giãn nhỏ: +20% ngân sách không thể tăng vài chục %

    def test_post_level_model_beats_nothing_but_platform_dominates(self):
        pm = self.ns["post_metrics"]
        self.assertGreater(pm.iloc[0, 0], 0.5)                                    # biết nền tảng đã giải thích > 50%
        self.assertGreaterEqual(pm.iloc[2, 0], pm.iloc[0, 0] - 0.01)


class TestConclusionsAreGroundedInData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _STATE["ns"]

    def test_insights_exist_and_contain_no_placeholders(self):
        ins = self.ns["insights"]
        self.assertEqual(len(ins), 8)
        for line in ins + self.ns["for_business"] + self.ns["for_users"]:
            self.assertNotRegex(line, r"\bnan\b|None|\{|\}", line)

    def test_ranking_sentence_matches_computed_ranking(self):
        order = self.ns["summary"]["er_trung_vi"].sort_values(ascending=False).index.tolist()
        self.assertEqual(order, ["TikTok", "Instagram", "YouTube", "Facebook", "X"])
        self.assertIn(" > ".join(order), self.ns["insights"][0])

    def test_forecast_sentence_uses_the_computed_growth(self):
        total = (self.ns["next12"].sum() / self.ns["last12"].sum() - 1) * 100
        self.assertIn(f"{total:+.1f}%", self.ns["insights"][1])
        self.assertIn("nếu xu hướng hiện tại tiếp tục", self.ns["insights"][1])      # cảnh báo ngoại suy luôn đi kèm

    def test_budget_sentence_warns_that_raw_correlation_misleads(self):
        line = self.ns["insights"][5]
        self.assertIn(f"{self.ns['elasticity']:.2f}", line)
        self.assertIn(f"{self.ns['raw_slope']:.2f}", line)

    def test_real_differences_require_pvalue_and_effect_size(self):
        ce = self.ns["content_effects"]
        real = ce[ce["ket_luan"] == "khác biệt thật"]
        self.assertTrue(((real["p"] < 0.05) & (real["chenh_lech_pct"] >= 5)).all())
        fake = ce[ce["ket_luan"] != "khác biệt thật"]
        self.assertTrue(((fake["p"] >= 0.05) | (fake["chenh_lech_pct"] < 5)).all())

    def test_built_in_content_effects_found(self):
        ce = self.ns["content_effects"].set_index(["nen_tang", "yeu_to"])
        self.assertEqual(ce.loc[("Instagram", "Định dạng bài"), "nhom_tot_nhat"], "video ngắn")
        self.assertEqual(ce.loc[("X", "Định dạng bài"), "nhom_tot_nhat"], "văn bản")
        self.assertEqual(ce.loc[("Facebook", "Định dạng bài"), "nhom_tot_nhat"], "ảnh")
        self.assertEqual(ce.loc[("TikTok", "Khung giờ đăng"), "nhom_tot_nhat"], "Tối (18-23h)")
        self.assertEqual(ce.loc[("X", "Cuối tuần/ngày thường"), "nhom_tot_nhat"], "ngày thường")      # X giảm cuối tuần

    def test_caveats_always_present_in_saved_report(self):
        with open(os.path.join(_STATE["tmp"], "output", "insights.md"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("DỮ LIỆU GIẢ LẬP", text.split("## Business insight")[0])
        self.assertIn("tương quan", text)
        self.assertIn("YouTube không có lượt chia sẻ", text)
        self.assertIn("Khuyến nghị cho doanh nghiệp", text)
        self.assertIn("Khuyến nghị cho người dùng", text)

    def test_all_output_files_and_figures_written(self):
        out = os.path.join(_STATE["tmp"], "output")
        for name in ["posts_cleaned.csv", "platform_summary.csv", "content_effects.csv", "model_metrics.csv",
                     "forecast_12m.csv", "scenario_budget.csv", "insights.md"]:
            self.assertTrue(os.path.exists(os.path.join(out, name)), name)
        figs = [f for f in os.listdir(os.path.join(out, "figures")) if f.endswith(".png")]
        self.assertEqual(len(figs), 15)
        forecast_csv = pd.read_csv(os.path.join(out, "forecast_12m.csv"))
        self.assertEqual(len(forecast_csv), 60)


# ----------------------------------------------------------------------
class TestNotebookBuilder(unittest.TestCase):
    def test_split_cells(self):
        text = "x = 1\n# %% [markdown]\n# # Tiêu đề\n# nội dung\n#\n# %%\nprint('a')\n\n# %%\n\n# %%\ny = 2\n"
        cells = builder.split_cells(text)
        self.assertEqual([k for k, _ in cells], ["markdown", "code", "code"])
        self.assertEqual(cells[0][1], "# Tiêu đề\nnội dung\n")
        self.assertEqual(cells[1][1], "print('a')")
        self.assertEqual(cells[2][1], "y = 2")

    def test_to_lines_roundtrip(self):
        self.assertEqual("".join(builder.to_lines("a\nb\nc")), "a\nb\nc")
        self.assertEqual(builder.to_lines("a"), ["a"])

    def test_every_code_cell_is_valid_python(self):
        with open(os.path.join(ROOT, "bai_tap_lon.py"), encoding="utf-8") as f:
            cells = builder.split_cells(f.read())
        self.assertGreater(len(cells), 60)
        for i, (kind, src) in enumerate(cells):
            if kind == "code":
                compile(src, f"<ô {i}>", "exec")

    def _build_in_temp(self, execute):
        tmp = tempfile.mkdtemp(prefix="btl_nb_")
        self.addCleanup(shutil.rmtree, tmp, True)
        for name in ["bai_tap_lon.py", "build_notebook.py", "tao_du_lieu.py"]:
            shutil.copy(os.path.join(ROOT, name), tmp)
        shutil.copytree(os.path.join(_STATE["tmp"], "data"), os.path.join(tmp, "data"))
        env = {k: v for k, v in os.environ.items() if k not in ("BTL_DIR", "BTL_NOTEBOOK")}
        cmd = [sys.executable, "build_notebook.py"] + (["--execute"] if execute else [])
        res = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(res.returncode, 0, res.stderr[-1500:])
        with open(os.path.join(tmp, "bai_tap_lon.ipynb"), encoding="utf-8") as f:
            return json.load(f)

    def test_build_without_execution_gives_valid_empty_notebook(self):
        nb = self._build_in_temp(execute=False)
        self.assertEqual(nb["nbformat"], 4)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreater(len(code), 40)
        self.assertTrue(all(c["outputs"] == [] and c["execution_count"] is None for c in code))
        self.assertEqual(nb["cells"][0]["cell_type"], "markdown")

    @unittest.skipIf(SKIP_SLOW, "bỏ qua bài dựng notebook có chạy (SKIP_SLOW=1)")
    def test_build_with_execution_embeds_real_results_without_errors(self):
        nb = self._build_in_temp(execute=True)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        outs = [o for c in code for o in c["outputs"]]
        self.assertFalse(any(o["output_type"] == "error" for o in outs))
        self.assertEqual(sum("image/png" in o.get("data", {}) for o in outs), 15)
        self.assertGreater(sum("text/html" in o.get("data", {}) for o in outs), 15)          # bảng hiển thị dạng HTML
        text = "".join("".join(o.get("text", [])) for o in outs if o["output_type"] == "stream")
        self.assertIn("BUSINESS INSIGHT", text)
        self.assertEqual([c["execution_count"] for c in code], list(range(1, len(code) + 1)))


if __name__ == "__main__":
    unittest.main()