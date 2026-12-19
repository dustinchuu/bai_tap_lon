# -*- coding: utf-8 -*-
"""
TẠO DỮ LIỆU GIẢ LẬP CHO BÀI TẬP LỚN: PHÂN TÍCH VÀ SO SÁNH TƯƠNG TÁC GIỮA CÁC MẠNG XÃ HỘI

*** ĐÂY LÀ DỮ LIỆU GIẢ LẬP (được thầy cho phép). Kết luận rút ra từ nó phản ánh các GIẢ ĐỊNH bên dưới,
    không phải bằng chứng về hành vi thật của người dùng. Báo cáo phải ghi rõ điều này. ***

Dữ liệu gồm 8 file, MỖI NGUỒN MỘT ĐỊNH DẠNG và một cách đặt tên cột riêng (giống thực tế khi tải từ từng nền tảng):
    data/facebook_posts.csv      Facebook   (CSV,  ngày dạng dd/mm/YYYY HH:MM)
    data/instagram_posts.csv     Instagram  (CSV,  ngày ISO)
    data/tiktok_posts.json       TikTok     (JSON, ngày dạng epoch giây, UTC)
    data/youtube_videos.xlsx     YouTube    (Excel, ngày ISO có chữ Z = UTC, KHÔNG có lượt chia sẻ)
    data/x_posts.csv             X          (CSV)
    data/brands.xlsx             hồ sơ 12 thương hiệu (ngành hàng, thành phố, quy mô)
    data/campaigns.csv           ngân sách quảng cáo theo thương hiệu x nền tảng x tháng
    data/calendar.json           lịch sự kiện theo tháng (Tết, 11.11, Giáng sinh...), CÓ CẢ 12 THÁNG TƯƠNG LAI

Thiết kế:
  - 12 thương hiệu có mặt trên cả 5 nền tảng, 36 tháng (12/2023 - 11/2026), khoảng 25.000 bài đăng.
  - Mức tương tác nền của từng nền tảng neo theo benchmark công bố (Socialinsider 2026, tỷ lệ tương tác trên
    người theo dõi năm 2025: TikTok ~3.7%, Instagram ~0.48%, Facebook ~0.15%, X ~0.12%).
    YouTube KHÔNG có trong benchmark đó: mức của YouTube là giả định của tác giả, độ tin cậy thấp.
  - Tăng trưởng người theo dõi: TikTok nhanh nhất, Facebook/X gần như đi ngang (nhận định định tính của
    Emplifi 2026); tốc độ cụ thể mỗi tháng là giả định.
  - Mùa vụ, sự kiện, ngân sách quảng cáo (co giãn 0.12), khung giờ vàng, hiệu ứng cuối tuần, hashtag... đều là
    GIẢ ĐỊNH minh hoạ, ghi đầy đủ trong data/simulation_assumptions.json.
  - Có chủ ý chèn lỗi (trùng lặp, ngày sai, "1.2K", số âm, thiếu, ngoại lệ) để bước làm sạch có việc để làm.

Cách chạy:
  python tao_du_lieu.py                      # mặc định: 12 thương hiệu, seed 42, 3% dữ liệu bẩn
  python tao_du_lieu.py --brands 16 --seed 7 --dirty 0.05
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

START = pd.Timestamp("2023-12-01")      # tháng đầu tiên của dữ liệu
N_MONTHS = 36                           # 12/2023 -> 11/2026 (đúng "3 năm gần đây")
N_FUTURE = 12                           # lịch sự kiện có thêm 12 tháng tương lai (12/2026 -> 11/2027)
REF_FOLLOWERS = 50_000
SIZE_EXPONENT = -0.12                   # tài khoản càng lớn, tỷ lệ tương tác trên người theo dõi càng thấp
BRAND_SIGMA = 0.25
BRAND_PLATFORM_SIGMA = 0.20
VIRAL_PROB = 0.03
VIRAL_LOGMEAN, VIRAL_LOGSD = 1.2, 0.5
BUDGET_ELASTICITY = 0.12                # tăng 1% ngân sách -> tăng ~0.12% tương tác (GIẢ ĐỊNH)
REF_BUDGET = 6.0                        # triệu đồng/tháng

# Hệ số mùa vụ chung theo tháng (giả định)
SEASON = {1: 1.02, 2: 1.03, 5: 0.97, 6: 0.95, 7: 0.93, 8: 0.96, 11: 1.05, 12: 1.08}
# Hệ số mùa vụ của NGÂN SÁCH (doanh nghiệp chi nhiều hơn dịp Tết, 11.11, cuối năm): tạo yếu tố gây nhiễu có chủ ý
BUDGET_SEASON = {1: 1.2, 2: 1.3, 7: 0.8, 11: 1.5, 12: 1.6}

PLATFORMS = {
    "Facebook": {
        "median_er_full": 0.15, "calibration": "Socialinsider 2026: 0.15%",
        "comments_per_like": 0.06, "shares_per_like": 0.12, "likes_per_view": 0.03,
        "observes_shares": True, "views_formats": ["video", "reel"],
        "formats": {"photo": [0.35, 1.20], "video": [0.20, 1.00], "reel": [0.15, 1.10],
                    "link": [0.20, 0.70], "text": [0.10, 0.80]},
        "hour_peaks": [[20, 2.0, 0.35], [12, 1.5, 0.15]], "weekend_mult": 1.10,
        "hashtag_effect": -0.01, "question_mult": 1.10,
        "posts_per_month": 11, "followers_ratio": 1.0, "monthly_growth": 0.000, "noise_sigma": 0.55,
        "budget_share": 0.30,
    },
    "Instagram": {
        "median_er_full": 0.50, "calibration": "Socialinsider 2026: 0.48%",
        "comments_per_like": 0.04, "shares_per_like": 0.10, "likes_per_view": 0.04,
        "observes_shares": True, "views_formats": ["reel"],
        "formats": {"photo": [0.25, 0.80], "carousel": [0.35, 1.00], "reel": [0.40, 1.80]},
        "hour_peaks": [[20, 2.0, 0.40], [12, 1.5, 0.20]], "weekend_mult": 1.05,
        "hashtag_effect": 0.04, "question_mult": 1.05,
        "posts_per_month": 11, "followers_ratio": 0.8, "monthly_growth": 0.005, "noise_sigma": 0.50,
        "budget_share": 0.25,
    },
    "TikTok": {
        "median_er_full": 3.00, "calibration": "Socialinsider 2026: 3.70% (2025), 2.50% (2026)",
        "comments_per_like": 0.03, "shares_per_like": 0.06, "likes_per_view": 0.025,
        "observes_shares": True, "views_formats": ["video", "photo"],
        "formats": {"video": [0.85, 1.00], "photo": [0.15, 0.70]},
        "hour_peaks": [[21, 2.5, 0.45]], "weekend_mult": 1.15,
        "hashtag_effect": 0.02, "question_mult": 1.05,
        "posts_per_month": 14, "followers_ratio": 1.5, "monthly_growth": 0.040, "noise_sigma": 0.80,
        "budget_share": 0.25,
    },
    "YouTube": {
        "median_er_full": 0.25,
        "calibration": "KHÔNG có trong benchmark Socialinsider. Giả định của tác giả, tham khảo thô một số liệu ngành "
                       "làm đẹp của Dash Social (~0.2% trên người đăng ký): độ tin cậy THẤP",
        "comments_per_like": 0.03, "shares_per_like": 0.05, "likes_per_view": 0.01,
        "observes_shares": False, "views_formats": ["short", "medium", "long", "live"],
        "formats": {"short": [0.30, 1.00], "medium": [0.35, 1.10], "long": [0.28, 0.90], "live": [0.07, 0.80]},
        "hour_peaks": [[19, 2.5, 0.30]], "weekend_mult": 1.20,
        "hashtag_effect": 0.00, "question_mult": 1.03,
        "posts_per_month": 5, "followers_ratio": 0.5, "monthly_growth": 0.010, "noise_sigma": 0.50,
        "budget_share": 0.10,
    },
    "X": {
        "median_er_full": 0.10, "calibration": "Socialinsider 2026: 0.12%",
        "comments_per_like": 0.08, "shares_per_like": 0.15, "likes_per_view": 0.012,
        "observes_shares": True, "views_formats": ["text", "photo", "video", "link", "gif"],
        "formats": {"text": [0.40, 1.20], "photo": [0.25, 1.00], "video": [0.15, 0.90],
                    "link": [0.15, 0.70], "gif": [0.05, 1.10]},
        "hour_peaks": [[9, 1.5, 0.25], [18, 1.5, 0.20]], "weekend_mult": 0.85,
        "hashtag_effect": 0.01, "question_mult": 1.10,
        "posts_per_month": 17, "followers_ratio": 0.4, "monthly_growth": -0.002, "noise_sigma": 0.60,
        "budget_share": 0.10,
    },
}

TOPICS = ["khuyến mãi", "sản phẩm mới", "mẹo hay", "review", "livestream", "tuyển dụng", "câu chuyện thương hiệu",
          "giveaway", "hướng dẫn", "cảm ơn khách hàng", "xu hướng", "hậu trường"]
HASHTAGS = ["#sale", "#new", "#tips", "#review", "#live", "#hanoi", "#viral", "#giveaway", "#trend", "#hot",
            "#vietnam", "#cuahang"]
EMOJIS = ["🔥", "😍", "🎉", "👉", "❤️", "✨"]
INDUSTRIES = ["thời trang", "mỹ phẩm", "ẩm thực", "công nghệ", "du lịch", "giáo dục", "đồ gia dụng", "thể thao"]
CITIES = ["Hà Nội", "TP.HCM", "Đà Nẵng", "Cần Thơ", "Hải Phòng"]

# Tên định dạng bài đăng như xuất ra từ từng nền tảng (khác nhau giữa các nền tảng)
NATIVE_FORMAT = {
    "Facebook": {"photo": "Photo", "video": "Video", "reel": "Reel", "link": "Link", "text": "Status"},
    "Instagram": {"photo": "IMAGE", "carousel": "CAROUSEL_ALBUM", "reel": "REELS"},
    "TikTok": {"video": "video", "photo": "photo_mode"},
    "YouTube": {"short": "short", "medium": "medium", "long": "long", "live": "live"},
    "X": {"text": "tweet", "photo": "image", "video": "video", "link": "link", "gif": "gif"},
}

SOURCES = [
    "Socialinsider, 2026 Social Media Benchmarks (70 triệu bài đăng): tỷ lệ tương tác trên người theo dõi năm 2025 "
    "TikTok 3.70%, Instagram 0.48%, Facebook 0.15%, X 0.12%.",
    "Emplifi, 2026 Social Media Benchmarks: TikTok tăng người theo dõi nhanh nhất, X và Facebook gần như đi ngang "
    "(nhận định định tính, tốc độ cụ thể trong dữ liệu là giả định).",
    "Dash Social, 2026 Social Media Benchmark Report: Reels có tỷ lệ tương tác cao gần gấp đôi carousel trên Instagram.",
    "Buffer, 2026 benchmarks: dạng bài tốt nhất trên Facebook là ảnh, trên X là văn bản.",
]
NOT_BENCHMARKED = [
    "Mức tương tác nền của YouTube", "Tốc độ tăng người theo dõi mỗi tháng", "Mùa vụ theo tháng",
    "Hệ số sự kiện (Tết, 11.11, Giáng sinh...)", "Độ co giãn của tương tác theo ngân sách quảng cáo (0.12)",
    "Phân bổ ngân sách giữa các nền tảng", "Khung giờ vàng", "Hiệu ứng cuối tuần", "Hiệu ứng hashtag",
    "Hiệu ứng câu hỏi", "Hiệu ứng quy mô tài khoản", "Tỷ lệ comment/share trên like", "Tỷ lệ like trên lượt xem",
]


# ----------------------------------------------------------------------
# CÁC HÀM PHỤ
# ----------------------------------------------------------------------
def hour_multiplier(hours, peaks):
    m = np.ones(len(hours))
    for centre, width, amp in peaks:
        m += amp * np.exp(-0.5 * ((hours - centre) / width) ** 2)
    return m


HOUR_P = np.array([0.03 / 6] * 6 + [0.97 / 18] * 18)      # phân bố giờ đăng của thương hiệu
HOUR_P = HOUR_P / HOUR_P.sum()


def make_caption(rng, platform, n_tags, has_question):
    k = 1 if platform == "X" else int(rng.integers(2, 5))
    words = list(rng.choice(TOPICS, k, replace=False))
    if has_question:
        words.append("bạn nghĩ sao?")
    if n_tags:
        words += list(rng.choice(HASHTAGS, n_tags, replace=False))
    words += list(rng.choice(EMOJIS, int(rng.integers(0, 3))))
    return " ".join(words)


def build_calendar():
    """Lịch sự kiện theo tháng cho 36 tháng quá khứ + 12 tháng tương lai. Mỗi tháng đúng MỘT dòng (khoá: month)."""
    months = pd.date_range(START, periods=N_MONTHS + N_FUTURE, freq="MS")
    tet = {"2024-02", "2025-01", "2026-02", "2027-02"}                # tháng có mùng 1 Tết Nguyên Đán
    rows = []
    for m in months:
        key, mn = m.strftime("%Y-%m"), m.month
        names, mult = [], 1.0
        if key in tet:
            names.append("Tết Nguyên Đán"); mult *= 1.12
        if mn == 2:
            names.append("Valentine 14/2"); mult *= 1.04
        if mn == 3:
            names.append("Quốc tế Phụ nữ 8/3"); mult *= 1.03
        if mn in (4, 5):
            names.append("Lễ 30/4 - 1/5"); mult *= 1.02
        if mn == 9:
            names.append("Quốc khánh 2/9"); mult *= 1.03
        if mn == 10:
            names.append("Phụ nữ Việt Nam 20/10"); mult *= 1.04
        if mn == 11:
            names.append("11.11 và Black Friday"); mult *= 1.10
        if mn == 12:
            names.append("12.12 và Giáng sinh"); mult *= 1.08
        rows.append({"month": key, "event": " + ".join(names) if names else "Không có",
                     "event_multiplier": round(mult, 4), "is_holiday": int(bool(names))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# SINH DỮ LIỆU SẠCH (chuẩn chung, chưa có lỗi, chưa chia theo nền tảng)
# ----------------------------------------------------------------------
def simulate_clean(n_brands=12, seed=42):
    """Trả về (posts, brands, campaigns, calendar), tất cả đều SẠCH."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(START, periods=N_MONTHS, freq="MS")
    cal = build_calendar()
    event_arr = cal["event_multiplier"].to_numpy()[:N_MONTHS]
    season_arr = np.array([SEASON.get(m.month, 1.0) for m in months])
    se = season_arr * event_arr
    season_arr, event_arr = season_arr / se.mean(), event_arr          # (mùa vụ x sự kiện) có trung bình bằng 1
    bseason_arr = np.array([BUDGET_SEASON.get(m.month, 1.0) for m in months])

    brand_base = REF_FOLLOWERS * rng.lognormal(0, 0.9, n_brands)
    brand_quality = rng.normal(0, BRAND_SIGMA, n_brands)
    pnames = list(PLATFORMS)

    # Ngân sách quảng cáo (triệu đồng/tháng) theo thương hiệu x nền tảng x tháng
    budget = np.zeros((n_brands, len(pnames), N_MONTHS))
    camp_rows = []
    for b in range(n_brands):
        for pi, pname in enumerate(pnames):
            val = (20.0 * brand_base[b] / REF_FOLLOWERS * bseason_arr * PLATFORMS[pname]["budget_share"]
                   * rng.lognormal(0, 0.35, N_MONTHS))
            val = np.where(rng.random(N_MONTHS) < 0.08, 0.0, val)        # 8% tháng không chạy quảng cáo
            val = np.round(val, 1)
            budget[b, pi] = val
            for mi, m in enumerate(months):
                ctype = "Không chạy" if val[mi] == 0 else ("Khuyến mãi" if cal["is_holiday"].iloc[mi] else "Nhận diện thương hiệu")
                camp_rows.append({"brand_id": f"Brand{b + 1:02d}", "platform": pname, "month": m.strftime("%Y-%m"),
                                  "ad_budget_mvnd": val[mi], "campaign_type": ctype})
    campaigns = pd.DataFrame(camp_rows)

    frames = []
    for b in range(n_brands):
        brand = f"Brand{b + 1:02d}"
        for pi, pname in enumerate(pnames):
            cfg = PLATFORMS[pname]
            counts = rng.poisson(cfg["posts_per_month"], N_MONTHS)
            n = int(counts.sum())
            m_idx = np.repeat(np.arange(N_MONTHS), counts)
            month_start = months[m_idx]
            day = (rng.random(n) * month_start.days_in_month).astype(int)
            hour = rng.choice(24, size=n, p=HOUR_P)
            created = month_start + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hour, unit="h") \
                + pd.to_timedelta(rng.integers(0, 60, n), unit="m")

            fmts = list(cfg["formats"])
            probs = np.array([cfg["formats"][f][0] for f in fmts])
            fmt = rng.choice(fmts, size=n, p=probs / probs.sum())
            fmt_mult = np.array([cfg["formats"][f][1] for f in fmt])
            hour_norm = float(np.sum(HOUR_P * hour_multiplier(np.arange(24), cfg["hour_peaks"])))
            fmt_norm = float(np.sum(probs / probs.sum() * np.array([cfg["formats"][f][1] for f in fmts])))

            pb_effect = rng.normal(0, BRAND_PLATFORM_SIGMA)
            followers = brand_base[b] * cfg["followers_ratio"] * np.exp(pb_effect) * (1 + cfg["monthly_growth"]) ** m_idx

            max_tags = 6 if pname in ("Instagram", "TikTok") else 3
            n_tags = rng.integers(0, max_tags + 1, n)
            has_q = rng.random(n) < 0.30
            weekend = created.dayofweek >= 5
            bud = budget[b, pi, m_idx]
            budget_factor = ((1 + bud) / (1 + REF_BUDGET)) ** BUDGET_ELASTICITY
            viral = np.where(rng.random(n) < VIRAL_PROB, rng.lognormal(VIRAL_LOGMEAN, VIRAL_LOGSD, n), 1.0)

            er_full = (cfg["median_er_full"] / 100
                       * np.exp(brand_quality[b] + pb_effect)
                       * (followers / REF_FOLLOWERS) ** SIZE_EXPONENT
                       * fmt_mult / fmt_norm
                       * hour_multiplier(hour, cfg["hour_peaks"]) / hour_norm
                       * np.where(weekend, cfg["weekend_mult"], 1.0)
                       * season_arr[m_idx] * event_arr[m_idx] * budget_factor
                       * (1 + cfg["hashtag_effect"] * np.minimum(n_tags, 5))
                       * np.where(has_q, cfg["question_mult"], 1.0)
                       * viral
                       * rng.lognormal(0, cfg["noise_sigma"], n))
            total = er_full * followers
            c, s = cfg["comments_per_like"], cfg["shares_per_like"]
            likes = rng.poisson(total / (1 + c + s))
            comments = rng.poisson(likes * c * rng.lognormal(0, 0.2, n))
            shares = rng.poisson(likes * s * rng.lognormal(0, 0.2, n)).astype(float)
            if not cfg["observes_shares"]:
                shares[:] = np.nan                                   # nền tảng không cung cấp lượt chia sẻ
            views = (likes + 1) / (cfg["likes_per_view"] * rng.lognormal(0, 0.15, n))
            views = np.where(np.isin(fmt, cfg["views_formats"]), np.round(views), np.nan)

            frames.append(pd.DataFrame({
                "platform": pname, "brand_id": brand,
                "post_id": [f"{pname[:2].upper()}-{brand}-{i:04d}" for i in range(n)],
                "created_time": created, "post_type": fmt,
                "caption": [make_caption(rng, pname, int(t), bool(q)) for t, q in zip(n_tags, has_q)],
                "likes": likes, "comments": comments, "shares": shares, "views": views,
                "followers": np.round(followers).astype(int),
            }))
    posts = pd.concat(frames, ignore_index=True)

    brands = pd.DataFrame({
        "ma_thuong_hieu": [f"Brand{b + 1:02d}" for b in range(n_brands)],
        "ten_thuong_hieu": [f"Thương hiệu {b + 1:02d}" for b in range(n_brands)],
        "nganh_hang": rng.choice(INDUSTRIES, n_brands),
        "thanh_pho": rng.choice(CITIES, n_brands),
        "nam_thanh_lap": rng.integers(2008, 2023, n_brands),
    })
    q1, q2 = np.quantile(brand_base, [1 / 3, 2 / 3])
    brands["quy_mo"] = np.where(brand_base < q1, "nhỏ", np.where(brand_base < q2, "vừa", "lớn"))
    return posts, brands, campaigns, cal


# ----------------------------------------------------------------------
# XUẤT RA TỪNG NGUỒN (mỗi nền tảng một cách đặt tên cột, một định dạng ngày/giờ, một loại file)
# ----------------------------------------------------------------------
def to_native(posts, platform):
    p = posts[posts["platform"] == platform].reset_index(drop=True)
    fmt = p["post_type"].map(NATIVE_FORMAT[platform])
    local = p["created_time"]
    b = p["brand_id"].str.extract(r"(\d+)")[0]
    if platform == "Facebook":
        return pd.DataFrame({
            "post_id": p["post_id"], "page_name": "Brand" + b + " - Fanpage",
            "published_at": local.dt.strftime("%d/%m/%Y %H:%M"), "post_format": fmt, "message": p["caption"],
            "reactions": p["likes"], "comments_count": p["comments"], "shares_count": p["shares"],
            "video_views": p["views"], "page_followers": p["followers"]})
    if platform == "Instagram":
        return pd.DataFrame({
            "media_id": p["post_id"], "username": "brand" + b + ".vn",
            "timestamp": local.dt.strftime("%Y-%m-%dT%H:%M:%S"), "media_type": fmt, "caption": p["caption"],
            "like_count": p["likes"], "comments_count": p["comments"], "shares_count": p["shares"],
            "plays": p["views"], "followers_count": p["followers"]})
    if platform == "TikTok":
        epoch = ((local - pd.Timedelta(hours=7)) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
        return pd.DataFrame({
            "video_id": p["post_id"], "author": "@brand" + b, "create_time": epoch.astype(float),
            "type": fmt, "desc": p["caption"], "digg_count": p["likes"], "comment_count": p["comments"],
            "share_count": p["shares"], "play_count": p["views"], "fans": p["followers"]})
    if platform == "YouTube":
        utc = (local - pd.Timedelta(hours=7)).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        return pd.DataFrame({
            "videoId": p["post_id"], "channelTitle": "Brand" + b + " Channel", "publishedAt": utc,
            "format": fmt, "title": p["caption"], "likeCount": p["likes"], "commentCount": p["comments"],
            "viewCount": p["views"], "subscriberCount": p["followers"]})
    return pd.DataFrame({                                              # X
        "tweet_id": p["post_id"], "handle": "@Brand" + b + "_VN",
        "created_at": local.dt.strftime("%Y-%m-%d %H:%M:%S"), "kind": fmt, "text": p["caption"],
        "favorite_count": p["likes"], "reply_count": p["comments"], "retweet_count": p["shares"],
        "impression_count": p["views"], "followers": p["followers"]})


DIRT_COLUMNS = {      # tên cột (id, likes, comments, shares, followers, time, format) của từng nền tảng
    "Facebook": dict(id="post_id", likes="reactions", comments="comments_count", shares="shares_count",
                     followers="page_followers", time="published_at", fmt="post_format"),
    "Instagram": dict(id="media_id", likes="like_count", comments="comments_count", shares="shares_count",
                      followers="followers_count", time="timestamp", fmt="media_type"),
    "TikTok": dict(id="video_id", likes="digg_count", comments="comment_count", shares="share_count",
                   followers="fans", time="create_time", fmt="type"),
    "YouTube": dict(id="videoId", likes="likeCount", comments="commentCount", shares=None,
                    followers="subscriberCount", time="publishedAt", fmt="format"),
    "X": dict(id="tweet_id", likes="favorite_count", comments="reply_count", shares="retweet_count",
              followers="followers", time="created_at", fmt="kind"),
}


def inject_dirt(df, platform, seed, frac=0.03):
    """Chèn lỗi vào dữ liệu của một nền tảng. frac = 0.03 là mức mặc định; frac = 0 thì giữ nguyên dữ liệu sạch."""
    if frac <= 0:
        return df.copy()
    rng = np.random.default_rng(seed)
    c = DIRT_COLUMNS[platform]
    k, n = frac / 0.03, len(df)
    out = df.copy()
    pick = lambda p: rng.random(n) < min(1.0, p * k)

    out[c["likes"]] = out[c["likes"]].astype(object)
    big = (out[c["likes"]].astype(float) >= 1000) & pick(0.30)
    out.loc[big, c["likes"]] = [f"{v / 1000:.1f}K" for v in out.loc[big, c["likes"]].astype(float)]   # "1.2K"
    out.loc[pick(0.003), c["likes"]] = -1                                                              # số âm
    out.loc[pick(0.01), c["likes"]] = np.nan                                                           # thiếu like
    out.loc[pick(0.02), c["comments"]] = np.nan                                                        # thiếu comment
    if c["shares"]:
        out.loc[pick(0.015), c["shares"]] = np.nan
    out.loc[pick(0.005), c["followers"]] = np.nan
    if not pd.api.types.is_numeric_dtype(out[c["time"]]):                # cột ngày dạng chữ (không dùng dtype == object vì pandas 3 đổi kiểu chuỗi)
        out.loc[pick(0.005), c["time"]] = "N/A"                                                        # ngày không hợp lệ
    else:
        out.loc[pick(0.005), c["time"]] = np.nan                                                       # epoch (số): để trống
    m = pick(0.05)
    out.loc[m, c["fmt"]] = [rng.choice([t.upper(), " " + t + " ", t.capitalize()]) for t in out.loc[m, c["fmt"]]]
    spike = pick(0.0015) & out[c["likes"]].apply(lambda v: isinstance(v, (int, float, np.integer, np.floating)) and v > 0)
    out.loc[spike, c["likes"]] = out.loc[spike, c["likes"]].astype(float) * 1000                      # nhập sai số liệu
    out = pd.concat([out, out.sample(frac=0.01 * k, random_state=seed)], ignore_index=True)           # trùng lặp
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def write_assumptions(path, n_brands, seed, dirty):
    info = {
        "CANH_BAO": "DỮ LIỆU GIẢ LẬP. Kết luận từ dữ liệu này phản ánh các giả định dưới đây, không phải bằng chứng thực tế.",
        "tham_so": {"so_thuong_hieu": n_brands, "seed": seed, "muc_du_lieu_ban": dirty, "ngay_bat_dau": str(START.date()),
                    "so_thang": N_MONTHS, "so_thang_tuong_lai_trong_lich": N_FUTURE, "followers_tham_chieu": REF_FOLLOWERS,
                    "size_exponent": SIZE_EXPONENT, "do_co_gian_ngan_sach": BUDGET_ELASTICITY, "ngan_sach_tham_chieu_mvnd": REF_BUDGET,
                    "xac_suat_bai_bung_no": VIRAL_PROB, "mua_vu_theo_thang": SEASON, "mua_vu_ngan_sach": BUDGET_SEASON},
        "nen_tang": PLATFORMS,
        "nguon_hieu_chuan": SOURCES,
        "cac_gia_dinh_khong_co_benchmark": NOT_BENCHMARKED,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


def generate_all(data_dir=DATA_DIR, n_brands=12, seed=42, dirty=0.03, verbose=True):
    """Tạo toàn bộ 8 file dữ liệu + file giả định. Trả về dict các DataFrame SẠCH (để kiểm thử/đối chiếu)."""
    os.makedirs(data_dir, exist_ok=True)
    posts, brands, campaigns, cal = simulate_clean(n_brands, seed)
    path = lambda name: os.path.join(data_dir, name)

    inject_dirt(to_native(posts, "Facebook"), "Facebook", seed + 1, dirty).to_csv(path("facebook_posts.csv"), index=False, encoding="utf-8-sig")
    inject_dirt(to_native(posts, "Instagram"), "Instagram", seed + 2, dirty).to_csv(path("instagram_posts.csv"), index=False, encoding="utf-8-sig")
    inject_dirt(to_native(posts, "TikTok"), "TikTok", seed + 3, dirty).to_json(path("tiktok_posts.json"), orient="records", force_ascii=False, indent=1)
    inject_dirt(to_native(posts, "YouTube"), "YouTube", seed + 4, dirty).to_excel(path("youtube_videos.xlsx"), index=False)
    inject_dirt(to_native(posts, "X"), "X", seed + 5, dirty).to_csv(path("x_posts.csv"), index=False, encoding="utf-8-sig")
    brands.to_excel(path("brands.xlsx"), index=False)
    campaigns.to_csv(path("campaigns.csv"), index=False, encoding="utf-8-sig")
    cal.to_json(path("calendar.json"), orient="records", force_ascii=False, indent=1)
    write_assumptions(path("simulation_assumptions.json"), n_brands, seed, dirty)

    if verbose:
        print(f"Đã tạo dữ liệu giả lập trong: {data_dir}")
        print(f"  {n_brands} thương hiệu x {len(PLATFORMS)} nền tảng x {N_MONTHS} tháng = {len(posts):,} bài đăng (trước khi chèn lỗi)")
        er = (posts["likes"] + posts["comments"] + posts["shares"].fillna(0)) / posts["followers"] * 100
        print("  Trung vị (like+comment+share)/người theo dõi theo nền tảng (%):")
        print(er.groupby(posts["platform"]).median().round(3).sort_values(ascending=False).to_string())
        print("LƯU Ý: đây là dữ liệu GIẢ LẬP. Các giả định nằm trong data/simulation_assumptions.json.")
    return {"posts": posts, "brands": brands, "campaigns": campaigns, "calendar": cal}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tạo dữ liệu giả lập cho bài tập lớn")
    ap.add_argument("--brands", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dirty", type=float, default=0.03, help="mức dữ liệu bẩn, 0 = không chèn lỗi")
    ap.add_argument("--out", default=DATA_DIR)
    args = ap.parse_args(argv)
    generate_all(args.out, args.brands, args.seed, args.dirty)


if __name__ == "__main__":
    main()