# %% [markdown]
# # BÀI TẬP LỚN: CHUYÊN ĐỀ TỐT NGHIỆP 3
# ## Phân tích và so sánh tương tác (like, comment, share) giữa các mạng xã hội: dự báo và khuyến nghị
#
# **Bộ môn Công nghệ phần mềm, Khoa Công nghệ thông tin, Trường ĐH Công nghệ Đông Á**
#
# > **Lưu ý về dữ liệu:** toàn bộ dữ liệu trong bài là **DỮ LIỆU GIẢ LẬP** (được giảng viên cho phép), dựng theo các giả định
# > ghi trong `data/simulation_assumptions.json`. Kết luận trong bài mô tả bộ dữ liệu này, **không phải bằng chứng về hành vi
# > thật của người dùng**. Điểm cốt lõi của bài là *quy trình phân tích*, có thể chạy lại y nguyên với dữ liệu thật.
#
# ### Bài toán
# Một doanh nghiệp (hoặc nhà sáng tạo nội dung) cần chọn nên đầu tư vào mạng xã hội nào, đăng nội dung gì, vào lúc nào.
# Bài phân tích **5 mạng xã hội** (Facebook, Instagram, TikTok, YouTube, X) của **12 thương hiệu** trong **36 tháng**.
#
# ### Cấu trúc bài (bám sát quy trình trong Chương 1)
# | Bước trong quy trình | Cấp độ phân tích | Nội dung trong notebook |
# |---|---|---|
# | B1. Thu thập dữ liệu | | Đọc 8 file thuộc 4 định dạng (CSV, Excel, JSON) |
# | B2. Làm sạch và chuẩn bị | | Thiếu, trùng, sai định dạng, ngoại lệ; **tích hợp** bằng `merge`; tạo đặc trưng |
# | B3. Khám phá dữ liệu (EDA) | **Descriptive**: dữ liệu đang nói gì? | Thống kê mô tả, `groupby`, `pivot_table`, biểu đồ |
# | B4. Phân tích và mô hình | **Diagnostic**: vì sao xảy ra? | So sánh nhóm, tác động của ngân sách, mùa vụ, sự kiện |
# | | **Predictive**: sẽ xảy ra gì? | Chuỗi thời gian, mô hình hồi quy, dự báo 12 tháng (Chương 4) |
# | B5. Trình bày kết quả | **Prescriptive**: nên làm gì? | Kịch bản ngân sách, khuyến nghị cho doanh nghiệp và người dùng |

# %% [markdown]
# ## 0. Chuẩn bị môi trường

# %%
import os
import re
import sys
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib

# Nhận biết đang chạy trong Jupyter hay chạy file .py (PyCharm, terminal)
IN_NOTEBOOK = ("ipykernel" in sys.modules) or (os.environ.get("BTL_NOTEBOOK") == "1")
if not IN_NOTEBOOK:
    matplotlib.use("Agg")          # chạy file .py: chỉ LƯU biểu đồ vào output/figures, không mở cửa sổ

import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:                  # trong Jupyter không có biến __file__
    SCRIPT_DIR = os.getcwd()
BASE_DIR = os.environ.get("BTL_DIR", SCRIPT_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "output")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rc("figure", figsize=(9, 5))
plt.rc("axes", unicode_minus=False)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
RANDOM_STATE = 42
PLATFORM_ORDER = ["TikTok", "Instagram", "YouTube", "Facebook", "X"]     # xếp theo mức tương tác nền (từ cao xuống thấp)


def show(name):
    """Lưu biểu đồ vào output/figures rồi hiển thị (trong notebook)."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    plt.close("all")


def table(obj):
    """Hiển thị bảng: trong notebook hiện bảng đẹp, chạy file .py thì in dạng chữ."""
    hook = globals().get("_display_hook")             # công cụ dựng notebook (build_notebook.py) có thể gắn sẵn hàm hiển thị
    if hook is not None:
        hook(obj)
    elif IN_NOTEBOOK:
        from IPython.display import display           # Jupyter thật
        display(obj)
    else:
        print(obj.to_string() if hasattr(obj, "to_string") else obj)


def add_labels(ax, bars, fmt="{:.2f}", horizontal=False):
    """Ghi giá trị lên đầu mỗi cột (như ví dụ plt.text ở Chương 3)."""
    for b in bars:
        if horizontal:
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(b.get_width()), va="center")
        else:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h, fmt.format(h), ha="center", va="bottom" if h >= 0 else "top")


# %% [markdown]
# ---
# ## B1. THU THẬP DỮ LIỆU
# Dữ liệu đến từ **nhiều nguồn, nhiều định dạng** (Chương 1, bước 1): mỗi nền tảng xuất một kiểu file, đặt tên cột
# riêng và lưu ngày giờ theo cách riêng. Ngoài ra có 3 bảng bổ trợ: hồ sơ thương hiệu, ngân sách quảng cáo, lịch sự kiện.
# Nếu chưa có thư mục `data/`, chương trình tự tạo dữ liệu giả lập bằng `tao_du_lieu.py`.

# %%
NEED = ["facebook_posts.csv", "instagram_posts.csv", "tiktok_posts.json", "youtube_videos.xlsx", "x_posts.csv",
        "brands.xlsx", "campaigns.csv", "calendar.json"]
if not all(os.path.exists(os.path.join(DATA_DIR, f)) for f in NEED):
    sys.path.insert(0, SCRIPT_DIR)
    import tao_du_lieu
    tao_du_lieu.generate_all(DATA_DIR)

p = lambda name: os.path.join(DATA_DIR, name)
facebook = pd.read_csv(p("facebook_posts.csv"))                       # CSV
instagram = pd.read_csv(p("instagram_posts.csv"))                     # CSV
tiktok = pd.read_json(p("tiktok_posts.json"), convert_dates=False)    # JSON
youtube = pd.read_excel(p("youtube_videos.xlsx"))                     # Excel
x_posts = pd.read_csv(p("x_posts.csv"))                               # CSV
brands = pd.read_excel(p("brands.xlsx"))                              # hồ sơ thương hiệu
campaigns = pd.read_csv(p("campaigns.csv"))                           # ngân sách quảng cáo theo tháng
calendar = pd.read_json(p("calendar.json"), convert_dates=False)      # lịch sự kiện theo tháng

raw_tables = {"Facebook": facebook, "Instagram": instagram, "TikTok": tiktok, "YouTube": youtube, "X": x_posts}
for name, t in raw_tables.items():
    print(f"{name:10s}: {t.shape[0]:>6,} dòng x {t.shape[1]:>2} cột | các cột: {list(t.columns)[:5]} ...")
for name, t in [("brands", brands), ("campaigns", campaigns), ("calendar", calendar)]:
    print(f"{name:10s}: {t.shape[0]:>6,} dòng x {t.shape[1]:>2} cột | các cột: {list(t.columns)}")

# %% [markdown]
# **Nhận xét:** mỗi nền tảng dùng tên cột khác nhau (`reactions`, `like_count`, `digg_count`, `likeCount`, `favorite_count`
# đều là *số like*), nên chưa thể ghép trực tiếp. Hãy xem thử dữ liệu thô của Facebook và TikTok:

# %%
table(facebook.head(4))
table(tiktok.head(4))

# %% [markdown]
# ---
# ## B2. LÀM SẠCH VÀ CHUẨN BỊ DỮ LIỆU
# Theo Chương 1, đây là bước tốn nhiều thời gian nhất (70–80%) và quyết định chất lượng phân tích.
# Thứ tự: (2.1) chuẩn hoá cấu trúc, (2.2) sai định dạng, (2.3) trùng lặp, (2.4) thiếu, (2.5) giá trị bất thường,
# (2.6) **tích hợp** các bảng bằng `merge`.

# %% [markdown]
# ### 2.1. Chuẩn hoá cấu trúc: đổi tên cột về một chuẩn chung rồi ghép (`rename`, `concat`)

# %%
STANDARD = ["post_id", "account_raw", "time_raw", "format_raw", "caption", "likes", "comments", "shares", "views", "followers"]
COLUMN_MAP = {      # tên cột riêng của từng nền tảng  ->  tên cột chuẩn
    "Facebook": {"post_id": "post_id", "page_name": "account_raw", "published_at": "time_raw", "post_format": "format_raw",
                 "message": "caption", "reactions": "likes", "comments_count": "comments", "shares_count": "shares",
                 "video_views": "views", "page_followers": "followers"},
    "Instagram": {"media_id": "post_id", "username": "account_raw", "timestamp": "time_raw", "media_type": "format_raw",
                  "caption": "caption", "like_count": "likes", "comments_count": "comments", "shares_count": "shares",
                  "plays": "views", "followers_count": "followers"},
    "TikTok": {"video_id": "post_id", "author": "account_raw", "create_time": "time_raw", "type": "format_raw",
               "desc": "caption", "digg_count": "likes", "comment_count": "comments", "share_count": "shares",
               "play_count": "views", "fans": "followers"},
    "YouTube": {"videoId": "post_id", "channelTitle": "account_raw", "publishedAt": "time_raw", "format": "format_raw",
                "title": "caption", "likeCount": "likes", "commentCount": "comments", "viewCount": "views",
                "subscriberCount": "followers"},          # YouTube không có cột chia sẻ
    "X": {"tweet_id": "post_id", "handle": "account_raw", "created_at": "time_raw", "kind": "format_raw", "text": "caption",
          "favorite_count": "likes", "reply_count": "comments", "retweet_count": "shares", "impression_count": "views",
          "followers": "followers"},
}

frames = []
for platform, t in raw_tables.items():
    t = t.rename(columns=COLUMN_MAP[platform]).reindex(columns=STANDARD)    # cột thiếu (shares của YouTube) -> NaN
    t["platform"] = platform
    frames.append(t)
df = pd.concat(frames, ignore_index=True)
n_raw = len(df)
print(f"Sau khi ghép 5 nền tảng: {df.shape[0]:,} dòng x {df.shape[1]} cột")

# %% [markdown]
# ### 2.2. Dữ liệu sai định dạng (Incorrect Data Format)
# Giá trị đúng nhưng sai kiểu (Chương 1.3): ngày lưu dạng chữ với **4 cách viết khác nhau**, số like lưu dạng chữ như `"1.2K"`,
# tên thương hiệu viết khác nhau (`Brand01 - Fanpage`, `brand01.vn`, `@brand01`...), tên định dạng bài đăng không thống nhất.

# %%
print("Kiểu dữ liệu TRƯỚC khi chuẩn hoá:")
print(df[["time_raw", "likes", "comments", "followers"]].dtypes.to_string())
print("\nVí dụ số like đang là chữ:", df.loc[df["likes"].astype(str).str.contains("K"), "likes"].head(3).tolist())


# %%
def to_number(v):
    """Đổi '1.2K', '3M', '1,234', 'N/A' thành số; không đổi được thì trả NaN."""
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip().upper().replace(",", "")
    m = re.fullmatch(r"([\d.]+)\s*([KM]?)", s)
    if not m:
        return np.nan
    return float(m.group(1)) * {"": 1, "K": 1e3, "M": 1e6}[m.group(2)]


def to_brand_id(text):
    """'brand01.vn', '@Brand01_VN', 'Brand01 Channel' ... -> 'Brand01'."""
    m = re.search(r"(\d+)", str(text))
    return f"Brand{int(m.group(1)):02d}" if m else np.nan


def parse_time(platform, s):
    """Mỗi nền tảng lưu ngày giờ một kiểu -> đưa hết về giờ Việt Nam (datetime)."""
    if platform == "Facebook":                           # '24/05/2024 20:33'
        return pd.to_datetime(s, format="%d/%m/%Y %H:%M", errors="coerce")
    if platform == "TikTok":                             # epoch (giây), UTC -> UTC+7
        return pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="s") + pd.Timedelta(hours=7)
    if platform == "YouTube":                            # '2024-05-24T13:33:00Z' (UTC) -> UTC+7
        return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_convert("Asia/Ho_Chi_Minh").dt.tz_localize(None)
    return pd.to_datetime(s, errors="coerce")            # Instagram, X: ISO


FORMAT_MAP = {      # tên định dạng riêng của từng nền tảng -> nhóm định dạng chung
    "Facebook": {"photo": "ảnh", "video": "video dài", "reel": "video ngắn", "link": "liên kết", "status": "văn bản"},
    "Instagram": {"image": "ảnh", "carousel_album": "nhiều ảnh", "reels": "video ngắn"},
    "TikTok": {"video": "video ngắn", "photo_mode": "ảnh"},
    "YouTube": {"short": "video ngắn", "medium": "video dài", "long": "video dài", "live": "livestream"},
    "X": {"tweet": "văn bản", "image": "ảnh", "video": "video ngắn", "link": "liên kết", "gif": "ảnh"},
}

# (1) Ngày giờ -> kiểu datetime
times = pd.concat([parse_time(pf, g["time_raw"]) for pf, g in df.groupby("platform")]).reindex(df.index)
df["created_time"] = times
# (2) Chữ -> số
for col in ["likes", "comments", "shares", "views", "followers"]:
    df[col] = df[col].apply(to_number)
# (3) Tên thương hiệu và định dạng bài đăng
df["brand_id"] = df["account_raw"].apply(to_brand_id)
fmt_clean = df["format_raw"].astype(str).str.lower().str.strip()
df["format_group"] = [FORMAT_MAP[pf].get(f, "khác") for pf, f in zip(df["platform"], fmt_clean)]

print("Kiểu dữ liệu SAU khi chuẩn hoá:")
print(df[["created_time", "likes", "comments", "followers"]].dtypes.to_string())
print("\nSố thương hiệu nhận diện được:", df["brand_id"].nunique(), "| Nhóm định dạng:", sorted(df["format_group"].unique()))
table(df[["platform", "brand_id", "created_time", "format_group", "likes", "comments", "shares", "followers"]].sample(5, random_state=1))

# %% [markdown]
# ### 2.3. Dữ liệu trùng lặp (Duplicate Data)
# Theo Chương 1: *xác định tiêu chí trùng → tìm bản ghi trùng → giữ một bản hợp lệ*. Tiêu chí: cùng nền tảng và cùng `post_id`.

# %%
n_dup = int(df.duplicated(subset=["platform", "post_id"]).sum())
print(f"Số bản ghi trùng: {n_dup:,} ({n_dup / len(df):.2%})")
df = df.drop_duplicates(subset=["platform", "post_id"])
print(f"Sau khi loại trùng còn {len(df):,} dòng")

# %% [markdown]
# ### 2.4. Dữ liệu thiếu (Missing values)
# Chương 1 nhấn mạnh: **không phải lúc nào cũng xoá dữ liệu thiếu, cần hiểu vì sao nó thiếu.** Ta xem thiếu ở đâu trước khi quyết định.

# %%
count_cols = ["likes", "comments", "shares", "views", "followers"]
missing = df[["created_time"] + count_cols].isna().groupby(df["platform"]).sum()
table(missing)

# %% [markdown]
# **Quyết định xử lý (có lý do):**
# | Cột | Tình trạng | Cách xử lý | Lý do |
# |---|---|---|---|
# | `created_time` | một ít ngày không hợp lệ (`N/A`) | **xoá dòng** (`dropna`) | không có thời gian thì không phân tích theo thời gian được |
# | `likes` | một ít bị thiếu | **xoá dòng** | là chỉ số chính, điền bừa sẽ làm sai kết luận |
# | `comments`, `followers` | thiếu ngẫu nhiên, ít | **điền bằng trung vị của chính tài khoản** (`fillna`) | số liệu của một tài khoản khá ổn định |
# | `shares` của **YouTube** | thiếu 100% | **giữ nguyên NaN** | *không phải lỗi*: YouTube không công bố lượt chia sẻ |
# | `views` | thiếu theo định dạng | **giữ nguyên NaN** | nhiều định dạng bài (ảnh, văn bản) không có lượt xem |

# %%
df["account_key"] = df["platform"] + "|" + df["brand_id"]          # một tài khoản = một thương hiệu trên một nền tảng
n0 = len(df)
df = df.dropna(subset=["created_time", "likes"])
print(f"Xoá {n0 - len(df):,} dòng thiếu thời gian hoặc like")

for col in ["comments", "followers", "shares"]:                     # điền theo trung vị của tài khoản
    df[col] = df[col].fillna(df.groupby("account_key")[col].transform("median"))
df = df.dropna(subset=["followers", "comments"])
print("Thiếu còn lại sau khi xử lý:")
print(df[count_cols].isna().sum().to_string())

# %% [markdown]
# ### 2.5. Giá trị bất thường (số âm, like > view, ngoại lệ)

# %%
n0 = len(df)
for col in ["likes", "comments", "shares"]:
    df = df[~(df[col] < 0)]                                         # số âm là sai dữ liệu
df.loc[df["views"] <= 0, "views"] = np.nan
df = df[~(df["views"].notna() & (df["likes"] > df["views"]))]       # like không thể nhiều hơn lượt xem
print(f"Loại {n0 - len(df):,} dòng số âm hoặc like > view")

# Tỷ lệ tương tác = (like + comment) / người theo dõi x 100: thước đo chung, có ở MỌI nền tảng
df["engagement"] = df["likes"] + df["comments"]
df["er_lc"] = df["engagement"] / df["followers"] * 100

# Ngoại lệ (vd. bài bị nhập sai số liệu gấp 1000 lần): cắt ngưỡng ở phân vị 99,5% của TỶ LỆ trong từng nền tảng.
# Quyết định cắt theo TỶ LỆ (không cắt số like thô) để không làm thiệt các kênh lớn có lượng like lớn hợp lệ.
# Bài vượt ngưỡng được co về ngưỡng bằng cách nhân like, comment, share với CÙNG một hệ số (<1): giữ nguyên cơ cấu
# tương tác của bài và bảo đảm mọi tổng hợp về sau (theo tháng, theo nền tảng) không bị méo bởi vài con số sai.
cap = df.groupby("platform")["er_lc"].transform(lambda s: s.quantile(0.995))
scale = np.where(df["er_lc"] > cap, cap / df["er_lc"], 1.0)
n_out = int((scale < 1).sum())
for col in ["likes", "comments", "shares"]:
    df[col] = df[col] * scale
df["engagement"] = df["likes"] + df["comments"]
df["er_lc"] = df["engagement"] / df["followers"] * 100
print(f"Co {n_out} bài ngoại lệ về ngưỡng 99,5% của tỷ lệ tương tác (cùng hệ số cho like, comment, share)")

# %% [markdown]
# ### 2.6. Tích hợp dữ liệu (`merge`): ghép bài đăng với hồ sơ thương hiệu, ngân sách quảng cáo và lịch sự kiện
# Chương 2: `merge` có 4 kiểu `how` (`inner`, `left`, `right`, `outer`). Ở đây dùng **`left`** để *giữ nguyên mọi bài đăng*,
# chỉ thêm thông tin từ các bảng bổ trợ. Trước hết kiểm tra khoá ghép có **duy nhất** không, vì khoá trùng sẽ làm nhân đôi dòng.

# %%
df["month"] = df["created_time"].dt.to_period("M").astype(str)       # khoá ghép: '2024-02'

assert not campaigns.duplicated(["brand_id", "platform", "month"]).any(), "khoá ngân sách bị trùng"
assert calendar["month"].is_unique and brands["ma_thuong_hieu"].is_unique, "khoá bảng bổ trợ bị trùng"

key = ["brand_id", "platform", "month"]
print("Số dòng bài đăng :", len(df))
print("  merge inner    :", len(df.merge(campaigns, on=key, how="inner")))
print("  merge left     :", len(df.merge(campaigns, on=key, how="left")))
n_outer = len(df.merge(campaigns, on=key, how="outer"))
note = (f"<- hơn left {n_outer - len(df)} dòng: tháng có ngân sách nhưng không có bài đăng nào"
        if n_outer > len(df) else "<- bằng left vì mọi tháng có ngân sách đều có bài đăng")
print("  merge outer    :", n_outer, note)

# %%
n_before = len(df)
# (1) Hồ sơ thương hiệu: tên khoá KHÁC nhau ở hai bảng -> dùng left_on / right_on
df = df.merge(brands, left_on="brand_id", right_on="ma_thuong_hieu", how="left").drop(columns="ma_thuong_hieu")
# (2) Ngân sách quảng cáo: khoá gồm 3 cột
df = df.merge(campaigns, on=key, how="left")
df["ad_budget_mvnd"] = df["ad_budget_mvnd"].fillna(0)                 # không có dòng ngân sách = không chạy quảng cáo
# (3) Lịch sự kiện theo tháng
df = df.merge(calendar, on="month", how="left")
assert len(df) == n_before, "merge làm thay đổi số dòng!"
print(f"Sau 3 lần merge vẫn đúng {len(df):,} dòng (không nhân đôi, không mất dòng). Số cột: {df.shape[1]}")
table(df[["platform", "brand_id", "nganh_hang", "quy_mo", "month", "ad_budget_mvnd", "campaign_type", "event", "event_multiplier"]].head(4))

# %% [markdown]
# ### 2.7. Tổng kết bước làm sạch

# %%
clean_log = pd.Series({
    "Số dòng sau khi ghép 5 nguồn": n_raw,
    "Bản ghi trùng đã loại": n_dup,
    "Số dòng sạch cuối cùng": len(df),
    "Tỷ lệ giữ lại (%)": round(len(df) / n_raw * 100, 2),
})
table(clean_log)
df = df.sort_values("created_time").reset_index(drop=True)
df.to_csv(os.path.join(OUT_DIR, "posts_cleaned.csv"), index=False, encoding="utf-8-sig")

# %% [markdown]
# ---
# ## 3. TẠO ĐẶC TRƯNG (Feature Engineering, Chương 2)
# Biến dữ liệu đã sạch thành các biến phục vụ phân tích: đặc trưng thời gian, nội dung, tỷ trọng trong nhóm,
# trung bình có trọng số, **chỉ số tương đối so với chính tài khoản** (`groupby` + `transform`) và biến giả (`get_dummies`).

# %%
# 3.1. Đặc trưng thời gian
df["year"] = df["created_time"].dt.year
df["quarter"] = df["created_time"].dt.quarter
df["hour"] = df["created_time"].dt.hour
df["weekday"] = df["created_time"].dt.dayofweek                      # 0 = thứ Hai
df["is_weekend"] = (df["weekday"] >= 5).astype(int)
BANDS = ["Đêm (0-5h)", "Sáng (6-11h)", "Trưa (12-13h)", "Chiều (14-17h)", "Tối (18-23h)"]
df["time_band"] = pd.cut(df["hour"], bins=[-1, 5, 11, 13, 17, 23], labels=BANDS)       # chia khoảng bằng pd.cut

# 3.2. Đặc trưng nội dung
df["n_hashtags"] = df["caption"].str.count(r"#\w+")
df["has_question"] = df["caption"].str.contains(r"\?").astype(int)
df["caption_len"] = df["caption"].str.len()

# 3.3. Tỷ trọng của từng định dạng trong mỗi nền tảng (tỷ lệ trong nhóm)
fmt_share = pd.crosstab(df["platform"], df["format_group"], normalize="index").round(3) * 100

# 3.4. Trung bình có trọng số: tỷ lệ tương tác "gộp" theo số người theo dõi (kênh lớn có trọng số lớn hơn)
weighted_er = (df["er_lc"] * df["followers"]).groupby(df["platform"]).sum() / df.groupby("platform")["followers"].sum()

# 3.5. Chỉ số TƯƠNG ĐỐI so với chính tài khoản (groupby + transform): 1.0 = mức thường thấy của tài khoản đó.
#      Dùng để so sánh nội dung mà không bị lẫn với quy mô/phong cách của từng thương hiệu.
df["rel_er"] = df["er_lc"] / df.groupby("account_key")["er_lc"].transform("median")

# 3.6. Quy mô tài khoản theo nhóm phân vị (pd.qcut) trong từng nền tảng
df["size_tier"] = df.groupby("platform")["followers"].transform(lambda s: pd.qcut(s, 4, labels=["Q1 nhỏ", "Q2", "Q3", "Q4 lớn"]))

print("Tỷ trọng định dạng trong từng nền tảng (%):")
table(fmt_share)
print("\nTrung bình có trọng số vs trung bình thường của er_lc (%):")
table(pd.DataFrame({"trung_binh_thuong": df.groupby("platform")["er_lc"].mean(), "co_trong_so_follower": weighted_er}).round(3))

# 3.7. Biến giả (get_dummies) cho nhóm định dạng, dùng ở mô hình ở Phần 7
dummies_demo = pd.get_dummies(df["format_group"], prefix="fmt")
print("\nBiến giả của nhóm định dạng:", list(dummies_demo.columns))

# %% [markdown]
# ---
# ## 4. KHÁM PHÁ DỮ LIỆU (EDA, bước B3)
# Theo Chương 1: *hiểu dữ liệu trước khi phân tích sâu là yêu cầu bắt buộc.* Xem cấu trúc, thống kê mô tả, phân bố và các bất thường.

# %%
print("Số dòng x số cột :", df.shape)
print("Khoảng thời gian :", df["created_time"].min().date(), "->", df["created_time"].max().date())
print("Số thương hiệu   :", df["brand_id"].nunique(), "| Số nền tảng:", df["platform"].nunique())
table(df[["likes", "comments", "shares", "views", "followers", "er_lc", "ad_budget_mvnd"]].describe().round(2))
table(df["platform"].value_counts().to_frame("so_bai"))

# %%
# Phân bố của tỷ lệ tương tác: histogram (ghi số lượng trên mỗi cột như ví dụ ở Chương 3)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
ax[0].hist(df["er_lc"], bins=40, color="skyblue", edgecolor="black")
ax[0].set_title("Tỷ lệ tương tác (like+comment)/người theo dõi (%)")
ax[0].set_xlabel("er_lc (%)")
ax[0].set_ylabel("Số bài đăng")
counts, bins, patches = ax[1].hist(np.log10(df["er_lc"].clip(lower=1e-3)), bins=10, color="skyblue", edgecolor="black")
for count, left, right in zip(counts, bins[:-1], bins[1:]):
    ax[1].text((left + right) / 2, count, int(count), ha="center", va="bottom", fontsize=8)
ax[1].set_title("Cùng dữ liệu, thang log10 (dễ nhìn hơn)")
ax[1].set_xlabel("log10(er_lc)")
show("01_phan_phoi_ty_le_tuong_tac.png")
skew = df["er_lc"].skew()
print(f"Nhận xét: độ lệch (skewness) = {skew:.1f}; trung bình {df['er_lc'].mean():.2f}% lớn hơn trung vị {df['er_lc'].median():.2f}% "
      f"{df['er_lc'].mean() / df['er_lc'].median():.1f} lần -> phân phối LỆCH PHẢI (vài bài rất cao kéo trung bình lên), "
      "nên các so sánh dưới đây dùng TRUNG VỊ thay cho trung bình.")

# %%
# Ma trận tương quan giữa các biến số
cols = ["likes", "comments", "shares", "views", "followers", "er_lc", "ad_budget_mvnd", "hour"]
plt.figure(figsize=(8, 6))
sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Ma trận tương quan (Pearson)")
show("02_ma_tran_tuong_quan.png")
print("Nhận xét: like, comment, share, view và followers tương quan mạnh với nhau vì cùng phụ thuộc QUY MÔ tài khoản; "
      "vì vậy cần dùng tỷ lệ (er_lc) thay cho số like thô khi so sánh.")

# %% [markdown]
# ---
# ## 5. PHÂN TÍCH MÔ TẢ (Descriptive: *dữ liệu đang nói gì?*)

# %% [markdown]
# ### 5.1. Tổng hợp theo nền tảng (`groupby` + `agg`)

# %%
summary = (df.groupby("platform")
             .agg(so_bai=("post_id", "count"), so_thuong_hieu=("brand_id", "nunique"),
                  followers_tb=("followers", "mean"),
                  er_trung_vi=("er_lc", "median"), er_trung_binh=("er_lc", "mean"),
                  like_tb=("likes", "mean"), comment_tb=("comments", "mean"), share_tb=("shares", "mean"))
             .loc[PLATFORM_ORDER].round(3))
summary["binh_luan_tren_100_like"] = (df.groupby("platform")["comments"].sum() / df.groupby("platform")["likes"].sum() * 100).round(2)
summary["chia_se_tren_100_like"] = (df.groupby("platform")["shares"].sum(min_count=1) / df.groupby("platform")["likes"].sum() * 100).round(2)
table(summary)
print("Lưu ý: YouTube không cung cấp lượt chia sẻ nên cột chia sẻ để trống (NaN), không phải bằng 0.")

# %% [markdown]
# ### 5.2. Bảng chéo `pivot_table`: nền tảng x định dạng bài đăng (trung vị er_lc, có tổng `margins`)

# %%
pv = pd.pivot_table(df, values="er_lc", index="platform", columns="format_group", aggfunc="median", margins=True,
                    margins_name="Tất cả").round(3)
table(pv.reindex(PLATFORM_ORDER + ["Tất cả"]))

# %% [markdown]
# ### 5.3. Biểu đồ cột có ghi giá trị: so sánh các nền tảng

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
colors = sns.color_palette("Set2", 5)
bars = ax[0].bar(summary.index, summary["er_trung_vi"], color=colors, edgecolor="black")
add_labels(ax[0], bars, "{:.2f}%")
ax[0].set_title("Tỷ lệ tương tác trung vị theo nền tảng")
ax[0].set_ylabel("er_lc (%)")
bars = ax[1].barh(summary.index[::-1], summary["so_bai"][::-1], color=colors[::-1], edgecolor="black")
add_labels(ax[1], bars, "{:,.0f}", horizontal=True)
ax[1].set_title("Số bài đăng theo nền tảng")
ax[1].set_xlim(0, summary["so_bai"].max() * 1.15)
show("03_so_sanh_nen_tang_cot.png")
top = summary["er_trung_vi"].idxmax()
low = summary["er_trung_vi"].idxmin()
print(f"Nhận xét: {top} có tỷ lệ tương tác trung vị cao nhất ({summary.loc[top, 'er_trung_vi']:.2f}%), {low} thấp nhất "
      f"({summary.loc[low, 'er_trung_vi']:.2f}%): chênh nhau {summary.loc[top, 'er_trung_vi'] / summary.loc[low, 'er_trung_vi']:.0f} lần.")

# %% [markdown]
# ### 5.4. Bảng điều khiển tổng quan: nhiều biểu đồ trong một Figure (`add_subplot`, Chương 3)

# %%
fig = plt.figure(figsize=(14, 9))
ax1 = fig.add_subplot(2, 2, 1)
sns.boxplot(data=df, x="platform", y="er_lc", order=PLATFORM_ORDER, hue="platform", palette="Set2", showfliers=False, legend=False, ax=ax1)
ax1.set_yscale("log")
ax1.set_title("(a) Phân tán tỷ lệ tương tác (thang log)")
ax1.set_xlabel("")
ax2 = fig.add_subplot(2, 2, 2)
mix = pd.DataFrame({"Like": df.groupby("platform")["likes"].sum(), "Comment": df.groupby("platform")["comments"].sum(),
                    "Share": df.groupby("platform")["shares"].sum()}).loc[PLATFORM_ORDER].fillna(0)
(mix.div(mix.sum(axis=1), axis=0) * 100).plot(kind="bar", stacked=True, ax=ax2, color=["#4C72B0", "#DD8452", "#55A868"], rot=0)
ax2.set_title("(b) Cơ cấu tương tác (%), Share=0 nghĩa là không có số liệu")
ax2.set_ylim(0, 118)
ax2.legend(loc="upper center", ncol=3, fontsize=8)
ax2.set_xlabel("")
ax3 = fig.add_subplot(2, 2, 3)
samp = df.sample(4000, random_state=RANDOM_STATE)
sns.scatterplot(data=samp, x="followers", y="er_lc", hue="platform", hue_order=PLATFORM_ORDER, alpha=0.35, s=12, ax=ax3)
ax3.set_xscale("log")
ax3.set_yscale("log")
ax3.set_title("(c) Quy mô tài khoản và tỷ lệ tương tác")
ax4 = fig.add_subplot(2, 2, 4)
sns.histplot(data=df, x="hour", bins=24, color="skyblue", edgecolor="black", ax=ax4)
ax4.set_title("(d) Giờ đăng bài của các thương hiệu")
ax4.set_xlabel("Giờ trong ngày")
show("04_bang_dieu_khien_tong_quan.png")

# %% [markdown]
# ### 5.5. Biểu đồ đường: xu hướng theo thời gian (tuỳ chỉnh màu, ký hiệu, kiểu đường)

# %%
monthly_er = df.groupby(["month", "platform"])["er_lc"].median().unstack()[PLATFORM_ORDER]
monthly_er.index = pd.to_datetime(monthly_er.index + "-01")
styles = {"TikTok": ("tab:red", "o", "-"), "Instagram": ("tab:purple", "s", "--"), "YouTube": ("tab:orange", "^", "-."),
          "Facebook": ("tab:blue", "D", "-"), "X": ("tab:gray", "v", ":")}
plt.figure(figsize=(11, 5))
for pf in PLATFORM_ORDER:
    color, marker, ls = styles[pf]
    plt.plot(monthly_er.index, monthly_er[pf], color=color, marker=marker, linestyle=ls, markersize=4, linewidth=1.8, label=pf)
plt.yscale("log")
plt.title("Tỷ lệ tương tác trung vị theo tháng (thang log)")
plt.xlabel("Tháng")
plt.ylabel("er_lc (%)")
plt.legend(loc="upper left", ncol=5)
show("05_xu_huong_er_theo_thang.png")

# %% [markdown]
# ### 5.6. Biểu đồ phân loại theo nhóm (`catplot` + Facet Grid): định dạng bài đăng trong từng nền tảng
# Dùng **chỉ số tương đối** `rel_er` (1.0 = mức thường của chính tài khoản) để so sánh định dạng mà không lẫn với quy mô thương hiệu.

# %%
g = sns.catplot(data=df, x="format_group", y="rel_er", col="platform", col_order=PLATFORM_ORDER, col_wrap=3, kind="bar",
                estimator="median", errorbar=None, height=3.4, aspect=1.2, sharex=False, hue="format_group", legend=False)
g.set_titles("{col_name}")
g.set_axis_labels("", "Chỉ số tương đối (1 = mức thường của kênh)")
for a in g.axes.flat:
    a.axhline(1, color="gray", ls="--", lw=1)
    a.tick_params(axis="x", rotation=25)
show("06_dinh_dang_theo_nen_tang_catplot.png")

# %% [markdown]
# ---
# ## 6. PHÂN TÍCH CHẨN ĐOÁN (Diagnostic: *vì sao xảy ra?*)
# Chương 1: so sánh giữa các nhóm, phân tích mối quan hệ và phát hiện bất thường để **tìm nguyên nhân**.

# %% [markdown]
# ### 6.1. Khác biệt giữa các nền tảng có bền vững không? (so sánh trong cùng một thương hiệu)
# Mỗi thương hiệu có mặt trên cả 5 nền tảng, nên ta so sánh **cặp đôi theo từng thương hiệu**: nếu TikTok cao hơn Instagram
# ở 12/12 thương hiệu thì đó là khác biệt của *nền tảng*, không phải do thương hiệu nào đó đặc biệt.

# %%
brand_platform = df.pivot_table(index="brand_id", columns="platform", values="er_lc", aggfunc="median")[PLATFORM_ORDER]
rank_mean = brand_platform.rank(axis=1, ascending=False).mean().round(2).to_frame("hang_trung_binh (1 = cao nhất)")
table(rank_mean)
wins = pd.DataFrame({b: {a: int((brand_platform[a] > brand_platform[b]).sum()) for a in PLATFORM_ORDER} for b in PLATFORM_ORDER})
plt.figure(figsize=(7, 5.5))
sns.heatmap(wins, annot=True, fmt="d", cmap="Blues", cbar=False, vmin=0, vmax=len(brand_platform))
plt.title(f"Số thương hiệu (trên {len(brand_platform)}) mà nền tảng ở HÀNG\ncó tỷ lệ tương tác cao hơn nền tảng ở CỘT")
plt.xlabel("")
plt.ylabel("")
show("07_so_sanh_cap_doi_nen_tang.png")
print("Nhận xét: thứ hạng giữa các nền tảng gần như giống nhau ở mọi thương hiệu -> khác biệt là của NỀN TẢNG, không phải của thương hiệu.")

# %% [markdown]
# ### 6.2. Nội dung và thời gian nào hiệu quả hơn, và khác biệt có đáng kể không?
# Với mỗi nền tảng: tìm nhóm có chỉ số tương đối cao nhất, tính mức chênh so với nhóm thấp nhất, và kiểm tra bằng
# **Kruskal-Wallis** (kiểm định không tham số, hợp với dữ liệu lệch phải). Chỉ coi là *khác biệt thật* khi
# **p < 0,05 và mức chênh ≥ 5%** (vì dữ liệu lớn nên chênh nhỏ xíu cũng "có ý nghĩa thống kê").


# %%
def best_group(d, col, min_n=30):
    """Nhóm tốt nhất theo trung vị rel_er, mức chênh với nhóm thấp nhất (%), và p-value Kruskal-Wallis."""
    groups = {k: v["rel_er"].values for k, v in d.groupby(col, observed=True) if len(v) >= min_n}
    if len(groups) < 2:
        return None
    med = {k: float(np.median(v)) for k, v in groups.items()}
    best, worst = max(med, key=med.get), min(med, key=med.get)
    return {"nhom_tot_nhat": str(best), "chi_so": med[best], "nhom_thap_nhat": str(worst), "chi_so_thap": med[worst],
            "chenh_lech_pct": (med[best] / med[worst] - 1) * 100, "p": float(stats.kruskal(*groups.values())[1])}


df["weekend_label"] = np.where(df["is_weekend"] == 1, "cuối tuần", "ngày thường")
rows = []
for pf in PLATFORM_ORDER:
    d = df[df["platform"] == pf]
    for label, col in [("Định dạng bài", "format_group"), ("Khung giờ đăng", "time_band"), ("Cuối tuần/ngày thường", "weekend_label")]:
        r = best_group(d, col)
        if r:
            rows.append({"nen_tang": pf, "yeu_to": label, **r})
content_effects = pd.DataFrame(rows)
content_effects["ket_luan"] = np.where((content_effects["p"] < 0.05) & (content_effects["chenh_lech_pct"] >= 5), "khác biệt thật", "không đáng kể")
table(content_effects.round(3))

# %%
# Biểu đồ: chỉ số tương đối theo khung giờ trong từng nền tảng
pv_time = df.pivot_table(index="platform", columns="time_band", values="rel_er", aggfunc="median", observed=False).loc[PLATFORM_ORDER]
plt.figure(figsize=(9, 4.5))
sns.heatmap(pv_time, annot=True, fmt=".2f", cmap="YlOrRd", center=1)
plt.title("Chỉ số tương đối theo khung giờ đăng (1 = mức thường của kênh)")
plt.xlabel("")
plt.ylabel("")
show("08_khung_gio_theo_nen_tang.png")
real = content_effects[content_effects["ket_luan"] == "khác biệt thật"]
print(f"Nhận xét: có {len(real)}/{len(content_effects)} phép so sánh cho khác biệt thật. Một số ví dụ:")
for _, r in real.sort_values("chenh_lech_pct", ascending=False).head(5).iterrows():
    print(f"  - {r['nen_tang']}, {r['yeu_to']}: '{r['nhom_tot_nhat']}' cao hơn '{r['nhom_thap_nhat']}' {r['chenh_lech_pct']:.0f}%")

# %% [markdown]
# ### 6.3. Quảng cáo có hiệu quả không? (tác động của ngân sách)
# Câu hỏi giống Bài 10 của Chương 4 ("chương trình khuyến mãi có hiệu quả không?"). Nhưng nhìn thẳng tương quan **dễ bị đánh lừa**:
# doanh nghiệp chi nhiều tiền hơn đúng vào dịp cuối năm (mùa vụ), thương hiệu lớn chi nhiều hơn (quy mô), và mỗi nền tảng có
# mặt bằng tương tác khác nhau. Vì vậy so sánh *thô* và so sánh **đã kiểm soát** các yếu tố đó.

# %%
panel = (df.groupby(["account_key", "platform", "month"])
           .agg(er_med=("er_lc", "median"), n_posts=("post_id", "count"), followers=("followers", "mean"),
                budget=("ad_budget_mvnd", "first"))
           .reset_index())
panel = panel[(panel["n_posts"] >= 3) & (panel["er_med"] > 0)].copy()
panel["log_er"] = np.log(panel["er_med"])
panel["log_budget"] = np.log1p(panel["budget"])
panel["log_followers"] = np.log(panel["followers"])
panel["cal_month"] = panel["month"].str[-2:]
print(f"Bảng tháng x tài khoản: {len(panel):,} dòng ({panel['account_key'].nunique()} tài khoản)")

# (a) Cách THÔ: chỉ nhìn log(er) và log(ngân sách)
raw_slope = np.polyfit(panel["log_budget"], panel["log_er"], 1)[0]
raw_corr = np.corrcoef(panel["log_budget"], panel["log_er"])[0, 1]

# (b) Cách ĐÃ KIỂM SOÁT: loại ảnh hưởng của tài khoản, tháng trong năm, và số người theo dõi (get_dummies + hồi quy)
def estimate_elasticity(p):
    """Độ co giãn của tỷ lệ tương tác theo ngân sách, sau khi loại ảnh hưởng của tài khoản, tháng và quy mô.
    Trả về (độ co giãn, sai số chuẩn, phần dư của x, phần dư của y)."""
    ctrl = pd.concat([p[["log_followers"]], pd.get_dummies(p["account_key"], drop_first=True),
                      pd.get_dummies(p["cal_month"], drop_first=True)], axis=1).astype(float)
    res = lambda v: v - LinearRegression().fit(ctrl, v).predict(ctrl)
    x_res, y_res = res(p["log_budget"]), res(p["log_er"])
    e = float(np.polyfit(x_res, y_res, 1)[0])
    resid = y_res - e * x_res
    se = float(np.sqrt((resid ** 2).sum() / (len(p) - ctrl.shape[1] - 2) / (x_res ** 2).sum()))
    return e, se, x_res, y_res


elasticity, se, x_res, y_res = estimate_elasticity(panel)
ci = (elasticity - 1.96 * se, elasticity + 1.96 * se)
print(f"THÔ        : độ dốc = {raw_slope:+.3f} (tương quan {raw_corr:+.2f})")
print(f"ĐÃ KIỂM SOÁT: độ co giãn = {elasticity:+.3f}  (khoảng tin cậy 95% ≈ [{ci[0]:+.3f}, {ci[1]:+.3f}])")

# Độ co giãn riêng của từng nền tảng
rows = []
for pf in PLATFORM_ORDER:
    e, s_e, _, _ = estimate_elasticity(panel[panel["platform"] == pf])
    rows.append({"nen_tang": pf, "do_co_gian": e, "ci_duoi": e - 1.96 * s_e, "ci_tren": e + 1.96 * s_e})
elast_table = pd.DataFrame(rows).set_index("nen_tang")
table(elast_table.round(3))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
sns.scatterplot(data=panel.sample(min(len(panel), 1500), random_state=RANDOM_STATE), x="log_budget", y="log_er", hue="platform",
                hue_order=PLATFORM_ORDER, alpha=0.4, s=14, ax=ax[0])
ax[0].set_title(f"(a) THÔ: độ dốc {raw_slope:+.2f} (bị lẫn mùa vụ, quy mô, nền tảng)")
ax[0].set_xlabel("log(1 + ngân sách)")
ax[0].set_ylabel("log(tỷ lệ tương tác)")
ax[1].scatter(x_res, y_res, s=8, alpha=0.3, color="tab:green")
xs = np.linspace(x_res.min(), x_res.max(), 50)
ax[1].plot(xs, elasticity * xs, color="black", lw=2)
ax[1].set_title(f"(b) ĐÃ KIỂM SOÁT: độ co giãn {elasticity:+.3f}")
ax[1].set_xlabel("log(1 + ngân sách), phần còn lại sau khi loại ảnh hưởng khác")
ax[1].set_ylabel("log(tỷ lệ tương tác), phần còn lại")
show("09_ngan_sach_va_tuong_tac.png")
if ci[0] > 0:
    verdict = (f"tăng ngân sách 10% thì tỷ lệ tương tác tăng khoảng {((1.1 ** elasticity) - 1) * 100:.1f}% (có tác động dương). "
               f"Độ co giãn nhỏ hơn 1 nghĩa là lợi ích GIẢM DẦN: chi thêm 10% chỉ đem lại chừng đó.")
else:
    verdict = "khoảng tin cậy chứa số 0 nên chưa đủ bằng chứng rằng ngân sách làm tăng tương tác."
print(f"Nhận xét: cách thô cho độ dốc {raw_slope:+.2f}, {raw_slope / elasticity:.1f} lần so với con số đã kiểm soát -> bị lẫn mùa vụ/quy mô/nền tảng. "
      f"Sau khi kiểm soát: {verdict}")

# %% [markdown]
# ### 6.4. Mùa vụ, sự kiện và quy mô tài khoản

# %%
ev = df.groupby("is_holiday")["rel_er"].median().rename({0: "Tháng thường", 1: "Tháng có sự kiện"})
size_pv = df.pivot_table(index="platform", columns="size_tier", values="er_lc", aggfunc="median", observed=False).loc[PLATFORM_ORDER].round(3)
print("Chỉ số tương đối trung vị: tháng có sự kiện so với tháng thường")
table(ev.round(3).to_frame("rel_er_trung_vi"))
print("Tỷ lệ tương tác trung vị theo nhóm quy mô tài khoản (Q1 = nhỏ nhất):")
table(size_pv)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
size_pv.T.plot(marker="o", ax=ax[0])
ax[0].set_yscale("log")
ax[0].set_title("Tỷ lệ tương tác theo nhóm quy mô tài khoản")
ax[0].set_xlabel("Nhóm quy mô (theo số người theo dõi)")
ax[0].set_ylabel("er_lc (%)")
by_event = df.groupby("event")["rel_er"].median().sort_values()
ax[1].barh(by_event.index, by_event.values, color="skyblue", edgecolor="black")
ax[1].axvline(1, color="gray", ls="--")
ax[1].set_title("Chỉ số tương đối theo sự kiện trong tháng")
show("10_su_kien_va_quy_mo.png")
q_ratio = (size_pv["Q4 lớn"] / size_pv["Q1 nhỏ"]).round(2)
print("Nhận xét về quy mô: tỷ lệ giữa nhóm lớn nhất và nhỏ nhất (Q4/Q1) theo nền tảng:", q_ratio.to_dict())
clear = q_ratio[(q_ratio - 1).abs() >= 0.15]
print("  -> " + (f"chênh rõ (≥15%) ở: {', '.join(clear.index)}." if len(clear) else
                 "không thấy khác biệt rõ giữa các nhóm quy mô: không nên kết luận quy mô quyết định tỷ lệ tương tác."))

# %% [markdown]
# ### 6.5. Mức độ phụ thuộc vào vài bài "bùng nổ"
# Nếu 5% bài tốt nhất của mỗi tài khoản chiếm phần lớn tổng tương tác, kết quả trung bình sẽ **kém ổn định** (rủi ro cho doanh nghiệp).

# %%
def top5_share(g):
    return g["engagement"].nlargest(max(int(np.ceil(len(g) * 0.05)), 1)).sum() / g["engagement"].sum()


viral = df.groupby(["platform", "account_key"]).apply(top5_share).groupby("platform").median().loc[PLATFORM_ORDER]
table((viral * 100).round(1).to_frame("5pct_bai_hay_nhat_chiem_%_tong_tuong_tac"))

# %% [markdown]
# ---
# ## 7. PHÂN TÍCH DỰ BÁO (Predictive: *sẽ xảy ra gì?*): kiến thức Chương 4
# Quy trình 7 bước như Bài 10: **B1** chuẩn bị chuỗi thời gian, **B2** tạo đặc trưng, **B3** khám phá (xu hướng, mùa vụ, trung bình trượt),
# **B4** xây mô hình, **B5** đánh giá (MAE, MSE, RMSE, MAPE), **B6** dự báo 12 tháng tới, **B7** nhận xét và khuyến nghị.
#
# Đối tượng dự báo: **tổng tương tác (like + comment) theo tháng của từng nền tảng**, giống "doanh thu theo tháng" trong Bài 10.

# %% [markdown]
# ### 7.1. Chuẩn bị chuỗi thời gian (datetime index, `resample`)
# Chú ý: trong pandas mới, ký hiệu `freq="M"` ở slide đã bị thay; dùng `"MS"` (đầu tháng) chạy được ở mọi phiên bản.

# %%
ts = (df.set_index("created_time")
        .groupby("platform")["engagement"]
        .resample("MS").sum()
        .unstack(0)[PLATFORM_ORDER]
        .asfreq("MS"))
print("Kích thước chuỗi:", ts.shape, "| từ", ts.index.min().date(), "đến", ts.index.max().date())
print("Có tháng bị thiếu không?", bool(ts.isna().any().any()), "| Có tháng bằng 0 không?", bool((ts == 0).any().any()))
table(ts.head(3))

cal = calendar.assign(date=pd.to_datetime(calendar["month"] + "-01")).set_index("date")      # lịch sự kiện (biết trước cả tương lai)

# %% [markdown]
# ### 7.2. Khám phá: xu hướng, trung bình trượt và mùa vụ

# %%
fig, axes = plt.subplots(len(PLATFORM_ORDER), 1, figsize=(11, 13), sharex=True)
for ax, pf in zip(axes, PLATFORM_ORDER):
    s_ = ts[pf]
    ax.plot(s_.index, s_, marker="o", ms=3, color="tab:blue", label="Tổng tương tác theo tháng")
    ax.plot(s_.index, s_.rolling(3).mean(), ls="--", color="tab:orange", label="Trung bình trượt 3 tháng")
    ax.plot(s_.index, s_.rolling(12).mean(), lw=2.5, color="tab:red", label="Trung bình trượt 12 tháng (xu hướng)")
    ax.set_title(pf, loc="left", fontsize=11)
    ax.set_ylabel("Tương tác")
axes[0].legend(ncol=3, fontsize=8, loc="upper left")
show("11_chuoi_thoi_gian_va_trung_binh_truot.png")

# Tốc độ tăng trưởng mỗi tháng: độ dốc của log(y) theo thời gian
t_idx = np.arange(len(ts))
trend_growth = pd.Series({pf: np.exp(np.polyfit(t_idx, np.log(ts[pf]), 1)[0]) - 1 for pf in PLATFORM_ORDER}) * 100
followers_m = df.groupby(["platform", "month"])["followers"].mean().unstack(0)[PLATFORM_ORDER]
followers_growth = pd.Series({pf: np.exp(np.polyfit(np.arange(len(followers_m)), np.log(followers_m[pf]), 1)[0]) - 1
                              for pf in PLATFORM_ORDER}) * 100
table(pd.DataFrame({"tang_truong_tuong_tac_%_moi_thang": trend_growth, "tang_truong_followers_%_moi_thang": followers_growth}).round(2))
gap = (trend_growth - followers_growth).abs()
print(f"Nhận xét: tốc độ tăng của tổng tương tác khá sát tốc độ tăng người theo dõi (chênh lớn nhất {gap.max():.2f} điểm %/tháng, ở {gap.idxmax()}) "
      "-> xu hướng chủ yếu đến từ việc tệp người theo dõi lớn dần.")

# %%
# Chỉ số mùa vụ: chia chuỗi cho trung bình trượt 12 tháng (loại xu hướng), rồi lấy trung vị theo tháng trong năm
ratio = ts / ts.rolling(12, center=True).mean()
seasonal_index = ratio.groupby(ratio.index.month).median().T
plt.figure(figsize=(11, 4))
sns.heatmap(seasonal_index, annot=True, fmt=".2f", cmap="RdYlGn", center=1, cbar_kws={"label": "1 = mức trung bình năm"})
plt.title("Chỉ số mùa vụ của tổng tương tác theo tháng trong năm")
plt.xlabel("Tháng")
plt.ylabel("")
show("12_chi_so_mua_vu.png")
peak = seasonal_index.mean().idxmax()
trough = seasonal_index.mean().idxmin()
print(f"Nhận xét: trung bình các nền tảng, tháng {peak} là cao điểm ({seasonal_index.mean()[peak]:.2f}) và tháng {trough} là thấp điểm "
      f"({seasonal_index.mean()[trough]:.2f}).")

# %% [markdown]
# ### 7.3. Tạo đặc trưng cho mô hình (Bài 5): tháng, quý, năm, **lag**, trung bình trượt
# - `t`: chỉ số thời gian (bắt nhịp **xu hướng**); `month_sin`, `month_cos`: mã hoá **mùa vụ** theo vòng tròn 12 tháng
#   (để tháng 12 và tháng 1 nằm gần nhau, thay vì cách xa như khi dùng số 12 và 1);
# - `event_mult`: hệ số sự kiện lấy từ bảng lịch (biết trước cả tương lai);
# - `lag_1`, `lag_3`: giá trị 1 và 3 tháng trước; `roll_3`: trung bình 3 tháng trước đó.
#
# **Tránh rò rỉ dữ liệu:** `roll_3` dùng `shift(1)` trước khi tính trung bình trượt, để không dùng chính giá trị của tháng cần dự đoán.

# %%
def calendar_features(idx, t0=0):
    """Đặc trưng chỉ phụ thuộc lịch, biết trước được cả cho các tháng tương lai."""
    f = pd.DataFrame(index=idx)
    f["t"] = np.arange(t0, t0 + len(idx))
    f["month"] = idx.month
    f["quarter"] = idx.quarter
    f["year"] = idx.year
    f["month_sin"] = np.sin(2 * np.pi * f["month"] / 12)
    f["month_cos"] = np.cos(2 * np.pi * f["month"] / 12)
    f["event_mult"] = cal["event_multiplier"].reindex(idx).values
    return f


def make_features(y):
    f = calendar_features(y.index)
    f["y"] = y.values
    f["lag_1"] = y.shift(1).values
    f["lag_3"] = y.shift(3).values
    f["roll_3"] = y.shift(1).rolling(3).mean().values
    return f


table(make_features(ts["TikTok"]).head(6).round(3))

# %% [markdown]
# ### 7.4. Xây dựng và đánh giá mô hình (Bài 6 đến Bài 9)
# **Chia train/test THEO THỜI GIAN** (80% tháng cũ để học, 20% tháng mới để kiểm tra), không xáo trộn ngẫu nhiên.
# So sánh 6 phương pháp, từ đơn giản đến phức tạp. Chương 1 nhắc: *"không phải lúc nào cũng cần mô hình phức tạp"*,
# vì vậy các phương pháp đơn giản (Bài 9) đóng vai trò **mốc so sánh**: mô hình phức tạp chỉ có giá trị nếu thắng được chúng.
#
# | Ký hiệu | Phương pháp |
# |---|---|
# | M0 | Naive: dự báo tháng này = tháng trước |
# | M1 | Trung bình trượt 3 tháng trước |
# | M2 | Naive mùa vụ: bằng cùng tháng năm trước |
# | M3 | Hồi quy tuyến tính: xu hướng + mùa vụ + sự kiện |
# | M4 | Hồi quy tuyến tính: M3 + lag + trung bình trượt |
# | M5 | Random Forest: M3 + lag + trung bình trượt |
#
# Mô hình hồi quy học trên **log** của tương tác (vì mùa vụ và tăng trưởng tác động theo %, tức dạng nhân; lấy log biến thành dạng cộng),
# rồi đổi ngược bằng `exp`.

# %%
def evaluate(y_true, y_pred):
    """Bốn thước đo của Chương 4: MAE, MSE, RMSE, MAPE (%)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse, "RMSE": float(np.sqrt(mse)),
            "MAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)}


DIRECT = ["t", "month_sin", "month_cos", "event_mult"]
LAGGED = DIRECT + ["lag_1", "lag_3", "roll_3"]
M = ["M0 Naive (tháng trước)", "M1 Trung bình trượt 3 tháng", "M2 Naive mùa vụ (năm trước)",
     "M3 Hồi quy: xu hướng + mùa vụ", "M4 Hồi quy: + lag + trượt", "M5 Random Forest: + lag + trượt"]


def backtest(y, test_frac=0.2):
    """Trả về (giá trị thật của tập kiểm tra, dict dự báo của từng phương pháp)."""
    f = make_features(y).dropna()                 # bỏ 3 tháng đầu vì chưa đủ lag
    cut = int(len(f) * (1 - test_frac))
    train, test = f.iloc[:cut], f.iloc[cut:]
    pred = {M[0]: y.shift(1).loc[test.index],
            M[1]: y.shift(1).rolling(3).mean().loc[test.index],
            M[2]: y.shift(12).loc[test.index]}
    m3 = LinearRegression().fit(train[DIRECT], np.log(train["y"]))
    pred[M[3]] = pd.Series(np.exp(m3.predict(test[DIRECT])), index=test.index)
    m4 = LinearRegression().fit(train[LAGGED], np.log(train["y"]))
    pred[M[4]] = pd.Series(np.exp(m4.predict(test[LAGGED])), index=test.index)
    m5 = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE).fit(train[LAGGED], np.log(train["y"]))
    pred[M[5]] = pd.Series(np.exp(m5.predict(test[LAGGED])), index=test.index)
    return test["y"], pred


rows, bt = [], {}
for pf in PLATFORM_ORDER:
    y_test, preds = backtest(ts[pf])
    bt[pf] = (y_test, preds)
    for name, pr in preds.items():
        rows.append({"nen_tang": pf, "mo_hinh": name, **evaluate(y_test, pr)})
metrics = pd.DataFrame(rows)
first = bt[PLATFORM_ORDER[0]][0]
print(f"Tập huấn luyện: các tháng trước {first.index[0].strftime('%m/%Y')} | tập kiểm tra: {first.index[0].strftime('%m/%Y')} đến "
      f"{first.index[-1].strftime('%m/%Y')} ({len(first)} tháng)\n")
print("MAPE (%) trên tập kiểm tra: càng thấp càng tốt")
mape_tbl = metrics.pivot(index="mo_hinh", columns="nen_tang", values="MAPE_%").loc[M, PLATFORM_ORDER].round(1)
table(mape_tbl)
best_model = mape_tbl.idxmin()
print("Phương pháp tốt nhất theo từng nền tảng:", best_model.to_dict())

# %%
# Biểu đồ giá trị thật và giá trị dự đoán (y_true vs y_pred) của phương pháp tốt nhất, trên tập kiểm tra
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, pf in zip(axes.flat, PLATFORM_ORDER):
    y_test, preds = bt[pf]
    full = ts[pf]
    ax.plot(full.index, full, color="lightgray", label="Toàn bộ chuỗi")
    ax.plot(y_test.index, y_test, marker="o", color="tab:blue", label="Thực tế (kiểm tra)")
    ax.plot(y_test.index, preds[best_model[pf]], marker="s", ls="--", color="tab:red", label=f"Dự đoán: {best_model[pf][:2]}")
    ax.set_title(f"{pf}: MAPE {mape_tbl.loc[best_model[pf], pf]:.1f}%")
    ax.tick_params(axis="x", rotation=30)
axes.flat[0].legend(fontsize=8)
im = axes.flat[5]
sns.heatmap(mape_tbl, annot=True, fmt=".0f", cmap="YlOrRd_r", cbar=False, ax=im)
im.set_title("MAPE (%) của 6 phương pháp")
im.set_xlabel("")
im.set_ylabel("")
show("13_du_doan_vs_thuc_te.png")
simple_wins = [pf for pf in PLATFORM_ORDER if best_model[pf][:2] in ("M0", "M1", "M2")]
print(f"Nhận xét: phương pháp ĐƠN GIẢN (M0 đến M2) thắng ở {len(simple_wins)}/{len(PLATFORM_ORDER)} nền tảng trong dự báo 1 tháng kế tiếp "
      "-> đúng tinh thần Chương 1: không phải lúc nào cũng cần mô hình phức tạp. "
      f"Tập kiểm tra chỉ có {len(first)} tháng nên MAPE chỉ mang tính tham khảo; xem thêm kiểm chứng ở 7.5.")
print("Mô hình có lag (M4, M5) không hơn hẳn: chúng cần giá trị tháng trước, nên cũng KHÔNG dùng được để dự báo xa hơn 1 tháng.")

# %% [markdown]
# ### 7.5. Kiểm chứng lại độ tin cậy (kiểm tra trượt theo thời gian)
# Chỉ 7 tháng kiểm tra thì dễ gặp may. Ta kiểm tra thêm bằng cách **dự báo 3 tháng liền** rồi lùi dần 4 lần
# (học đến tháng 24 → dự báo 25–27; học đến tháng 27 → dự báo 28–30; ...). Đây cũng là tình huống giống dự báo 12 tháng: *không có số thật của tháng trước*.

# %%
def rolling_check(y, starts=(24, 27, 30, 33), horizon=3):
    f = make_features(y)
    out = {"M3 Hồi quy: xu hướng + mùa vụ": [], "M0 Naive (giữ giá trị cuối)": [], "M2 Naive mùa vụ (năm trước)": []}
    for st in starts:
        tr, te = f.iloc[:st], f.iloc[st:st + horizon]
        m = LinearRegression().fit(tr[DIRECT], np.log(tr["y"]))
        out["M3 Hồi quy: xu hướng + mùa vụ"].append(evaluate(te["y"], np.exp(m.predict(te[DIRECT])))["MAPE_%"])
        out["M0 Naive (giữ giá trị cuối)"].append(evaluate(te["y"], np.repeat(tr["y"].iloc[-1], len(te)))["MAPE_%"])
        out["M2 Naive mùa vụ (năm trước)"].append(evaluate(te["y"], y.shift(12).iloc[st:st + horizon])["MAPE_%"])
    return {k: float(np.mean(v)) for k, v in out.items()}


roll_tbl = pd.DataFrame({pf: rolling_check(ts[pf]) for pf in PLATFORM_ORDER}).round(1)
print("MAPE trung bình (%) qua 4 lần dự báo 3 tháng:")
table(roll_tbl)
m3_row, best_naive = roll_tbl.loc["M3 Hồi quy: xu hướng + mùa vụ"], roll_tbl.drop(index="M3 Hồi quy: xu hướng + mùa vụ").min()
m3_wins = [pf for pf in PLATFORM_ORDER if m3_row[pf] <= best_naive[pf]]
print(f"Nhận xét: khi dự báo 3 tháng liền, hồi quy xu hướng + mùa vụ (M3) thắng hoặc hoà các mốc đơn giản ở {len(m3_wins)}/{len(PLATFORM_ORDER)} nền tảng "
      f"(MAPE trung bình {m3_row.mean():.1f}% so với {best_naive.mean():.1f}% của mốc tốt nhất). Vì vậy dùng M3 cho dự báo 12 tháng là hợp lý.")

# %% [markdown]
# ### 7.6. Dự báo 12 tháng tới (12/2026 đến 11/2027)
# Với dự báo xa hơn 1 tháng, ta **không biết trước lag và trung bình trượt** của các tháng chưa xảy ra, nên dùng mô hình **M3**
# (chỉ cần những thứ biết trước: thời gian, tháng, lịch sự kiện). Mô hình học trên **toàn bộ 36 tháng**.
# Khoảng dự báo ≈ ±1,96 độ lệch chuẩn của phần dư (chỉ mang tính tham khảo, chưa tính sai số của tham số).
#
# **Cảnh báo ngoại suy:** mô hình giả định xu hướng tăng trưởng của 3 năm qua **tiếp tục** thêm 12 tháng nữa. Nếu tốc độ tăng người theo dõi
# chậm lại (rất có thể với nền tảng đang tăng nhanh như TikTok), dự báo sẽ quá lạc quan.

# %%
future_idx = pd.date_range(ts.index[-1] + pd.offsets.MonthBegin(1), periods=12, freq="MS")
forecast = {}
for pf in PLATFORM_ORDER:
    y = ts[pf]
    f = make_features(y)
    model = LinearRegression().fit(f[DIRECT], np.log(f["y"]))
    sd = float((np.log(f["y"]) - model.predict(f[DIRECT])).std(ddof=len(DIRECT) + 1))
    pred = np.exp(model.predict(calendar_features(future_idx, t0=len(y))[DIRECT]))
    forecast[pf] = pd.DataFrame({"du_bao": pred, "can_duoi": pred * np.exp(-1.96 * sd), "can_tren": pred * np.exp(1.96 * sd)}, index=future_idx)

last12 = ts.iloc[-12:].sum()
next12 = pd.Series({pf: forecast[pf]["du_bao"].sum() for pf in PLATFORM_ORDER})
fc_summary = pd.DataFrame({
    "thuc_te_12_thang_qua": last12, "du_bao_12_thang_toi": next12.round(0), "tang_truong_%": ((next12 / last12 - 1) * 100).round(1),
    "thang_cao_nhat": [forecast[pf]["du_bao"].idxmax().strftime("%m/%Y") for pf in PLATFORM_ORDER],
    "thang_thap_nhat": [forecast[pf]["du_bao"].idxmin().strftime("%m/%Y") for pf in PLATFORM_ORDER]}).loc[PLATFORM_ORDER]
table(fc_summary)

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, pf in zip(axes.flat, PLATFORM_ORDER):
    ax.plot(ts.index, ts[pf], color="tab:blue", marker="o", ms=3, label="Thực tế")
    fc = forecast[pf]
    ax.plot(fc.index, fc["du_bao"], color="tab:red", marker="s", ms=3, ls="--", label="Dự báo 12 tháng")
    ax.fill_between(fc.index, fc["can_duoi"], fc["can_tren"], color="tab:red", alpha=0.15, label="Khoảng dự báo ~95%")
    ax.set_title(f"{pf}: {fc_summary.loc[pf, 'tang_truong_%']:+.1f}% so với 12 tháng qua")
    ax.tick_params(axis="x", rotation=30)
axes.flat[0].legend(fontsize=8)
ax = axes.flat[5]
bars = ax.bar(fc_summary.index, fc_summary["tang_truong_%"], color=sns.color_palette("Set2", 5), edgecolor="black")
add_labels(ax, bars, "{:+.1f}%")
ax.axhline(0, color="k", lw=0.8)
ax.set_ylim(min(0, fc_summary["tang_truong_%"].min()) * 1.3 - 3, fc_summary["tang_truong_%"].max() * 1.15 + 3)
ax.set_title("Tăng trưởng dự báo (12 tháng tới / 12 tháng qua)", fontsize=10)
show("14_du_bao_12_thang.png")
fastest, slowest = fc_summary["tang_truong_%"].idxmax(), fc_summary["tang_truong_%"].idxmin()
print(f"Nhận xét: tổng tương tác 12 tháng tới dự báo {'tăng' if fc_summary['tang_truong_%'].mean() > 0 else 'giảm'}; nhanh nhất ở {fastest} "
      f"({fc_summary.loc[fastest, 'tang_truong_%']:+.1f}%), chậm nhất ở {slowest} ({fc_summary.loc[slowest, 'tang_truong_%']:+.1f}%).")

# %% [markdown]
# ### 7.7. Dự đoán mức tương tác của MỘT BÀI ĐĂNG (hồi quy với biến giả)
# Ngoài dự báo theo tháng, ta thử dự đoán tỷ lệ tương tác của từng bài từ các thứ biết **trước khi đăng**:
# nền tảng, định dạng, khung giờ, cuối tuần, hashtag, câu hỏi, quy mô, ngân sách, sự kiện. Dùng `get_dummies` (Chương 2) cho biến phân loại,
# chia theo thời gian (80% bài cũ học, 20% bài mới kiểm tra), và so với **mốc: chỉ biết nền tảng**.

# %%
dm = pd.get_dummies(df[["platform", "format_group", "time_band"]], dtype=float)
X_all = pd.concat([dm, df[["is_weekend", "n_hashtags", "has_question"]].astype(float),
                   np.log(df["followers"]).rename("log_followers"), np.log1p(df["ad_budget_mvnd"]).rename("log_budget"),
                   df["event_multiplier"].astype(float)], axis=1)
y_post = np.log1p(df["er_lc"])
cut = int(len(df) * 0.8)                                  # df đã sắp xếp theo thời gian
Xtr, Xte, ytr, yte = X_all.iloc[:cut], X_all.iloc[cut:], y_post.iloc[:cut], y_post.iloc[cut:]
plat_cols = [c for c in X_all.columns if c.startswith("platform_")]

post_models = {
    "Mốc: chỉ biết nền tảng": (LinearRegression().fit(Xtr[plat_cols], ytr), plat_cols),
    "Hồi quy tuyến tính (đủ đặc trưng)": (LinearRegression().fit(Xtr, ytr), list(X_all.columns)),
    "Random Forest (đủ đặc trưng)": (RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=-1,
                                                           random_state=RANDOM_STATE).fit(Xtr, ytr), list(X_all.columns)),
}
rows = []
for name, (mdl, cols_) in post_models.items():
    pr = mdl.predict(Xte[cols_])
    rows.append({"mo_hinh": name, "R2 (thang log)": r2_score(yte, pr), "MAE (điểm %)": mean_absolute_error(np.expm1(yte), np.expm1(pr))})
post_metrics = pd.DataFrame(rows).set_index("mo_hinh").round(3)
table(post_metrics)
r2_base, r2_rf = post_metrics.iloc[0, 0], post_metrics.iloc[2, 0]
print(f"Nhận xét: chỉ cần biết NỀN TẢNG đã giải thích khoảng {r2_base * 100:.0f}% biến thiên; thêm nội dung, thời gian, ngân sách chỉ tăng thêm "
      f"{(r2_rf - r2_base) * 100:.0f} điểm phần trăm. Chọn đúng nền tảng quan trọng hơn tinh chỉnh từng bài đăng.")

# %% [markdown]
# ---
# ## 8. PHÂN TÍCH KHUYẾN NGHỊ (Prescriptive: *nên làm gì?*)
# Chương 1: *"Phân tích dữ liệu chỉ thực sự có giá trị khi dẫn tới quyết định"* và *"dữ liệu hỗ trợ quyết định, không thay thế con người."*

# %% [markdown]
# ### 8.1. Kịch bản ngân sách quảng cáo: có nên chi thêm?
# Dùng **độ co giãn theo từng nền tảng** (mục 6.3) để ước tính tương tác tăng thêm khi đổi ngân sách so với kế hoạch cơ sở
# (= ngân sách 12 tháng qua), rồi chia cho chi phí thêm để biết **mỗi 1.000 tương tác thêm tốn bao nhiêu triệu đồng**.
# Đây là ước tính *theo mô hình*, độ co giãn được giả định không đổi khi tăng ngân sách.
#
# **Cảnh báo:** con số "triệu đồng trên 1.000 tương tác" kết hợp *ngân sách giả lập* với *độ co giãn ước lượng* nên chênh lệch rất lớn giữa các
# nền tảng chủ yếu do quy mô tương tác khác nhau (TikTok có tương tác trên mỗi người theo dõi cao gấp hàng chục lần). Với dữ liệu thật cần dùng chi phí quảng
# cáo thực tế của từng nền tảng. Ở đây nó minh hoạ **cách làm**, không phải kết luận về thị trường.

# %%
last12_months = ts.index[-12:].strftime("%Y-%m")
base_budget = campaigns[campaigns["month"].isin(last12_months)].groupby("platform")["ad_budget_mvnd"].sum().reindex(PLATFORM_ORDER)
rows = []
for pf in PLATFORM_ORDER:
    e = elast_table.loc[pf, "do_co_gian"]
    for delta in (-0.2, 0.2, 0.5):
        factor = (1 + delta) ** e
        extra = next12[pf] * (factor - 1)
        cost = base_budget[pf] * delta
        rows.append({"nen_tang": pf, "doi_ngan_sach_%": int(delta * 100), "tuong_tac_thay_doi_%": (factor - 1) * 100,
                     "tuong_tac_them": extra, "chi_phi_them_trieu_dong": cost,
                     "trieu_dong_tren_1000_tuong_tac": (cost / (extra / 1000)) if extra != 0 else np.nan})
scenario = pd.DataFrame(rows)
table(scenario[scenario["doi_ngan_sach_%"] == 20].set_index("nen_tang").round(2))

# %%
s20 = scenario[scenario["doi_ngan_sach_%"] == 20].set_index("nen_tang").loc[PLATFORM_ORDER]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
bars = ax[0].bar(s20.index, s20["tuong_tac_thay_doi_%"], color=sns.color_palette("Set2", 5), edgecolor="black")
add_labels(ax[0], bars, "{:+.1f}%")
ax[0].set_title("Tương tác tăng thêm khi tăng 20% ngân sách")
ax[0].set_ylabel("%")
bars = ax[1].bar(s20.index, s20["trieu_dong_tren_1000_tuong_tac"], color=sns.color_palette("Set2", 5), edgecolor="black")
add_labels(ax[1], bars, "{:.1f}")
ax[1].set_title("Chi phí thêm cho mỗi 1.000 tương tác thêm (triệu đồng)")
show("15_kich_ban_ngan_sach.png")
cheap, pricey = s20["trieu_dong_tren_1000_tuong_tac"].idxmin(), s20["trieu_dong_tren_1000_tuong_tac"].idxmax()
print(f"Nhận xét: cùng chi thêm 20%, tương tác tăng thêm chỉ vài %. Chi phí cho mỗi 1.000 tương tác thêm thấp nhất ở {cheap} "
      f"({s20.loc[cheap, 'trieu_dong_tren_1000_tuong_tac']:.2f} triệu) và cao nhất ở {pricey} ({s20.loc[pricey, 'trieu_dong_tren_1000_tuong_tac']:.2f} triệu).")

# %% [markdown]
# ### 8.2. Nhận xét kinh doanh (Business insight) và khuyến nghị
# Các câu dưới đây được **tự sinh từ số liệu ở trên** (nên luôn khớp với kết quả); người đọc cần tự đánh giá lại trước khi ra quyết định.

# %%
order_data = summary["er_trung_vi"].sort_values(ascending=False).index.tolist()
n_brand = len(brand_platform)
rk = brand_platform.rank(axis=1, ascending=False)
consistent = int((rk[order_data].values == np.arange(1, len(order_data) + 1)).all(axis=1).sum())
total_growth = (next12.sum() / last12.sum() - 1) * 100
time_real = content_effects[(content_effects["yeu_to"] == "Khung giờ đăng") & (content_effects["ket_luan"] == "khác biệt thật")]
evening_n = int((time_real["nhom_tot_nhat"] == "Tối (18-23h)").sum())
fmt_real = (content_effects[(content_effects["yeu_to"] == "Định dạng bài") & (content_effects["ket_luan"] == "khác biệt thật")]
            .sort_values("chenh_lech_pct", ascending=False))
top_peak = seasonal_index.mean().nlargest(2).index.tolist()
viral_top = viral.idxmax()
vol_top = last12.idxmax()
stable_pf = viral.idxmin()                                                    # nền tảng ít phụ thuộc bài đột biến nhất
best_time = (content_effects[content_effects["yeu_to"] == "Khung giờ đăng"].set_index("nen_tang")["nhom_tot_nhat"])
best_time_txt = "; ".join(f"{pf}: {best_time[pf]}" for pf in PLATFORM_ORDER if pf in best_time.index)
night_worst = int((content_effects[content_effects["yeu_to"] == "Khung giờ đăng"]["nhom_thap_nhat"] == "Đêm (0-5h)").sum())
max_fmt_gap = float(fmt_real["chenh_lech_pct"].max()) if len(fmt_real) else 0.0
ratio_top_low = summary["er_trung_vi"].max() / summary["er_trung_vi"].min()

insights = [
    f"Xếp hạng tương tác trên mỗi người theo dõi: {' > '.join(order_data)}; thứ hạng này đúng ở {consistent}/{n_brand} thương hiệu "
    f"(chênh giữa cao nhất và thấp nhất khoảng {summary['er_trung_vi'].max() / summary['er_trung_vi'].min():.0f} lần).",
    f"Dự báo 12 tháng tới (12/2026 đến 11/2027), nếu xu hướng hiện tại tiếp tục: tổng tương tác {total_growth:+.1f}% so với 12 tháng qua "
    f"(chủ yếu nhờ {vol_top}, chiếm {last12[vol_top] / last12.sum() * 100:.0f}% tổng tương tác); tăng nhanh nhất ở {fastest} "
    f"({fc_summary.loc[fastest, 'tang_truong_%']:+.1f}%), chậm nhất ở {slowest} ({fc_summary.loc[slowest, 'tang_truong_%']:+.1f}%).",
    f"Mùa vụ: cao điểm vào tháng {top_peak[0]} và {top_peak[1]}, thấp điểm tháng {trough}; nên dồn nội dung trọng tâm và ngân sách vào các tháng cao điểm.",
    ("Định dạng: " + "; ".join(f"{r['nen_tang']} nên ưu tiên '{r['nhom_tot_nhat']}' (cao hơn '{r['nhom_thap_nhat']}' {r['chenh_lech_pct']:.0f}%)"
                              for _, r in fmt_real.iterrows())) + "." if len(fmt_real) else "Định dạng: chưa thấy khác biệt đáng kể giữa các định dạng.",
    f"Giờ đăng: khung buổi tối (18-23h) hiệu quả nhất ở {evening_n}/{len(PLATFORM_ORDER)} nền tảng. Khung tốt nhất theo nền tảng: {best_time_txt}; khung đêm (0-5h) thấp nhất ở {night_worst}/{len(PLATFORM_ORDER)} nền tảng.",
    f"Ngân sách quảng cáo: độ co giãn khoảng {elasticity:.2f} (sau khi kiểm soát mùa vụ, quy mô, nền tảng) nghĩa là tăng 20% ngân sách chỉ tăng "
    f"khoảng {((1.2 ** elasticity) - 1) * 100:.1f}% tương tác; cách tính thô cho {raw_slope:.2f} sẽ làm ta đánh giá quá cao hiệu quả quảng cáo.",
    f"Rủi ro: ở {viral_top}, 5% bài tốt nhất của mỗi tài khoản chiếm khoảng {viral[viral_top] * 100:.0f}% tổng tương tác, nên kết quả phụ thuộc nhiều vào vài bài đột biến.",
    "Hạn chế: dữ liệu giả lập; YouTube không có lượt chia sẻ; chưa tính chi phí sản xuất nội dung; kết quả là quan hệ tương quan, chưa phải nhân quả.",
]
print("BUSINESS INSIGHT")
for i, line in enumerate(insights, 1):
    print(f"{i}. {line}")

# %%
for_business = [
    f"Chọn kênh theo mục tiêu: muốn tương tác cao trên mỗi người theo dõi thì ưu tiên {order_data[0]}; muốn kết quả ổn định hơn "
    f"(ít phụ thuộc vài bài đột biến) thì cân nhắc {stable_pf}.",
    f"Phân bổ ngân sách theo mùa vụ (cao điểm tháng {top_peak[0]} và {top_peak[1]}), thay vì chi đều cả năm.",
    f"Trước khi tăng ngân sách, hãy tối ưu định dạng và giờ đăng: chênh lệch giữa định dạng tốt nhất và kém nhất lên tới {max_fmt_gap:.0f}%, "
    f"trong khi tăng 20% ngân sách chỉ đem lại ≈ {((1.2 ** elasticity) - 1) * 100:.1f}% tương tác.",
    f"Theo dõi chi phí cho mỗi 1.000 tương tác thêm (xem cảnh báo ở 8.1): thấp nhất ở {cheap} trong mô hình này.",
    "Đặt kỳ vọng thận trọng: dự báo có khoảng sai số và giả định xu hướng cũ tiếp tục; kết quả ở kênh nhỏ dao động mạnh vì phụ thuộc vài bài đột biến.",
]
for_users = [
    f"Chọn khung giờ theo từng nền tảng ({best_time_txt}); khung đêm (0-5h) là khung thấp nhất ở {night_worst}/{len(PLATFORM_ORDER)} nền tảng.",
    "Chọn định dạng mạnh của từng nền tảng (xem mục 6.2) thay vì dùng một kiểu nội dung cho mọi nơi.",
    f"Đừng so sánh tỷ lệ tương tác giữa các nền tảng như nhau: mỗi nền tảng có mặt bằng riêng ({order_data[0]} cao hơn {order_data[-1]} khoảng {ratio_top_low:.0f} lần).",
    "Đánh giá bài đăng bằng chỉ số tương đối so với chính kênh của mình (1 = mức thường), không so với kênh của người khác.",
]
print("\nKHUYẾN NGHỊ CHO DOANH NGHIỆP")
for line in for_business:
    print("-", line)
print("\nKHUYẾN NGHỊ CHO NGƯỜI DÙNG / NHÀ SÁNG TẠO NỘI DUNG")
for line in for_users:
    print("-", line)

# %% [markdown]
# ### 8.3. Trả lời câu hỏi của Chương 1: *"Em dự báo điều gì? Em khuyến nghị làm gì?"*

# %%
print(f"DỰ BÁO: trong 12 tháng tới tổng tương tác {total_growth:+.1f}%, tăng mạnh nhất ở {fastest}, với cao điểm quanh tháng {top_peak[0]} và {top_peak[1]}.")
print(f"KHUYẾN NGHỊ: ưu tiên {order_data[0]} (hiệu quả nhất trên mỗi người theo dõi), tối ưu định dạng và khung giờ trước khi chi thêm quảng cáo, "
      f"dồn nguồn lực vào mùa cao điểm, và luôn đánh giá theo chỉ số tương đối của chính kênh.")

# %%
# Lưu kết quả ra thư mục output/
IS_SIMULATED = os.path.exists(os.path.join(DATA_DIR, "simulation_assumptions.json"))
summary.to_csv(os.path.join(OUT_DIR, "platform_summary.csv"), encoding="utf-8-sig")
content_effects.round(4).to_csv(os.path.join(OUT_DIR, "content_effects.csv"), index=False, encoding="utf-8-sig")
metrics.round(4).to_csv(os.path.join(OUT_DIR, "model_metrics.csv"), index=False, encoding="utf-8-sig")
pd.concat({pf: forecast[pf] for pf in PLATFORM_ORDER}).round(1).to_csv(os.path.join(OUT_DIR, "forecast_12m.csv"), encoding="utf-8-sig")
scenario.round(3).to_csv(os.path.join(OUT_DIR, "scenario_budget.csv"), index=False, encoding="utf-8-sig")
with open(os.path.join(OUT_DIR, "insights.md"), "w", encoding="utf-8") as f_out:
    f_out.write("# Nhận xét kinh doanh (tự sinh từ số liệu)\n\n")
    if IS_SIMULATED:
        f_out.write("> **DỮ LIỆU GIẢ LẬP.** Mọi nhận xét mô tả bộ dữ liệu giả lập, dựng theo các giả định trong "
                    "`data/simulation_assumptions.json`; không phải bằng chứng về hành vi thật của người dùng.\n\n")
    f_out.write("## Business insight\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(insights, 1)) + "\n\n")
    f_out.write("## Khuyến nghị cho doanh nghiệp\n" + "\n".join(f"- {t}" for t in for_business) + "\n\n")
    f_out.write("## Khuyến nghị cho người dùng / nhà sáng tạo nội dung\n" + "\n".join(f"- {t}" for t in for_users) + "\n")
print("Đã lưu kết quả trong:", OUT_DIR)

# %% [markdown]
# ---
# ## 9. KẾT LUẬN VÀ HẠN CHẾ
# **Kết luận chính**
# 1. Dữ liệu từ 5 nguồn (CSV, Excel, JSON) được làm sạch, chuẩn hoá và **tích hợp bằng `merge`** thành một bảng thống nhất.
# 2. **Nền tảng là yếu tố quyết định** mức tương tác trên mỗi người theo dõi; thứ hạng gần như giống nhau ở mọi thương hiệu.
# 3. Trong từng nền tảng, **định dạng và khung giờ** tạo ra khác biệt thật; nhìn tương quan thô về ngân sách sẽ **đánh giá quá cao** quảng cáo.
# 4. Dự báo 12 tháng bằng hồi quy *xu hướng + mùa vụ* thắng được các mốc đơn giản ở đa số chuỗi; dự báo xa không dùng được lag nên mô hình có lag
#    chỉ phù hợp để dự báo tháng kế tiếp.
# 5. Từ dự báo và phân tích, đưa ra khuyến nghị cho doanh nghiệp và người dùng (mục 8).
#
# **Hạn chế**
# - **Dữ liệu giả lập**: kết luận phản ánh các giả định cài vào dữ liệu (đặc biệt độ co giãn ngân sách 0,12, mùa vụ, sự kiện, tăng trưởng người theo dõi).
#   Mức tương tác nền chỉ neo vào benchmark công bố cho 4/5 nền tảng; YouTube là giả định.
# - Chuỗi chỉ có 36 tháng nên mô hình mùa vụ dựa trên 3 chu kỳ; khoảng dự báo chỉ mang tính tham khảo.
# - YouTube không cung cấp lượt chia sẻ; cách đo "like + comment trên người theo dõi" không đo cùng một thứ ở mọi nền tảng (TikTok đề xuất nội dung cho cả người chưa theo dõi).
# - Chưa tính chi phí sản xuất nội dung và chi phí cơ hội; quan hệ phát hiện là tương quan, chưa chứng minh nhân quả.
# - Các bài đăng của cùng một thương hiệu không độc lập nên p-value ở mục 6.2 có thể hơi lạc quan (đã bù bằng điều kiện mức chênh ≥ 5%).

# %% [markdown]
# ## 10. Phụ lục: đối chiếu kiến thức đã vận dụng
# | Chương | Kiến thức | Vị trí trong bài |
# |---|---|---|
# | 1 | Quy trình 5 bước, 4 cấp độ phân tích, xử lý thiếu/trùng/sai định dạng, EDA | Toàn bài; mục 2, 4 |
# | 2 | `dropna`, `fillna`, `drop_duplicates`, `astype`/chuyển kiểu, `to_datetime` | 2.2 đến 2.5 |
# | 2 | `groupby`, `agg`, `pivot_table` (có `margins`), `crosstab` | 3, 5.1, 5.2 |
# | 2 | `merge` (inner/left/outer, `left_on`/`right_on`, nhiều khoá) | 2.6 |
# | 2 | Tỷ trọng trong nhóm, trung bình có trọng số, `transform`, `get_dummies`, `pd.cut`/`pd.qcut` | 3 |
# | 2 | Hồi quy tuyến tính trên NumPy/scikit-learn | 6.3, 7.3 đến 7.7 |
# | 3 | Figure/Subplots, tuỳ chỉnh màu/ký hiệu/kiểu đường, `savefig`, `rc` | `show()`, 5.3 đến 5.5 |
# | 3 | Biểu đồ đường, cột (có ghi số), histogram (có ghi số), scatter, `catplot`/Facet Grid | 4, 5, 6 |
# | 4 | Chuỗi thời gian: datetime index, `resample`, trung bình trượt, xu hướng, mùa vụ | 7.1, 7.2 |
# | 4 | Đặc trưng thời gian, lag, rolling; chia train/test theo thời gian | 7.3, 7.4 |
# | 4 | Naive, trung bình trượt, hồi quy tuyến tính, Random Forest; MAE, MSE, RMSE, MAPE | 7.4, 7.5 |
# | 4 | Dự báo 12 tháng, nhận xét kinh doanh 5 đến 10 dòng | 7.6, 8.2 |