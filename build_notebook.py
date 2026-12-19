# -*- coding: utf-8 -*-
"""
DỰNG FILE NOTEBOOK (.ipynb) TỪ FILE NGUỒN bai_tap_lon.py

File bai_tap_lon.py viết theo "định dạng ô" (mỗi ô bắt đầu bằng dòng '# %%', ô văn bản bằng '# %% [markdown]').
Công cụ này đổi nó thành notebook Jupyter. Nếu bật --execute, công cụ còn CHẠY TỪNG Ô và nhúng kết quả
(chữ, bảng, biểu đồ) vào notebook, để mở lên là thấy kết quả ngay mà không cần chạy lại.

(Cách chạy ô ở đây tự viết, không cần cài Jupyter. Khi bạn tự mở notebook bằng Jupyter và bấm Run All, kết quả sẽ giống nhau.)

Cách dùng:
    python build_notebook.py                 # chỉ dựng notebook, chưa có kết quả
    python build_notebook.py --execute       # dựng và chạy, nhúng kết quả (mất khoảng 20-30 giây)
"""

import argparse
import ast
import base64
import contextlib
import io
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "bai_tap_lon.py")
TARGET = os.path.join(HERE, "bai_tap_lon.ipynb")


def split_cells(text):
    """Tách file nguồn thành danh sách (loại_ô, nội_dung)."""
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        lines = list(buf)
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines:
            return
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines]
        cells.append((kind, "\n".join(lines)))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
        elif kind is not None:
            buf.append(line)
    flush()
    return cells


def to_lines(text):
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


class FakeDisplay:
    """Thay cho IPython.display.display khi tự chạy ô: thu bảng vào danh sách đầu ra của ô hiện tại."""

    def __init__(self):
        self.outputs = []

    def display(self, obj):
        data = {"text/plain": to_lines(repr(obj))}
        if hasattr(obj, "_repr_html_"):
            html = obj._repr_html_()
            if html:
                data["text/html"] = to_lines(html)
        self.outputs.append({"output_type": "display_data", "data": data, "metadata": {}})


def execute(cells):
    """Chạy lần lượt các ô code trong CÙNG một không gian tên, thu đầu ra giống Jupyter."""
    os.environ["BTL_NOTEBOOK"] = "1"
    os.chdir(HERE)                                   # như Jupyter: thư mục làm việc = thư mục chứa notebook
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fake = FakeDisplay()

    def capture_show(*args, **kwargs):               # thay plt.show(): lấy ảnh PNG của mọi hình đang mở
        for num in plt.get_fignums():
            buf = io.BytesIO()
            plt.figure(num).savefig(buf, format="png", dpi=110, bbox_inches="tight")
            fake.outputs.append({"output_type": "display_data", "metadata": {},
                                 "data": {"image/png": base64.b64encode(buf.getvalue()).decode("ascii"),
                                          "text/plain": ["<Figure>"]}})
    plt.show = capture_show

    ns = {"__name__": "__main__", "_display_hook": fake.display}      # móc hiển thị bảng (xem hàm table() trong notebook)
    nb_cells, count = [], 0
    for idx, (kind, src) in enumerate(cells, 1):
        if kind == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": to_lines(src)})
            continue
        count += 1
        fake.outputs = []
        out_buf = io.StringIO()
        tree = ast.parse(src)
        last_expr = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):         # biểu thức cuối ô sẽ được hiển thị như Jupyter
            last_expr = ast.Expression(tree.body.pop().value)
        try:
            with contextlib.redirect_stdout(out_buf):
                exec(compile(tree, f"<ô {idx}>", "exec"), ns)
                value = eval(compile(last_expr, f"<ô {idx}>", "eval"), ns) if last_expr is not None else None
        except Exception:
            print(f"LỖI ở ô số {idx}:\n{src[:400]}\n", file=sys.stderr)
            traceback.print_exc()
            raise SystemExit(1)
        outputs = []
        if out_buf.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": to_lines(out_buf.getvalue().rstrip("\n"))})
        outputs.extend(fake.outputs)
        if value is not None:
            data = {"text/plain": to_lines(repr(value))}
            if hasattr(value, "_repr_html_"):
                data["text/html"] = to_lines(value._repr_html_())
            outputs.append({"output_type": "execute_result", "execution_count": count, "data": data, "metadata": {}})
        nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": count, "source": to_lines(src), "outputs": outputs})
    return nb_cells


def build(execute_cells=False):
    with open(SOURCE, encoding="utf-8") as f:
        cells = split_cells(f.read())
    if execute_cells:
        nb_cells = execute(cells)
    else:
        nb_cells = []
        for kind, src in cells:
            if kind == "markdown":
                nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": to_lines(src)})
            else:
                nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "source": to_lines(src), "outputs": []})
    nb = {"cells": nb_cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "file_extension": ".py", "mimetype": "text/x-python"}},
          "nbformat": 4, "nbformat_minor": 4}
    with open(TARGET, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    n_code = sum(c["cell_type"] == "code" for c in nb_cells)
    n_img = sum(1 for c in nb_cells if c["cell_type"] == "code" for o in c["outputs"] if "image/png" in o.get("data", {}))
    print(f"Đã dựng {TARGET}: {len(nb_cells)} ô ({n_code} ô code, {len(nb_cells) - n_code} ô văn bản)"
          + (f", {n_img} biểu đồ được nhúng" if execute_cells else ""))
    return nb


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dựng notebook từ bai_tap_lon.py")
    ap.add_argument("--execute", action="store_true", help="chạy từng ô và nhúng kết quả vào notebook")
    build(ap.parse_args().execute)