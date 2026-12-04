"""Sinh notebooks/TUNING.html từ notebooks/TUNING.md để mở trực tiếp bằng trình duyệt.

Đọc nhật ký TUNING.md (chỉ đọc, không sửa), đổi sang HTML bằng thư viện markdown (có bảng),
bọc vào một file độc lập: UTF-8, CSS nằm trong file, bảng rộng cuộn ngang được trên màn hình
hẹp. Tiêu đề trang lấy từ dòng "# " đầu tiên của file.

Chạy từ thư mục gốc của repo:
    python src/build_tuning_html.py
Chạy lại nhiều lần cho cùng kết quả (luôn đọc TUNING.md và ghi đè TUNING.html).
"""

import html
import re
import sys
from pathlib import Path

import markdown
from markdown.extensions import Extension
from markdown.treeprocessors import Treeprocessor

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "notebooks" / "TUNING.md"
HTML_PATH = ROOT / "notebooks" / "TUNING.html"

TITLE_LINE = re.compile(r"^# +(.+?) *$", re.MULTILINE)
FENCE = re.compile(r"^( *)(`{3,}|~{3,})")
LIST_ITEM = re.compile(r"^ *(?:[-*+]|\d+[.)])[ \t]+\S")
TABLE_SEP = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
URL_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):")
SAFE_SCHEMES = {"http", "https", "mailto"}

# CSS theo kiểu notebooks/huong_dan_gan_nhan.html; .table-wrap cho bảng rộng cuộn ngang
CSS = """\
body { font-family: Arial, sans-serif; font-size: 11pt; line-height: 1.45; color: #222; max-width: 860px; margin: 0 auto; padding: 24px 16px; }
h1 { font-size: 20pt; }
h2 { font-size: 14pt; margin-top: 2em; }
h3 { font-size: 12pt; margin-top: 1.5em; }
.table-wrap { overflow-x: auto; margin: 1em 0; }
table { border-collapse: collapse; width: 100%; }
th, td { border: 1px solid #bbb; padding: 5px 8px; text-align: left; vertical-align: top; }
th { background-color: #eef3ee; }
code { background-color: #f3f3f3; padding: 0 3px; }
pre { overflow-x: auto; background-color: #f3f3f3; padding: 8px; }
pre code { padding: 0; }
"""

# Windows: tránh lỗi in tiếng Việt ra terminal
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


def page_title(md_text: str) -> str:
    m = TITLE_LINE.search(md_text)
    if not m:
        raise SystemExit(f"{MD_PATH.relative_to(ROOT)} không có dòng '# ' làm tiêu đề")
    return m.group(1)


def fix_block_spacing(md_text: str) -> str:
    """Sửa mấy chỗ Python-Markdown khắt khe hơn cách người ta thường viết, bỏ qua khối code:
    - danh sách hoặc bảng viết ngay dưới đoạn văn (không có dòng trống) thì chèn một dòng trống;
    - mục danh sách viết ngay dưới đoạn nối tiếp của mục trước (đoạn đó cách mục bằng dòng trống)
      cũng được chèn một dòng trống, nếu không mục bị nuốt vào đoạn;
    - danh sách con thụt 2 dấu cách thì đổi thành 4 dấu cách mỗi cấp (theo cấp lồng thật);
    - khối code rào ``` nằm trong mục danh sách thì đổi thành khối code thụt (Python-Markdown
      chỉ nhận rào ở đầu dòng), giữ nguyên từng dòng code.
    Ngoài khối code, chỉ đổi dòng trống và phần thụt đầu dòng; không đụng nội dung dòng."""
    lines = md_text.split("\n")
    out: list[str] = []
    # rào đang mở: (ký tự rào, độ dài, thụt đầu dòng, cấp lồng); cấp lồng > 0 là rào trong mục
    fence = None
    stack: list[int] = []  # thụt đầu dòng gốc của các mục danh sách đang mở
    # prev_blank: dòng trước là dòng trống hoặc ranh giới (đầu file, rào code, tiêu đề), tức
    # không cần chèn dòng trống nữa; in_code: đang ở trong khối code thụt 4 dấu cách;
    # cont_para: đang ở đoạn nối tiếp (sau dòng trống) của một mục danh sách
    prev_blank = True
    in_code = False
    cont_para = False
    for i, line in enumerate(lines):
        indent = len(line) - len(line.lstrip(" "))
        m = FENCE.match(line)
        if fence:
            char, size, f, depth = fence
            if m and m[2][0] == char and len(m[2]) >= size and line.strip() == m[2]:
                fence = None
                prev_blank = True
                if depth:
                    out.append("")
                else:
                    out.append(line)
            elif depth:
                code = line[min(f, indent) :]
                out.append(" " * (4 * (depth + 1)) + code if code else "")
            else:
                out.append(line)
            continue
        if m and (indent < 4 or stack):
            depth = sum(1 for s in stack if s < indent)
            fence = (m[2][0], len(m[2]), indent, depth)
            in_code = cont_para = False
            if depth:
                if not prev_blank:
                    out.append("")
                prev_blank = True
            else:
                stack = []
                out.append(line)
                prev_blank = False
            continue
        if not line.strip():
            out.append(line)
            prev_blank = True
            continue

        item = LIST_ITEM.match(line)
        if not stack and indent >= 4 and (prev_blank or in_code):
            out.append(line)  # khối code thụt 4 dấu cách: giữ nguyên
            in_code = True
            prev_blank = False
            continue
        in_code = False
        if indent == 0 and not item:
            stack = []
        if item:
            if not prev_blank and (not stack or cont_para):
                out.append("")  # mục mở ngay dưới đoạn văn
            while stack and stack[-1] >= indent:
                stack.pop()
            out.append(" " * (4 * len(stack)) + line.lstrip(" "))
            stack.append(indent)
            cont_para = False
        elif stack and indent > 0:  # dòng nối tiếp của một mục danh sách
            cont_para = cont_para or prev_blank
            depth = sum(1 for s in stack if s < indent)
            out.append(" " * (4 * depth) + line.lstrip(" ") if depth else line)
        else:
            cont_para = False
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if not prev_blank and "|" in line and "|" in nxt and TABLE_SEP.match(nxt):
                out.append("")  # bảng mở ngay dưới đoạn văn
            out.append(line)
        prev_blank = line.startswith("#")  # tiêu đề: ngay dưới nó không cần dòng trống
    return "\n".join(out)


class SafeLinks(Treeprocessor):
    """Bỏ href/src có giao thức nguy hiểm (javascript:, data:, ...). Python-Markdown không tự lọc."""

    def run(self, root):
        for el in root.iter():
            for attr in ("href", "src"):
                url = el.get(attr)
                if url is None:
                    continue
                # trình duyệt bỏ khoảng trắng và ký tự điều khiển trong giao thức, nên bỏ trước khi so
                clean = re.sub(r"[\x00-\x20]", "", html.unescape(url))
                scheme = URL_SCHEME.match(clean)
                if scheme and scheme.group(1).lower() not in SAFE_SCHEMES:
                    del el.attrib[attr]


class PlainTextHtml(Extension):
    """Mọi HTML thô trong file Markdown hiện ra thành chữ thay vì chạy: bỏ khối HTML thô và thẻ
    HTML nội dòng của Python-Markdown (chữ như <s>, <unk> không bị nuốt, <script> không chạy)."""

    def extendMarkdown(self, md):
        md.preprocessors.deregister("html_block")
        md.inlinePatterns.deregister("html")
        md.treeprocessors.register(SafeLinks(md), "safe_links", 5)


def md_to_body(md_text: str) -> str:
    body = markdown.markdown(
        fix_block_spacing(md_text),
        extensions=["tables", "fenced_code", "sane_lists", PlainTextHtml()],
    )
    # bọc mỗi bảng để cuộn ngang được khi màn hình hẹp
    body = body.replace("<table>", '<div class="table-wrap">\n<table>')
    return body.replace("</table>", "</table>\n</div>")


def build_page(title: str, body: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="vi">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n"
        f"<style>\n{CSS}</style>\n</head>\n<body>\n\n{body}\n\n</body>\n</html>\n"
    )


def main() -> None:
    if not MD_PATH.exists():
        raise SystemExit(f"Không thấy {MD_PATH.relative_to(ROOT)}")
    md_text = MD_PATH.read_text(encoding="utf-8-sig")
    page = build_page(page_title(md_text), md_to_body(md_text))
    # newline="\n": file giống hệt nhau giữa các lần chạy và giữa các hệ điều hành
    with open(HTML_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"{MD_PATH.relative_to(ROOT)} -> {HTML_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
