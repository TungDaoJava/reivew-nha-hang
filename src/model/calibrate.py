"""Hiệu chỉnh xác suất (temperature scaling) và chọn ngưỡng chuyển sang ChatGPT cho từng khía cạnh.

Đầu vào: thư mục kết quả train, ví dụ models/<run_name>/ (do notebooks/train_phobert.ipynb tạo):
    val_logits.npz   khoá logits [N, 4, 4] (review x khía cạnh x nhãn) và labels [N, 4]
    log.json         cấu hình và kết quả train (chỉ dùng để đối chiếu số review val)
Thứ tự khía cạnh: khong_gian, gia, chat_luong_mon, phuc_vu. Nhãn: 0 không đề cập, 1 tích cực,
2 trung tính, 3 tiêu cực.

Các bước:
    1. Temperature scaling (t25). Mỗi khía cạnh có một nhiệt độ T > 0 riêng, tìm bằng cách tối thiểu
       NLL của softmax(logits / T) trên val. Dùng torch LBFGS (strong Wolfe) trên log T nên T luôn
       dương, tính bằng float64. In T, NLL và ECE trước/sau (ECE: 15 bin đều theo độ tin cậy, tức
       xác suất lớn nhất). Chia logits cho T > 0 không đổi argmax nên accuracy không đổi (có assert).
    2. Chọn ngưỡng (t26). Với xác suất đã hiệu chỉnh, thử ngưỡng 0,50 đến 0,95 bước 0,05. Review có
       xác suất lớn nhất >= ngưỡng thì giữ lại dùng nhãn của model, còn lại chuyển sang ChatGPT. Mỗi
       ngưỡng tính tỷ lệ giữ lại, accuracy và macro-F1 (4 nhãn, zero_division=0) của phần giữ lại,
       tỷ lệ chuyển = 1 - giữ lại.
       Quy tắc chọn: ngưỡng NHỎ NHẤT sao cho accuracy phần giữ lại >= 0,90 VÀ tỷ lệ chuyển <= 0,30
       (nếu ngay 0,50 đã đạt thì chọn 0,50). Nếu không ngưỡng nào thoả cả hai thì chọn ngưỡng có
       accuracy giữ lại cao nhất trong các ngưỡng có tỷ lệ chuyển <= 0,30 (bằng nhau thì lấy ngưỡng
       nhỏ hơn) và ghi "met_target": false. Nếu không ngưỡng nào có tỷ lệ chuyển <= 0,30 thì lấy
       ngưỡng có tỷ lệ chuyển thấp nhất, cũng ghi "met_target": false.

Đầu ra:
    models/<run_name>/calibration.json   T, NLL, ECE, accuracy, ngưỡng đã chọn và bảng đủ các ngưỡng
    reports/figures/<run_name>_reliability.png   reliability diagram trước/sau (hàng trên trước, hàng dưới sau)
    reports/figures/<run_name>_thresholds.png    tỷ lệ chuyển ChatGPT và accuracy phần giữ lại, đánh dấu ngưỡng đã chọn
    và bảng tóm tắt in ra màn hình.

Cần matplotlib để vẽ hình (numpy, torch, scikit-learn dùng chung với phần train). Thiếu matplotlib
thì script vẫn tính, ghi calibration.json và in bảng, chỉ bỏ qua 2 hình kèm cảnh báo.

Chạy từ thư mục gốc của repo:
    python src/model/calibrate.py --run models/<run_name>

Lưu ý: T và ngưỡng được chọn trên chính tập val dùng để chọn checkpoint, nên các điểm số trên val
là lạc quan. Đánh giá thật phải làm trên test, dùng T và ngưỡng đã chọn ở đây.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "reports" / "figures"

ASPECTS = ["khong_gian", "gia", "chat_luong_mon", "phuc_vu"]
ASPECT_NAMES = {
    "khong_gian": "Không gian",
    "gia": "Giá",
    "chat_luong_mon": "Chất lượng món",
    "phuc_vu": "Phục vụ",
}
N_CLASSES = 4
N_BINS = 15
# lưới ngưỡng 0,50 .. 0,95 bước 0,05
THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]
TARGET_ACCURACY = 0.90
MAX_DEFERRED = 0.30
EPS = 1e-9


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """Trung bình -log p(nhãn đúng) của softmax(logits / T)."""
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(labels)), labels].mean())


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = N_BINS) -> float:
    """Expected calibration error, n_bins bin đều theo độ tin cậy (xác suất lớn nhất)."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if lo == 0.0:
            in_bin |= conf == 0.0
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(total)


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = N_BINS):
    """Trả về (tâm bin, accuracy mỗi bin, số review mỗi bin) để vẽ reliability diagram."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers, accs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        centers.append((lo + hi) / 2)
        counts.append(int(in_bin.sum()))
        accs.append(float(correct[in_bin].mean()) if in_bin.any() else np.nan)
    return np.array(centers), np.array(accs), np.array(counts)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Tìm T > 0 tối thiểu NLL bằng torch LBFGS trên log T."""
    z = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)  # T khởi đầu = 1
    opt = torch.optim.LBFGS(
        [log_t], lr=1.0, max_iter=200, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.detach().exp())
    if not np.isfinite(t) or t <= 0:
        raise RuntimeError(f"LBFGS không hội tụ, T = {t}")
    return t


def threshold_grid(probs: np.ndarray, labels: np.ndarray) -> list[dict]:
    """Số liệu phần giữ lại (max prob >= ngưỡng) với từng ngưỡng."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    n = len(labels)
    rows = []
    for thr in THRESHOLDS:
        keep = conf >= thr - EPS
        n_kept = int(keep.sum())
        kept = n_kept / n
        if n_kept:
            acc = float((pred[keep] == labels[keep]).mean())
            f1 = float(
                f1_score(
                    labels[keep],
                    pred[keep],
                    labels=list(range(N_CLASSES)),
                    average="macro",
                    zero_division=0,
                )
            )
        else:
            acc, f1 = None, None
        rows.append(
            {
                "threshold": thr,
                "kept": kept,
                "kept_accuracy": acc,
                "kept_macro_f1": f1,
                "deferred": 1.0 - kept,
                "n_kept": n_kept,
            }
        )
    return rows


def choose_threshold(grid: list[dict]) -> tuple[dict, bool]:
    """Chọn dòng của lưới theo quy tắc trong docstring, trả về (dòng, met_target)."""
    for row in grid:  # lưới tăng dần nên dòng đầu tiên thoả là ngưỡng nhỏ nhất
        if (
            row["kept_accuracy"] is not None
            and row["kept_accuracy"] >= TARGET_ACCURACY - EPS
            and row["deferred"] <= MAX_DEFERRED + EPS
        ):
            return row, True
    allowed = [
        r
        for r in grid
        if r["kept_accuracy"] is not None and r["deferred"] <= MAX_DEFERRED + EPS
    ]
    if allowed:
        # max giữ phần tử đầu tiên khi bằng nhau, tức ngưỡng nhỏ hơn
        return max(allowed, key=lambda r: r["kept_accuracy"]), False
    return min(grid, key=lambda r: r["deferred"]), False


def plot_reliability(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
    for col, asp in enumerate(ASPECTS):
        r = results[asp]
        for row, (key, title) in enumerate((("before", "trước"), ("after", "sau"))):
            ax = axes[row, col]
            centers, accs, counts = reliability_bins(r[f"probs_{key}"], r["labels"])
            ok = counts > 0
            ax.bar(
                centers[ok],
                accs[ok],
                width=1 / N_BINS,
                color="#4c78a8",
                edgecolor="white",
                label="Accuracy theo bin",
            )
            ax.plot([0, 1], [0, 1], "--", color="#555555", label="Hiệu chỉnh hoàn hảo")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            e = r[f"ece_{key}"]
            ax.set_title(f"{ASPECT_NAMES[asp]} ({title}) ECE={e:.3f}")
            if row == 1:
                ax.set_xlabel("Độ tin cậy (xác suất lớn nhất)")
            if col == 0:
                ax.set_ylabel("Accuracy")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Reliability diagram trước và sau temperature scaling")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_thresholds(results: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    fig, ax = plt.subplots(figsize=(8, 6))
    for asp, color in zip(ASPECTS, colors):
        grid = results[asp]["grid"]
        pts = [
            (r["deferred"], r["kept_accuracy"])
            for r in grid
            if r["kept_accuracy"] is not None
        ]
        if not pts:
            continue
        ax.plot(*zip(*pts), "-o", color=color, markersize=4, label=ASPECT_NAMES[asp])
        chosen = results[asp]["chosen"]
        if chosen["kept_accuracy"] is not None:
            ax.scatter(
                [chosen["deferred"]],
                [chosen["kept_accuracy"]],
                s=160,
                facecolors="none",
                edgecolors=color,
                linewidths=2.5,
                zorder=5,
            )
            ax.annotate(
                f"{chosen['threshold']:.2f}",
                (chosen["deferred"], chosen["kept_accuracy"]),
                textcoords="offset points",
                xytext=(8, -12),
                fontsize=8,
                color=color,
            )
    ax.axhline(TARGET_ACCURACY, ls="--", color="#888888", lw=1)
    ax.axvline(MAX_DEFERRED, ls="--", color="#888888", lw=1)
    ax.set_xlabel("Tỷ lệ chuyển sang ChatGPT")
    ax.set_ylabel("Accuracy phần giữ lại")
    ax.set_title("Đánh đổi giữa tỷ lệ chuyển và accuracy (vòng tròn là ngưỡng đã chọn)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def resolve_run(arg: str) -> Path:
    p = Path(arg)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if not p.is_dir():
        raise SystemExit(f"Không thấy thư mục {arg}")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--run", required=True, help="thư mục kết quả train, ví dụ models/<run_name>"
    )
    args = ap.parse_args()

    run_dir = resolve_run(args.run)
    run_name = run_dir.name
    npz = np.load(run_dir / "val_logits.npz")
    logits, labels = npz["logits"].astype(np.float64), npz["labels"].astype(np.int64)
    n = len(labels)
    if logits.shape != (n, len(ASPECTS), N_CLASSES) or labels.shape != (
        n,
        len(ASPECTS),
    ):
        raise SystemExit(f"Sai shape: logits {logits.shape}, labels {labels.shape}")

    log_path = run_dir / "log.json"
    if log_path.exists():
        n_val = json.loads(log_path.read_text(encoding="utf-8")).get("n_val")
        if n_val is not None and n_val != n:
            print(
                f"Cảnh báo: log.json ghi n_val = {n_val} nhưng val_logits.npz có {n} review"
            )

    results = {}
    for i, asp in enumerate(ASPECTS):
        z, y = logits[:, i, :], labels[:, i]
        t_note = None
        if (z.argmax(axis=1) == y).all():
            # accuracy 100% thì NLL giảm mãi khi T -> 0, không có cực tiểu hữu hạn
            t, t_note = 1.0, "accuracy 100%, giữ T=1"
        else:
            t = fit_temperature(z, y)
        probs_before = softmax_np(z)
        probs_after = softmax_np(z / t)
        acc_before = float((probs_before.argmax(axis=1) == y).mean())
        assert (probs_before.argmax(axis=1) == probs_after.argmax(axis=1)).all(), asp
        acc = float((probs_after.argmax(axis=1) == y).mean())
        assert acc == acc_before, asp
        grid = threshold_grid(probs_after, y)
        chosen, met = choose_threshold(grid)
        results[asp] = {
            "T": t,
            "t_note": t_note,
            "nll_before": nll(z, y, 1.0),
            "nll_after": nll(z, y, t),
            "ece_before": ece(probs_before, y),
            "ece_after": ece(probs_after, y),
            "accuracy": acc,
            "chosen": chosen,
            "met_target": met,
            "grid": grid,
            "probs_before": probs_before,
            "probs_after": probs_after,
            "labels": y,
        }

    out = {
        "source": "val_logits.npz",
        "n": n,
        "aspects": {
            asp: {
                "T": r["T"],
                "nll_before": r["nll_before"],
                "nll_after": r["nll_after"],
                "ece_before": r["ece_before"],
                "ece_after": r["ece_after"],
                "accuracy": r["accuracy"],
                "threshold": r["chosen"]["threshold"],
                "met_target": r["met_target"],
                "kept": r["chosen"]["kept"],
                "kept_accuracy": r["chosen"]["kept_accuracy"],
                "deferred": r["chosen"]["deferred"],
                **({"t_note": r["t_note"]} if r["t_note"] else {}),
            }
            for asp, r in results.items()
        },
        "grid": {asp: r["grid"] for asp, r in results.items()},
    }
    out_path = run_dir / "calibration.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Run {run_name}: {n} review val")
    print("\nTemperature scaling")
    print(
        f"{'Khía cạnh':<16}{'T':>7}{'NLL trước':>11}{'NLL sau':>9}{'ECE trước':>11}{'ECE sau':>9}{'Accuracy':>10}"
    )
    for asp, r in results.items():
        print(
            f"{ASPECT_NAMES[asp]:<16}{r['T']:>7.3f}{r['nll_before']:>11.4f}{r['nll_after']:>9.4f}"
            f"{r['ece_before']:>11.4f}{r['ece_after']:>9.4f}{r['accuracy']:>10.4f}"
        )
        if r["t_note"]:
            print(
                f"  Cảnh báo ({ASPECT_NAMES[asp]}): {r['t_note']}, NLL không có cực tiểu hữu hạn"
            )
    print(
        f"\nNgưỡng đã chọn (mục tiêu: accuracy giữ lại >= {TARGET_ACCURACY:.2f}, "
        f"tỷ lệ chuyển <= {MAX_DEFERRED:.2f})"
    )
    print(
        f"{'Khía cạnh':<16}{'Ngưỡng':>8}{'Giữ lại':>9}{'Acc giữ':>9}{'Chuyển':>9}{'Số giữ':>8}  Đạt mục tiêu"
    )
    for asp, r in results.items():
        c = r["chosen"]
        acc_kept = "n/a" if c["kept_accuracy"] is None else f"{c['kept_accuracy']:.4f}"
        print(
            f"{ASPECT_NAMES[asp]:<16}{c['threshold']:>8.2f}{c['kept']:>9.4f}{acc_kept:>9}"
            f"{c['deferred']:>9.4f}{c['n_kept']:>8}  {'có' if r['met_target'] else 'không'}"
        )
    print(f"\nĐã ghi {out_path}")

    # vẽ sau cùng và là tuỳ chọn: thiếu matplotlib hoặc lỗi vẽ không làm mất kết quả ở trên
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print(
            "\nCảnh báo: chưa có matplotlib, bỏ qua 2 hình; "
            "cài bằng pip install matplotlib rồi chạy lại"
        )
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rel_path = FIG_DIR / f"{run_name}_reliability.png"
    thr_path = FIG_DIR / f"{run_name}_thresholds.png"
    for plot, path in ((plot_reliability, rel_path), (plot_thresholds, thr_path)):
        try:
            plot(results, path)
            print(f"Đã ghi {path}")
        except Exception as e:
            print(
                f"Cảnh báo: lỗi khi vẽ {path.name} ({e!r}); kết quả đã ghi ở {out_path}"
            )


if __name__ == "__main__":
    main()
