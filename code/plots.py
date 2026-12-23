"""生成测试集分组图和验证集阈值曲线，无中文字体时回退到英文。"""

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import pandas as pd


def plot(base):
    o = base / "figures"
    o.mkdir(exist_ok=True)
    installed = {f.name for f in fontManager.ttflist}
    options = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
    ]
    family = next((s for s in options if s in installed), None)

    def tr(cn, en):
        return cn if family else en

    def ft(size=11, bold=0):
        return FontProperties(
            family=family or "DejaVu Sans",
            size=size,
            weight="bold" if bold else "normal",
        )

    ink = "#172e48"
    green = "#00766e"
    orange = "#bf551f"
    grey = "#4e6277"
    models = ["lr", "rf", "lr_reweighted"]
    names = [
        tr("逻辑回归", "LR"),
        tr("随机森林", "RF"),
        tr("重加权逻辑回归", "Reweighted LR"),
    ]

    def style(ax):
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=grey, labelsize=11, length=0, pad=7)
        ax.set_axisbelow(True)

    d = pd.read_csv(base / "gender_audit_detail.csv")
    fig, ax = plt.subplots(figsize=(9.5, 3.7))
    fig.subplots_adjust(left=0.2, bottom=0.21, right=0.82, top=0.82)
    style(ax)
    ax.set(xlim=(15.6, 22.4), ylim=(-0.55, 2.55))
    ax.set_xticks(range(16, 23), [str(i) + "%" for i in range(16, 23)])
    ax.set_yticks([2, 1, 0], names, fontproperties=ft(12, 1), color=ink)
    ax.grid(axis="x", color="#dde5eb", lw=0.7)
    for k, m in enumerate(models):
        q = d[d.model == m]
        a, b = q.FPR.to_numpy() * 100
        y = 2 - k
        ax.plot([a, b], [y, y], color="#b2c3d1", lw=2.2)
        for n, (xx, dx, ha, marker, color) in enumerate(
            [(a, 0.15, "left", "o", ink), (b, -0.15, "right", "D", green)]
        ):
            ax.plot(
                xx,
                y,
                marker=marker,
                markersize=9,
                color=color,
                label=[tr("男性组", "Male"), tr("女性组", "Female")][n]
                if k == 0
                else None,
            )
            ax.text(
                xx + dx,
                y,
                f"{xx:.2f}%",
                ha=ha,
                va="center",
                color=color,
                fontsize=12,
                weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8),
            )
        ax.text(
            1.13,
            y,
            f"{abs(a - b):.4f}",
            transform=ax.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=12,
            color=ink,
        )
    ax.text(
        1.13,
        1.09,
        tr("差距（百分点）", "Gap (pp)"),
        transform=ax.transAxes,
        ha="center",
        fontproperties=ft(10, 1),
        color=grey,
    )
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        prop=ft(11),
        frameon=False,
        handletextpad=0.1,
    )
    ax.set_xlabel(
        tr("未违约客户中的误报率", "False positive rate"),
        fontproperties=ft(11),
        labelpad=8,
        color=grey,
    )
    fig.savefig(o / "test-fpr.png", dpi=215)
    plt.close(fig)
    d = pd.read_csv(base / "threshold_curve_data.csv")
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.9), sharey=True)
    fig.subplots_adjust(left=0.073, right=0.982, top=0.84, bottom=0.225, wspace=0.14)
    for k, (m, ax) in enumerate(zip(models, axs)):
        style(ax)
        q = d[d.model == m]
        b = q[q.overall_TPR >= 0.6].iloc[0]
        col = [ink, green, "#60568d"][k]
        ax.plot(q.overall_TPR * 100, q.FPR_gap * 100, color=col, linewidth=1.25)
        ax.axvline(60, color=orange, lw=1.1, linestyle=(0, (3, 3)))
        ax.set_xticks([45, 55, 60, 65, 75], ["45%", "55%", "60%", "65%", "75%"])
        ax.tick_params(axis="x", labelsize=9)
        ax.set_xlim(44.5, 75.5)
        ax.set_ylim(0, 4.1)
        ax.set_yticks(range(5))
        ax.grid(axis="y", color="#dce4eb", lw=0.8)
        ax.set_title(names[k], fontproperties=ft(12, 1), color=col, pad=11)
        ax.plot(
            60,
            b.FPR_gap * 100,
            marker="o",
            markersize=7,
            mec="white",
            mew=0.9,
            color=orange,
        )
        ax.annotate(
            f"{b.FPR_gap * 100:.3f}",
            xy=(60, b.FPR_gap * 100),
            xytext=(60, 3.25),
            ha="center",
            va="center",
            weight="bold",
            fontsize=12,
            color=orange,
            bbox=dict(facecolor="white", edgecolor="none", pad=2),
        )
    axs[0].set_ylabel(
        tr("误报率绝对差（百分点）", "Absolute FPR gap (pp)"),
        fontproperties=ft(11),
        color=grey,
        labelpad=6,
    )
    fig.text(
        0.52,
        0.048,
        tr("验证集总体违约召回率", "Overall validation recall"),
        ha="center",
        fontproperties=ft(11),
        color=grey,
    )

    fig.savefig(o / "validation-curve.png", dpi=210)

    plt.close(fig)
