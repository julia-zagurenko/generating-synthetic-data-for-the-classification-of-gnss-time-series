"""Visualize GNSS training data and paper-versus-local experiment results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
from matplotlib.ticker import MultipleLocator

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "attention_gan_outputs"
FIG3_TABLES_FILENAME = "gnss_fig3_paper_vs_local_tables.pdf"
FIG3_FILENAME = "gnss_fig3_paper_vs_local_tables.png"
IDENTIFIER_COLUMNS = {"GPS_Time(s)", "PRN", "index"}
LABEL_COLUMN = "label"
EXPECTED_FEATURE_COUNT = 16
SCENARIOS = (
    ("Tsim Sha Tsui", 2, 10392),
    ("Whampo", 10393, 38144),
    ("Mong Kok", 38145, 74086),
)
CLASSIFIER_MODELS = ("SVM", "RF", "LR", "GB")
TABLE_METRICS = (
    ("accuracy", "Accuracy"),
    ("precision_nlos", "Precision NLOS"),
    ("precision_los", "Precision LOS"),
    ("recall_nlos", "Recall NLOS"),
    ("recall_los", "Recall LOS"),
    ("f1_nlos", "F1 NLOS"),
    ("f1_los", "F1 LOS"),
)
COMPARISON_SERIES = (
    ("baseline", "paper", "Baseline paper", "#264653"),
    ("baseline", "local", "Baseline local", "#2A9D8F"),
    ("augmented", "paper", "Augmented paper", "#E76F51"),
    ("augmented", "local", "Augmented local", "#E9C46A"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create GNSS data visualizations and comparison tables."
    )
    parser.add_argument("--train-path", type=Path, default=ROOT / "GNSS_train.xlsx")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--local-results",
        type=Path,
        default=OUTPUT_DIR / "full-train" / "paper_vs_local.csv",
        help="Paper/local CSV for the full-train (local subset) experiment.",
    )
    parser.add_argument(
        "--fixed-results",
        type=Path,
        default=OUTPUT_DIR / "fixed-subset" / "paper_vs_local.csv",
        help="Paper/local CSV for the fixed-subset experiment.",
    )
    parser.add_argument(
        "--pdf-only",
        action="store_true",
        help="Generate only the paper-versus-local PDF without loading the workbook.",
    )
    return parser.parse_args()


def load_training_data(path: Path) -> tuple[pd.DataFrame, list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Training workbook not found: {path}")

    frame = pd.read_excel(path)
    frame.columns = frame.columns.astype(str).str.strip()
    required = {LABEL_COLUMN, "GPS_Time(s)", "PRN"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")

    feature_names = [
        column
        for column in frame.columns
        if column != LABEL_COLUMN and column not in IDENTIFIER_COLUMNS
    ]
    if len(feature_names) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"{path.name} must contain {EXPECTED_FEATURE_COUNT} numeric feature "
            f"columns after excluding label and identifiers; found "
            f"{len(feature_names)}: {feature_names}"
        )

    numeric_columns = [*feature_names, LABEL_COLUMN, "GPS_Time(s)", "PRN"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    values = frame.loc[:, numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            f"{path.name} contains missing or non-finite values in plotted columns."
        )
    labels = set(frame[LABEL_COLUMN].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{LABEL_COLUMN} must contain only binary values 0 and 1.")
    return frame, feature_names


def plot_feature_correlation(
    frame: pd.DataFrame, features: list[str], output_path: Path
) -> None:
    correlation = frame.loc[:, features].corr()
    fig, axis = plt.subplots(figsize=(13, 11))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(features)), labels=features, rotation=65, ha="right")
    axis.set_yticks(range(len(features)), labels=features)
    axis.set_title("GNSS training features: Pearson correlation")
    for row in range(len(features)):
        for column in range(len(features)):
            axis.text(
                column,
                row,
                f"{correlation.iloc[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="black",
            )
    fig.colorbar(image, ax=axis, label="Pearson correlation", shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_label_and_feature_overview(
    frame: pd.DataFrame, features: list[str], output_path: Path
) -> list[str]:
    class_counts = frame[LABEL_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    associations = (
        frame.loc[:, features]
        .corrwith(frame[LABEL_COLUMN])
        .dropna()
        .abs()
        .sort_values(ascending=False)
    )
    if len(associations) < 6:
        raise ValueError(
            "At least six non-constant numeric features are needed to rank "
            "label associations."
        )
    top_features = associations.head(6).index.tolist()
    top_prns = frame["PRN"].value_counts().head(10).index
    prn_mix = (
        frame.loc[frame["PRN"].isin(top_prns)]
        .groupby(["PRN", LABEL_COLUMN])
        .size()
        .unstack(fill_value=0)
        .reindex(index=top_prns, columns=[0, 1], fill_value=0)
    )
    prn_fraction = prn_mix.div(prn_mix.sum(axis=1), axis=0)

    row_numbers = np.arange(2, len(frame) + 2)
    coverage = np.zeros(len(frame), dtype=np.int8)
    scenario_rows = []
    for name, start, end in SCENARIOS:
        selected = (row_numbers >= start) & (row_numbers <= end)
        if not selected.any():
            raise ValueError(
                f"Scenario {name!r} ({start}-{end}) has no rows in the workbook."
            )
        coverage += selected
        scenario_rows.append((name, frame.loc[selected]))
    if not np.all(coverage == 1):
        raise ValueError(
            "The SCENARIOS row ranges must cover every workbook data row exactly "
            "once; check the workbook row count and scenario boundaries."
        )

    fig = plt.figure(figsize=(18, 15))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=(1.15, 1),
        left=0.06,
        right=0.98,
        bottom=0.07,
        top=0.92,
        hspace=0.32,
        wspace=0.2,
    )
    time_grid = grid[0, 0].subgridspec(len(SCENARIOS), 1, hspace=0.42)
    for index, (name, scenario_frame) in enumerate(scenario_rows):
        time_axis = fig.add_subplot(time_grid[index, 0])
        label_fraction = scenario_frame.groupby("GPS_Time(s)", sort=True)[
            LABEL_COLUMN
        ].mean()
        time_axis.scatter(
            label_fraction.index,
            label_fraction.values,
            color="#2878B5",
            s=5,
            alpha=0.65,
        )
        time_axis.set(
            title=f"{name}: fraction label=1 over GPS time",
            xlabel="GPS_Time(s)" if index == len(SCENARIOS) - 1 else "",
            ylabel="Fraction label=1",
            ylim=(-0.03, 1.03),
        )
        time_axis.title.set_fontsize(9)
        time_axis.tick_params(labelsize=8, pad=1)
        time_axis.grid(alpha=0.25)

    right_grid = grid[0, 1].subgridspec(2, 1, hspace=0.35)
    count_axis = fig.add_subplot(right_grid[0, 0])
    count_axis.bar(
        ["label=0 (NLOS)", "label=1 (LOS)"],
        class_counts.values,
        color=["#E07A5F", "#3D9970"],
    )
    count_axis.set(title="Target class count", ylabel="Samples")
    count_axis.bar_label(count_axis.containers[0], fmt="%d", padding=3)

    prn_axis = fig.add_subplot(right_grid[1, 0])
    x = np.arange(len(prn_fraction))
    label0 = prn_fraction[0].to_numpy()
    label1 = prn_fraction[1].to_numpy()
    prn_axis.bar(x, label0, label="label=0", color="#E07A5F")
    prn_axis.bar(x, label1, bottom=label0, label="label=1", color="#3D9970")
    prn_axis.set_xticks(x, labels=[str(value) for value in prn_fraction.index])
    prn_axis.set(
        title="Label mix for the 10 most observed PRNs",
        xlabel="PRN",
        ylabel="Fraction within PRN",
        ylim=(0, 1),
    )
    prn_axis.legend()

    feature_grid = grid[1, :].subgridspec(2, 3, hspace=0.48, wspace=0.24)
    for index, feature in enumerate(top_features):
        axis = fig.add_subplot(feature_grid[index // 3, index % 3])
        values_by_label = [
            frame.loc[frame[LABEL_COLUMN] == label, feature].to_numpy()
            for label in (0, 1)
        ]
        axis.boxplot(
            values_by_label,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "#A8DADC"},
            medianprops={"color": "#C1121F"},
        )
        axis.set_xticks([1, 2], labels=["0", "1"])
        axis.set_title(
            f"{feature}\n|corr(label)|={associations[feature]:.3f}",
            fontsize=9,
            pad=3,
        )
        axis.set_xlabel("label", fontsize=8, labelpad=1)
        axis.tick_params(labelsize=8, pad=1)
        axis.grid(axis="y", alpha=0.2)

    fig.suptitle("GNSS training data overview", fontsize=16)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return top_features


def make_comparison_table(csv_path: Path) -> tuple[str, list[str], list[list[str]]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Comparison CSV not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    required = {"setup", "model"}
    for metric, _ in TABLE_METRICS:
        required.update({f"paper_{metric}", f"local_{metric}"})
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{csv_path.name} is missing required columns: {missing}")

    headers = ["Setup", "Model", *[name for _, name in TABLE_METRICS]]
    rows = []
    for _, row in frame.iterrows():
        cells = [str(row["setup"]), str(row["model"])]
        cells.extend(
            f'{row[f"paper_{metric}"]:.4f} / {row[f"local_{metric}"]:.4f}'
            for metric, _ in TABLE_METRICS
        )
        rows.append(cells)
    title = "Fixed-subset" if "fixed-subset" in str(csv_path.parent).lower() else "Local subset"
    return title, headers, rows


def save_comparison_tables(
    local_csv: Path, fixed_csv: Path, output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tables = [
        make_comparison_table(local_csv),
        make_comparison_table(fixed_csv),
    ]
    with PdfPages(output_path) as pdf:
        for title, headers, rows in tables:
            fig, axis = plt.subplots(figsize=(17, 5.5))
            axis.axis("off")
            axis.set_title(
                f"Paper vs local metrics — {title}\n"
                "Each metric cell is Paper / Local",
                fontsize=14,
                pad=18,
            )
            table = axis.table(
                cellText=rows,
                colLabels=headers,
                cellLoc="center",
                colLoc="center",
                loc="center",
                colWidths=[0.11, 0.08, *([0.115] * len(TABLE_METRICS))],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.55)
            for (row, _), cell in table.get_celld().items():
                if row == 0:
                    cell.set_facecolor("#264653")
                    cell.set_text_props(color="white", weight="bold")
                elif row % 2 == 0:
                    cell.set_facecolor("#E9F1F2")
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

def plot_paper_local_comparison(csv_path: Path, output_path: Path) -> None:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Comparison CSV not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    required = {"setup", "model"}
    for metric, _ in TABLE_METRICS:
        required.update({f"paper_{metric}", f"local_{metric}"})
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{csv_path.name} is missing required columns: {missing}")

    expected_pairs = {
        (setup, model)
        for setup in ("baseline", "augmented")
        for model in CLASSIFIER_MODELS
    }
    observed_pairs = list(zip(frame["setup"], frame["model"]))
    duplicate_pairs = sorted(
        pair for pair in expected_pairs if observed_pairs.count(pair) > 1
    )
    missing_pairs = sorted(expected_pairs.difference(observed_pairs))
    if duplicate_pairs or missing_pairs:
        raise ValueError(
            f"{csv_path.name} must contain exactly one row for each baseline/"
            f"augmented classifier; missing={missing_pairs}, "
            f"duplicates={duplicate_pairs}"
        )

    value_columns = [
        f"{source}_{metric}"
        for metric, _ in TABLE_METRICS
        for source in ("paper", "local")
    ]
    for column in value_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    values = frame[value_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(
            f"{csv_path.name} must contain finite metric values between 0 and 1."
        )

    fig, axes = plt.subplots(2, 2, figsize=(17, 10), sharey=True)
    positions = np.arange(len(TABLE_METRICS))
    width = 0.19
    for axis, model in zip(axes.flat, CLASSIFIER_MODELS):
        model_rows = frame.loc[frame["model"] == model].set_index("setup")
        for series_index, (setup, source, label, color) in enumerate(
            COMPARISON_SERIES
        ):
            series_values = [
                model_rows.loc[setup, f"{source}_{metric}"]
                for metric, _ in TABLE_METRICS
            ]
            axis.bar(
                positions + (series_index - 1.5) * width,
                series_values,
                width,
                label=label,
                color=color,
            )
        axis.set_title(model)
        axis.set_xticks(
            positions,
            labels=[label for _, label in TABLE_METRICS],
            rotation=35,
            ha="right",
        )
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_locator(MultipleLocator(0.1))
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

    fig.suptitle("Paper vs local metrics — fixed subset", fontsize=16)
    fig.supylabel("Score")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables_path = args.output_dir / FIG3_TABLES_FILENAME

    if args.pdf_only:
        save_comparison_tables(args.local_results, args.fixed_results, tables_path)

        fig3_path = args.output_dir / FIG3_FILENAME
        plot_paper_local_comparison(args.fixed_results, fig3_path)
        print(f"Saved: {tables_path}")
        print(f"Saved: {fig3_path}")
        return

    frame, features = load_training_data(args.train_path)
    scaler = StandardScaler()
    frame[features] = scaler.fit_transform(frame[features])

    correlation_path = args.output_dir / "gnss_fig1_feature_correlation.png"
    overview_path = args.output_dir / "gnss_fig2_data_overview.png"
    plot_feature_correlation(frame, features, correlation_path)
    top_features = plot_label_and_feature_overview(frame, features, overview_path)
    save_comparison_tables(args.local_results, args.fixed_results, tables_path)

    print(f"Saved: {correlation_path}")
    print(f"Saved: {overview_path}")
    print(f"Saved: {tables_path}")
    print(f"Top label-associated features: {', '.join(top_features)}")


if __name__ == "__main__":
    main()
