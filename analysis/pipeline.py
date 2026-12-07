import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go


class ToolWearPipeline:
    """
    AIM-01: Tool Wear Degradation Data Pipeline
    Student: Zhyruz Ydlazir D. Acosta (TUPM-26-1826)
    Dataset: AI4I 2020 Predictive Maintenance Dataset (Synthetic Benchmark)
    Unique Filter: Product Quality Variant Type == 'M' (Medium)
    """

    REQUIRED_COLUMNS = [
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
        "TWF",
    ]

    def __init__(self, base_dir="."):
        self.base_dir = base_dir
        self.raw_path = os.path.join(base_dir, "data", "ai4i2020.csv")
        self.cleaned_path = os.path.join(base_dir, "data", "cleaned_aim01_type_m.csv")
        self.static_dir = os.path.join(base_dir, "outputs", "static")
        self.anim_dir = os.path.join(base_dir, "outputs", "animations")
        self.tables_dir = os.path.join(base_dir, "outputs", "tables")

        for folder in [self.static_dir, self.anim_dir, self.tables_dir]:
            os.makedirs(folder, exist_ok=True)

    def load_data(self):
        if not os.path.exists(self.raw_path):
            raise FileNotFoundError(
                f"Dataset not found at {self.raw_path}. Download ai4i2020.csv into data/."
            )
        df = pd.read_csv(self.raw_path)
        missing_cols = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        return df

    def standardize_and_filter(self, df):
        raw_count = int(len(df))
        numeric_cols = [
            "UDI",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Machine failure",
            "TWF",
        ]
        conversion_failures = 0
        for col in numeric_cols:
            before_na = df[col].isna().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce")
            after_na = df[col].isna().sum()
            conversion_failures += int(after_na - before_na)

        df["Type"] = df["Type"].astype(str).str.strip().str.upper()

        # Unique Filter: Medium-quality product variant (Type == 'M')
        filtered_df = df[df["Type"] == "M"].copy()
        if filtered_df.empty:
            raise ValueError("Unique filter (Type == 'M') returned an empty subset.")

        return filtered_df, {
            "raw_rows": raw_count,
            "conversion_failures": conversion_failures,
            "filtered_rows_type_m": int(len(filtered_df)),
        }

    def clean_data(self, df, stage_counts):
        before_dups = len(df)
        df = df.drop_duplicates(subset=["UDI"]).copy()
        duplicates_removed = int(before_dups - len(df))

        before_na = len(df)
        df = df.dropna(
            subset=["Tool wear [min]", "Torque [Nm]", "Rotational speed [rpm]", "Machine failure"]
        ).copy()
        missing_removed = int(before_na - len(df))

        # Physical validity check: negative wear, negative speed, or non-positive torque
        invalid_mask = (
            (df["Tool wear [min]"] < 0)
            | (df["Rotational speed [rpm]"] <= 0)
            | (df["Torque [Nm]"] <= 0)
        )
        invalid_removed = int(invalid_mask.sum())
        df = df[~invalid_mask].copy()

        if len(df) < 10:
            raise ValueError("Insufficient valid rows remaining after cleaning.")

        # Flag IQR outliers on Tool wear and Torque (retained for engineering analysis)
        for col, flag_col in [("Tool wear [min]", "wear_outlier"), ("Torque [Nm]", "torque_outlier")]:
            arr = df[col].to_numpy(dtype=float)
            q1, q3 = np.percentile(arr, [25, 75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            df[flag_col] = (arr < lower) | (arr > upper)

        # Create wear regimes for animation & subgroup context
        df["Wear_Regime"] = pd.cut(
            df["Tool wear [min]"],
            bins=[-1, 80, 160, 300],
            labels=["Low Wear (0-80 min)", "Moderate Wear (81-160 min)", "High Wear (>160 min)"],
        ).astype(str)

        df["Status_Label"] = np.where(df["Machine failure"] == 1, "Failure (1)", "Nominal (0)")

        cleaning_summary = {
            **stage_counts,
            "duplicates_removed": duplicates_removed,
            "missing_removed": missing_removed,
            "invalid_removed": invalid_removed,
            "final_clean_rows": int(len(df)),
            "wear_iqr_outliers_flagged": int(df["wear_outlier"].sum()),
            "torque_iqr_outliers_flagged": int(df["torque_outlier"].sum()),
        }
        return df, cleaning_summary

    @staticmethod
    def _compute_var_stats(series):
        arr = series.to_numpy(dtype=float)
        n = int(arr.size)
        mean = float(np.mean(arr))
        median = float(np.median(arr))
        std = float(np.std(arr, ddof=1))
        var = float(np.var(arr, ddof=1))
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = float(q3 - q1)
        data_range = float(np.max(arr) - np.min(arr))
        # Adjusted Fisher-Pearson sample skewness
        m3 = float(np.mean((arr - mean) ** 3))
        s3 = float(np.std(arr, ddof=0) ** 3)
        skew = float((np.sqrt(n * (n - 1)) / (n - 2)) * (m3 / s3)) if n > 2 and s3 > 0 else 0.0
        return {
            "count": n,
            "mean": round(mean, 4),
            "median": round(median, 4),
            "std_sample": round(std, 4),
            "var_sample": round(var, 4),
            "q1": round(float(q1), 4),
            "q3": round(float(q3), 4),
            "iqr": round(iqr, 4),
            "range": round(data_range, 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
            "skewness": round(skew, 4),
        }

    def compute_statistics(self, df):
        variables = {
            "tool_wear_min": "Tool wear [min]",
            "torque_nm": "Torque [Nm]",
            "rotational_speed_rpm": "Rotational speed [rpm]",
        }
        descriptive = {key: self._compute_var_stats(df[col]) for key, col in variables.items()}

        # Pearson correlation matrix via NumPy
        wear_arr = df["Tool wear [min]"].to_numpy(dtype=float)
        torque_arr = df["Torque [Nm]"].to_numpy(dtype=float)
        rpm_arr = df["Rotational speed [rpm]"].to_numpy(dtype=float)

        r_wear_torque = float(np.corrcoef(wear_arr, torque_arr)[0, 1])
        r_wear_rpm = float(np.corrcoef(wear_arr, rpm_arr)[0, 1])
        r_torque_rpm = float(np.corrcoef(torque_arr, rpm_arr)[0, 1])

        # Group comparison: Nominal (0) vs Failure (1)
        nominal_df = df[df["Machine failure"] == 0]
        failure_df = df[df["Machine failure"] == 1]

        groups = {
            "Nominal (Machine failure = 0)": {
                "size": int(len(nominal_df)),
                "tool_wear_min": self._compute_var_stats(nominal_df["Tool wear [min]"]),
                "torque_nm": self._compute_var_stats(nominal_df["Torque [Nm]"]),
                "rotational_speed_rpm": self._compute_var_stats(nominal_df["Rotational speed [rpm]"]),
            },
            "Failure (Machine failure = 1)": {
                "size": int(len(failure_df)),
                "tool_wear_min": self._compute_var_stats(failure_df["Tool wear [min]"]),
                "torque_nm": self._compute_var_stats(failure_df["Torque [Nm]"]),
                "rotational_speed_rpm": self._compute_var_stats(failure_df["Rotational speed [rpm]"]),
            },
        }

        return {
            "descriptive": descriptive,
            "correlations": {
                "wear_vs_torque_r": round(r_wear_torque, 4),
                "wear_vs_rpm_r": round(r_wear_rpm, 4),
                "torque_vs_rpm_r": round(r_torque_rpm, 4),
            },
            "group_comparison": groups,
        }

    def generate_visualizations(self, df, stats):
        from matplotlib.colors import LinearSegmentedColormap

        gold_cmap = LinearSegmentedColormap.from_list(
            "aim01_gold", ["#98662e", "#b98d4e", "#e1b002", "#ffe501"]
        )

        # 1. Static Graph 1: Histogram of Tool Wear [min]
        fig1, ax1 = plt.subplots(figsize=(8, 4.8), dpi=150)
        wear_vals = df["Tool wear [min]"].to_numpy()
        ax1.hist(wear_vals, bins=25, color="#e1b002", edgecolor="#98662e", alpha=0.92)
        ax1.axvline(
            stats["descriptive"]["tool_wear_min"]["mean"],
            color="#98662e",
            linestyle="--",
            linewidth=2.2,
            label=f"Mean = {stats['descriptive']['tool_wear_min']['mean']:.2f} min",
        )
        ax1.axvline(
            stats["descriptive"]["tool_wear_min"]["median"],
            color="#b98d4e",
            linestyle="-.",
            linewidth=2.2,
            label=f"Median = {stats['descriptive']['tool_wear_min']['median']:.2f} min",
        )
        ax1.set_title("Distribution of Tool Wear in Type M Milling Runs (n = 2,997)", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Tool Wear [min]")
        ax1.set_ylabel("Observation Count")
        ax1.legend(frameon=True, facecolor="white", edgecolor="#98662e")
        ax1.grid(axis="y", linestyle=":", color="#b98d4e", alpha=0.5)
        plt.tight_layout()
        fig1.savefig(os.path.join(self.static_dir, "static_1_wear_histogram.png"))
        plt.close(fig1)

        # 2. Static Graph 2: Scatter Plot (Rotational Speed vs Torque colored by Tool Wear)
        fig2, ax2 = plt.subplots(figsize=(8, 4.8), dpi=150)
        nom = df[df["Machine failure"] == 0]
        fail = df[df["Machine failure"] == 1]
        sc = ax2.scatter(
            nom["Rotational speed [rpm]"],
            nom["Torque [Nm]"],
            c=nom["Tool wear [min]"],
            cmap=gold_cmap,
            alpha=0.8,
            s=24,
            edgecolor="#98662e",
            linewidth=0.25,
            label="Nominal (0)",
        )
        ax2.scatter(
            fail["Rotational speed [rpm]"],
            fail["Torque [Nm]"],
            color="#98662e",
            marker="X",
            s=70,
            edgecolor="#ffe501",
            linewidth=0.9,
            label="Failure Event (1)",
        )
        cbar = plt.colorbar(sc, ax=ax2)
        cbar.set_label("Tool Wear [min]")
        ax2.set_title("Spindle Torque vs. Rotational Speed by Tool Wear & Failure Status", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Rotational Speed [rpm]")
        ax2.set_ylabel("Torque [Nm]")
        ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#98662e")
        ax2.grid(True, linestyle=":", color="#b98d4e", alpha=0.5)
        plt.tight_layout()
        fig2.savefig(os.path.join(self.static_dir, "static_2_speed_torque_scatter.png"))
        plt.close(fig2)

        # 3. Static Graph 3: Grouped Boxplot (Tool Wear & Torque across Nominal vs Failure)
        fig3, axes = plt.subplots(1, 2, figsize=(9, 4.6), dpi=150)
        groups_wear = [nom["Tool wear [min]"].to_numpy(), fail["Tool wear [min]"].to_numpy()]
        bp1 = axes[0].boxplot(
            groups_wear,
            tick_labels=["Nominal (0)", "Failure (1)"],
            patch_artist=True,
            widths=0.45,
            medianprops=dict(color="#111111", linewidth=2),
        )
        for patch, color, hatch in zip(bp1["boxes"], ["#ebd34e", "#b98d4e"], ["", "//"]):
            patch.set_facecolor(color)
            patch.set_edgecolor("#98662e")
            patch.set_hatch(hatch)
        axes[0].set_title("Tool Wear by Operating Status", fontsize=10.5, fontweight="bold")
        axes[0].set_ylabel("Tool Wear [min]")
        axes[0].grid(axis="y", linestyle=":", color="#b98d4e", alpha=0.5)

        groups_torque = [nom["Torque [Nm]"].to_numpy(), fail["Torque [Nm]"].to_numpy()]
        bp2 = axes[1].boxplot(
            groups_torque,
            tick_labels=["Nominal (0)", "Failure (1)"],
            patch_artist=True,
            widths=0.45,
            medianprops=dict(color="#111111", linewidth=2),
        )
        for patch, color, hatch in zip(bp2["boxes"], ["#ffe501", "#cc9a00"], ["", "//"]):
            patch.set_facecolor(color)
            patch.set_edgecolor("#98662e")
            patch.set_hatch(hatch)
        axes[1].set_title("Spindle Torque by Operating Status", fontsize=10.5, fontweight="bold")
        axes[1].set_ylabel("Torque [Nm]")
        axes[1].grid(axis="y", linestyle=":", color="#b98d4e", alpha=0.5)

        plt.tight_layout()
        fig3.savefig(os.path.join(self.static_dir, "static_3_status_boxplots.png"))
        plt.close(fig3)

        # 4. Playable Animation 1: Sequential UDI Batch Progression
        df_anim = df.sort_values("UDI").reset_index(drop=True)
        df_anim["Sequence_Batch"] = (df_anim.index // 300) + 1
        df_anim["Batch_Label"] = df_anim["Sequence_Batch"].apply(
            lambda b: f"Batch {b:02d} (Runs {(b-1)*300+1}-{b*300})"
        )

        anim1 = px.scatter(
            df_anim,
            x="Tool wear [min]",
            y="Torque [Nm]",
            animation_frame="Batch_Label",
            color="Status_Label",
            symbol="Status_Label",
            color_discrete_map={"Nominal (0)": "#e1b002", "Failure (1)": "#98662e"},
            symbol_map={"Nominal (0)": "circle", "Failure (1)": "x"},
            range_x=[-5, 260],
            range_y=[0, 80],
            title="Animation 1: Tool Wear vs. Spindle Torque Across Sequential Run Batches (Type M)",
            labels={"Tool wear [min]": "Tool Wear [min]", "Torque [Nm]": "Torque [Nm]", "Status_Label": "Condition"},
            template="simple_white",
        )
        anim1.update_traces(marker=dict(size=7.5, line=dict(width=0.7, color="#111111")))
        anim1.update_layout(height=480, margin=dict(l=40, r=20, t=55, b=40))
        anim1.write_html(
            os.path.join(self.anim_dir, "anim_1_batch_progression.html"),
            include_plotlyjs="cdn",
            full_html=True,
        )

        # 5. Playable Animation 2: Torque vs. Rotational Speed Across Regimes
        regime_order = ["Low Wear (0-80 min)", "Moderate Wear (81-160 min)", "High Wear (>160 min)"]
        df_reg = df.copy()
        df_reg["Wear_Regime"] = pd.Categorical(df_reg["Wear_Regime"], categories=regime_order, ordered=True)
        df_reg = df_reg.sort_values("Wear_Regime")

        anim2 = px.scatter(
            df_reg,
            x="Rotational speed [rpm]",
            y="Torque [Nm]",
            animation_frame="Wear_Regime",
            color="Status_Label",
            symbol="Status_Label",
            color_discrete_map={"Nominal (0)": "#ffe501", "Failure (1)": "#98662e"},
            symbol_map={"Nominal (0)": "circle", "Failure (1)": "x"},
            range_x=[1100, 2950],
            range_y=[0, 80],
            title="Animation 2: Operating Envelope Shift Across Tool Wear Regimes (Low -> Moderate -> High)",
            labels={
                "Rotational speed [rpm]": "Rotational Speed [rpm]",
                "Torque [Nm]": "Torque [Nm]",
                "Status_Label": "Condition",
            },
            template="simple_white",
        )
        anim2.update_traces(marker=dict(size=7.5, line=dict(width=0.7, color="#111111")))
        anim2.update_layout(height=480, margin=dict(l=40, r=20, t=55, b=40))
        anim2.write_html(
            os.path.join(self.anim_dir, "anim_2_wear_regimes.html"),
            include_plotlyjs="cdn",
            full_html=True,
        )

    def run(self):
        t0 = time.perf_counter()
        raw_df = self.load_data()
        filtered_df, stage_counts = self.standardize_and_filter(raw_df)
        clean_df, cleaning_summary = self.clean_data(filtered_df, stage_counts)
        stats = self.compute_statistics(clean_df)
        self.generate_visualizations(clean_df, stats)

        clean_df.to_csv(self.cleaned_path, index=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        payload = {
            "topic_id": "AIM-01",
            "topic_title": "Tool Wear Degradation",
            "student": "Zhyruz Ydlazir D. Acosta",
            "student_number": "TUPM-26-1826",
            "dataset_name": "AI4I 2020 Predictive Maintenance Dataset (Synthetic Benchmark)",
            "unique_filter": "Product Quality Variant Type == 'M'",
            "processing_time_ms": elapsed_ms,
            "cleaning_summary": cleaning_summary,
            "statistics": stats,
            "preview_rows": clean_df.head(10).to_dict(orient="records"),
        }

        summary_json_path = os.path.join(self.tables_dir, "summary_stats.json")
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return payload

if __name__ == "__main__":
    pipeline = ToolWearPipeline(base_dir=".")
    result = pipeline.run()
    print(f"AIM-01 pipeline completed in {result['processing_time_ms']} ms.")
    print(json.dumps(result["cleaning_summary"], indent=2))
