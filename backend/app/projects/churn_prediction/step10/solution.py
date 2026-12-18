import csv
from pathlib import Path
from typing import Any
import numpy as np
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def resolve_data_dir() -> Path:
    candidates = [
        Path("app/project_data/churn_prediction"),
        Path("tutorials/churn_prediction/data"),
        Path("data"),
    ]
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent.parent / "data")
    candidates.append(Path("/app/app/project_data/churn_prediction"))
    for candidate in candidates:
        if (candidate / "churn_snapshots.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate churn_prediction data directory.")


DATA_DIR = resolve_data_dir()
DRIFT_FEATURES = [
    "tenure_months",
    "days_since_last_login",
    "spend_30d",
    "spend_prev_30d",
    "support_tickets_30d",
    "support_tickets_90d",
]


def load_snapshots(filename: str = "churn_snapshots.csv") -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with (DATA_DIR / filename).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, Any] = {
                "customer_id": row["customer_id"],
                "snapshot_month": row["snapshot_month"],
                "plan_tier": row["plan_tier"],
                "tenure_months": int(row["tenure_months"]),
                "days_since_last_login": int(row["days_since_last_login"]),
                "spend_30d": float(row["spend_30d"]),
                "spend_prev_30d": float(row["spend_prev_30d"]),
                "support_tickets_30d": int(row["support_tickets_30d"]),
                "support_tickets_90d": int(row["support_tickets_90d"]),
            }
            if "churned" in row and row["churned"] != "":
                parsed["churned"] = int(row["churned"])
            records.append(parsed)
    return records


def _engineer_rfm(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in records:
        out = dict(row)
        s30 = float(row["spend_30d"])
        s_prev = float(row["spend_prev_30d"])
        t30 = float(row["support_tickets_30d"])
        t90 = float(row["support_tickets_90d"])
        days = float(row["days_since_last_login"])
        tenure = float(row["tenure_months"])
        out["spend_delta_ratio"] = (s30 - s_prev) / max(s_prev, 1.0)
        out["ticket_velocity"] = (t30 + 1.0) / ((t90 / 3.0) + 1.0)
        out["recency_risk"] = days / (tenure + 1.0)
        enriched.append(out)
    return enriched


def _compute_psi(ref_vals: np.ndarray, prod_vals: np.ndarray, n_bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref_vals, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    prod_counts, _ = np.histogram(prod_vals, bins=edges)
    ref_pct = np.clip(ref_counts / len(ref_vals), 1e-6, None)
    prod_pct = np.clip(prod_counts / len(prod_vals), 1e-6, None)
    ref_pct = ref_pct / ref_pct.sum()
    prod_pct = prod_pct / prod_pct.sum()
    return float(np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct)))


def _detect_drift(
    reference_records: list[dict[str, Any]],
    prod_records: list[dict[str, Any]],
) -> dict[str, Any]:
    features: dict[str, dict[str, Any]] = {}
    drifted: list[str] = []
    has_moderate = False
    for feat in DRIFT_FEATURES:
        ref_vals = np.asarray([float(r[feat]) for r in reference_records], dtype=float)
        prod_vals = np.asarray([float(r[feat]) for r in prod_records], dtype=float)
        psi = _compute_psi(ref_vals, prod_vals)
        ks_res = ks_2samp(ref_vals, prod_vals)
        ks_stat = float(ks_res.statistic)
        if psi >= 0.25 or ks_stat >= 0.25:
            status = "significant_drift"
            drifted.append(feat)
        elif psi >= 0.10 or ks_stat >= 0.15:
            status = "moderate_drift"
            has_moderate = True
        else:
            status = "stable"
        features[feat] = {
            "psi": round(psi, 6),
            "ks_stat": round(ks_stat, 6),
            "ks_pvalue": round(float(ks_res.pvalue), 6),
            "status": status,
        }
    overall = "drift_detected" if drifted else ("warning" if has_moderate else "stable")
    return {"features": features, "drifted_features": drifted, "overall_status": overall}


def _allocate_offers(
    customers: list[dict[str, Any]],
    budget: float,
    save_rate: float,
    offer_cost: float,
    ltv_months: float = 6.0,
) -> dict[str, Any]:
    candidates = []
    for cust in customers:
        p_churn = float(cust["p_churn"])
        ltv = float(cust["spend_30d"]) * ltv_months
        ev = p_churn * save_rate * ltv - offer_cost
        if ev > 0.0 and offer_cost > 0.0:
            candidates.append(
                {
                    "customer_id": cust["customer_id"],
                    "p_churn": round(p_churn, 6),
                    "ltv": round(ltv, 2),
                    "offer_cost": round(offer_cost, 2),
                    "expected_net_value": round(ev, 4),
                    "_roi": ev / offer_cost,
                }
            )
    candidates.sort(
        key=lambda item: (item["_roi"], item["expected_net_value"], item["customer_id"]),
        reverse=True,
    )
    selected, spent, total_ev = [], 0.0, 0.0
    for item in candidates:
        if spent + item["offer_cost"] <= budget + 1e-9:
            spent += item["offer_cost"]
            total_ev += item["expected_net_value"]
            selected.append({k: v for k, v in item.items() if k != "_roi"})
    return {
        "selected_customer_ids": [c["customer_id"] for c in selected],
        "selected_customers": selected,
        "targeted_count": len(selected),
        "total_cost": round(spent, 2),
        "total_expected_net_value": round(total_ev, 2),
        "roi": round(total_ev / spent, 4) if spent > 0.0 else 0.0,
    }


def _audit_tiers(
    records: list[dict[str, Any]],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.35,
) -> dict[str, Any]:
    grouped: dict[str, list[int]] = {}
    for idx, row in enumerate(records):
        grouped.setdefault(str(row["plan_tier"]), []).append(idx)
    segments: dict[str, dict[str, Any]] = {}
    for tier in [t for t in ("starter", "pro", "enterprise") if t in grouped]:
        idx = grouped[tier]
        sy, sp = y_true[idx], y_prob[idx]
        pred = (sp >= threshold).astype(int)
        segments[tier] = {
            "count": len(idx),
            "actual_churn_rate": round(float(np.mean(sy)), 6),
            "mean_predicted_prob": round(float(np.mean(sp)), 6),
            "calibration_gap": round(abs(float(np.mean(sp)) - float(np.mean(sy))), 6),
            "recall": round(float(recall_score(sy, pred, zero_division=0.0)), 6),
            "precision": round(float(precision_score(sy, pred, zero_division=0.0)), 6),
            "brier_score": round(float(brier_score_loss(sy, sp)), 6),
        }
    return segments


class ChurnMonitorPipeline:
    """End-to-end churn prediction, probability calibration, offer ROI, and drift pipeline."""

    def __init__(
        self,
        cutoff_month: str = "2026-08",
        calibration_method: str = "isotonic",
        smoothing: float = 10.0,
        random_state: int = 42,
    ) -> None:
        self.cutoff_month = cutoff_month
        self.calibration_method = calibration_method
        self.smoothing = smoothing
        self.random_state = random_state
        self.model: Any = None
        self.tier_encoding_map: dict[str, float] = {}
        self.tier_global_mean: float = 0.0
        self.reference_records: list[dict[str, Any]] = []

    def _fit_tier_encoding(self, train_rows: list[dict[str, Any]]) -> list[float]:
        y = [int(r["churned"]) for r in train_rows]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        oof_vals = [0.0] * len(train_rows)

        for fit_idx, val_idx in skf.split(train_rows, y):
            g_mean = sum(y[i] for i in fit_idx) / len(fit_idx)
            sums: dict[str, float] = {}
            counts: dict[str, int] = {}
            for i in fit_idx:
                t = train_rows[i]["plan_tier"]
                sums[t] = sums.get(t, 0.0) + y[i]
                counts[t] = counts.get(t, 0) + 1
            mapping = {
                t: (sums[t] + self.smoothing * g_mean) / (counts[t] + self.smoothing)
                for t in counts
            }
            for i in val_idx:
                oof_vals[i] = mapping.get(train_rows[i]["plan_tier"], g_mean)

        full_mean = sum(y) / len(y)
        full_sums: dict[str, float] = {}
        full_counts: dict[str, int] = {}
        for r in train_rows:
            t = r["plan_tier"]
            full_sums[t] = full_sums.get(t, 0.0) + int(r["churned"])
            full_counts[t] = full_counts.get(t, 0) + 1
        self.tier_global_mean = full_mean
        self.tier_encoding_map = {
            t: (full_sums[t] + self.smoothing * full_mean) / (full_counts[t] + self.smoothing)
            for t in full_counts
        }
        return oof_vals

    def _to_matrix(
        self,
        records: list[dict[str, Any]],
        tier_encoded: list[float] | None = None,
    ) -> np.ndarray:
        rows = []
        for idx, r in enumerate(records):
            t_enc = (
                tier_encoded[idx]
                if tier_encoded is not None
                else self.tier_encoding_map.get(r["plan_tier"], self.tier_global_mean)
            )
            rows.append(
                [
                    t_enc,
                    float(r["tenure_months"]),
                    float(r["days_since_last_login"]),
                    float(r["spend_30d"]),
                    float(r["spend_prev_30d"]),
                    float(r["support_tickets_30d"]),
                    float(r["support_tickets_90d"]),
                    float(r["spend_delta_ratio"]),
                    float(r["ticket_velocity"]),
                    float(r["recency_risk"]),
                ]
            )
        return np.asarray(rows, dtype=float)

    def fit(self, snapshots: list[dict[str, Any]]) -> dict[str, Any]:
        """Temporally split snapshots, engineer features, calibrate model, and audit holdout."""
        train_raw = sorted(
            [dict(r) for r in snapshots if r["snapshot_month"] < self.cutoff_month],
            key=lambda r: (r["snapshot_month"], r["customer_id"]),
        )
        val_raw = sorted(
            [dict(r) for r in snapshots if r["snapshot_month"] >= self.cutoff_month],
            key=lambda r: (r["snapshot_month"], r["customer_id"]),
        )
        if not train_raw or not val_raw:
            raise ValueError("Temporal split produced an empty train or validation cohort.")

        train_feat = _engineer_rfm(train_raw)
        val_feat = _engineer_rfm(val_raw)
        train_tier_oof = self._fit_tier_encoding(train_feat)

        X_tr = self._to_matrix(train_feat, tier_encoded=train_tier_oof)
        y_tr = np.asarray([int(r["churned"]) for r in train_feat], dtype=int)
        X_va = self._to_matrix(val_feat)
        y_va = np.asarray([int(r["churned"]) for r in val_feat], dtype=int)

        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        cv_split = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)
        self.model = CalibratedClassifierCV(
            estimator=base,
            method=self.calibration_method,
            cv=cv_split,
        )
        self.model.fit(X_tr, y_tr)
        self.reference_records = train_raw

        val_probs = self.model.predict_proba(X_va)[:, 1]
        val_auc = float(roc_auc_score(y_va, val_probs))
        val_brier = float(brier_score_loss(y_va, val_probs))
        tier_audit = _audit_tiers(val_feat, y_va, val_probs)

        return {
            "train_size": len(train_feat),
            "val_size": len(val_feat),
            "val_roc_auc": round(val_auc, 6),
            "val_brier_score": round(val_brier, 6),
            "tier_audit": tier_audit,
        }

    def score_and_monitor(
        self,
        prod_records: list[dict[str, Any]],
        offer_budget: float = 1500.0,
        save_rate: float = 0.35,
        offer_cost: float = 25.0,
    ) -> dict[str, Any]:
        """Score prod_records with calibrated churn probabilities, allocate offers, and detect drift."""
        if self.model is None:
            raise RuntimeError("ChurnMonitorPipeline must be fitted before calling score_and_monitor().")

        prod_feat = _engineer_rfm(prod_records)
        X_prod = self._to_matrix(prod_feat)
        probs = self.model.predict_proba(X_prod)[:, 1]

        scored_customers = [
            {
                "customer_id": row["customer_id"],
                "spend_30d": row["spend_30d"],
                "p_churn": float(prob),
            }
            for row, prob in zip(prod_feat, probs)
        ]
        offer_plan = _allocate_offers(
            scored_customers,
            budget=offer_budget,
            save_rate=save_rate,
            offer_cost=offer_cost,
        )
        drift_report = _detect_drift(self.reference_records, prod_records)
        drift_status = drift_report["overall_status"]

        return {
            "scored_count": len(prod_records),
            "mean_predicted_churn": round(float(np.mean(probs)), 6),
            "offer_plan": offer_plan,
            "drift_report": drift_report,
            "drift_status": drift_status,
            "retrain_recommended": drift_status == "drift_detected",
        }


if __name__ == "__main__":
    snapshots = load_snapshots("churn_snapshots.csv")
    prod_batch = load_snapshots("prod_batch.csv")
    pipeline = ChurnMonitorPipeline()
    fit_summary = pipeline.fit(snapshots)
    prod_summary = pipeline.score_and_monitor(prod_batch, offer_budget=1500.0)
    assert fit_summary["val_roc_auc"] > 0.72
    assert prod_summary["drift_status"] == "drift_detected"
    assert prod_summary["retrain_recommended"] is True
    print("Fit Summary:", {k: v for k, v in fit_summary.items() if k != "tier_audit"})
    print("Prod Drift Status:", prod_summary["drift_status"], "Targeted:", prod_summary["offer_plan"]["targeted_count"])
