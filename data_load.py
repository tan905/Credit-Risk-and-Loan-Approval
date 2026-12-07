"""Credora CSV ingestion and data-quality validation (Python 3.10+)."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text

FILES = {"customers": "customers.csv", "credit_history": "credit_history.csv",
         "loan_applications": "loan_applications.csv", "transactions": "transactions.csv"}
PK = {"customers": "customer_id", "credit_history": "credit_id",
      "loan_applications": "application_id", "transactions": "transaction_id"}
FK = {"credit_history": "customer_id", "loan_applications": "customer_id", "transactions": "customer_id"}

def load_csvs(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(data_dir)
    frames = {}
    for table, filename in FILES.items():
        path = root / filename
        if not path.exists() and table == "customers":
            alt = root / "customers (1).csv"
            if alt.exists(): path = alt
        if not path.exists(): raise FileNotFoundError(f"Required dataset not found: {path}")
        frames[table] = pd.read_csv(path, low_memory=False)
    return frames

def validate_frames(frames: dict[str, pd.DataFrame]) -> dict:
    required = set(FILES)
    missing = required - set(frames)
    if missing: raise ValueError(f"Missing tables: {sorted(missing)}")
    report = {}
    customer_ids = set(frames['customers']['customer_id'].dropna())
    for table, df in frames.items():
        key = PK[table]
        if key not in df: raise ValueError(f"{table}: missing primary key {key}")
        if df[key].isna().any(): raise ValueError(f"{table}: null primary keys")
        if df[key].duplicated().any(): raise ValueError(f"{table}: duplicate primary keys")
        orphan_count = 0
        if table in FK:
            if 'customer_id' not in df: raise ValueError(f"{table}: missing customer_id")
            orphan_count = int((~df.customer_id.isin(customer_ids)).sum())
            if orphan_count: raise ValueError(f"{table}: {orphan_count} orphan customer_id values")
        report[table] = {"rows": len(df), "columns": len(df.columns), "duplicate_pk": 0, "orphan_fk": orphan_count}
    if frames['credit_history']['customer_id'].duplicated().any():
        raise ValueError("credit_history must contain one bureau snapshot per customer")
    apps = frames['loan_applications']
    invalid_target = apps.loc[apps.loan_default.notna() & ~apps.loan_default.isin([0, 1])]
    if len(invalid_target): raise ValueError("loan_default must be 0, 1 or NULL")
    if not apps.loc[apps.disbursed_flag.eq(1), 'loan_default'].notna().all():
        raise ValueError("Disbursed applications must have an observed loan_default target")
    return report

def load_to_database(frames: dict[str, pd.DataFrame], database_url: str) -> None:
    """Load validated frames. Use a PostgreSQL URL for the PRD database target."""
    engine = create_engine(database_url)
    # Parent first. Database-level constraints should be created from sql/credit_risk_platform.sql.
    with engine.begin() as conn:
        for table in FILES:
            frames[table].to_sql(table, conn, if_exists="replace", index=False, chunksize=1000, method="multi")
    engine.dispose()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='datasets')
    p.add_argument('--database-url', default=None, help='Optional SQLAlchemy URL, e.g. postgresql+psycopg2://...')
    p.add_argument('--report', default='outputs/data_quality_report.csv')
    args = p.parse_args()
    frames = load_csvs(args.data_dir); report = validate_frames(frames)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).T.to_csv(args.report, index=True)
    if args.database_url: load_to_database(frames, args.database_url)
    print(pd.DataFrame(report).T.to_string())
if __name__ == '__main__': main()
