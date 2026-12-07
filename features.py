"""PRD-aligned application-grain feature engineering; PII and post-decision fields excluded."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from data_load import load_csvs, validate_frames

PII = {'first_name','last_name','email','phone','occupation','date_of_birth','gender','city','state','kyc_status','credit_id'}
POST_DECISION = {'approval_status','approved_amount','decision_date','disbursed_flag'}

def build_features(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    validate_frames(frames)
    c = frames['customers'].copy(); h = frames['credit_history'].copy(); a = frames['loan_applications'].copy(); t = frames['transactions'].copy()
    c['customer_tenure_years'] = ((pd.Timestamp('today').normalize() - pd.to_datetime(c.customer_since, errors='coerce')).dt.days / 365.25).clip(lower=0)
    h['debt_to_limit_ratio'] = h.total_outstanding_debt.div(h.total_credit_limit.replace(0, np.nan))
    # Aggregate transactions once at customer grain; never join transaction-grain rows to applications.
    t['amount'] = pd.to_numeric(t.amount, errors='coerce').fillna(0)
    t['is_credit'] = t.transaction_type.astype(str).str.lower().eq('credit')
    t['is_emi'] = t.category.astype(str).str.lower().eq('emi') & ~t.is_credit
    t['inflow'] = np.where(t.is_credit, t.amount, 0.0)
    t['outflow'] = np.where(~t.is_credit, t.amount, 0.0)
    tx = t.groupby('customer_id').agg(txn_total_inflow=('inflow','sum'), txn_total_outflow=('outflow','sum'),
        txn_count=('transaction_id','count'), txn_average_balance=('balance_after','mean'),
        txn_emi_outflow=('amount', lambda s: float(s[t.loc[s.index, 'is_emi']].sum()))).reset_index()
    tx['txn_net_cash_flow'] = tx.txn_total_inflow - tx.txn_total_outflow
    tx['txn_inflow_outflow_ratio'] = tx.txn_total_inflow.div(tx.txn_total_outflow.replace(0, np.nan))
    out = a.merge(c, on='customer_id', how='left', validate='many_to_one', suffixes=('','_customer'))
    out = out.merge(h.drop(columns=['as_of_date'], errors='ignore'), on='customer_id', how='left', validate='many_to_one')
    out = out.merge(tx, on='customer_id', how='left', validate='many_to_one')
    out['loan_to_income'] = out.requested_amount.div(out.annual_income.replace(0, np.nan))
    out['application_month'] = pd.to_datetime(out.application_date, errors='coerce').dt.month
    out['application_year'] = pd.to_datetime(out.application_date, errors='coerce').dt.year
    out = out.replace([np.inf, -np.inf], np.nan)
    # Exclude PII, identifiers and all post-decision/target fields from predictors.
    drop = PII | POST_DECISION | {'transaction_id','as_of_date','customer_since','application_date','first_name_customer','last_name_customer'}
    out = out.drop(columns=[x for x in drop if x in out.columns])
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default='datasets'); p.add_argument('--output',default='outputs/feature_table_all_applications.csv'); p.add_argument('--modeling-output',default='outputs/modeling_dataset.csv'); args=p.parse_args()
    frames=load_csvs(args.data_dir); feat=build_features(frames); Path(args.output).parent.mkdir(parents=True,exist_ok=True); feat.to_csv(args.output,index=False)
    train=feat.loc[feat.loan_default.notna()].copy(); train.to_csv(args.modeling_output,index=False)
    print(f"Feature rows: {len(feat):,}; observed-target rows: {len(train):,}; features: {len(feat.columns)-2}")
if __name__=='__main__': main()
