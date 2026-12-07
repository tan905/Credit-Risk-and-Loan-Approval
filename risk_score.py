"""Apply the saved champion model and publish the PRD scored_customers output."""
from __future__ import annotations
import argparse, os
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sqlalchemy import create_engine
from features import build_features
from data_load import load_csvs

OUTPUT_COLUMNS=['customer_id','default_probability','risk_score','risk_category']

def assign_risk(probability):
    score=np.rint(np.asarray(probability,dtype=float)*100).astype(int).clip(0,100)
    category=np.select([score<=33,score<=66],['Low Risk','Medium Risk'],'High Risk')
    return score,category

def score_customers(frames, bundle):
    all_features=build_features(frames)
    ids=all_features[['customer_id','application_id']].copy()
    X=all_features.drop(columns=['customer_id','application_id','loan_default'],errors='ignore')
    X=X.reindex(columns=bundle['feature_columns'])
    probabilities=bundle['pipeline'].predict_proba(X)[:,1]
    scores,categories=assign_risk(probabilities)
    app=ids.copy(); app['default_probability']=probabilities; app['risk_score']=scores; app['risk_category']=categories
    # Latest application represents each customer; ties resolved deterministically by application_id.
    app_dates=frames['loan_applications'][['application_id','application_date']]
    app=app.merge(app_dates,on='application_id',how='left')
    app['application_date']=pd.to_datetime(app.application_date,errors='coerce')
    customers=(app.sort_values(['application_date','application_id']).drop_duplicates('customer_id',keep='last')
               [OUTPUT_COLUMNS].sort_values('customer_id').reset_index(drop=True))
    if customers.customer_id.isna().any() or customers.customer_id.duplicated().any(): raise ValueError('Customer output must have one non-null row per customer')
    if not customers.default_probability.between(0,1).all(): raise ValueError('Probability outside [0,1]')
    if not customers.risk_score.between(0,100).all(): raise ValueError('Risk score outside [0,100]')
    return app,customers

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default='datasets'); p.add_argument('--model',default='models/default_model.pkl'); p.add_argument('--output-dir',default='outputs'); p.add_argument('--database-url',default=os.getenv('CREDORA_DATABASE_URL'),help='Optional SQLAlchemy URL; defaults to local SQLite'); args=p.parse_args()
    frames=load_csvs(args.data_dir); bundle=joblib.load(args.model); app,customers=score_customers(frames,bundle)
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    app.to_csv(out/'scored_applications.csv',index=False); customers.to_csv(out/'scored_customers.csv',index=False)
    customers.groupby('risk_category').size().rename('customer_count').to_csv(out/'risk_distribution.csv')
    customers.query("risk_category == 'High Risk'").sort_values('default_probability',ascending=False).to_csv(out/'high_risk_watchlist.csv',index=False)
    db=args.database_url or f"sqlite:///{(out/'credora_risk_scores.db').resolve().as_posix()}"
    engine=create_engine(db)
    with engine.begin() as conn: customers.to_sql('scored_customers',conn,if_exists='replace',index=False)
    engine.dispose()
    print(f"Scored {len(app):,} applications and {len(customers):,} customers. Wrote scored_customers to {db}")
if __name__=='__main__': main()
