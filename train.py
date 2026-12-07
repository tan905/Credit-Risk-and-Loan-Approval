"""Train/evaluate Credora default models and persist the champion pipeline."""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from features import build_features
from data_load import load_csvs

SEED=42
ID_COLS={'customer_id','application_id'}
TARGET='loan_default'

def make_pipeline(model, numeric, categorical, scale_numeric=False):
    num_steps=[('imputer',SimpleImputer(strategy='median', add_indicator=True))]
    if scale_numeric: num_steps.append(('scaler',StandardScaler()))
    cat=Pipeline([('imputer',SimpleImputer(strategy='constant',fill_value='Unknown')),('onehot',OneHotEncoder(handle_unknown='ignore'))])
    prep=ColumnTransformer([('num',Pipeline(num_steps),numeric),('cat',cat,categorical)],remainder='drop')
    return Pipeline([('preprocess',prep),('model',model)])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default='datasets'); p.add_argument('--features',default=None); p.add_argument('--model-dir',default='models'); p.add_argument('--output-dir',default='outputs'); p.add_argument('--quick',action='store_true',help='Skip randomized hyperparameter search'); args=p.parse_args()
    if args.features and Path(args.features).exists(): data=pd.read_csv(args.features)
    else: data=build_features(load_csvs(args.data_dir))
    data=data.loc[data[TARGET].notna()].copy(); y=data[TARGET].astype(int)
    if set(y.unique())!={0,1}: raise ValueError('Training target must contain both classes 0 and 1')
    X=data.drop(columns=[TARGET,*[c for c in ID_COLS if c in data.columns]],errors='ignore')
    numeric=X.select_dtypes(include=np.number).columns.tolist(); categorical=X.select_dtypes(exclude=np.number).columns.tolist()
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,stratify=y,random_state=SEED)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    models={
      'Logistic Regression':make_pipeline(LogisticRegression(max_iter=2000,class_weight='balanced',random_state=SEED),numeric,categorical,True),
      'Decision Tree':make_pipeline(DecisionTreeClassifier(class_weight='balanced',random_state=SEED,min_samples_leaf=10),numeric,categorical),
      'Random Forest':make_pipeline(RandomForestClassifier(n_estimators=120,class_weight='balanced_subsample',n_jobs=-1,random_state=SEED,min_samples_leaf=3),numeric,categorical),
    }
    try:
      from xgboost import XGBClassifier
      neg=int((ytr==0).sum()); pos=int((ytr==1).sum())
      models['XGBoost']=make_pipeline(XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.85,reg_lambda=2,scale_pos_weight=neg/max(pos,1),eval_metric='logloss',n_jobs=-1,random_state=SEED),numeric,categorical)
    except Exception as e: warnings.warn(f'XGBoost unavailable; skipped: {e}')
    scoring={'roc_auc':'roc_auc','recall':'recall','precision':'precision','f1':'f1','accuracy':'accuracy'}
    rows=[]; fitted={}
    for name,pipe in models.items():
      cvres=cross_validate(pipe,Xtr,ytr,cv=cv,scoring=scoring,n_jobs=1,error_score='raise')
      pipe.fit(Xtr,ytr); fitted[name]=pipe
      rows.append({'model':name,**{f'cv_{m}':float(np.mean(cvres['test_'+m])) for m in scoring}})
    # Optional RF/XGB tuning on training folds only.
    if not args.quick:
      if 'Random Forest' in fitted:
        search=RandomizedSearchCV(models['Random Forest'],{'model__max_depth':[None,8,12,18],'model__min_samples_leaf':[2,3,5,10],'model__max_features':['sqrt',.7]},n_iter=3,scoring='roc_auc',cv=cv,random_state=SEED,n_jobs=1)
        search.fit(Xtr,ytr); fitted['Random Forest']=search.best_estimator_
      if 'XGBoost' in models:
        search=RandomizedSearchCV(models['XGBoost'],{'model__max_depth':[3,4,5],'model__learning_rate':[.03,.05,.08],'model__n_estimators':[80,120]},n_iter=2,scoring='roc_auc',cv=cv,random_state=SEED,n_jobs=1)
        search.fit(Xtr,ytr); fitted['XGBoost']=search.best_estimator_
    # Champion: ROC-AUC first, recall as tie-breaker, both measured by CV.
    cvdf=pd.DataFrame(rows).sort_values(['cv_roc_auc','cv_recall'],ascending=False)
    champion_name=cvdf.iloc[0]['model']; champion=fitted[champion_name]
    # Holdout is evaluated once after model selection.
    prob=champion.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
    metrics={'champion_model':champion_name,'threshold':.5,'test_accuracy':float(accuracy_score(yte,pred)),
      'test_precision':float(precision_score(yte,pred,zero_division=0)),'test_recall':float(recall_score(yte,pred,zero_division=0)),
      'test_f1':float(f1_score(yte,pred,zero_division=0)),'test_roc_auc':float(roc_auc_score(yte,prob)),
      'confusion_matrix':confusion_matrix(yte,pred).tolist(),'classification_report':classification_report(yte,pred,output_dict=True,zero_division=0)}
    out=Path(args.output_dir); md=Path(args.model_dir); out.mkdir(parents=True,exist_ok=True); md.mkdir(parents=True,exist_ok=True)
    cvdf.to_csv(out/'model_comparison.csv',index=False)
    (out/'test_metrics.json').write_text(json.dumps(metrics,indent=2))
    # Persist preprocessing + estimator together, with exact input feature schema.
    bundle={'pipeline':champion,'model_name':champion_name,'feature_columns':X.columns.tolist(),'numeric_features':numeric,'categorical_features':categorical,'threshold':.5,'random_state':SEED,'metrics':metrics}
    joblib.dump(bundle,md/'default_model.pkl')
    # Permutation importance on untouched holdout, against ROC-AUC.
    pi=permutation_importance(champion,Xte,yte,n_repeats=5,random_state=SEED,scoring='roc_auc',n_jobs=-1)
    imp=pd.DataFrame({'feature':X.columns,'importance_mean':pi.importances_mean,'importance_std':pi.importances_std}).sort_values('importance_mean',ascending=False)
    imp.to_csv(out/'feature_importance.csv',index=False)
    print(json.dumps(metrics,indent=2)); print('\nTop features:\n',imp.head(15).to_string(index=False))
if __name__=='__main__': main()
