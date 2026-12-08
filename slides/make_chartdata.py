import pandas as pd, numpy as np, json
from sklearn.metrics import precision_recall_curve
out={}
sh=pd.read_csv('data_processed/station_hour.csv',dtype={'station_id':str})
sp=pd.read_csv('data_processed/split_dates.csv')
sh=sh.merge(sp,on='date')
tr=sh[sh.split=='train'].copy()
tr['prob']=(tr.net_flow.abs()>=15)
tr['wk']=~(tr.weekday.isin(['Sat','Sun'])|tr.holiday.notna())
g=tr.groupby(['wk','hour']).prob.mean()
out['hourly_weekday']=[round(float(g[(True,h)])*100,1) for h in range(24)]
out['hourly_weekend']=[round(float(g[(False,h)])*100,1) for h in range(24)]
p=pd.read_parquet('data_processed/test_predictions.parquet')
rng=np.random.default_rng(42510); p['tie']=rng.permutation(len(p))
pr={}
for m in ['rf_no_weather','baseline2_hist_rate','lasso_no_weather','baseline1_last_week']:
    P,R,_=precision_recall_curve(p.y_true,p[m])
    idx=np.unique(np.linspace(0,len(R)-1,80).astype(int))
    pr[m]=[[round(float(R[i]),3),round(float(P[i]),3)] for i in idx]
out['pr']=pr
# budget sweep for rf and b2
def sweep(m):
    d=p.sort_values(['hour_start',m,'tie'],ascending=[True,False,True]).copy()
    d['rank']=d.groupby('hour_start').cumcount()+1
    res=[]
    tot=d.y_true.sum()
    for k in [1,2,5,10,15,20,30,40,60,80,100,150,200,300]:
        a=d[d['rank']<=k]; tp=int(a.y_true.sum()); fp=len(a)-tp; fn=int(tot-tp); tn=len(d)-tp-fp-fn
        res.append(dict(k=k,tp=tp,fp=fp,fn=fn,tn=tn))
    return res
out['sweep_rf']=sweep('rf_no_weather'); out['sweep_b2']=sweep('baseline2_hist_rate')
# grid: one weekday, top 24 stations by test problem hours
day=p[p.hour_start.dt.date==pd.Timestamp('2025-10-15').date()].copy()
top=p.groupby('station_id').y_true.sum().sort_values(ascending=False).index[:24]
names=sh.drop_duplicates('station_id').set_index('station_id').station_name
day=day[day.station_id.isin(top)]
day['h']=day.hour_start.dt.hour
day['rk']=p[p.hour_start.dt.date==pd.Timestamp('2025-10-15').date()].groupby('hour_start').rf_no_weather.rank(ascending=False,method='first').reindex(day.index)
grid=[]
for s in top:
    r=day[day.station_id==s].sort_values('h')
    grid.append(dict(name=names.get(s,s),y=r.y_true.astype(int).tolist(),risk=[round(float(x),3) for x in r.rf_no_weather],alert=(r.rk<=20).astype(int).tolist()))
out['grid_date']='Wed 15 Oct 2025'; out['grid']=grid
# net flow example for busiest station, one week of test (week 7)
s0=top[0]; w=sh[(sh.station_id==s0)&(sh.date>='2025-10-13')&(sh.date<='2025-10-19')]
out['example_station']=names.get(s0,s0); out['example_netflow']=w.net_flow.tolist()
json.dump(out,open('slides/chartdata.json','w'))
print(out['hourly_weekday'][7:10], out['sweep_rf'][5], out['sweep_b2'][5], out['example_station'], [g['name'] for g in grid][:5])
print(sum(sum(g['y']) for g in grid), sum(sum(g['alert']) for g in grid))
