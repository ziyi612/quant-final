"""从课程输入、候选快照和每日账本复核信号窗口、96 次调仓和所有量价情景。
python code/verify_grid.py --data data --alpha results_alpha101 --review course_review --research results
"""
import pandas as pd, numpy as np
import argparse, json, hashlib
from pathlib import Path
from scipy.stats import rankdata
def verify(root,a,r,out):
    def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
    def load(f,**kw):return pd.read_csv(f,**kw)
    with np.load(root/'market.npz',allow_pickle=False) as m:
        d=pd.DatetimeIndex(m['dates']);codes=m['codes'];close=m['close'].T.astype(float);vol=m['vol'].T;ad=m['adj_factor'].T.astype(float)
        assert d.is_monotonic_increasing and d.is_unique
        marks=pd.DataFrame(np.where((close>0)&(vol>0)&(ad>0),close*ad,np.nan)).ffill().values
        amount=m['amount'].T.astype(float)
    with np.load(root/'ohlc.npz',allow_pickle=False) as m:
        assert np.array_equal(d.to_numpy(),m['dates']) and np.array_equal(codes,m['codes'])
        high=m['high'].T.astype(float)
    common={'data':{p:sha(root/p) for p in ('market.npz','ohlc.npz')}}
    calendar=pd.Series(np.arange(len(d)),index=d)
    idx=calendar.groupby(d.to_period('M')).max().to_numpy()[:-1]
    src=load(a/'factor_ic.csv',index_col=0,parse_dates=True)
    got={}
    for k in src.columns:
        path=a/'_cache'/f'{k}_{d[-1]:%Y%m%d}_{len(d)}_{len(codes)}.parquet'
        source=pd.read_parquet(path)
        assert np.array_equal(source.index,d) and np.array_equal(source.columns,codes)
        mat=source.to_numpy()
        values={}
        for j in idx:
            y=marks[j+2]/marks[j]-1
            x=mat[j];keep=np.isfinite(y)&np.isfinite(x)
            if keep.sum()<100:continue
            u,v=rankdata(x[keep]),rankdata(y[keep])
            values[d[j+1]]=np.corrcoef(u,v)[0,1] if np.ptp(u) and np.ptp(v) else np.nan
        rebuilt=pd.Series(values).reindex(src.index)
        assert np.allclose(rebuilt,src[k],atol=2.e-11,rtol=0,equal_nan=True),k
        got[k]=int(rebuilt.count())
        if k.startswith('a23'):
            hh=pd.DataFrame(high)
            diff=hh.shift(2)-hh
            x=diff.where(hh>hh.rolling(20,min_periods=10).mean(),0).to_numpy()
            assert np.allclose(x,mat,atol=2e-10,rtol=0,equal_nan=True)
        if k.startswith('a16'):
            h=pd.DataFrame(high).rank(axis=1,pct=True)
            v=pd.DataFrame(amount).rank(axis=1,pct=True)
            cov=h.rolling(5,min_periods=2).cov(v)
            rebuilt=-cov.rank(axis=1,pct=True).to_numpy()
            assert np.allclose(rebuilt,mat,atol=1e-10,rtol=0,equal_nan=True)
    common['two_day_rank_correlations']=got;common['selected_signals_rebuilt']=['A16','A23']
    raw=load(a/'daily_nav.csv')
    ret=load(out/'daily.csv',index_col=0)
    audit=[]
    for k,g in raw.groupby('strategy'):
        assert len(g)==1942
        assert g.date.is_unique and g.date.tolist()==list(ret.index)
        fees=.0005*(g.buy_nav_units+g.sell_nav_units)
        n0=g.nav_net.shift(1,fill_value=1)
        n1=n0*(1+g.return_gross)-fees
        assert abs(n1-g.nav_net).max()<2e-10
        for label,q in [('front',g[g.date<'2021']),('holdout',g[g.date>='2021']),('full',g)]:
            length=len(q)
            start=n0.loc[q.index[0]]
            ann=(q.nav_net.iloc[-1]/start)**(252/length)-1
            high=np.maximum.accumulate(np.r_[start,q.nav_net])
            dd=min(q.nav_net.to_numpy()/high[1:])-1
            ax=q.return_net.to_numpy()-ret.loc[q.date,'index'].to_numpy()
            ratio=ax.mean()/ax.std(ddof=1)*np.sqrt(252)
            audit.append(dict(strategy=k,period=label,annual=ann,mdd=dd,ir=ratio))
    v=pd.DataFrame(audit)
    ref=load(out/'risk.csv')
    m=v.merge(ref,on=['period','strategy'],suffixes=('_a','_b'),validate='1:1')
    assert len(m)==18
    for metric in ['annual','mdd','ir']:assert np.allclose(m[metric+'_a'],m[metric+'_b'],atol=1e-9,rtol=0)
    common['ledger_reconstructions']=len(m)
    common['max_daily_nav_difference']=float((raw.groupby('strategy').nav_net.shift(1).fillna(1)*(1+raw.return_gross)-.0005*(raw.buy_nav_units+raw.sell_nav_units)-raw.nav_net).abs().max())
    day=load(r/'executed_trades.csv')
    st=day[day.strategy=='research']
    assert st.groupby('execution_date').ngroups==96
    common['research_trades']=len(st)
    (out/'independent_check.json').write_text(json.dumps(common,indent=2,ensure_ascii=False),'utf8')
    print(json.dumps(common,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ['data','alpha','research','review']:p.add_argument('--'+s,type=Path,required=True)
    args=p.parse_args()
    verify(args.data,args.alpha,args.research,args.review)
