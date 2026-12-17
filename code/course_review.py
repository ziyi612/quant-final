"""复核课程四因子和 Alpha101 结果。先分别运行 code/research.py 和 run.py --alpha101。
例：python code/course_review.py --research results --alpha results_alpha101 --output course_review
不联网，不交易。仅汇总已有结果。全部作图逻辑见 course_figures.py。
"""
from pathlib import Path
from argparse import ArgumentParser
import json, math, re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def review(r,a,o):
    o.mkdir(exist_ok=True,parents=True)
    def load(k): return pd.read_csv(r/(k+'.csv'))
    def save(d,k): d.to_csv(o/(k+'.csv'),index=False,float_format='%.12g',encoding='utf-8-sig')
    runs=json.loads((r/'run_summary.json').read_text(encoding='utf-8'))
    param=json.loads((r/'run_manifest.json').read_text(encoding='utf-8'))['parameters']
    assert runs['all_checks_passed'] and param['one_way_cost_bps']==5
    daily=load('daily_portfolios')
    bm=load('benchmark_csi300').set_index('date')['return']
    base=daily.set_index(['strategy','date'])
    main=base.loc['research'].copy()
    assert main.index.equals(bm.index) and len(main)==1942
    fees=(daily.buy_nav_units+daily.sell_nav_units)*0.0005
    err=(daily.transaction_cost_nav_units-fees).abs().max()
    assert err<1e-9 and daily.weight_cash_sum.sub(1).abs().max()<1e-8
    attr=load('return_attribution')
    reg=load('cross_sectional_regressions')
    reb=load('rebalances')
    styles=['value_bp','small_size','momentum_12_1','low_volatility']
    names=['intercept']+styles+['residual']
    samp=attr.loc[(attr.strategy=='research')&~attr.partial_final_period].copy()
    assert len(samp)==95
    style=reb.loc[reb.strategy=='research'].set_index('signal_date')
    coefs=reg.set_index('signal_date').loc[samp.signal_date]
    assert coefs.regression_rank.eq(5).all()
    for n in names[:-1]:
        exposure=style.loc[samp.signal_date,'invested_weight' if n=='intercept' else n].to_numpy()
        assert np.max(abs(coefs[n].to_numpy()*exposure-samp[n+'_contribution'].to_numpy()))<1e-9
    check=samp[[n+'_contribution' for n in names]].sum(axis=1)-samp.gross_return
    assert check.abs().max()<1e-9
    attribution=[]
    for st in ['baseline','research','research_iv']:
        for pr,t in [('full',attr),('front',attr[attr.execution_date<'2021']),('holdout',attr[attr.execution_date>='2021'])]:
            x=t.loc[(t.strategy==st)&~t.partial_final_period]
            attribution.append(dict(strategy=st,period=pr,n=len(x),gross=x.gross_return.mean(),
                                    **{k:x[k+'_contribution'].mean() for k in names}))
    save(pd.DataFrame(attribution),'attribution')
    save(samp,'attribution_by_month')
    save(load('factor_ic_summary'),'ic')
    perf=load('performance_metrics')
    save(perf[perf.return_type=='net'],'metrics')
    save(load('product_fee_metrics'),'product')
    save(load('benchmark_metrics'),'benchmark')
    save(load('returns_annual'),'years')
    rows=[]
    series=pd.DataFrame({'index':bm},index=bm.index)
    for k in ['baseline','research','research_iv']:
        series[k]=base.loc[k].return_net
    acct=series.copy()
    alpha_done=(a/'study_overview.csv').exists()
    if alpha_done:
        meta=json.loads((a/'validation.json').read_text('utf-8'))
        assert meta['complete']
        overview=pd.read_csv(a/'study_overview.csv')
        alpha=pd.read_csv(a/'daily_nav.csv')
        for k,t in alpha.groupby('strategy'):
            acct[k]=t.set_index('date').return_net
            assert np.allclose(0.0005*(t.buy_nav_units+t.sell_nav_units),t.transaction_cost_nav_units,atol=1e-10,rtol=0)
        for k,k2 in [('baseline','baseline_value_size'),('research','research_four_factor'),('research','alpha101_0.00')]:
            assert np.max(abs(acct[k]-acct[k2]))<1e-8
        save(overview,'alpha_overview')
        ic=pd.read_csv(a/'factor_ic.csv',index_col=0)
        sel=pd.read_csv(a/'factor_selection.csv').set_index('factor')
        sel['late_ic']=ic.loc[ic.index>='2021'].mean()
        sel['late_n']=ic.loc[ic.index>='2021'].count()
        sel['early_ic']=ic.loc[(ic.index>='2018')&(ic.index<'2021')].mean()
        save(sel.reset_index(),'alpha_ic')
        print('Alpha',ic.index.min(),ic.index.max(),meta['alpha_factor_weights'],meta['alpha_factors_dropped_for_correlation'])
        print(overview.loc[overview.period=='holdout',['strategy','annualized_return','annualized_volatility','sharpe_rf0','max_drawdown','annualized_excess','tracking_error','information_ratio','mean_one_way_turnover']].round(6).to_string(index=False))
        cost=alpha.pivot(index='date',columns='strategy',values='transaction_cost_fraction_previous_nav')
        save(cost.cumsum().reset_index(),'cumulative_cost')
        print('cost',cost.sum().round(6).to_dict())
    assert acct.notna().all().all()
    save(acct.reset_index(),'daily')
    for period,sl in [('full',acct),('front',acct[acct.index<'2021']),('holdout',acct[acct.index>='2021'])]:
        for st,x in sl.items():
            b=sl['index']; net=(1+x).cumprod()
            v=pd.concat([pd.Series([1.],index=['期初']),net])
            dd=v/v.cummax()-1
            low=dd.idxmin(); peak=v.loc[:low].idxmax()
            back=v.loc[low:][v.loc[low:]>=v[peak]]
            active=x-b
            row=dict(strategy=st,period=period,n=len(x),cumulative=net.iloc[-1]-1,
                annual=net.iloc[-1]**(252/len(x))-1,vol=x.std()*np.sqrt(252),
                sharpe=x.mean()*np.sqrt(252)/x.std(),mdd=dd.min(),peak=peak,low=low,
                recovery=back.index[0] if len(back) else '期内未恢复',beta=x.cov(b)/b.var(),
                tail=-x.nsmallest(math.ceil(len(x)*0.05)).mean(),
                te=active.std()*np.sqrt(252),ir=active.mean()*np.sqrt(252)/active.std() if active.std() else np.nan)
            rows.append(row)
            if st in ('baseline','research','research_iv'):
                z=perf.loc[(perf.strategy==st)&(perf.period=={'full':'full','front':'front_2018_2020','holdout':'historical_holdout_2021_2025'}[period])&(perf.return_type=='net')].iloc[0]
                assert np.allclose([row['annual'],row['sharpe'],row['mdd'],row['ir'],row['vol']],[z.annualized_return,z.sharpe_rf0,z.max_drawdown,z.information_ratio,z.annualized_volatility],atol=1e-8,rtol=0)
            if alpha_done and st in set(overview.strategy):
                z=overview.loc[(overview.strategy==st)&(overview.period=={'front':'development'}.get(period,period))].iloc[0]
                assert np.allclose([row['annual'],row['mdd'],row['sharpe']],[z.annualized_return,z.max_drawdown,z.sharpe_rf0],atol=1e-8,rtol=0)
    risk=pd.DataFrame(rows)
    save(risk,'risk')
    print(risk[risk.strategy.isin(['baseline','research','index','research_iv'])].round(5).to_string(index=False))
    # 以固定种子对同一日期的日收益联动抽样，量化估计误差
    late=acct[acct.index>='2021']
    rng=np.random.default_rng(612)
    n=len(late);blocks=math.ceil(n/21)
    j=((rng.integers(0,n,size=(2000,blocks,1))+np.arange(21))%n).reshape(2000,-1)[:,:n]
    def boot(k):
        x=late[k].to_numpy()[j]
        return np.sqrt(252)*x.mean(axis=1)/x.std(axis=1,ddof=1)
    def ir(k):
        x=(late[k]-late['index']).to_numpy()[j]
        return np.sqrt(252)*x.mean(axis=1)/x.std(axis=1,ddof=1)
    dif={'equal_minus_base_sharpe':boot('research')-boot('baseline'),'iv_minus_equal_sharpe':boot('research_iv')-boot('research')}
    if alpha_done:dif['alpha_minus_equal_ir']=ir('alpha101_0.17')-ir('research')
    boots=pd.DataFrame(dif).quantile([.025,.50,.975])
    save(boots.rename_axis('percentile').reset_index(),'uncertainty')
    print('bootstrap',boots.round(5).to_string())
    # 只对实际成交且有历史成交额的交易估计三日瓶颈
    by=reb[reb.strategy.isin(['research','research_iv','baseline'])]
    stats=by.groupby('strategy').agg(turnover=('one_way_turnover','mean'),n=('execution_date','size'),
        cap_min=('capacity_min_rmb','min'),cap_median=('capacity_min_rmb','median'),
        cap_missing=('capacity_missing_traded_count','sum'),
        cap_known=('capacity_observed_traded_count','sum'),mean_cash=('cash_weight','mean'),
        min_n=('held_count','min'),max_n=('held_count','max'))
    save(stats.reset_index(),'capacity')
    print(stats.round(5).to_string(),flush=True)
    exps=[]
    for st,g in by.groupby('strategy'):
        for t,q in [('full',g),('front',g[g.execution_date<'2021']),('holdout',g[g.execution_date>='2021'])]:
            exps.append(dict(strategy=st,period=t,**q[styles].mean().to_dict()))
    save(pd.DataFrame(exps),'exposure')
    check_data=dict(fee_max_abs_error=float(err),account_rows=len(daily),full_periods=len(samp),
             attr_max_abs_error=float(check.abs().max()),reg_median_r2=float(coefs.r_squared.median()),
             alpha_verified=alpha_done,checks=len(json.loads((r/'validation.json').read_text('utf-8'))['checks']),
             min_universe=runs['minimum_signal_universe'],max_universe=runs['maximum_signal_universe'])
    assert alpha_done, 'Run all Alpha101 scenarios first'
    assert param['capacity_execution_days']==3 and param['capacity_participation']==.05
    trade_table=load('executed_trades')
    traded=trade_table[trade_table.strategy=='research'].copy()
    traded['single_day_rmb']=traded.adv_thousand_rmb*1000*.05/traded.absolute_trade_weight
    assert np.allclose(traded.single_day_rmb*3,traded.capacity_rmb,rtol=1e-7,equal_nan=True)
    caps=traded.groupby('execution_date').single_day_rmb.min()
    assert np.allclose(caps.to_numpy()*3,style.capacity_min_rmb.to_numpy(),rtol=1e-7)
    save(pd.DataFrame({'day1':caps,'day3':caps*3,'missing':style.capacity_missing_traded_count.values}).reset_index(),'capacity_dates')
    # 独立核算月末因子筛选，原实现使用 i 到 i+2 收益，日期记在 i+1。
    screen=ic.loc[ic.index<'2021']
    rat=screen.mean()/screen.std()
    ranking=rat.abs().sort_values(ascending=False)
    picked=[]
    for name in ranking[ranking>=.20].index:
        if not any(abs(spearmanr(*screen[[name,other]].dropna().values.T).statistic)>.50 for other in picked):
            picked.append(name)
    assert picked==meta['alpha_factors_selected']
    for name in picked: assert np.isclose(abs(rat[name]),meta['alpha_factor_weights'][name]['weight'])
    assert np.allclose(alpha.weight_cash_sum,1,atol=1e-8,rtol=0)
    yearly=(1+acct).groupby(acct.index.str[:4]).prod()-1
    save(yearly.rename_axis('year').reset_index(),'all_years')
    gross=[]
    for k,t in alpha.groupby('strategy'):
        assert t.date.tolist()==acct.index.tolist()
        assert np.allclose((1+t.return_net).cumprod(),t.nav_net,atol=1e-9,rtol=0)
        old=t.nav_net.shift(1,fill_value=1.)
        assert np.allclose(t.return_gross-t.transaction_cost_nav_units/old,t.return_net,rtol=0,atol=1e-9)
        for label,part in [('full',t),('holdout',t[t.date>='2021'])]:
            raw=(1+part.return_gross).prod()**(252/len(part))-1
            net=(1+part.return_net).prod()**(252/len(part))-1
            gross.append(dict(strategy=k,period=label,gross=raw,net=net,drag=raw-net))
    save(pd.DataFrame(gross),'cost_analysis')
    gr=load('factor_groups_monthly')
    save(gr[~gr.partial_final_period].pivot_table(index='factor',columns='group',values='return_gross').reset_index(),'quintiles')
    # 锚定首个执行日基准，并将同一版本各区间的实际换手独立汇总。
    flow=alpha.assign(oneway=(alpha.buy_nav_units+alpha.sell_nav_units)/2)
    turnover=[]
    for k,t in flow.groupby('strategy'):
        denom=t.nav_net.shift(1,fill_value=1.)*(1+t.return_gross)
        mask=t.date.isin(style.execution_date)
        for label,slice_ in [('full',mask),('holdout',mask&(t.date>='2021'))]:
            turn=(t.oneway/denom)[slice_]
            turnover.append(dict(strategy=k,period=label,mean=turn.mean(),trades=len(turn)))
            if label=='full':assert np.isclose(turn.mean(),overview[overview.strategy==k].iloc[0].mean_one_way_turnover)
    save(pd.DataFrame(turnover),'turnover')
    check_data.update(selected=picked,alpha_rows=len(alpha),all_ledger_rows=len(alpha)+len(daily),
                      grid_weights=meta['alpha_weight_scenarios'],benchmark_first_day_zero=True)

    (o/'checks.json').write_text(json.dumps(check_data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(check_data)
if __name__=='__main__':
    parser=ArgumentParser()
    for k in ['research','alpha','output']:parser.add_argument('--'+k,required=True,type=Path)
    args=parser.parse_args()
    review(args.research,args.alpha,args.output)
