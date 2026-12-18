"""课程报告与路演共用作图脚本。python code/course_figures.py course_review deliverables/figs"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.dates import YearLocator, DateFormatter
r,o=map(Path,sys.argv[1:3])
o.mkdir(exist_ok=True,parents=True)
available={f.name for f in fm.fontManager.ttflist}
family=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','Source Han Sans CN','PingFang SC'] if f in available),'sans-serif')
plt.rcParams.update({'font.family':family,'axes.unicode_minus':False,'font.size':12,'axes.spines.top':False,
'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.labelcolor':'#263c52',
'xtick.color':'#253c54','ytick.color':'#253c54','text.color':'#193755','legend.frameon':False,'xtick.major.size':0,
'ytick.major.size':0,'axes.grid.axis':'y','axes.grid':True,'grid.color':'#dce4ea','grid.linewidth':.8,'figure.facecolor':'white'})
blue='#1C416C';teal='#007E80';red='#AD492E';grey='#738697';och='#BA7D23';light='#A5B7C4'
colors={'index':grey,'research':blue,'baseline':och,'alpha101_0.17':teal,'alpha101_0.33':red,'alpha101_0.25':och,'research_iv':teal}
labels={'index':'沪深300','research':'四因子','baseline':'双因子','alpha101_0.17':'量价 16.7%','alpha101_0.33':'量价 33.3%','alpha101_0.25':'量价 25%','research_iv':'逆波动'}
data=pd.read_csv(r/'daily.csv',parse_dates=['date']).set_index('date')
nav=(1+data).cumprod()
def make(h=4.45):
 fig,ax=plt.subplots(figsize=(9.5,h),dpi=202)
 fig.subplots_adjust(left=.087,bottom=.14,right=.976,top=.82)
 return fig,ax
def save(fig,key):
 fig.savefig(o/(key+'.png'),dpi=202,bbox_inches='tight',pad_inches=.11,facecolor='white');plt.close(fig)
def legend(ax,n):
 ax.legend(loc='lower center',bbox_to_anchor=(.5,1.008),ncol=n,fontsize=11.6,columnspacing=1.5,handlelength=2,handletextpad=.45)
def series(series,cols,key,yfmt=None,brk=True):
 fig,ax=make()
 for j in cols:
  ax.plot(series.index,series[j],lw=1.9 if j=='research' else 1.3,color=colors[j],label=labels[j],zorder=5 if j=='research' else 2)
 if brk:ax.axvline(pd.Timestamp('2021-01-01'),lw=1.1,ls='--',color='#85929d')
 ax.xaxis.set_major_locator(YearLocator());ax.xaxis.set_major_formatter(DateFormatter('%Y'))
 ax.set_xlim(series.index.min()-pd.Timedelta('40D'),series.index.max())
 if yfmt:ax.yaxis.set_major_formatter(PercentFormatter(yfmt,decimals=0))
 if key=='cost_group':
  ax.set_yticks(np.arange(5)/100)
 else:
  ax.yaxis.set_major_locator(MaxNLocator(6))
 legend(ax,len(cols));save(fig,key)
series(nav,['index','baseline','research'],'nav_group')
series(nav/nav.cummax().clip(lower=1)-1,['baseline','research','research_iv'],'drawdown_group',1)
series(nav[['alpha101_0.17','alpha101_0.25','alpha101_0.33']].div(nav.research,axis=0)-1,['alpha101_0.17','alpha101_0.25','alpha101_0.33'],'nav_alpha_variants',1)
cost=pd.read_csv(r/'cumulative_cost.csv',parse_dates=['date']).set_index('date').rename(columns={'research_four_factor':'research'})
series(cost,['research','alpha101_0.17','alpha101_0.25','alpha101_0.33'],'cost_group',1)
years=pd.read_csv(r/'all_years.csv')
fig,ax=make()
for j,k in enumerate(['index','baseline','research']):
 ax.bar(np.arange(8)+(j-1)*.244,years[k],width=.224,color=colors[k],label=labels[k])
ax.set_xticks(range(8),years.year)
ax.axhline(0,color='#52697b',lw=.9)
ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));legend(ax,3);save(fig,'yearly_group')
ic=pd.read_csv(r/'alpha_ic.csv')
fig,ax=make()
for j,(k,v,c) in enumerate([('development_mean_ic','截至 2020 年',blue),('late_ic','2021–2025 年',teal)]):
 ax.bar(np.arange(len(ic))+(j-.5)*.38,ic[k],width=.36,color=c,label=v)
ax.set_xticks(np.arange(len(ic)),ic.factor.str[:3].str.upper(),fontsize=10.5)
ax.axhline(0,color='#52697b',lw=.8);legend(ax,2);save(fig,'ic_group')
fig,ax=make()
x=np.arange(len(ic))
ax.bar(x,ic.development_icir,width=.65,color=[teal if v else grey for v in ic.selected])
ax.axhline(.20,color=red,ls='--',lw=1.2);ax.axhline(-.20,color=red,ls='--',lw=1.2)
ax.axhline(0,color='#52697b',lw=.8)
ax.set_xticks(x,ic.factor.str[:3].str.upper(),fontsize=10.5)
for j,v in enumerate(ic.development_icir):
 ax.text(j,v+(.012 if v>0 else -.012),f'{v:.2f}',va='bottom' if v>0 else 'top',ha='center',fontsize=10.4)
ax.set_ylim(-.245,.66);save(fig,'selection_group')
fig,ax=make()
x=np.arange(4)
turn=pd.read_csv(r/'turnover.csv').query('period=="holdout"').set_index('strategy')
risk=pd.read_csv(r/'risk.csv').query('period=="holdout"').set_index('strategy')
names=['research','alpha101_0.17','alpha101_0.25','alpha101_0.33']
v=turn.loc[['research_four_factor']+names[1:],'mean']
ax.bar(x,v,color=[blue,teal,och,red],width=.5)
for j,i in enumerate(v): ax.text(j,i+.012,f'{i:.2%}',fontsize=14,ha='center')
ax.set_ylim(0,.49);ax.set_xticks(x,[labels[k] for k in names]);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));save(fig,'turnover_group')
