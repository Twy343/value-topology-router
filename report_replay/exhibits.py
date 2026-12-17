"""Generate the three vector figures and five table bodies used by the paper."""
from collections import Counter
from pathlib import Path
import math

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch, Rectangle
import numpy as np

from analysis import DATA, read, by

NAVY = '#163551'
TEAL = '#007369'
RUST = '#AB4525'
DIM = '#40576B'
FAINT = '#D4DFE4'
PALE = '#E5EDEE'
mpl.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8, 'text.color':NAVY,
                     'axes.labelcolor':NAVY, 'axes.titlesize':9, 'axes.titleweight':'bold',
                     'axes.titlelocation':'left','axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':FAINT, 'xtick.color':DIM, 'ytick.color':DIM, 'axes.linewidth':.8,
                     'xtick.major.size':0, 'ytick.major.size':0, 'pdf.fonttype':42,
                     'pdf.compression':9, 'axes.unicode_minus':True})


def finish(fig, path):
    fig.savefig(path, format='pdf', metadata={'Author':'Tan Wei Ye','Creator':'Matplotlib',
                'CreationDate':None, 'ModDate':None})
    plt.close(fig)


def matrix(path):
    rows = [r for r in read(DATA/'additional/repeats.csv') if r['phase']=='topology']
    order = list(by(rows,'problem_id'))
    order.sort(key=lambda q: (next(r['topology_stratum'] for r in rows if r['problem_id']==q)!='high',
                              int(q.split('/')[-1])))
    seeds = [1729,2718,31415,16180]
    d = Counter()
    for r in rows:
        d[r['problem_id'],int(r['seed'])] += int(r['correct'])
    fig = plt.figure(figsize=(6.48,1.49))
    ax = fig.add_axes([.095,.237,.895,.595])
    for i,q in enumerate(order):
        for j,s in enumerate(seeds):
            x = i + .5*(i>=12)
            k = d[q,s]
            ax.add_patch(Rectangle((x+.05,j+.055),.9,.89,facecolor=[NAVY,RUST,RUST,PALE][k],lw=0))
            if k<3:
                ax.text(x+.5,j+.5,str(k),ha='center',va='center',color='white',weight='bold',size=7.8)
    ax.set(xlim=(0,24.5),ylim=(4,0),xticks=[],yticks=np.arange(4)+.5,yticklabels=seeds)
    ax.axhline(2,color='white',lw=2.2)
    ax.text(-.28,-.36,'Seed',ha='right',weight='bold',size=8)
    for x,h in [(6,'More numeric literals'),(18.5,'Other questions')]:
        ax.text(x,-.36,h,weight='bold',ha='center',size=8.3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.legend(handles=[Patch(color=PALE,label='All three correct'),Patch(color=RUST,label='One or two correct'),
                        Patch(color=NAVY,label='None correct')],loc='lower center',ncol=3,
               frameon=False,handlelength=1.2,columnspacing=2.1,borderaxespad=.28)
    finish(fig,path)


def live_plot(path, data):
    rows = read(DATA/'live-timing/questions.csv')
    def delta(r, k):
        return int(r['pair_start_'+k])-int(r['four_first_'+k])
    x = np.array([delta(r,'input_tokens')+delta(r,'output_tokens') for r in rows])
    y = np.array([delta(r,'resident_ns')/1e9 for r in rows])
    cont = np.array([int(r['pair_start_batches'])>1 for r in rows])
    fig = plt.figure(figsize=(6.48,2.94))
    a = fig.add_axes([.086,.164,.485,.67])
    a.set_title('A   Change per question',pad=15)
    a.axhline(0, c=DIM, lw=.75, zorder=0)
    a.axvline(0, c=DIM, lw=.75, zorder=0)
    for mask,marker,col,label in [(~cont,'o',TEAL,'Returned after two'),(cont,'^',RUST,'Continued')]:
        a.scatter(x[mask],y[mask],s=14 if marker=='o' else 23,color=col,
                  alpha=.58 if marker=='o' else .9,marker=marker,edgecolor='white',
                  linewidth=.28,label=label)
    a.set_xlabel('Token difference',labelpad=4)
    a.set_ylabel('Warm time difference (s)',labelpad=3)
    a.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    a.yaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
    a.margins(x=.07,y=.08)
    a.legend(loc='upper left',bbox_to_anchor=(-.018,1.045),fontsize=7.2,frameon=False,
             handletextpad=.28,borderaxespad=.17,labelspacing=.27)
    b = fig.add_axes([.65,.164,.33,.67])
    b.set_title('B   Total time change',pad=15)
    r,c = (data[g]['sum_s'] for g in ('returned','continued'))
    for i,start,change,col,lab in [(2,0,r,TEAL,'Returned after two'),(1,r,c,RUST,'Continued'),(0,0,r+c,NAVY,'All pairs')]:
        b.barh(i,change,left=start,color=col,height=.32)
        b.text(-150,i+.245,lab,ha='left',size=7.8,
               bbox=dict(facecolor='white',edgecolor='none',pad=.6))
        b.text(17,i+.245,f'{change:+.1f}'.replace('-','−'),ha='right',weight='bold',size=8.1,color=col,
               bbox=dict(facecolor='white',edgecolor='none',pad=.25))
    b.plot([r,r],[1.16,1.84],color=DIM,lw=.75,ls=':')
    b.plot([r+c,r+c],[.16,.84],color=DIM,lw=.75,ls=':')
    b.axvline(0,c=DIM,lw=.65,zorder=-1)
    b.set(xlim=(-157,21),ylim=(-.44,2.69),yticks=[],xticks=[-150,-100,-50,0])
    b.spines['left'].set_visible(False)
    b.set_xlabel('Seconds across 480 pairs',labelpad=4)
    finish(fig,path)


def forest(path):
    rows = []
    for file in ('controls','replication'):
        rows.extend(read(DATA/'confidence'/f'{file}-comparisons.csv'))
    data = {(r['panel'],r['method']):r for r in rows if r['mode']=='recorded' and r['subset']=='panel'}
    fig = plt.figure(figsize=(6.48,2.67))
    ax = fig.add_axes([.362,.171,.364,.724])
    # Keep all endpoints inside the plot. Position text independently of the data range.
    ax.set(xlim=(-3.25,8.85),ylim=(-.68,10.65),yticks=[],xticks=[-2,0,2,4,6,8])
    labels = ax.get_yaxis_transform()
    panel_x, control_x, estimate_x = -.975, -.43, 1.725
    ax.axvline(0,lw=.9,c=DIM)
    ax.grid(axis='x',color=FAINT,lw=.45)
    ax.spines['left'].set_visible(False)
    for x,txt,align in [(panel_x,'Panel','left'),(control_x,'Control','left'),(.5,'Accuracy difference','center'),(estimate_x,'Estimate [95% CI]','right')]:
        ax.text(x,11.3,txt,transform=labels,weight='bold',ha=align,fontsize=8.3,clip_on=False)
    for k,(panel,title,n) in enumerate([('gsm','GSM8K','300 requests'),('numina','AMC 12','72 requests'),('native','AMC 12','216 requests')]):
        y = 9.1 - 4*k
        ax.text(panel_x,y+.25,title,transform=labels,weight='bold',va='center',size=8.2)
        ax.text(panel_x,y-.72,n,transform=labels,va='center',size=7.4,color=DIM)
        for off,(method,col,marker) in enumerate([('earliest',NAVY,'o'),('uniform',TEAL,'D'),('shortest',RUST,'s')]):
            t = data[panel,method]
            mid,lo,hi = [100*float(t[z]) for z in ('delta','delta_lo','delta_hi')]
            assert ax.get_xlim()[0] < lo <= mid <= hi < ax.get_xlim()[1]
            yi = y+1-off
            ax.text(control_x,yi,method.capitalize(),transform=labels,color=col,va='center',size=8)
            ax.plot([lo,hi],[yi,yi],lw=1.15,color=col,solid_capstyle='round')
            ax.scatter([mid],[yi],s=22,marker=marker,c=col,zorder=3,edgecolor='white',linewidths=.45)
            lab = f'{mid:.2f}  [{lo:.2f}, {hi:.2f}]'.replace('-','−')
            ax.text(estimate_x,yi,lab,transform=labels,va='center',ha='right',fontsize=7.9,
                    color=col if method=='uniform' else NAVY,weight='bold' if method=='uniform' else 'normal')
        if k<2:
            ax.plot([panel_x,estimate_x],[y-2,y-2],transform=labels,clip_on=False,c=FAINT,lw=.62)
    ax.set_xlabel('Percentage points',labelpad=4)
    finish(fig,path)


def tables(out,s):
    def save(name, records):
        lines = [r if isinstance(r,str) else ' & '.join(r)+r' \\' for r in records]
        (out/name).write_text('\n'.join(lines)+'\n')
    pilot = s['topology']['pilot']
    labels = [('single_response','Single'),('iterative_refinement','Refinement'),
              ('parallel_sampling','Sampling'),('bounded_tree_search','Tree')]
    parts = []
    for m,label in labels:
        t=pilot[m]
        parts.append([label, str(t['correct'])+'/64']+[f"{t[k]:,.1f}" for k in ('input','output','mean_tokens')]
                     +[f"{t['warm_s']:.2f}"])
    save('pilot.tex',parts)
    rows = read(DATA/'stopping/methods.csv')
    d = {(r['domain'],r['method']):r for r in rows}
    methods = [('single','Single'),('two','Fixed two'),('disagree4','Two, then four on conflict'),
               ('five','Up to five'),('full','Full vote'),('margin','Four-first'),('two_first','Two-first'),
               ('esc2','ESC-2'),('esc5','ESC-5'),('ac','Adaptive-Consistency'),('f2r','First-to-Repeat'),
               ('bayes','Bayesian'),('reasc','ReASC'),('cisc2','CISC-RP, two'),('cisc5','CISC-RP, up to five')]
    both = []
    for m,label in methods:
        if m in ['margin','esc2','reasc']:
            both.append(r'\midrule')
        row = [label]
        for dom in ['gsm','amc']:
            r = d[dom,m]
            row += [r['right'],f"{float(r['samples']):.2f}"]+[f'{float(r[k]):,.0f}' for k in
                    ('tokens','issued_tokens','score_positions')]
        both.append(row)
    save('all-methods.tex',both)
    short = []
    for m,label in [('full','Full vote'),('margin','Four-first'),('two_first','Two-first'),('esc2','ESC-2'),
                    ('esc5','ESC-5'),('ac','Adaptive-Consistency'),('f2r','First-to-Repeat'),('bayes','Bayesian')]:
        r=d['gsm',m]
        if m == 'two_first':
            label=r'\textbf{Two-first}'
        short.append(['Adaptive-Cons.' if m == 'ac' else label, r['right']+'/300',f"{float(r['samples']):.2f}",
                      f"{float(r['tokens']):,.1f}",f"{float(r['issued_tokens']):,.1f}"])
    save('streams.tex',short)
    held = []
    for m,label in [('single','Single response'),('fixed_two','Fixed two'),('missing_only','Missing only'),
                    ('pair_start','Two-first'),('esc2','ESC-2')]:
        r = s['test']['policies'][m]
        held.append([label, str(r['correct'])+'/356',f"{100*r['correct']/356:.2f}\\%",
                     f"{r['tokens']:.1f}",f"{r['draws']:.3f}"])
    save('heldout.tex',held)

    policies = s['timing']['summary']['policies']
    quantiles = s['timing']['timing']['seconds_by_arm']
    live = []
    arms = ['pair_start', 'four_first']
    live.append(['Correct'] + [str(policies[k]['correct'])+'/480' for k in arms])
    for field,label in [('input_tokens','Mean input tokens'),('output_tokens','Mean output tokens'),
                        ('tokens','Mean total tokens')]:
        live.append([label]+[f"{policies[k]['means'][field]:,.1f}" for k in arms])
    live.append(r'\midrule')
    live.append(['Mean time']+[f"{policies[k]['means']['resident_ns']*1e-9:.3f}" for k in arms])
    for field,label in [('p50','Median time'),('p95','95th percentile time')]:
        live.append([label]+[f"{quantiles[k][field]:.3f}" for k in arms])
    save('live.tex',live)


def render(out, estimates):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables(out,estimates)
    matrix(out/'strategies.pdf')
    live_plot(out/'timing.pdf',estimates['timing'])
    forest(out/'confidence.pdf')
