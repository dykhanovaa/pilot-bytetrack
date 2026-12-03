"""Plot saved results only. Does not rerun or modify the experiments."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'evidence/revision_review/comparison_plots'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    old=json.loads((ROOT/'runs/2026-11-23_11-39-47-213800/metrics_full_frames.json').read_text())
    provenance=json.loads((ROOT/'evidence/revision_review/fresh_v2_pilot.json').read_text())
    current=json.loads((ROOT/provenance['fresh_run']/'metrics_full_frames.json').read_text())
    def row(data,seq,mode,k):return next(r for r in data if r['sequence']==seq and r['tracker']==f'{mode}_k{k}')
    seqs=['MVI_39031','MVI_39051','MVI_39211']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(11.4,4.7),sharey=True,layout='constrained')
    differences=[]
    for ax,seq in zip(axes,seqs):
        x=list(range(1,11))
        y1=[row(old,seq,'adapted',k)['HOTA'] for k in x]
        y2=[row(current,seq,'adapted',k)['HOTA'] for k in x]
        differences += [abs(a-b) for a,b in zip(y1,y2)]
        ax.plot(x,[row(old,seq,'stock',k)['HOTA'] for k in x],color='#b34343',lw=1.8,marker='x',ms=4,label='Штатная схема с пустыми update')
        ax.plot(x,y1,color='#9c9c9c',lw=4,marker='o',ms=6,label='Адаптация v1 — до исправления срока')
        ax.plot(x,y2,color='#165a8a',lw=1.9,ls='--',marker='o',ms=3,label='Адаптация v2 — после исправления')
        ax.set(title=seq,xlabel='Интервал детекций k',xticks=[1,2,3,4,5,6,7,8,9,10],ylim=(0,100))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('HOTA, шкала 0–100')
    fig.suptitle('Сравнение сохранённых результатов на трёх фрагментах по 120 кадров',fontsize=12)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=1,frameon=False)
    fig.savefig(OUT/'hota_before_after.png',dpi=180);plt.close(fig)
    assert max(differences)==0

    traces={version:json.loads((ROOT/f'evidence/revision_review/boundaries/boundary_{version}_k2_gap26.json').read_text()) for version in ['v1','v2']}
    colors={0:'#e3e7ec',1:'#cb6c36',2:'#247a9a'}
    fig,ax=plt.subplots(figsize=(10.8,4.2))
    fig.subplots_adjust(left=.18,right=.99,top=.85,bottom=.22)
    for y,version in [(1,'v1'),(0,'v2')]:
        for frame in range(24,30):
            outputs=traces[version][frame-1]['output'];ident=int(outputs[0][4]) if outputs else 0
            ax.add_patch(Rectangle((frame-.46,y-.27),.92,.54,color=colors[ident]))
            ax.text(frame,y,'нет выдачи' if ident==0 else f'ID {ident}',ha='center',va='center',fontsize=10,color='#333' if ident==0 else 'white',weight='bold' if ident else 'normal')
    ax.axvline(27,color='#333',ls=':',lw=1.3)
    ax.text(27,1.56,'Возврат: кадр 27\nпрошло 26 кадров с последнего наблюдения',ha='center',va='center',fontsize=10)
    ax.set(xlim=(23.4,29.6),ylim=(-.65,1.98),xticks=range(24,30),
           yticks=[0,1],yticklabels=['v2 — исправлено','v1 — прежняя версия'],xlabel='Исходный номер кадра')
    ax.set_title('Граничная проверка: k = 2, последнее наблюдение на кадре 1',fontsize=12,pad=12)
    ax.tick_params(axis='y',length=0)
    ax.spines['left'].set_visible(False)
    fig.text(.55,.025,'В v2 прежний трек удалён; новый ID 2 подтверждён на кадре 29.',ha='center',fontsize=9)
    fig.savefig(OUT/'boundary_before_after.png',dpi=180);plt.close(fig)
    (OUT/'sources.json').write_text(json.dumps({'v1_metrics':'runs/2026-11-23_11-39-47-213800/metrics_full_frames.json','v2_metrics':str(Path(provenance['fresh_run'])/'metrics_full_frames.json'),'max_absolute_HOTA_difference_v1_v2':max(differences),'boundary':'k2 gap26; original saved boundary_v1/v2 traces'},indent=2)+'\n')
    print(OUT)

if __name__=='__main__':main()
