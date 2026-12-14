"""Plot learning curves and reward components from an experiment log."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(run, output):
    data=json.loads((run/'progress.json').read_text())
    history=data['training']
    checks=data['validation']
    updates=data.get('optimization')
    has_policy_diagnostics='training_mix' in data or (checks and 'sampled' in checks[0])
    fig,axes=plt.subplots(4 if updates else 2,2,figsize=(12,13 if updates else 7),layout='constrained')
    x=[r.get('cumulative_decisions',i+1) for i,r in enumerate(history)]
    for metric in ('seconds','stationary_seconds'):
        axes[0,0].plot(x,[r.get(metric,0) for r in history],label=metric)
    axes[0,0].set_title('Episode duration and longest stop')
    for key in history[0]['components'] if history else ():
        axes[0,1].plot(x,[r['components'].get(key,0) for r in history],label=key)
    axes[0,1].set_title('Episode reward components')
    xv=[r['decisions'] for r in checks]
    for metric in ('survival_rate','collision_rate','median_moving'):
        axes[1,0].plot(xv,[r.get('summary',{}).get(metric) for r in checks],marker='o',label=metric)
    if checks and 'sampled' in checks[0]:
        axes[1,0].plot(xv,[r['sampled']['summary']['survival_rate'] for r in checks],marker='s',
                       linestyle='--',label='sampled survival')
    axes[1,0].set_title('Fixed validation')
    if updates:
        for metric in ('median_latter_moving','interior_fraction','local_rate','avoidance_rate'):
            axes[1,1].plot(xv,[r['summary'].get(metric) for r in checks],marker='o',label=metric)
        axes[1,1].set_title('Activity, street usage and avoidance')
        x_opt=[r['decisions'] for r in updates]
        for ax,title,metrics in (
            (axes[2,0],'PPO losses',('policy_loss','value_loss')),
            (axes[2,1],'Categorical policy exploration',('entropy',)),
            (axes[3,0],'Trust-region diagnostics',('approx_kl','clip_fraction')),
            (axes[3,1],'Gradient norm and critic explained variance' if 'explained_variance' in updates[0]
             else 'Pre-clipping gradient norm' if has_policy_diagnostics else 'Raw GAE statistics',
             ('gradient_norm','explained_variance') if 'explained_variance' in updates[0] else
             ('gradient_norm',) if has_policy_diagnostics else ('advantage_mean','advantage_std','advantage_min','advantage_max')),
        ):
            for metric in metrics:
                ax.plot(x_opt,[row.get(metric) for row in updates],label=metric)
            ax.set_title(title)
    else:
        for metric in ('passes','encounters'):
            axes[1,1].plot(xv,[r.get('blocked',{}).get(metric,0) for r in checks],marker='o',label=metric)
        axes[1,1].set_title('Validated passes and encounters')
    for ax in axes.flat:
        ax.set_xlabel('Decisions')
        if ax.lines:
            ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(output,dpi=145)
    plt.close(fig)
    if any('diagnostic' in row for row in checks):
        obstacle_plot(checks,output.with_name('reaction.png'))
    if updates:
        encounter_plot(checks,history,output.with_name('encounters.png'))


def gameplay_plot(runs, output):
    fig,axes=plt.subplots(3,3,figsize=(14,10),layout='constrained')
    validations=[('Survival','survival_rate',.90),('Vehicle collisions','vehicle_collision_rate',.10),
                 ('Conflict clearance','avoidance_rate',.65),('Moving time','median_moving',.75),
                 ('Latter-half moving time','median_latter_moving',.70),('Local repetition','local_rate',.10),
                 ('Parking','parking_rate',.10),('Median coverage (cells)','median_coverage',25)]
    for index_run,run in enumerate(runs):
        data=json.loads((run/'progress.json').read_text())
        config=json.loads((run/'configuration.json').read_text())
        checks=data['validation']
        x=[row['decisions'] for row in checks]
        mix=config['task']['training_mix']
        label=f"LR {config['agent']['lr']:g} · {mix['clear']/sum(mix.values()):.0%} clear"
        color=f'C{index_run}'
        for ax,(_,metric,_) in zip(axes.flat,validations):
            ax.plot(x,[v['summary'][metric] for v in checks],marker='o',color=color,label=label)
        for stage,label_stage in ((1,'Clear'),(3,'10 cars')):
            index=config['retention_stages'].index(stage)
            scores=[sum(v['retention'][index]['gates'].values())/len(v['retention'][index]['gates']) for v in checks]
            axes.flat[-1].plot(x,scores,marker='o',color=color,linestyle='-' if stage==1 else '--',
                              label=f'{label} · {label_stage}')
    for ax,(title,_,target) in zip(axes.flat,validations):
        ax.axhline(target,color='.45',linestyle=':',label='Gate')
        ax.set_title(title)
        if target<1:
            ax.set_ylim(-.03,1.04)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes.flat[-1].set_title('Retention gates passed')
    axes.flat[-1].set_ylim(-.03,1.04)
    axes.flat[-1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    for ax in axes.flat:
        ax.set_xlabel('Fine-tuning decisions')
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.savefig(output,dpi=145)
    plt.close(fig)


def benchmark_plot(path, output):
    results=json.loads(path.read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True,layout='constrained')
    for ax,title,tasks,labels in (
        (axes[0],'25 moving vehicles',('full-60s','full-120s','full-300s'),('60 sec','120 sec','5 min')),
        (axes[1],'60-second retention and diagnostic',('clear-60s','moving-60s','parked-60s'),
         ('Clear','10 moving cars','Stationary cars')),
    ):
        for mode,offset in (('deterministic',-.09),('stochastic',.09)):
            rows=[results[task][mode] for task in tasks]
            rates=[row['survived']/row['scenarios'] for row in rows]
            lower=[max(0.,rate-row['survival_ci95'][0]) for rate,row in zip(rates,rows)]
            upper=[max(0.,row['survival_ci95'][1]-rate) for rate,row in zip(rates,rows)]
            ax.errorbar([i+offset for i in range(len(tasks))],rates,yerr=[lower,upper],fmt='o',capsize=4,
                        label=mode.capitalize())
        ax.set_xticks(range(len(labels)),labels)
        ax.set_title(title)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Survival with 95% Wilson intervals')
    axes[0].set_ylim(-.04,1.06)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[1].legend(loc='lower left')
    fig.savefig(output,dpi=145)
    plt.close(fig)


def gameplay_candidates_plot(path, output):
    ranking=json.loads(path.read_text())['ranking']
    count=len(ranking)
    fig,axes=plt.subplots(1,3,figsize=(13,max(4,count*.29)),sharey=True,layout='constrained')
    for ax,(title,metric,gate) in zip(axes,(
            ('60-second survival','survival_rate',.90),
            ('Vehicle collisions','vehicle_collision_rate',.10),
            ('Conflict clearance','avoidance_rate',.65))):
        for mode,offset in (('deterministic',-.10),('stochastic',.10)):
            values=[row['summary'][mode]['summary'][metric] for row in ranking]
            ax.scatter(values,[i+offset for i in range(count)],label=mode.capitalize(),s=20)
        ax.axvline(gate,color='.5',linestyle=':',label='Gameplay target')
        ax.set_title(title)
        ax.set_xlim(-.035,1.035)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(range(count),[row['policy'] for row in ranking])
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=8)
    fig.savefig(output,dpi=145)
    plt.close(fig)


def survival_curves(results, output):
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True,layout='constrained')
    for ax,seconds in zip(axes,(60,120,300)):
        for model,suites in results.items():
            for mode,result in suites[f'full-{seconds}s'].items():
                rows=result['cases']
                x=[0.,*sorted({r['seconds'] for r in rows if r['collision']}),seconds]
                y=[sum(not r['collision'] or r['seconds']>time for r in rows)/len(rows) for time in x]
                ax.step(x,y,where='post',label=f'{model} · {mode}',linestyle='-' if mode=='deterministic' else '--')
        ax.set_title(f'{seconds} seconds')
        ax.set_xlabel('Elapsed seconds')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Share still driving')
    axes[0].set_ylim(0,1.02)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[-1].legend(fontsize=8)
    fig.savefig(output,dpi=145)
    plt.close(fig)


def plot_recovery(progress, output):
    checks=progress['validation']
    x=[row['decisions'] for row in checks]
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for name,key in (('Deterministic','summary'),('Sampled','sampled')):
        summaries=[row[key] if key=='summary' else row[key]['summary'] for row in checks]
        axes[0,0].plot(x,[m['success_rate'] for m in summaries],marker='o',label=name)
        axes[0,1].plot(x,[m['clean']/m['episodes'] for m in summaries],marker='o',label=name)
    for cause in checks[0]['summary']['by_cause']:
        axes[1,0].plot(x,[row['summary']['by_cause'][cause]['success_rate'] for row in checks],marker='o',label=cause)
    updates=progress['optimization']
    for key in ('policy_loss','value_loss','approx_kl'):
        axes[1,1].plot([row['decisions'] for row in updates],[row[key] for row in updates],label=key)
    axes[0,0].axhline(.90,ls=':',color='.45')
    axes[1,0].axhline(.80,ls=':',color='.45')
    for ax,title in zip(axes.flat,('Recovery success','Clean escapes','Deterministic success by cause','Optimizer')):
        ax.set(title=title,xlabel='Decisions')
        if ax is not axes[1,1]:
            ax.set_ylim(0,1.04)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)
    fig.savefig(output,dpi=145)
    plt.close(fig)


def recovery_performance(matched, recovery, output):
    from collections import Counter
    from rl.behavior import RECOVERY_CAUSES
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    grouped=[(model,mode) for model in matched for mode in ('deterministic','stochastic')]
    durations=(60,120,300)
    for index,(model,mode) in enumerate(grouped):
        label=f'{model} · {mode}'
        color=f'C{index}'
        offset=(index-1.5)*.17
        rows=[[r for r in matched[model][f'full-{seconds}s'][mode]['cases']] for seconds in durations]
        counts=Counter(r['motion_analysis']['reverse_maneuvers'] for horizon in rows for r in horizon)
        support=range(max(counts)+1)
        axes[0,0].plot(support,[counts[k]/sum(counts.values()) for k in support],marker='o',label=label,color=color)
        for ax,metric in ((axes[0,1],'reverse_maneuvers'),(axes[0,2],'stuck_events')):
            rate=[60*sum(r['motion_analysis'][metric] for r in horizon)/sum(r['seconds'] for r in horizon) for horizon in rows]
            ax.bar([i+offset for i in range(len(durations))],rate,.16,label=label,color=color)
            ax.set_xticks(range(len(durations)),[f'{n}s' for n in durations])
        post=[r for batch in recovery[model][mode].values() for r in batch['cases']]
        cause_groups=[[r for r in post if r['behavior']==cause] for cause in RECOVERY_CAUSES]
        axes[1,0].barh([i+offset for i in range(len(cause_groups))],
                       [sum(r['recovered'] for r in g)/len(g) for g in cause_groups],.16,label=label,color=color)
        times=sorted(r['recovery_seconds'] for r in post if r['recovered'])
        axes[1,1].step([0.,*times,12.],[0.,*[i/len(post) for i in range(1,len(times)+1)],len(times)/len(post)],
                       where='post',label=label,color=color)
        values=[sum(r['recovered'] for r in post)/len(post),
                sum(r['recovered'] and not r['additional_contacts'] for r in post)/len(post)]
        axes[1,2].bar([offset,1+offset],values,.16,label=label,color=color)
    axes[0,0].set_title('Reverse maneuvers per gameplay episode')
    axes[0,0].set_xlabel('Continuous maneuvers')
    axes[0,0].set_ylabel('Fraction of episodes')
    axes[0,1].set_title('Reverse maneuvers per minute')
    axes[0,2].set_title('Detected obstructions per minute')
    axes[1,0].set_title('Post-contact recovery by cause')
    axes[1,0].set_yticks(range(len(RECOVERY_CAUSES)),list(RECOVERY_CAUSES))
    axes[1,0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[1,1].set_title('Time to post-contact recovery')
    axes[1,1].set_xlabel('Seconds since contact')
    axes[1,1].set_ylabel('Share of setups recovered')
    axes[1,2].set_title('Recovery and clean recovery')
    axes[1,2].set_xticks((0,1),('Recovered','No extra contacts'))
    for ax in (axes[0,0],axes[1,1],axes[1,2]):
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    for ax in axes.flat:
        ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=7)
    fig.savefig(output,dpi=145)
    plt.close(fig)


def encounter_plot(checks,history,output):
    if not checks:
        return
    focus='success_rate' in checks[0]['summary']
    x=[row['decisions'] for row in checks]
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    metrics=('success_rate','timeout_rate','collision_rate') if focus else ('survival_rate','collision_rate','avoidance_rate')
    for key in metrics:
        axes[0,0].plot(x,[row['summary'].get(key) for row in checks],marker='o',label=key)
    axes[0,0].set_title('Conflict outcomes' if focus else 'Survival and verified clearance')
    for key in ('closing_decision_fraction','focus_decision_fraction') if focus else ('closing_decision_fraction','with_encounter'):
        axes[0,1].plot(x,[row['summary'].get(key) for row in checks],marker='o',label=key)
    if history:
        decisions=[r['cumulative_decisions'] for r in history]
        for key in ('closing_decisions','focus_decisions') if focus else ('closing_decisions',):
            if key in history[0]:
                windows=(history[max(0,i-19):i+1] for i in range(len(history)))
                axes[0,1].plot(decisions,[sum(r[key] for r in w)/sum(r['decisions'] for r in w) for w in windows],
                               alpha=.55,label=key+' · training')
    axes[0,1].set_title('Encounter exposure')
    for key in ('median_moving','median_latter_moving','parking_rate','local_rate'):
        axes[1,0].plot(x,[row['summary'].get(key) for row in checks],marker='o',label=key)
    axes[1,0].set_title('Driving activity')
    for key in ('survival_rate','median_latter_moving','parking_rate','local_rate'):
        axes[1,1].plot(x,[row['retention'][0]['summary'].get(key) if row.get('retention') else None
                         for row in checks],marker='o',label=key)
    axes[1,1].set_title('Traffic-free skill retention')
    for ax in axes.flat:
        ax.set_xlabel('Decisions')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(output,dpi=145)
    plt.close(fig)


def obstacle_plot(checks,output):
    rows=[r for r in checks if 'diagnostic' in r]
    x=[r['decisions'] for r in rows]
    summaries=[r['diagnostic']['summary'] for r in rows]
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax,title,metrics in (
        (axes[0,0],'Where the first control response occurred',('reaction_distance',)),
        (axes[0,1],'Seconds from first closing risk and remaining TTC',('reaction_delay','reaction_ttc')),
        (axes[1,0],'Single-obstacle exposure and outcome',('with_encounter','avoidance_rate','pass_or_detour_rate','survival_rate')),
        (axes[1,1],'Confirmed maneuvers and measured responses',('genuine_passes','traffic_detours','reaction_count')),
    ):
        for metric in metrics:
            ax.plot(x,[m.get(metric) for m in summaries],marker='o',label=metric)
        ax.set_title(title)
        ax.set_xlabel('Training decisions')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(output,dpi=145)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--gameplay-compare',type=Path,nargs='*',help='plot mixed PPO validation, optionally with additional runs')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.gameplay_compare is None:
        plot(args.run,args.output)
    else:
        gameplay_plot([args.run,*args.gameplay_compare],args.output)


if __name__=='__main__':
    main()
