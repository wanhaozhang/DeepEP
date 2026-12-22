"""EP32 storage-independent checks. No code path awards M1 based on a single sample."""
import math, statistics, re, hashlib, json, sys, struct
from pathlib import Path
from collections import Counter

IDEAL = 4.932501504
PLAN = 'd051c0740e5e571701f9a7690f088912095a2b0a424df148e7f8ab14092d074f'
ROUTE = '6f80711cf8074b2adf8fdda56ec79b68b2e8196e14bfd50ec0fbac214208e1a8'
DW = {'dw1','dw2','shared_dw1','shared_dw2'}
OUT = DW | {'y','dx','dtopk_weights','counts'}
IN = {'x','ids','p','dy','w1','w2','shared_w1','shared_w2'}
FLAGS = dict(flexbal_pipeline_masks=[31,15],flexbal_forward_transport_flags=14839,flexbal_backward_transport_flags=2494980)
CONFIG = dict(seq=4096, hidden=3584, ffn=1792, topk=8, expert_per_rank=8, seed=20260825,
    warmup=5,loops=30,routing_mode='imbalanced',flexbal=True,flexbal_fixed_owner=False,
    flexbal_cost_ns=None,flexbal_owner_push=False,flexbal_proportional=True,flexbal_planner='device',
    flexbal_locality_quota=False,fuse_shared_and_redispatch=True,compare_fixed_dw=True,
    weight_quant='2d',routed_master_dtype='bf16',weight_grad_dtype='fp32',weight_grad_out=True,
    data_profile='random',routed_scaling_factor=1.0,save_gmm1_output='bf16',save_dispatched_x=False,
    dispatch_bf16=False,shared_expert='fused',shared_precision='mxfp8',shared_backward='fused',
    shared_activation='swiglu',save_shared_gate_up=True,shared_gmm1_save_type='bf16',framework_rebuild=False,
    swiglu_limit=10,max_recv_tokens=36864,topk_weight_dtype='bf16',topk_weight_values='bf16-rounded',
    skip=None,timer=False,reverse_check=False,microbatches=0)
def require(ok, why):
    if not ok: raise ValueError(why)
def hashes(d,keys):
    return set(d)==keys and all(re.fullmatch('[0-9a-f]{64}',v) for v in d.values())
def stats(seq):
    require(len(seq)==30 and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in seq),'invalid timing')
    return dict(p50=statistics.median(seq),p95=sorted(seq)[28])
def validate_report(doc,kind,historical=False):
    require(kind in ('kernel','event','timer'),'scope')
    rows=sorted(doc['ranks'],key=lambda r:r['rank'])
    require(doc['ep']==32 and [r['rank'] for r in rows]==list(range(32)), 'ranks')
    cfg=doc['config']
    expected=dict(CONFIG,kernel_benchmark=None if kind=='event' else 'device')
    if kind=='timer':
        expected.update(timer=True,skip='performance')
    for k,v in expected.items():
        require(k in cfg and cfg[k]==v,k)
    if not historical:
        require(doc['passed'] is True, 'driver failed')
        for k in ('forward_dispatch','forward_combine','backward_redispatch','backward_dispatch','backward_combine'):
            require(cfg[k]=='udma',k)
    require(not historical or kind=='kernel','archive scope')
    worst={}
    for r in rows:
        rank=r['rank']
        require(r['plan_digest']==PLAN and r['udma_stages']==31,'plan/UDMA')
        require(r['launch_flags']==FLAGS, 'effective flags')
        require(r['weight_grad_dtypes']==dict.fromkeys(DW,'torch.float32'),'dW dtype')
        require(set(r['bitwise_equal'])==OUT and all(v is True for v in r['bitwise_equal'].values()),'bitwise')
        require(hashes(r['output_sha256'],OUT),'output hashes')
        if not historical:
            require(r['outputs_finite'] is True and r['route_sha256']==ROUTE,'input or finite')
            require(hashes(r['input_sha256'],IN) and r['timer_build'] is (kind=='timer'),'input hashes or timer')
            require(r['entry_barrier'] in (None,'0') and r['timer_detail'] is False,'timing config')
            require(r['loaded'] and hashes(r['loaded'],set(r['loaded'])),'DSOs')
            require(any(k.endswith('/libmegamoe_kernel.so') for k in r['loaded']),'kernel DSO')
        for k in ('dw1','dw2'):
            fixed=r['fixed_owner_dw'][k]
            require([v['expert'] for v in fixed]==list(range(rank*8,rank*8+8)),'fixed experts')
            for v in fixed:
                require(v['nonfinite']==0 and all(math.isfinite(v[q]) and v[q]>=0 for q in ('max_abs','relative_l2')),'fixed dW')
                for q in ('max_abs','relative_l2'):
                    worst[k+'_'+q]=max(worst.get(k+'_'+q,(-1,-1)),(v[q],v['expert']))
        if kind=='kernel':
            require(r['kernel_alignment']=='device' and 'event_ms' not in r,'kernel alignment')
            for k in ('forward','backward'): stats(r['kernel_ms'][k])
        elif kind=='event':
            require(r['kernel_alignment']=='native_launch_after_rank_barrier','event alignment')
            stats(r['event_ms']['complete'])
        else:
            require(r['timer_exact'] is True and r['entry_exact'] is True and
                    'event_ms' not in r and 'kernel_ms' not in r,'timer mismatch')
    return rows,worst
def reduce_report(doc,kind='kernel',historical=False):
    require(kind in ('kernel','event'),'performance scope')
    rows,worst=validate_report(doc,kind,historical)
    def select_rounds(series):
        result=[]
        for position in (15,16,29):
            i=sorted(range(30),key=series.__getitem__)[position-1]
            raw=[]
            for r in rows:
                times=r['event_ms' if kind=='event' else 'kernel_ms']
                f=times['forward'][i] if 'forward' in times else None
                b=times['backward'][i] if 'backward' in times else None
                total=f+b if kind=='kernel' else times['complete'][i]
                raw.append(dict(rank=r['rank'],forward=f,backward=b,total=total))
            raw.sort(key=lambda x:-x['total'])
            result.append(dict(position=position,round_zero_based=i,ms=series[i],
                               ranks=[r for r in raw if r['total']>=raw[1]['total']]))
        return result
    if kind=='event':
        seq=[max(r['event_ms']['complete'][i] for r in rows) for i in range(30)]
        return dict(complete=stats(seq),samples=seq,worst=worst,selected=select_rounds(seq))
    rounds=[]
    for i in range(30):
        f,b=([r['kernel_ms'][k][i] for r in rows] for k in ('forward','backward'))
        a=[x+y for x,y in zip(f,b)]
        top=max(a)
        rounds.append(dict(round=i,forward=max(f),backward=max(b),paired=top,second=sorted(a)[-2],
                           slow=[j for j,x in enumerate(a) if x==top],by_rank=a))
    summary={k:stats([r[k] for r in rounds]) for k in ('forward','backward','paired','second')}
    p=summary['paired']['p50']
    return dict(**summary,paired_us=p*1000,mfu=100*IDEAL/p,gap_ms={t:max(0,p-100*IDEAL/t) for t in (80,85,90)},
                slow=Counter(j for r in rounds for j in r['slow']),worst=worst,rounds=rounds,
                selected=select_rounds([r['paired'] for r in rounds]))

def screen(args):
    if not args:
        for arm,v in json.loads(Path(__file__).with_name('rounds.json').read_bytes()).items():
            k=stats(v['paired_ms'])
            print(arm,'paired',k,'MFU %',100*IDEAL/k['p50'],'event',stats(v['complete_ms']))
        return
    if len(args) not in (2,4):
        raise SystemExit("Expected [A-kernel A-event] S4-kernel S4-event report paths")
    docs=[json.loads(Path(x).read_bytes()) for x in args]
    results=[reduce_report(x,k) for x,k in zip(docs,('kernel','event')*2)]
    baseline=sorted(docs[0]['ranks'],key=lambda r:r['rank'])
    for doc in docs:
        for a,b in zip(baseline,sorted(doc['ranks'],key=lambda r:r['rank']),strict=True):
            for k in ('input_sha256','output_sha256','plan_digest','physical_slot_counts','replica_copies','driver_sha256'):
                require(a[k]==b[k],f"{k} rank {a['rank']}")
            require(b['driver_sha256']=='2c3b404b4b43340e4e7eb3d545719af495f82864ee0ad52cc3136373202c91bc','driver')
    bk,be=results[-2:]
    for label,k,e in zip(('A4','S4')[-len(args)//2:],results[::2],results[1::2],strict=True):
        print(label,{n:k[n] for n in ('forward','backward','paired','mfu')},'event',e['complete'])
    if len(args)==4:
        print('Event checks',{q:be['complete'][q]<=results[1]['complete'][q] for q in ('p50','p95')})
    print('Single batch MFU >=80%',bk['paired']['p50']<=IDEAL/.8)
    table=[v for i,guests in enumerate(baseline[0]['replica_copies'])
           for v in [*range(i*8,i*8+8),*guests]]
    fixture=struct.pack('<512i',*table)
    require(hashlib.sha256(fixture).hexdigest()=='30798f2b823c25042abb041e779904291030a4016f2963fcf76e67968827fc12','placement')
    Path('placement-i32.bin').write_bytes(fixture)

if __name__=='__main__':
    screen(sys.argv[1:])
