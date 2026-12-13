#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/smoke_real_%j.log
# synthetic exp disc (ident 0) through the real-galaxy path, against the analytic exp_q50 kernel
cd ~/research/tractor-shape-sims
T=${1:-/project/6001537/cmurray/tractor_sims/cosmos/truth_synth}
rm -f /scratch/cmurray/tractor_sims/runs/smoke_real.jsonl
./apptainer.sh run_real.py --truth $T --out /scratch/cmurray/tractor_sims/runs/smoke_real.jsonl --brick 0267p062 --res 1.0 4.0 --snr 120 --noise 2 --procs 2 2>&1 | grep -v -E "Saturmap|Satmap"
./apptainer.sh -c "
import json, numpy as np
for l in open('/scratch/cmurray/tractor_sims/runs/smoke_real.jsonl'):
    d = json.loads(l)
    if 'error' in d: print(d['error'][-1500:]); continue
    K = np.array(d['K']); k = 0.5*(K[:,0,0]+K[:,1,1]); nodes = np.array(d['nodes'])
    print('ident', d['ident'], 'res', d['res'], 'type', d['noiseless']['type'], 'e1g %.4f' % d['noiseless']['e1g'], 'eps0 %.4f' % d['eps0'],
          'Rtot %.3f aK %.3f' % (k.sum(), np.exp((k*np.log(nodes)).sum()/k.sum())), 'rh_check %.3f' % d['r_half_check'],
          'offdiag', np.round(K.sum(0), 3).tolist(), 't %.0f' % d['t_total'])
    print('  k', np.round(k, 3).tolist())
    for r in d['noisy']:
        c = 'e1g' if r['dir'] == 0 else 'e2g'
        print('  noisy', r['0']['type'], 'resp %.3f' % ((r['p'][c]-r['m'][c])/0.1))
"
