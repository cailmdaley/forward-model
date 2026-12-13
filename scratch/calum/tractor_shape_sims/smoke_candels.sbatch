#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/candels/smoke_%j.log
# two four-band truths at res 1 and 4, multi and mono
cd ~/research/tractor-shape-sims
T=${1:-/scratch/cmurray/tractor_sims/candels/truth_sf}
O=/scratch/cmurray/tractor_sims/candels/smoke
rm -f ${O}_*.jsonl
for m in multi mono; do
  F=""; [ $m = mono ] && F=--mono
  ./apptainer.sh run_real.py --truth $T --out ${O}_$m.jsonl --brick 0267p062 --res 1.0 4.0 --snr 120 --noise 2 --procs 4 --limit 2 $F 2>&1 | grep -v -E "Saturmap|Satmap"
done
./apptainer.sh -c "
import json, numpy as np
for m in ('multi', 'mono'):
  for l in open('${O}_' + m + '.jsonl'):
    d = json.loads(l)
    if 'error' in d: print(d['error'][-1500:]); continue
    nodes = np.array(d['nodes'])
    s = m + ' ident %d res %.1f type %s e1g %.3f eps0 %.3f rh_check %.3f snr2 %s t %.0f' % (d['ident'], d['res'], d['noiseless']['type'], d['noiseless'].get('e1g', np.nan), d['eps0'], d['r_half_check'], {k: round(v, 2) for k, v in d['snr2_band'].items()}, d['t_total'])
    if 'K' in d:
        K = np.array(d['K']); k = 0.5*(K[:,0,0]+K[:,1,1])
        s += ' Rtot %.3f aK %.3f' % (k.sum(), np.exp((k*np.log(nodes)).sum()/k.sum()))
    print(s)
"
