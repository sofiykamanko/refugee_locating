import sys, json, time
from pathlib import Path
import yaml
from refugee_sim.simulation import load_config, expand, run_key, make_truth, run_simulation
cfg_path, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
config = load_config(cfg_path)
folder = Path(config['results_dir']) / config['name']; folder.mkdir(parents=True, exist_ok=True)
start=time.time(); truths={}; i=0
for point in expand(config):
    tkey = json.dumps(point['truth'], sort_keys=True)
    for seed in point['seeds']:
        i+=1
        if i % n != k: continue
        key = run_key(point, seed)
        if (folder/f'{key}.csv').exists(): continue
        if tkey not in truths: truths[tkey]=make_truth(point)
        df=run_simulation(point, seed, truths[tkey])
        df.to_csv(folder/f'{key}.tmp', index=False); (folder/f'{key}.tmp').rename(folder/f'{key}.csv')
        (folder/f'{key}.yaml').write_text(yaml.safe_dump({**point,'seed':seed}, sort_keys=False))
        print(f'{time.time()-start:6.0f}s {key}', flush=True)
