"""[AML project] Run many configs on several GPUs, one run per GPU at a time.

Start it INSIDE tmux so it survives SSH / VS Code disconnects (tools/start_queue.sh does that):
    tools/start_queue.sh <queue_name> <gpu ids...> -- <config.yml ...>

Behaviour
  * One worker per GPU; each worker takes the next config from the shared list.
  * Before starting a run, the worker waits until its GPU is free (< 2 GB used), because the
    machine is shared.
  * A config whose run folder already has results.json is skipped, so the queue can simply be
    started again after a crash or reboot.
  * Progress is written to ../logs/queue_<name>.txt (one line per start / finish).
"""
import argparse, datetime, os, subprocess, threading, time
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(os.path.dirname(ROOT), 'logs')


def gpu_used_mb(gpu):
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '-i', str(gpu)],
                         capture_output=True, text=True).stdout.strip()
    return float(out) if out else 1e9


def done(cfg_path):
    with open(cfg_path) as f:
        c = yaml.safe_load(f)
    return os.path.exists(os.path.join(c['output_root'], c['run_name'], 'results.json'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--gpus', type=int, nargs='+', required=True)
    ap.add_argument('--configs', nargs='+', required=True)
    a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    status = os.path.join(LOGS, f'queue_{a.name}.txt')
    lock = threading.Lock()
    todo = [os.path.abspath(c) for c in a.configs]

    def log(msg):
        line = f'[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
        with lock:
            with open(status, 'a') as f:
                f.write(line + '\n')
        print(line, flush=True)

    def worker(gpu):
        while True:
            with lock:
                if not todo:
                    return
                cfg = todo.pop(0)
            name = os.path.basename(cfg)[:-4]
            if done(cfg):
                log(f'SKIP (already has results.json) {name}')
                continue
            while gpu_used_mb(gpu) > 2000:
                time.sleep(60)
            log(f'START gpu={gpu} {name}')
            t0 = time.time()
            rc = subprocess.run(['bash', os.path.join(HERE, 'launch.sh'), str(gpu), cfg]).returncode
            ok = rc == 0 and done(cfg)
            log(f'{"DONE" if ok else "FAILED"} gpu={gpu} {name} rc={rc} hours={(time.time() - t0) / 3600:.2f}')

    log(f'queue {a.name}: {len(todo)} configs on GPUs {a.gpus}')
    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus]
    for i, t in enumerate(threads):
        t.start()
        time.sleep(20 if i < len(threads) - 1 else 0)   # stagger start-up (data loading)
    for t in threads:
        t.join()
    log(f'queue {a.name}: ALL FINISHED')


if __name__ == '__main__':
    main()
