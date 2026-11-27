"""Collect data over many sim launches, each with new random clues.

    ros2 run controller_pkg collect_rounds --rounds 10 --samples 40

Each round: start `data_collection.launch.py` (new random clue text on every
board, signs at new random spots) -> wait for it to load -> run
auto_collector -> shut the sim down. Images for round N go to
<out>/round_NN_<time>/ with their own labels.csv and clues.csv.

Do not run another copy of the sim at the same time.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from controller_pkg.data_collection.common import DEFAULT_OUT_DIR


def sim_ready():
    try:
        out = subprocess.run(['gz', 'model', '-m', 'sign_7', '-p'],
                             capture_output=True, text=True, timeout=10)
        return 'XYZ' in out.stdout
    except subprocess.TimeoutExpired:
        return False


def kill_leftover_gz():
    """Kill any `gz sim` process left behind (it sometimes ignores SIGINT)."""
    me = os.getpid()
    for pid in os.listdir('/proc'):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            cmd = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        if len(cmd) > 1 and cmd[0].endswith(b'gz') and cmd[1] == b'sim':
            try:
                os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    kill_leftover_gz()
    time.sleep(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--rounds', type=int, default=10)
    ap.add_argument('--samples', type=int, default=40,
                    help='images per sign per round')
    ap.add_argument('--out', default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for r in range(1, args.rounds + 1):
        name = f'round_{r:02d}_{time.strftime("%H%M%S")}'
        log = open(out / f'{name}_sim.log', 'w')
        print(f'=== Round {r}/{args.rounds}: launching sim', flush=True)
        sim = subprocess.Popen(
            ['ros2', 'launch', 'controller_pkg', 'data_collection.launch.py'],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.time() + 180
            while not sim_ready():
                if time.time() > deadline or sim.poll() is not None:
                    raise RuntimeError('sim did not start')
                time.sleep(2)
            time.sleep(5)  # let the robot and bridge finish starting
            print(f'=== Round {r}: collecting -> {out / name}', flush=True)
            rc = subprocess.call(
                ['ros2', 'run', 'controller_pkg', 'auto_collector',
                 '--ros-args', '-p', f'out_dir:={out}',
                 '-p', f'run_name:={name}',
                 '-p', f'samples_per_sign:={args.samples}'])
            if rc != 0:
                print(f'=== Round {r}: collector exited with {rc} '
                      '(images saved so far are kept)', flush=True)
        except RuntimeError as e:
            print(f'=== Round {r}: {e}, see {log.name}', flush=True)
        except KeyboardInterrupt:
            stop(sim)
            return 1
        finally:
            stop(sim)
            log.close()
    print('=== All rounds done', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
