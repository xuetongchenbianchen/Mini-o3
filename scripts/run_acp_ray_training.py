"""Join the ACP workers to one Ray cluster and run one trainer on the head."""

import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import ray


def publish(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(value + '\n')
    temporary.replace(path)


def wait_for(predicate, description, deadline, process=None):
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f'Ray exited with code {process.returncode} while waiting for {description}')
        if result := predicate():
            return result
        time.sleep(2)
    raise TimeoutError(f'Timed out waiting for {description}')


def port_is_open(ip, port):
    try:
        with socket.create_connection((ip, port), timeout=2):
            return True
    except OSError:
        return False


def live_gpu_nodes(nodes, gpus):
    live = [node for node in ray.nodes() if node['Alive'] and node['Resources'].get('GPU', 0) >= gpus]
    if len(live) == nodes:
        return [{'ip': node['NodeManagerAddress'], 'gpus': node['Resources']['GPU']} for node in live]


def terminate(_signum, _frame):
    raise SystemExit(143)


def main():
    run_dir = Path(sys.argv[1])
    nodes, gpus = map(int, sys.argv[2:4])
    training_args = sys.argv[4:]
    rendezvous = run_dir / 'ray-rendezvous'
    rendezvous.mkdir(exist_ok=True)
    try:
        (rendezvous / 'head').mkdir()
        is_head = True
    except FileExistsError:
        is_head = False

    address_file = rendezvous / 'address'
    result_file = run_dir / 'exit-code'
    deadline = time.monotonic() + 900
    ip = ray.util.get_node_ip_address()
    temp_dir = '/tmp/minio3-ray-' + hashlib.sha256(os.fsencode(run_dir)).hexdigest()[:12]
    ray_env = {**os.environ, 'RAY_TMPDIR': temp_dir}
    command = ['ray', 'start', '--block', f'--node-ip-address={ip}', f'--num-gpus={gpus}']
    server = None
    exit_code = 1
    signal.signal(signal.SIGTERM, terminate)
    try:
        if is_head:
            port = 6379
            address = f'{ip}:{port}'
            server = subprocess.Popen(command + ['--head', f'--port={port}', '--include-dashboard=false',
                                                   f'--temp-dir={temp_dir}'], env=ray_env)
            wait_for(lambda: port_is_open(ip, port), 'the Ray head port', deadline, server)
            ray.init(address=address, log_to_driver=False)
            publish(address_file, address)
            print(f'Ray head {address} waiting for {nodes} nodes with {gpus} GPUs each', flush=True)
            try:
                participants = wait_for(lambda: live_gpu_nodes(nodes, gpus), 'all Ray GPU nodes', deadline, server)
                publish(run_dir / 'ray-cluster.json', json.dumps(participants, indent=2))
            finally:
                ray.shutdown()
            print(f'Ray cluster ready with {nodes * gpus} GPUs. Starting trainer.', flush=True)
            exit_code = subprocess.call(
                ['bash', 'scripts/run_crop_credit_training.sh', *training_args,
                 '--output', str(run_dir), '--nodes', str(nodes), '--gpus', str(gpus)],
                env={**ray_env, 'RAY_ADDRESS': address},
            )
        else:
            wait_for(lambda: address_file.is_file() or result_file.is_file(), 'the Ray head address', deadline)
            if not result_file.is_file():
                address = address_file.read_text().strip()
                print(f'Ray worker {ip} joining {address}', flush=True)
                server = subprocess.Popen(command + [f'--address={address}'], env=ray_env)
                while not result_file.is_file():
                    try:
                        server.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        continue
                    if not result_file.is_file():
                        raise RuntimeError(f'Ray worker exited before training finished with code {server.returncode}')
            exit_code = int(result_file.read_text())
    finally:
        if is_head:
            publish(result_file, str(exit_code))
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
