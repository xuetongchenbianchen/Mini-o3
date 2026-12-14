"""Prepare and submit a Mini-o3 ACP job with a native object storage mount."""

import argparse
import base64
import configparser
from datetime import datetime, timezone
from email.utils import formatdate
from hashlib import sha256
import hmac
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.parse import quote, urlencode


AOSS_MOUNT = {
    'type': 'PV_AOSS',
    'name': 'chenb_save',
    'endpoint': 'https://aoss-internal.cn-sh-01g.sensecoreapi-oss.cn',
    'mount_path': '/data',
}
AOSS_PROFILE = 'chenb-aoss'


def job_config(args):
    afs_mounts = []
    for entry in args.storage_mount.split(','):
        volume, _, mount_path = entry.partition(':')
        volume_id, _, subdir = volume.partition('/')
        if not volume_id or not mount_path.startswith('/') or mount_path.rstrip('/') == AOSS_MOUNT['mount_path']:
            raise ValueError(f'Invalid AFS mount {entry!r}. /data is assigned to AOSS')
        afs_mounts.append({'type': 'PV_AFS', 'id': volume_id, 'mount_path': mount_path,
                           'subdir': '/' + subdir if subdir else '', 'zone': args.az})
    return {
        'name': 'pt-' + sha256(f'{args.workspace_name}/{args.output.resolve()}'.encode()).hexdigest()[:32],
        'display_name': args.job_name,
        'framework': 'PYTORCH_DDP' if args.worker_nodes > 1 else 'PYTORCH',
        'roles': [{
            'name': 'Worker',
            'resource_spec': [{'name': args.worker_spec}],
            'total_replicas': args.worker_nodes,
            'image_path': args.container_image_url,
            'startup_script': args.command,
        }],
        'mount': [*afs_mounts, {**AOSS_MOUNT, 'zone': args.az}],
        'scheduling': {'priority': args.priority, 'quota_type': args.quota_type.upper()},
        'resource_pool': {'name': args.aec2_name, 'zone': args.az, 'vpc_id': args.vpc_id},
    }


def credentials():
    sco_dir = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config')) / 'sco'
    sco_profile = (sco_dir / 'active_profile').read_text().strip()
    sco = tomllib.loads((sco_dir / 'profiles' / f'{sco_profile}.toml').read_text())
    aws_file = os.environ.get('AWS_SHARED_CREDENTIALS_FILE', str(Path.home() / '.aws' / 'credentials'))
    aws = configparser.RawConfigParser()
    aws.read(Path(aws_file).expanduser())
    aoss = aws[AOSS_PROFILE] if AOSS_PROFILE in aws else {}
    if not aoss.get('aws_access_key_id') or not aoss.get('aws_secret_access_key'):
        raise ValueError(f'AOSS credentials are missing from profile {AOSS_PROFILE!r} in {aws_file}')
    return sco, aoss


def submit(args, job, query):
    sco, aoss = credentials()
    command = [args.sco, 'srm', 'resources', 'list', '--format=json',
               f'--filter=resource_type="compute.workspace.v1.instance" AND name={json.dumps(args.workspace_name)}']
    environment = {key: value for key, value in os.environ.items()
                   if key.lower() not in {'http_proxy', 'https_proxy', 'all_proxy'}}
    workspaces = json.loads(subprocess.check_output(command, env=environment, timeout=30))
    if len(workspaces) != 1:
        raise ValueError(f'Expected one ACP workspace named {args.workspace_name!r}, found {len(workspaces)}')
    workspace = workspaces[0]
    region = workspace['region']
    if not re.fullmatch(r'cn-[a-z]+-[0-9]{2}', region):
        raise ValueError(f'Unrecognized SenseCore region {region!r}')
    subscription, group, zone = (quote(workspace[key], safe='') for key in
                                  ('subscription_name', 'resource_group_name', 'zone'))
    host = f'aec2.{region}.sensecoreapi.cn'
    path = (f'/compute/acp/data/v2/subscriptions/{subscription}/resourceGroups/{group}'
            f'/zones/{zone}/workspaces/{quote(args.workspace_name, safe="")}/trainingJobs?{urlencode(query)}')
    job['mount'][-1]['metadata'] = {'items': [
        {'key': 'access_key', 'value': aoss['aws_access_key_id']},
        {'key': 'secret_key', 'value': aoss['aws_secret_access_key']},
    ]}
    date = formatdate(usegmt=True)
    canonical = f'date: {date}\nhost: {host}\n@request-target: post {path}'
    signature = base64.b64encode(hmac.digest(sco['access_key_secret'].encode(), canonical.encode(), 'sha256')).decode()
    authorization = (f'hmac accesskey="{sco["access_key_id"]}", algorithm="hmac-sha256", '
                     f'headers="date host @request-target", signature="{signature}"')
    connection = HTTPSConnection(host, timeout=30)
    try:
        connection.request('POST', path, json.dumps(job), headers={
            'Date': date, 'X-Date': date, 'Authorization': authorization, 'Content-Type': 'application/json',
        })
        with connection.getresponse() as response:
            if response.status >= 300:
                request_id = response.getheader('x-request-id')
                raise ValueError(f'ACP API rejected {job["name"]} (HTTP {response.status}, request ID {request_id})')
            name = json.load(response)['name']
    finally:
        connection.close()
    print(f'job {name} submitted successfully')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sco', required=True)
    parser.add_argument('--storage-volume-name', required=True)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('sco_args', nargs=argparse.REMAINDER)
    options = parser.parse_args()
    legacy_args = options.sco_args[1:]
    parser = argparse.ArgumentParser()
    for flag in ('workspace-name', 'aec2-name', 'job-name', 'container-image-url', 'training-framework',
                 'worker-spec', 'priority', 'storage-mount', 'az', 'vpc-id', 'command'):
        parser.add_argument(f'--{flag}', required=True)
    parser.add_argument('--worker-nodes', type=int, required=True)
    parser.add_argument('--quota-type', choices=('reserved', 'spot'), required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args(legacy_args[3:], namespace=options)
    try:
        job = job_config(args)
        query = {'training_job_name': job['name'], 'enable_queuing': str(args.wait).lower()}
        submission = {
            'created_at': datetime.now(timezone.utc).isoformat(), 'container_name': 'vllm',
            'storage_volume_name': args.storage_volume_name, 'storage_directory': '/',
            'command': [args.sco, *legacy_args], 'api_request': job, 'api_query': query,
            'aoss_credentials_profile': AOSS_PROFILE,
        }
        (args.output / 'submission.json').write_text(json.dumps(submission, indent=2) + '\n')
        if args.submit:
            submit(args, job, query)
    except (KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f'ACP submission failed: {error}') from None


if __name__ == '__main__':
    main()
