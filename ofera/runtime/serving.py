"""Shared Unity framing and model selection for single and comparison servers."""
import argparse
import json
import logging
import math
import select
import socket
import struct
import time

LOG = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 1024 * 1024
SOCKET_POLL_INTERVAL = 0.25


def wait_for_readable(connection, timeout):
    # Short waits let Windows deliver Ctrl+C while the client is idle.
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        readable, _, _ = select.select([connection], [], [], min(SOCKET_POLL_INTERVAL, remaining))
        if readable:
            return
    raise socket.timeout('Client read timed out')


def receive_exact(connection, count, *, timeout=None):
    result = bytearray()
    while len(result) < count:
        if timeout is not None:
            wait_for_readable(connection, timeout)
        chunk = connection.recv(count - len(result))
        if not chunk:
            raise EOFError('Client disconnected')
        result.extend(chunk)
    return bytes(result)


def receive_message(connection, *, timeout=None):
    length, = struct.unpack('>I', receive_exact(connection, 4, timeout=timeout))
    if not 0 < length <= MAX_REQUEST_BYTES:
        raise ValueError('Invalid request length')
    message = json.loads(receive_exact(connection, length, timeout=timeout).decode('utf-8'))
    if not isinstance(message, dict):
        raise ValueError('Request must be a JSON object')
    return message


def send_message(connection, payload):
    connection.sendall(struct.pack('>I', len(payload)) + payload)


def make_init_payload(runtime):
    import numpy as np
    def array(value):
        return value.detach().cpu().numpy()
    xyz, rotation, scale = (array(v) for v in (runtime.xyz, runtime.rotation, runtime.scale))
    sh = np.concatenate([array(runtime.features_dc).reshape(len(xyz), -1),
                         array(runtime.features_rest).reshape(len(xyz), -1)], axis=1)
    expression = array(runtime.flame_exp_param).reshape(-1)
    poses = array(runtime.flame_pose_param)[6:15]
    if expression.shape != (100,):
        raise ValueError('Unity initialization requires 100 FLAME expression parameters')
    prefix = np.concatenate([expression, poses]).astype('<f4').tobytes()
    update_prefix = np.concatenate([expression[:50], poses]).astype('<f4').tobytes()
    initial = np.concatenate([xyz, rotation, scale, array(runtime.opacity), sh], axis=1)
    update = np.concatenate([xyz, rotation, scale], axis=1)
    if initial.shape[1] != 59 or not np.isfinite(initial).all():
        raise ValueError('Invalid initial Gaussian payload')
    return prefix + initial.astype('<f4').tobytes(), update_prefix + update.astype('<f4').tobytes()


def serve_client(connection, models, initial, fallback, *, timeout=None):
    """Keep binary replies for expression packets; control replies are JSON/init."""
    selected = next(iter(models))
    while True:
        message = receive_message(connection, timeout=timeout)
        if 'cmd' in message:
            command = message['cmd']
            if command == 'list':
                reply = {'models': list(models)}
            elif command == 'select' and message.get('model') in models:
                selected = message['model']
                if not message.get('no_init', False):
                    send_message(connection, initial[selected])
                continue
            else:
                reply = {'error': 'unknown_model' if command == 'select' else 'unknown_cmd',
                         'available': list(models)}
            send_message(connection, json.dumps(reply).encode('utf-8'))
            continue
        try:
            if not message or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                  or not math.isfinite(v) for v in message.values()):
                raise ValueError('Blendshape values must be finite numbers')
            payload = models[selected].infer(message)
        except (KeyError, ValueError, RuntimeError):
            LOG.exception('Inference failed for %s; sending the initial pose', selected)
            payload = fallback[selected]
        send_message(connection, payload)


def run_server(models, host='0.0.0.0', port=50051, timeout=30):
    payloads = {name: make_init_payload(model) for name, model in models.items()}
    initial = {name: value[0] for name, value in payloads.items()}
    fallback = {name: value[1] for name, value in payloads.items()}
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((host, port))
            listener.listen(1)
            listener.settimeout(SOCKET_POLL_INTERVAL)
            LOG.info('Listening on %s:%s; models=%s', *listener.getsockname(), ', '.join(models))
            while True:
                try:
                    connection, address = listener.accept()
                except socket.timeout:
                    continue
                with connection:
                    connection.settimeout(timeout)
                    try:
                        serve_client(connection, models, initial, fallback, timeout=timeout)
                    except (EOFError, ConnectionError):
                        LOG.info('Client disconnected: %s', address)
                    except socket.timeout:
                        LOG.info('Client timed out: %s', address)
                    except (OSError, ValueError) as error:
                        LOG.warning('Closing connection %s: %s', address, error)
    except KeyboardInterrupt:
        LOG.info('Server stopped')


def main(comparison=False):
    parser = argparse.ArgumentParser(description='OFERA comparison server' if comparison else 'OFERA single-model server')
    parser.add_argument('--subject', required=True)
    parser.add_argument('--weights', default='weights/mlp', help='EPM model and stats directory')
    parser.add_argument('--linear-weights', help='Linear mapping directory (default: weights/linear)')
    parser.add_argument('--avatar-workspace', required=comparison,
                        help='Subject checkpoint directory for EPM')
    parser.add_argument('--baseline-workspace', required=comparison,
                        help='Subject checkpoint directory for Matrix/Linear and comparison without MiA')
    if not comparison:
        parser.add_argument('--method', choices=('epm', 'matrix', 'linear'), default='epm')
        parser.add_argument('--bda', choices=('on', 'off'), help='EPM only (default: on)')
    parser.add_argument('--avatar-config')
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=50051)
    parser.add_argument('--timeout', type=float, default=300)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('Port must be 1..65535 and timeout must be finite and positive')
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    if comparison:
        variants = [
            ('ours', 'mlp', True, args.avatar_workspace),
            ('non_bda', 'mlp', False, args.avatar_workspace),
            ('non_mia', 'mlp', True, args.baseline_workspace),
            ('non_mia_non_bda', 'mlp', False, args.baseline_workspace),
            ('mp2flame', 'mp2flame', False, args.baseline_workspace),
            ('mat', 'mat', False, args.baseline_workspace),
        ]
    elif args.method == 'epm':
        if not args.avatar_workspace or args.baseline_workspace or args.linear_weights:
            parser.error('EPM requires --avatar-workspace; --baseline-workspace and --linear-weights apply to baselines')
        variants = [('epm', 'mlp', args.bda != 'off', args.avatar_workspace)]
    else:
        if not args.baseline_workspace or args.avatar_workspace:
            parser.error(f'{args.method} requires --baseline-workspace in place of --avatar-workspace')
        if args.bda == 'on':
            parser.error(f'{args.method} requires BDA off')
        if args.method == 'matrix' and args.linear_weights:
            parser.error('--linear-weights applies only to Linear')
        kind = {'matrix': 'mat', 'linear': 'mp2flame'}[args.method]
        variants = [(args.method, kind, False, args.baseline_workspace)]
    for directory in dict.fromkeys(workspace for _, _, _, workspace in variants):
        for relative in ('identity_dict.pkl', 'checkpoints_fullhead/fullhead.pth'):
            if not (root / directory / relative).is_file():
                parser.error(f'Avatar workspace is missing {relative}: {directory}')
    logging.basicConfig(level=logging.INFO)
    LOG.info('Initializing models: %s', ', '.join(name for name, _, _, _ in variants))
    from ofera.runtime.inference import Infer
    models = {}
    for name, kind, bda, workspace in variants:
        options = {'linear_weights': args.linear_weights} if kind == 'mp2flame' and args.linear_weights else {}
        models[name] = Infer(weights_path=args.weights, subject_name=args.subject, infer_type=kind,
                             blendshape_alignment=bda, avatar_workspace=workspace,
                             avatar_config=args.avatar_config, **options)
    run_server(models, args.host, args.port, args.timeout)
