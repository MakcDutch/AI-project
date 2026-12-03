"""Owned native Transport reader; original protobuf bytes over a bounded pipe."""
import fcntl
import hashlib
import os
from pathlib import Path
import shlex
import struct
import subprocess
import threading
import time

PROJECT = Path(__file__).resolve().parents[2]
MAX_MESSAGE_BYTES = 80*1024*1024


def build_reader():
    source = PROJECT / 'simulation/native/rgb_reader.cpp'
    output = PROJECT / 'outputs/simulation/native'
    output.mkdir(parents=True, exist_ok=True)
    executable, stamp = output/'rgb_reader', output/'rgb_reader.sha256'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with (output/'build.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not executable.is_file() or not stamp.is_file() or stamp.read_text()!=digest:
            flags = shlex.split(subprocess.check_output(
                ['pkg-config','--cflags','--libs','gz-transport13','gz-msgs10'],text=True))
            subprocess.run(['g++','-std=c++17','-O2',str(source),'-o',str(executable),*flags],check=True)
            stamp.write_text(digest)
    return executable


def read_exact(stream, length):
    data = bytearray()
    while len(data)<length:
        chunk = stream.read(length-len(data))
        if not chunk:
            raise EOFError('native Gazebo reader pipe closed')
        data.extend(chunk)
    return bytes(data)


class NativeCameraReader:
    def __init__(self, topics, receive, fail):
        self.receive, self.fail = receive, fail
        self.closed = False
        self.dropped = 0
        executable = build_reader()
        self.log = (executable.parent/'reader.log').open('ab')
        self.process = subprocess.Popen([str(executable),*topics,str(os.getpid())],stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,stderr=self.log,start_new_session=True)
        self.thread = threading.Thread(target=self._read,daemon=True,name='native-gazebo-rgb')
        self.thread.start()

    def _read(self):
        try:
            while not self.closed:
                tag, length, self.dropped, received_ns = struct.unpack('!BIQQ',read_exact(self.process.stdout,21))
                if tag not in (1,2,3) or not 0<length<=MAX_MESSAGE_BYTES:
                    raise ValueError('invalid native Gazebo IPC header')
                received = received_ns/1e9
                if not 0<received<=time.monotonic():
                    raise ValueError('native reader does not share the host monotonic clock')
                self.receive(tag,read_exact(self.process.stdout,length),received)
        except Exception as exc:
            if not self.closed:
                self.fail(f'native RGB transport failed: {exc}')

    def close(self):
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        self.thread.join(timeout=2)
        self.process.stdout.close()
        self.log.close()
