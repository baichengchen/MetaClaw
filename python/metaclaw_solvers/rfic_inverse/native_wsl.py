"""Minimal local WSL transport for the same isolated native worker protocol.

No service, distro, or unrelated process is stopped. File access is constrained
to absolute Linux paths exposed by the selected running distribution.
"""
from pathlib import Path, PurePosixPath
import os
import shutil
import subprocess
from types import SimpleNamespace


class _Channel:
    def __init__(self, process, timeout):
        self.process=process;self.timeout=timeout

    def exit_status_ready(self):
        return self.process.poll() is not None

    def recv_exit_status(self):
        return self.process.wait(timeout=self.timeout)


class _Output:
    def __init__(self, stream, channel):
        self.stream=stream;self.channel=channel

    def read(self):
        return self.stream.read()


class WslFiles:
    def __init__(self, distro):
        self.distro=distro

    def path(self, value):
        path=PurePosixPath(value)
        if not path.is_absolute() or '..' in path.parts:
            raise ValueError('Absolute traversal-free WSL path required')
        # Construct the complete server/share before Path parsing; a server-only
        # prefix is otherwise normalized into a local rooted Windows path.
        return Path('//wsl.localhost/'+self.distro+'/')/Path(*path.parts[1:])

    def mkdir(self, value):
        self.path(value).mkdir()

    def open(self, value, mode):
        return self.path(value).open(mode)

    def put(self, local, remote):
        shutil.copyfile(local,self.path(remote))

    def get(self, remote, local, callback=None):
        source=self.path(remote);size=source.stat().st_size;copied=0
        with source.open('rb') as reader,Path(local).open('wb') as writer:
            while block:=reader.read(2**20):
                writer.write(block);copied+=len(block)
                if callback:callback(copied,size)

    def listdir_attr(self, folder):
        return [SimpleNamespace(filename=p.name,st_mode=p.stat().st_mode,st_size=p.stat().st_size)
                for p in self.path(folder).iterdir()]

    def close(self):
        pass


class WslClient:
    def __init__(self, distro):
        if os.name!='nt':raise RuntimeError('The local WSL transport requires the admitted Windows host')
        if not isinstance(distro,str) or not distro or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-' for c in distro):
            raise ValueError('Concrete WSL distribution name required')
        self.distro=distro

    def open_sftp(self):
        return WslFiles(self.distro)

    def exec_command(self, command, timeout):
        process=subprocess.Popen(['wsl.exe','--distribution',self.distro,'--exec','sh','-lc',command],
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW)
        channel=_Channel(process,timeout)
        return None,_Output(process.stdout,channel),_Output(process.stderr,channel)

    def close(self):
        pass
