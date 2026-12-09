"""Build offline Rust examples used by the R6 diagnostics."""
import json
import os
from pathlib import Path
import shutil
import subprocess


def build_example(repo, name, *, cuda=False):
    cargo = shutil.which('cargo') or str(Path.home()/'.cargo'/'bin'/('cargo.exe' if os.name == 'nt' else 'cargo'))
    environment = os.environ.copy()
    environment.setdefault('CARGO_TARGET_DIR', str(repo/'tmp'/'harp'/'r6-build'))
    command = [cargo, 'build', '--locked', '--offline', '--release', '--jobs', '1',
               '-p', 'metaclaw-harp', '--example', name, '--message-format=json']
    if cuda:
        # Cargo uses the same example filename for both feature sets.
        environment['CARGO_TARGET_DIR'] = str(Path(environment['CARGO_TARGET_DIR'])/'canonical-cuda')
        command.extend(['--features', 'canonical-cuda'])
    result = subprocess.run(command, cwd=repo, env=environment, capture_output=True, text=True)
    if result.returncode:
        diagnostics = []
        for line in result.stdout.splitlines():
            record = json.loads(line)
            if record.get('reason') == 'compiler-message':
                diagnostics.append(record['message']['rendered'])
        raise RuntimeError(f'Rust {name} build failed: '+(''.join(diagnostics)+result.stderr)[-4000:])
    for line in result.stdout.splitlines():
        record = json.loads(line)
        if (record.get('reason') == 'compiler-artifact' and record['target']['name'] == name
                and record.get('executable')):
            executable = Path(record['executable'])
            if executable.is_file():
                return executable
    raise RuntimeError(f'Rust build returned no {name} executable')
