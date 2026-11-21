"""3.10.10: install.sh --launcher-only, torchcrepe in both environments.

Seen on optiplex: a launcher for xtts028 and none for xtts, and [Vox] in
xtts028 printing "torchcrepe non disponible, fallback pyin" once per segment.

    python -m unittest test_31010_launchers -v
"""
import builtins
import io
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from test_3109_requirements import requirements  # noqa: E402


class LauncherOnlyTests(unittest.TestCase):
    def run_install(self, *options, envs=('base', 'xtts', 'xtts028')):
        td = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, td, True)
        log = os.path.join(td, 'calls.log')
        bin_dir = os.path.join(td, 'bin')
        base = os.path.join(td, 'conda')
        os.makedirs(bin_dir)
        os.makedirs(os.path.join(base, 'etc', 'profile.d'))
        os.makedirs(os.path.join(td, 'Bureau'))
        Path(base, 'etc', 'profile.d', 'conda.sh').write_text(':\n')
        listing = '\\n'.join(f'{e}    {base}/envs/{e}' for e in envs)
        scripts = {
            'conda': f'''#!/bin/sh
echo "conda $*" >> "{log}"
if [ "$1 $2" = "info --base" ]; then echo "{base}"; fi
if [ "$1" = "--version" ]; then echo "conda 0"; fi
if [ "$1 $2" = "env list" ]; then printf '# conda environments:\\n{listing}\\n'; fi
exit 0
''',
            'pip': f'#!/bin/sh\necho "pip $*" >> "{log}"\nexit 0\n',
            'python': f'#!/bin/sh\necho "python $*" >> "{log}"\nexit 0\n',
        }
        for name, body in scripts.items():
            path = os.path.join(bin_dir, name)
            Path(path).write_text(body)
            os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
        env = dict(os.environ, PATH=bin_dir + os.pathsep + '/usr/bin:/bin', HOME=td)
        proc = subprocess.run(['bash', str(ROOT / 'install.sh'), *options],
                              capture_output=True, text=True, env=env, timeout=120)
        calls = Path(log).read_text() if os.path.exists(log) else ''
        return proc, calls, Path(td)

    def test_makes_the_launcher_without_installing(self):
        proc, calls, home = self.run_install('--launcher-only')
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn('pip ', calls)
        self.assertNotIn('conda create', calls)
        self.assertNotIn('config vars', calls)
        launcher = (home / '.local/bin/xtts-studio').read_text()
        self.assertIn('conda activate "xtts"\n', launcher)
        self.assertIn(f'cd "{ROOT}"\n', launcher)
        self.assertTrue(os.access(home / '.local/bin/xtts-studio', os.X_OK))
        desktop = (home / '.local/share/applications/xtts-studio.desktop').read_text()
        self.assertIn('Name=XTTS Voice Studio\n', desktop)
        self.assertIn(f'Exec={home}/.local/bin/xtts-studio\n', desktop)
        self.assertTrue((home / 'Bureau/xtts-studio.desktop').exists())
        self.assertIn(f'starts:     the code of {ROOT}, in env xtts', proc.stdout)

    def test_coqui_launcher(self):
        proc, calls, home = self.run_install('--launcher-only', '--coqui')
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn('pip ', calls)
        self.assertIn('conda activate "xtts028"\n', (home / '.local/bin/xtts-studio-coqui').read_text())
        desktop = (home / '.local/share/applications/xtts-studio-coqui.desktop').read_text()
        self.assertIn('Name=XTTS Voice Studio (coqui-tts)\n', desktop)
        self.assertFalse((home / '.local/bin/xtts-studio').exists())

    def test_overrides_no_icon(self):
        proc, _, home = self.run_install('--no-icon', '--launcher-only')
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue((home / '.local/bin/xtts-studio').exists())

    def test_missing_environment_stops(self):
        proc, calls, home = self.run_install('--launcher-only', '--coqui', envs=('base', 'xtts'))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("environment 'xtts028' not found", proc.stdout + proc.stderr)
        self.assertIn('./install.sh --coqui', proc.stdout + proc.stderr)
        self.assertFalse((home / '.local/bin/xtts-studio-coqui').exists())
        self.assertNotIn('pip ', calls)

    def test_an_env_name_like_another_is_not_taken_for_it(self):
        proc, _, _ = self.run_install('--launcher-only', envs=('base', 'xtts028', 'xtts-old'))
        self.assertNotEqual(proc.returncode, 0)

    def test_full_install_still_runs_every_step(self):
        proc, calls, home = self.run_install('--coqui', envs=('base',))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn('conda create -y -n xtts028 python=3.11', calls)
        self.assertIn('requirements-coqui-tts.txt', calls)
        self.assertTrue((home / '.local/bin/xtts-studio-coqui').exists())


class TorchcrepeTests(unittest.TestCase):
    FILES = ('requirements.txt', 'requirements-coqui-tts.txt')

    def test_in_both_requirement_files(self):
        for name in self.FILES:
            with self.subTest(file=name):
                self.assertEqual(requirements(name).get('torchcrepe'), '>=0.0.22,<0.1')

    def test_checked_by_both_installs(self):
        script = (ROOT / 'install.sh').read_text(encoding='utf-8')
        lines = [l for l in script.splitlines() if l.strip().startswith('CHECK_MODULES="') and '$CHECK_MODULES' not in l]
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertIn(' torchcrepe', line)

    def test_fallback_reported_once(self):
        import extract_voices as ev
        real_import = builtins.__import__

        def no_crepe(name, *a, **k):
            if name == 'torchcrepe':
                raise ImportError(name)
            return real_import(name, *a, **k)

        sr = 16000
        y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(sr // 4) / sr)).astype(np.float32)
        out = io.StringIO()
        with mock.patch.object(ev, '_CREPE_WARNED', False), \
                mock.patch.object(builtins, '__import__', no_crepe), \
                mock.patch.object(ev, '_f0_pyin', return_value=(None, None, 0.0, 512)) as pyin, \
                redirect_stdout(out):
            for _ in range(5):
                ev._f0_crepe(y, sr, 'cuda')
        self.assertEqual(pyin.call_count, 5)
        self.assertEqual(out.getvalue().count('torchcrepe not installed'), 1)
        self.assertIn('pip install torchcrepe', out.getvalue())


if __name__ == '__main__':
    unittest.main(verbosity=2)
