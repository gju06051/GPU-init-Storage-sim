from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

GIDS = Path(__file__).resolve().parents[1]

class Tokens(unittest.TestCase):
    @unittest.skipUnless(shutil.which('g++'), 'g++ required')
    def test_compiled_lifetime_generation_and_finite_admission(self):
        with tempfile.TemporaryDirectory(prefix='gids-async-token-') as tmp:
            binary = Path(tmp) / 'test'
            result = subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                '-I', str(GIDS.parent / 'gpu-simulator/gpgpu-sim/src/gpgpu-sim'),
                str(GIDS / 'tests/async_tokens_unit.cc'), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)

if __name__ == '__main__':
    unittest.main()
