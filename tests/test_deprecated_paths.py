"""The 1.1 import paths (attar.naive, attar.timing, attar.route, attar.rules, attar.evaluator, attar.metrics) still work in
1.2 and warn; they give the same module objects as the new paths (removed in 1.3)."""
import importlib  # noqa: F401
import os
import subprocess
import sys
import unittest
import warnings

import common  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OLD_NEW = {
    'attar.naive': 'attar.algo',
    'attar.naive.gp': 'attar.algo.gp',
    'attar.naive.cugr': 'attar.algo.cugr',
    'attar.timing': 'attar.eval.timing',
    'attar.timing.sta': 'attar.eval.timing.sta',
    'attar.timing.ir': 'attar.eval.timing.ir',
    'attar.route': 'attar.eval.route',
    'attar.route.router': 'attar.eval.route.router',
    'attar.rules': 'attar.eval.rules',
    'attar.rules.routing': 'attar.eval.rules.routing',
    'attar.evaluator': 'attar.eval.evaluator',
    'attar.metrics': 'attar.eval.metrics',
}


class DeprecatedPaths(unittest.TestCase):
    def test_same_modules_and_warning(self):
        # a fresh interpreter: the warning is emitted once, at the first import
        code = (
            "import warnings, importlib, sys\n"
            "OLD_NEW = %r\n"
            "for old, new in OLD_NEW.items():\n"
            "    with warnings.catch_warnings(record=True) as w:\n"
            "        warnings.simplefilter('always')\n"
            "        m = importlib.import_module(old)\n"
            "    assert m is importlib.import_module(new), old\n"
            "    assert sys.modules[old] is m, old\n"
            "    if old.count('.') == 1:\n"
            "        assert any(issubclass(x.category, DeprecationWarning) and old in str(x.message) and new in str(x.message)\n"
            "                   for x in w), (old, [str(x.message) for x in w])\n"
            "print('ok')\n" % (OLD_NEW,))
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.stdout.strip(), 'ok', r.stdout + r.stderr)

    def test_from_imports(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            from attar.naive import gp
            from attar.timing.sta import Timer
            from attar.route.groutes import GlobalRoutes
            import attar.naive.lg as lg
        import attar.algo.gp
        import attar.eval.timing.sta
        import attar.eval.route.groutes
        import attar.algo.lg
        self.assertIs(gp, attar.algo.gp)
        self.assertIs(Timer, attar.eval.timing.sta.Timer)
        self.assertIs(GlobalRoutes, attar.eval.route.groutes.GlobalRoutes)
        self.assertIs(lg, attar.algo.lg)

    def test_attar_itself_does_not_warn(self):
        code = (
            "import warnings\n"
            "warnings.simplefilter('error', DeprecationWarning)\n"
            "import attar, os, importlib\n"
            "root = os.path.dirname(attar.__file__)\n"
            "OLD = ('naive', 'timing', 'route', 'rules', 'evaluator.py', 'metrics.py')\n"
            "for dp, dns, fns in os.walk(root):\n"
            "    rel = os.path.relpath(dp, root)\n"
            "    if rel == '.':\n"
            "        dns[:] = [x for x in dns if x not in OLD and x != '__pycache__']\n"
            "        fns = [x for x in fns if x not in OLD]\n"
            "    dns[:] = [x for x in dns if x != '__pycache__']\n"
            "    for f in fns:\n"
            "        if f.endswith('.py'):\n"
            "            parts = ['attar'] + ([] if rel == '.' else rel.split(os.sep)) + ([] if f == '__init__.py' else [f[:-3]])\n"
            "            importlib.import_module('.'.join(parts))\n"
            "print('ok')\n")
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.stdout.strip(), 'ok', r.stdout + r.stderr)


if __name__ == '__main__':
    unittest.main()
