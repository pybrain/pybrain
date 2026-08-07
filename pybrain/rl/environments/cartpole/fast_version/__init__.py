# the extension is built in place next to this file, so it has to be imported
# from the package -- Python 3 dropped the implicit relative import that made
# a bare `import cartpolewrap` work here

__author__ = 'Marcus Grum'
try:
    from . import cartpolewrap #@UnusedImport
except ImportError:
    raise ImportError('This task needs to be compiled. Please run the script: '
                      'pybrain/rl/environments/cartpole/fast_version/cartpolecompile.py')

from pybrain.rl.environments.cartpole.fast_version.cartpoleenv import FastCartPoleTask
