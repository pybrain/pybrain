# -*- coding: utf-8 -*-
#
# PyBrain documentation build configuration file, originally created by
# sphinx-quickstart on Wed Jun 4 14:19:05 2008 and modernised for Sphinx 9.
#
# Build from this directory:
#     python -m sphinx -b html    . ../html      HTML, as shipped in docs/html
#     python -m sphinx -b doctest . _doctest     run every >>> in the sources
#     python -m sphinx -b latexpdf . _pdf        needs a LaTeX toolchain

import os
import sys

# so that autodoc can import pybrain itself
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


# -- General ----------------------------------------------------------------

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.inheritance_diagram',
    'sphinx.ext.imgmath',        # was pngmath, renamed in Sphinx 1.4 and later removed
    'sphinx.ext.doctest',        # lets the examples in these pages be executed
]

templates_path = ['_templates']
source_suffix = '.txt'
master_doc = 'index'

project = 'PyBrain'
copyright = '2009, CogBotLab & IDSIA; 2022-2026, Marcus Grum'

# 0.3.3 is where upstream stopped; this fork carries the modernisation on top
version = '0.3.3'
release = '0.3.3'

today_fmt = '%B %d, %Y'
pygments_style = 'sphinx'

# these are build outputs and scratch directories, not documentation
exclude_patterns = ['_build', '_doctest', '_pdf', '_static/README*']


# -- doctest ----------------------------------------------------------------

# ELLIPSIS so an example can show that a call returns an array without pinning
# numbers that come out of randomly initialised weights and cannot reproduce.
doctest_default_flags = 0
import doctest as _doctest
doctest_default_flags = (_doctest.ELLIPSIS | _doctest.NORMALIZE_WHITESPACE
                         | _doctest.IGNORE_EXCEPTION_DETAIL)

# Examples run from the repository root, so relative paths in them resolve, and
# numbers print the way they were written -- these pages predate numpy 2, which
# reprs a scalar as np.float64(1.0) rather than 1.0.
doctest_global_setup = '''
import os
import numpy
os.chdir(%r)
numpy.set_printoptions(legacy="1.13")
numpy.random.seed(0)
try:
    import mujoco
    haveMuJoCo = True
except ImportError:
    haveMuJoCo = False
try:
    import sklearn.svm
    haveSklearn = True
except ImportError:
    haveSklearn = False
try:
    import gymnasium
    haveGymnasium = True
except ImportError:
    haveGymnasium = False
''' % os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


# -- HTML -------------------------------------------------------------------

html_logo = 'pics/pybrain_logo.gif'
html_static_path = ['_static']
html_last_updated_fmt = '%b %d, %Y'
htmlhelp_basename = 'PyBraindoc'

# html_style = 'default.css' is gone: the stylesheet it named belonged to the
# theme of Sphinx 0.x. Modern Sphinx picks the theme's own stylesheet.


# -- LaTeX ------------------------------------------------------------------

latex_documents = [
    ('index', 'PyBrain.tex', 'PyBrain Documentation',
     'IDSIA/CogBotLab; Marcus Grum', 'manual'),
]

latex_elements = {
    'papersize': 'a4paper',
    'pointsize': '10pt',
    # List the sections under each chapter in the printed table of contents,
    # the way the 2009 PDF had them: 33 entries, chapter plus section, nothing
    # deeper. Sphinx used to derive this from the toctree maxdepth and now
    # emits \setcounter{tocdepth}{0} regardless, so the counter is set here --
    # a :tocdepth: field in the master document no longer reaches LaTeX.
    'tableofcontents': r'\setcounter{tocdepth}{1}\sphinxtableofcontents',
}

# latex_use_modindex was renamed to latex_domain_indices in Sphinx 1.0
latex_domain_indices = True
