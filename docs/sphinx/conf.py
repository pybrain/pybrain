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
}

# latex_use_modindex was renamed to latex_domain_indices in Sphinx 1.0
latex_domain_indices = True
