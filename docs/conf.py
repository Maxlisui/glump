# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

project = "Glump"
author = "Glump contributors"
copyright = "Glump contributors"
version = "0.1.0"
release = version

DOCS_DIR = Path(__file__).resolve().parent

extensions = [
    "myst_parser",
    "breathe",
]

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

myst_enable_extensions = [
    "colon_fence",
    "deflist",
]

myst_heading_anchors = 3

breathe_projects = {
    "glump": str(DOCS_DIR / "_build" / "doxygen" / "xml"),
}
breathe_default_project = "glump"
breathe_default_members = ("members", "undoc-members")
breathe_domain_by_extension = {"hpp": "cpp"}

templates_path = []
exclude_patterns = ["_build", "Doxyfile"]

html_theme = "furo"
html_title = "Glump"
html_static_path = []
