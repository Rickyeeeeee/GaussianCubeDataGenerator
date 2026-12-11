"""Compatibility entrypoint for the standalone generator."""

from gaussiancube_data.render_shapenet import *


if __name__ == "__main__":
    parse_gin(__doc__)
    render()
