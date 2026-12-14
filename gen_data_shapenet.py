"""Generate ShapeNet data directly; exceptions and compilation stay visible."""

from gaussiancube_data.cli import parse
from gaussiancube_data.pipeline import generate

if __name__ == "__main__":
    parse(__doc__, "generate")
    generate()
