"""Legacy entrypoint for the direct generation loop."""

from gaussiancube_data.pipeline import generate
from gaussiancube_data.config import parse_gin

if __name__ == "__main__":
    parse_gin(__doc__)
    generate()
