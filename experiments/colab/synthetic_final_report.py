"""Build a clearly labelled end-to-end demonstration, using only test fixtures."""
from pathlib import Path
import argparse
import sys
import tempfile
import time

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root/"tests"),str(root/"src")]
from test_colab_final_runner import sealed_fixture
from rag_thesis.colab_final_runner import load_evaluation_rows, publish_analysis

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--draws",type=int,default=2000)
    args=parser.parse_args()
    if args.destination.exists():
        raise FileExistsError(args.destination)
    start=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="invented-colab-") as tmp:
        fx,inputs=sealed_fixture(Path(tmp))
        result=publish_analysis(fx.r,fx.parent,lambda:load_evaluation_rows(**inputs),fx.basis,
                                args.destination,kind="synthetic",repetitions=args.draws)
        print("Synthetic report published:",result["counts"],"draws:",result["repetitions"],
              "seconds:",round(time.monotonic()-start,1))
