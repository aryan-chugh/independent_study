import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# Keep LLM caches from tests out of the working tree.
os.environ.setdefault("ISDUB_CACHE", os.path.join(os.path.dirname(__file__), "..", ".cache", "test-llm"))
