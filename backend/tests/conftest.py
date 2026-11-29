"""Test setup: the TF-IDF encoder (no downloads) and no LLM.

Environment variables must be set before `app` is imported, because the
settings are read once at import time.
"""
import os

os.environ["ENCODER"] = "tfidf_char"
os.environ["LLM_ENABLED"] = "false"
