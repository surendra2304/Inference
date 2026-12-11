"""Inference agent package.

FRG-045: makes ``Inference.tests`` a distinct pytest package so
``Inference/tests/conftest.py`` imports as ``Inference.tests.conftest`` instead of
colliding with the other agents' ``tests.conftest`` in a full-repo run.
"""
