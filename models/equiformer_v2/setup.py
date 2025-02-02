from setuptools import setup, find_packages

setup(
    name="equiformer_nets",  # Custom package name
    version="0.1",
    packages=find_packages(include=["nets", "nets.*"]),  # Only install nets
)
