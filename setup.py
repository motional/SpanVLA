from setuptools import find_packages, setup

setup(
    name="spanvla",
    version="1.0.0",
    description="SpanVLA: Efficient Action Bridging for Vision-Language-Action Models",
    url="https://github.com/motional/SpanVLA",
    license="Apache-2.0",
    python_requires=">=3.9,<3.10",
    packages=find_packages(exclude=["navsim", "navsim.*", "tests"]),
)
