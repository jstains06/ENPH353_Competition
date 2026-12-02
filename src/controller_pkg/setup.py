from glob import glob
import os
from setuptools import find_packages, setup

package_name = "controller_pkg"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "models"), glob("models/*.tflite")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="fizzer",
    maintainer_email="josh.m.stainsby@gmail.com",
    description="ENPH 353 Fizz Detective autonomous driving and signboard vision package",
    license="MIT",
    extras_require={
        "test": ["pytest"],
    },
    entry_points={
        "console_scripts": [
            "controller = controller_pkg.test_controller:main",
            "signboard_vision_node = controller_pkg.signboard_vision_node:main",
        ],
    },
)
