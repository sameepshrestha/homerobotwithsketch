from glob import glob

from setuptools import setup

package_name = "cs685_cv"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="sameep",
    description="Milestone",
    license="MIT",
    entry_points={
        "console_scripts": [
            "grab_jar = cs685_cv.grab_jar:main",
        ],
    },
)
