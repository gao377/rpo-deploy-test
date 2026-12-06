from glob import glob
import os
from setuptools import find_packages, setup

package_name = "roboparty_legged_nav"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (
            os.path.join("share", package_name, "config"),
            glob("config/*.yaml") + glob("config/*.json"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="RoboParty",
    maintainer_email="ZhihaoLiu_hit@163.com",
    description="Legged odometry and SE(2) local navigation package for RoboParty RPO humanoid",
    license="GPL-3.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "legged_odom_node = roboparty_legged_nav.odom_node:main",
            "se2_planner_node = roboparty_legged_nav.planner_node:main",
            "send_waypoints = roboparty_legged_nav.send_waypoints:main",
        ],
    },
)
