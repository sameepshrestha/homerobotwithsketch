import os
from glob import glob

from setuptools import setup

package_name = 'cs685_project'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', [f for f in glob('config/*') if os.path.isfile(f)]),
        ('share/' + package_name + '/config/item_prompts', glob('config/item_prompts/*')),
        ('share/' + package_name + '/maps', glob('maps/*')),
        ('share/' + package_name + '/ui', glob('ui/*.html')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sameep',
    maintainer_email='sameepshrestha@users.noreply.github.com',
    description='CS685 final project',
    license='TODO',
    entry_points={
        'console_scripts': [
            'map_house = cs685_project.map_house:main',
            'explore_map_filter = cs685_project.explore_map_filter:main',
            'run_task = cs685_project.task:main',
            'sim_driver = cs685_project.sim_driver:main',
            'collect_views = cs685_project.collect_views:main',
            'scan_items = cs685_project.scan_items:main',
            'detect_furniture = cs685_project.furniture:main',
            'prepare_house = cs685_project.prepare_house:main',
            'task_ui = cs685_project.task_ui:main',
        ],
    },
)
