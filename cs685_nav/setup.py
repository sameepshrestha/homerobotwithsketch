from glob import glob

from setuptools import setup

package_name = 'cs685_nav'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/maps', glob('maps/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sameep',
    maintainer_email='sameepshrestha@users.noreply.github.com',
    description='SLAM, map saving and map loading for Milestone 4',
    license='TODO',
    entry_points={
        'console_scripts': [
            'explore = cs685_nav.explore:main',
            'odom_tf = cs685_nav.odom_tf:main',
        ],
    },
)
