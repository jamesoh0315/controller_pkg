from setuptools import find_packages, setup

package_name = 'controller_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch',
            ['launch/data_collection.launch.py']),
        ('share/' + package_name + '/config',
            ['config/data_collection_bridge.yaml']),
        ('share/' + package_name + '/models',
            ['models/char_cnn.onnx', 'models/classes.txt']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fizzer',
    maintainer_email='jamesoh0315@gmail.com',
    description='ENPH 353 Fizz Detective controller, clue reader and data collection tools',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'teleport = controller_pkg.data_collection.teleport:main',
            'image_collector = '
            'controller_pkg.data_collection.image_collector:main',
            'auto_collector = '
            'controller_pkg.data_collection.auto_collector:main',
            'collect_rounds = '
            'controller_pkg.data_collection.collect_rounds:main',
        ],
    },
)
