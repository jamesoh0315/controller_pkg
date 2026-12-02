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
            ['launch/data_collection.launch.py',
             'launch/drone_sim.launch.py',
             'launch/drone_competition.launch.py',
             'launch/drone_controller.launch.py',
             'launch/ground_controller.launch.py',
             'launch/drone_join.launch.py']),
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
            # lane following (imitation learning)
            'recorder = controller_pkg.recorder:main',
            'drive = controller_pkg.drive:main',
            # competition: timer + clue submission, ground clue reading
            'score_keeper = controller_pkg.score_keeper:main',
            'ground_eyes = controller_pkg.ground_eyes:main',
            # drone
            'wall_flyer = controller_pkg.drone.wall_flyer:main',
            'drone_eyes = controller_pkg.drone.drone_eyes:main',
            'flight_test = controller_pkg.drone.flight_test:main',
            'vision_study = controller_pkg.drone.vision_study:main',
            'snipe_study = controller_pkg.drone.snipe_study:main',
        ],
    },
)
