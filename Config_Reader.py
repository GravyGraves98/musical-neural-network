import yaml

"""
The purpose of this class is to read our config1.yamlfile

-If proper_action is set to ['all'] then testing, training, and data visualization.
 will take place

-If proper_action is set to ['test'] then only testing and training will take place.
"""


def read_config(file_path):
    with open(file_path, 'r') as file:
        conf = yaml.safe_load(file)

        proper_action = ["all", "test"]

        action_type = conf.get('action_type')
        learning_rate = conf.get('learning_rate')
        lambda_val = conf.get('lambda_val')
        epsilon = conf.get('epsilon')

        if action_type not in proper_action:
            raise ValueError(f"Invalid action: {action_type}")

    return conf



