import yaml

"""
The purpose of this class is to read our config1.yamlfile

-If proper_action is set to ['all'] then testing, training, and data visualization.
 will take place

-If proper_action is set to ['test'] then only testing and training will take place.
"""
class Config_Reader:
    def __init__(self):
        self.action_type = None
        self.learning_rate = None
        self.lambda_val = None
        self.epsilon = None

    # This function reads the inputs from the config1.yaml
    def read_config(self, file_path):
        with open(file_path, 'r') as file:
            conf = yaml.safe_load(file)

            proper_action = ["all", "test"]

            # Access configuration values
            self.action_type = conf.get('action_type')
            self.learning_rate = conf.get('learning_rate')
            self.lambda_val = conf.get('lambda_val')
            self.epsilon = conf.get('epsilon')

            if self.action_type not in proper_action:
                raise ValueError(f"Invalid action: {self.action_type}")

        return conf

