ARM = ['sh_p', 'sh_r', 'sh_y', 'el_p']
WRIST = ['wr_y', 'wr_p', 'wr_r']
HAND = ['thumb', 'thumb_aux', 'index', 'middle', 'ring', 'pinky']


BASE_FEATURES = [
    'arm_range',
    'arm_movement',
    'arm_final_std',
    'wrist_range',
    'wrist_movement',
    'wrist_final_std',
    'hand_range',
    'hand_movement',
    'hand_final_std'
]

RELATIVE_FEATURES = [
    'arm_movement_ratio',
    'arm_final_ratio',
    'wrist_movement_ratio',
    'wrist_final_ratio',
    'hand_movement_ratio',
    'hand_final_ratio'
]

FEATURES = BASE_FEATURES + RELATIVE_FEATURES


def extract_features(trajectory):
    """Extract 15 movement features from one episode."""

    features = {}
    groups = {'arm': ARM, 'wrist': WRIST, 'hand': HAND}

    for name, joints in groups.items():

        values = trajectory[joints]
        final = values.iloc[-max(2, len(values) // 5):]

        # Absolute features
        movement_range = (values.max() - values.min()).mean()
        movement = values.diff().abs().sum().mean()
        final_std = final.std(ddof=0).mean()

        features[f'{name}_range'] = movement_range
        features[f'{name}_movement'] = movement
        features[f'{name}_final_std'] = final_std

        # Relative features
        denominator = max(movement_range, 1e-8)

        features[f'{name}_movement_ratio'] = movement / denominator
        features[f'{name}_final_ratio'] = final_std / denominator

    return features
