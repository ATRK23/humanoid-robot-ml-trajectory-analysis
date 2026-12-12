"""Episodes excluded from training due to ambiguous outcomes."""

EXCLUDED_EPISODES = {
    # Object dropped outside the visible area after an
    # unsuccessful grasp.
    "simulation/csv/fail/episode_000025.csv",

    # Object dropped outside the visible area; original
    # success label could not be reliably confirmed.
    "simulation/csv/success/episode_000049.csv",

    # Grasp difficulties, contact with the box and object
    # dropped outside the visible area.
    "simulation/csv/success/episode_000052.csv",
}