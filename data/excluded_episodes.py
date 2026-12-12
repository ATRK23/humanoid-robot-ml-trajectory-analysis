"""
Episodes excluded from the dataset during preprocessing.

Each excluded episode is identified by its relative path
and the reason for its exclusion.

Keeping the original datasets unchanged.
"""

# Example: 
#          "real/csv/fail/episode_001.csv": "Ambiguous outcome",

EXCLUDED_EPISODES = {
    "simulation/csv/fail/episode_000025.csv",
    "simulation/csv/success/episode_000049.csv",
    "simulation/csv/success/episode_000052.csv",
}   