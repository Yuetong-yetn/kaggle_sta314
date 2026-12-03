import os
import kagglehub

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

path = kagglehub.competition_download('sta-314-2026', output_dir=data_dir)
print("Path to competition files:", path)