### Project name: The economic value of wetlands in reducing riverine flood losses in the US
### Script name: paths.py
### Created by: Jesse D. Gourevitch
### Language: Python v3.9

### Import packages
import os

from pathlib import Path

####################### Initialize path to base directory ######################

stem = Path(__file__).resolve().parent.parent.parent.parent

####################### Initialize path to data directory ######################
data_dir = os.path.join(stem, 'Data')

############### Initialize paths to project folder sub-directories #############
outputs_dir = os.path.join(stem, 'Projects/Wetlands/Outputs')
figures_dir = os.path.join(stem, 'Projects/Wetlands/Figures')
tables_dir = os.path.join(stem, 'Projects/Wetlands/Tables')