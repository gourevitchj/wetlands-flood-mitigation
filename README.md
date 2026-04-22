# The economic value of wetlands in reducing riverine flood losses in the US

This repository contains the code used to perform the analyses described in the following paper:

Gourevitch, J., Gold, A., and Garcia, H. (2026) The economic value of wetlands in reducing riverine flood losses in the US. Published in Nature Water.

## Overview

Wetland conservation is a potentially effective but undervalued strategy in managing growing flood risk under climate change. We address this challenge by quantifying the effects of wetlands in reducing riverine flood losses across the U.S. using flood insurance claims data and annually observed changes in wetland area between 1985 and 2023. We find that claim amounts for individual properties increase by 0.01% – 0.03% per hectare of upstream wetland loss. Based on these effects, we estimate that wetland loss since 1985 has increased flood insurance claims by a total of $10.1 billion or 9.0%. We also calculate the marginal value of wetlands in reducing riverine flood losses for each sub-watershed in the U.S. In 16% of sub-watersheds, the marginal benefits of flood mitigation outweigh the costs of land conservation. Policymakers can use this information for conducting regulatory impact assessments, designing land use policies, and pricing flood insurance.

## Repository structure

```
├── main.py               # Top-level script to run the full analysis pipeline
├── preprocessing.py      # Prepare data for analysis
├── stats.py              # Statistical model specifications and estimation
├── postprocessing.py     # Post-estimation analysis and value calculations
├── figures.py            # Figure generation for main text and supplement
├── tables.py             # Table generation for supplement
├── paths.py              # Directory path configuration
├── utils.py              # General utility functions
├── requirements.txt      # Python package dependencies
├── LICENSE.txt
└── README.md
```

## Getting started

### OS Requirements

This package is supported for **macOS** and has been tested on macOS Sequoia (15.7.4). 

No non-standard hardware is required.

### Python Dependencies 

This package was developed and tested using Python version 3.9.6.

The following Python packages are required to run the code and can be installed using pip. Expected installation time is a few minutes.

* census==0.8.23
* cliffs_delta==1.0.0
* cpi==2.0.5
* gdal==3.10.2
* geopandas==1.0.1
* linearmodels==6.1
* matplotlib==3.9.4
* numpy==1.26.4
* openpyxl==3.1.5
* pandas==2.2.3
* rasterio==1.4.3
* rasterstats==0.20.0
* scipy==1.13.1
* seaborn==0.13.2
* shapely==2.0.7
* stargazer==0.0.7
* statsmodels==0.14.4
* tqdm==4.65.0
* us==3.2.0

### Usage

Run the full pipeline from the command line:

```bash
python3 main.py
```

To run only selected stages, comment out the relevant function calls in `main.py`.

### Citation

If you use this code or data in your research, please cite:

Gourevitch, J., Gold, A., and Garcia, H. (2026). The economic value of wetlands in reducing riverine flood losses in the US. Nature Water.

### License

This repository is released under an open license. See LICENSE.txt for details.
Copyright © 2026 Jesse D. Gourevitch.
