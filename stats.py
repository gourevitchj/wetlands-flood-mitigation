### Project name: The economic value of wetlands in reducing riverine flood losses in the US
### Script name: stats.py
### Created by: Jesse D. Gourevitch
### Language: Python v3.9

### Import packages
import os
import pickle
import hashlib
import numpy as np
import pandas as pd
import statsmodels.api as sm

from datetime import datetime
from linearmodels.panel import PanelOLS
from statsmodels.stats.outliers_influence import variance_inflation_factor

import paths

pd.options.mode.chained_assignment = None

def execute():

	"""
	Define and run all statistical model specifications.

	Initializes 22 model specification dictionaries covering the primary
	intensive margin model, extensive margin models, and a full suite of
	robustness checks (alternative precipitation aggregation windows and
	spatial weighting schemes, non-linear functional forms, alternative
	outcome variables, and expanded upstream watershed levels). For each
	specification, reads and filters the appropriate input data, prepares
	the panel dataset, fits the model, and exports results.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Initialize primary specification
	primary_spec = {
		'model_type': 'intensive',
		'time_col': 'state-year',
		'y_col': 'payment_amount',
		'x_var_type': 'asymmetric',
		'transform_precip': True,
		'precip_var': '',
		'impervious': True,
		'n_levels': 4,
		'balanced_panel': None,
		'cov_type': 'robust',
		'controls': ['elevatedBuildingIndicator', 'crsClassificationCode']}

	### Initialize primary intensive model
	model1 = primary_spec.copy()
	model1['model_name'] = 1

	### Initialize intensive model with clustered covariance type
	model2 = primary_spec.copy()
	model2['model_name'] = 2
	model2['cov_type'] = 'clustered'

	### Initialize intensive model with alt1 precip variable
	model3 = primary_spec.copy()
	model3['model_name'] = 3
	model3['precip_var'] = 'alt1'

	### Initialize intensive model with alt2 precip variable
	model4 = primary_spec.copy()
	model4['model_name'] = 4
	model4['precip_var'] = 'alt2'

	### Initialize intensive model with alt3 precip variable
	model5 = primary_spec.copy()
	model5['model_name'] = 5
	model5['precip_var'] = 'alt3'
	
	### Initialize intensive model with 20 upstream levels
	model6 = primary_spec.copy()
	model6['model_name'] = 6
	model6['n_levels'] = 20

	### Initialize extensive model with balanced panel
	model7 = primary_spec.copy()
	model7['model_name'] = 7
	model7['model_type'] = 'extensive'
	model7['balanced_panel'] = True

	### Initialize extensive model with unbalanced panel
	model8 = primary_spec.copy()
	model8['model_name'] = 8
	model8['model_type'] = 'extensive'
	model8['balanced_panel'] = False

	### Initialize intensive model with ACV damage as outcome
	model9 = primary_spec.copy()
	model9['model_name'] = 9
	model9['y_col'] = 'damage_amount'

	### Initialize intensive model with county-year FE
	model10 = primary_spec.copy()
	model10['model_name'] = 10
	model10['time_col'] = 'county-year'

	### Initialize intensive model with quadratic terms
	model11 = primary_spec.copy()
	model11['model_name'] = 11
	model11['x_var_type'] = 'quadratic'

	### Initialize intensive model with sqrt terms
	model12 = primary_spec.copy()
	model12['model_name'] = 12
	model12['x_var_type'] = 'sqrt'

	### Initialize intensive model with asinh terms
	model13 = primary_spec.copy()
	model13['model_name'] = 13
	model13['x_var_type'] = 'asinh'

	### Initialize intensive model with 'claims per coverage' as outcome
	model14 = primary_spec.copy()
	model14['model_name'] = 14
	model14['y_col'] = 'claims_per_coverage'

	### Initialize intensive model with 5-day precip variable
	model15 = primary_spec.copy()
	model15['model_name'] = 15
	model15['precip_var'] = '5day'

	### Initialize intensive model with alt1 5-day precip variable
	model16 = primary_spec.copy()
	model16['model_name'] = 16
	model16['precip_var'] = 'alt1_5day'

	### Initialize intensive model with alt2 5-day precip variable
	model17 = primary_spec.copy()
	model17['model_name'] = 17
	model17['precip_var'] = 'alt2_5day'

	### Initialize intensive model with alt3 5-day precip variable
	model18 = primary_spec.copy()
	model18['model_name'] = 18
	model18['precip_var'] = 'alt3_5day'

	### Initialize intensive model with 30-day precip variable
	model19 = primary_spec.copy()
	model19['model_name'] = 19
	model19['precip_var'] = '30day'

	### Initialize intensive model with alt1 30-day precip variable
	model20 = primary_spec.copy()
	model20['model_name'] = 20
	model20['precip_var'] = 'alt1_30day'

	### Initialize intensive model with alt2 30-day precip variable
	model21 = primary_spec.copy()
	model21['model_name'] = 21
	model21['precip_var'] = 'alt2_30day'

	### Initialize intensive model with alt3 30-day precip variable
	model22 = primary_spec.copy()
	model22['model_name'] = 22
	model22['precip_var'] = 'alt3_30day'

	### Initialize list of model specifications
	spec_list = [
		model1, 
		model2,
		model3,
		model4,
		model5,
		model6,
		model7,
		model8,
		model9,
		model10,
		model11,
		model12,
		model13,
		model14,
		model15,
		model16,
		model17,
		model18,
		model19,
		model20,
		model21,
		model22,
		]

	### Iterate through models in specification list
	for model in spec_list:

		### Get model specifications
		model_name = model['model_name']
		model_type = model['model_type']
		time_col = model['time_col']
		y_col = model['y_col']
		x_var_type = model['x_var_type']
		transform_precip = model['transform_precip']
		precip_var = model['precip_var']
		impervious = model['impervious']
		n_levels = model['n_levels']
		cov_type = model['cov_type']
		balanced_panel = model['balanced_panel']
		controls = model['controls']

		### Model model name
		print(f'MODEL SPECIFICATION: {model_name}')
		print(f'Start time: {datetime.now().strftime("%H:%M")}')

		### If 'intensive' in model_types, ...
		if model_type == 'intensive':

			### Initialize path to NFIP policies CSV file
			claims_csv_uri = os.path.join(paths.outputs_dir, 'claims_final.csv')

			### Read data CSV file to Pandas dataframe	
			df = pd.read_csv(claims_csv_uri, low_memory=False)

			### Filter claims data
			df = filter_claimsdata(df, model_type)		

		### If 'extensive' is in model_types, ...
		if model_type == 'extensive':

			### Initialize path to NFIP policies CSV file
			policies_csv_uri = os.path.join(paths.outputs_dir, 'policies_final.csv')

			### Read NFIP policies CSV file to Pandas dataframe
			df_policies = pd.read_csv(policies_csv_uri)

			### Filter NFIP policies data
			df_policies = filter_policiesdata(
				df_policies, balanced_panel)

			### Initialize path to NFIP policies CSV file
			claims_csv_uri = os.path.join(paths.outputs_dir, 'claims_final.csv')

			### Read data CSV file to Pandas dataframe	
			df_claims = pd.read_csv(claims_csv_uri, low_memory=False)

			### Filter NFIP claims data for merge with policies
			df_claims = filter_claimsdata(df_claims, model_type)

			### Merge claims data to NFIP policies data
			df = merge_policies_claims(df_policies, df_claims)

		### Prep data
		df_spec, X_cols = prep_data(
			df, time_col, x_var_type, model_type, impervious, n_levels, precip_var, controls)

		### Fit OLS model
		ols(df_spec, y_col, X_cols, model_name, model_type, cov_type, transform_precip)

	return None


def filter_claimsdata(df, model_type):

	"""
	Apply sample restrictions to the NFIP claims dataset.

	Removes coastal (V-zone) claims, claims where the cause of damage is not
	fluvial (e.g. tidal overflow, rainfall accumulation, erosion, earth
	movement, or closed-basin lake flooding), zero or near-zero payment claims
	(below $100), outlier claims (above $1,000,000), claims outside the 1985–2024
	NLCD coverage period, and claims missing a HUC12 identifier. For intensive 
	margin models, further restricts to properties that appear more than once in
	the dataset (repeat claims).

	Parameters
	----------
	df : pandas.DataFrame
		The NFIP claims DataFrame to be filtered.
	model_type : str
		The model type being estimated. If 'intensive', retains only properties
		with repeat claims. If 'extensive', all remaining records are kept.

	Returns
	-------
	df : pandas.DataFrame
		The filtered claims DataFrame.
	"""

	### Print
	print('\tFiltering claims data')
	print(f'\t\t0: {len(df):,}')

	### Remove V zone claims
	df = df[df['flood_zone'].str.contains('V')!=True]

	print(f'\t\t1: {len(df):,}')

	### Remove claims where cause of damage is not fluvial
	df = df[df['causeOfDamage']!=1] # Tidal water overflow
	df = df[df['causeOfDamage']!=4] # Accumulation of rainfall or snowmelt
	df = df[df['causeOfDamage']!=7] # Erosion-demolition
	df = df[df['causeOfDamage']!=8] # Erosion-removal
	df = df[df['causeOfDamage']!=9] # Earth movement, landslide, etc.
	df = df[df['causeOfDamage']!='A'] # Closed basin lake

	print(f'\t\t2: {len(df):,}')

	### Remove non-payment claims
	df = df[df['payment_amount'] > 100]

	print(f'\t\t3a: {len(df):,}')

	### Remove outlier claims
	df = df[df['payment_amount'] < 1000000]

	print(f'\t\t3b: {len(df):,}')

	### Subset claims to be within NLCD year range
	df = df[(df['year'] >= 1985) & (df['year'] <= 2024)]

	print(f'\t\t4: {len(df):,}')

	### Remove claims that have missing HUC12 identifier
	df = df[~df['huc12'].isna()]

	print(f'\t\t5: {len(df):,}')

	### Remove properties with only one claim
	if model_type == 'intensive':	
		df = df[df.duplicated(subset='property_id', keep=False)]

		print(f'\t\t6: {len(df):,}')
		print('')

	return df


def filter_policiesdata(df, balanced_panel):

	"""
	Apply sample restrictions to the NFIP policies dataset.

	Removes coastal (V-zone) policies, policies outside the 2009–2023 study
	period, policies missing a HUC12 identifier, and policies missing upstream
	wetland change data. Drops within-year duplicates and restricts to properties
	with more than one policy observation. Optionally enforces a balanced panel
	by retaining only properties observed in every year of the study period, or
	an unbalanced panel filtered to records with non-missing annual maximum
	precipitation data.

	Parameters
	----------
	df : pandas.DataFrame
		The raw or intermediate NFIP policies DataFrame to be filtered.
	balanced_panel : bool or None
		If True, retains only properties observed across all years of the study
		period. If False, applies the unbalanced panel filter. If None, no
		panel balance restriction is applied.

	Returns
	-------
	df : pandas.DataFrame
		The filtered policies DataFrame.
	"""

	### Print
	print('\tFiltering policies data')
	print(f'\t\t0: {len(df):,}')

	### Remove V zone policies
	df['flood_zone_V'] = df['flood_zone'].str.contains('V', na=False)
	df = df[df['flood_zone_V']!=True]
	df = df.drop('flood_zone_V', axis=1)

	print(f'\t\t1: {len(df):,}')

	### Subset policies to be within 2009 and 2023
	df = df[(df['year'] >= 2009) & (df['year'] <= 2023)]

	print(f'\t\t2: {len(df):,}')

	### Remove policies that have missing HUC12 identifier
	df = df[~df['huc12'].isna()]

	print(f'\t\t3: {len(df):,}')

	### Remove policies where 'upstream0_netchange_area_ha' is NA
	df = df[~df['upstream0_netchange_area_ha'].isna()]

	print(f'\t\t4: {len(df):,}')

	### Drop duplicates where 'property_id', 'year', and 'month' are same
	df = df.drop_duplicates(subset=['property_id', 'year'], keep='first')

	print(f'\t\t5: {len(df):,}')

	### Remove properties with only one policy
	df = df[df.duplicated(subset='property_id', keep=False)]

	print(f'\t\t6: {len(df):,}')

	### If balanced_panel equals True, only include policies observations across all years
	if balanced_panel == True:
		n_years = (df['year'].max() - df['year'].min()) + 1
		df = df.drop_duplicates(subset=['property_id', 'year'])
		pid_list, count_list = np.unique(df['property_id'], return_counts=True)
		pid_subset = pid_list[count_list == n_years]
		df = df[df['property_id'].isin(pid_subset)]

		print(f'\t\t7: {len(df):,}')

	### If balanced_panel equals False, subset policies based on max daily precip threshold
	if balanced_panel == False:
		df = df[df['upstream0_precip_yearmax']>=0]
		print(f'\t\t8: {len(df):,}')

	return df


def merge_policies_claims(df_policies, df_claims):

	"""
	Merge NFIP claims to policies for the extensive-margin model.

	Joins claim payment amounts to policy records by matching on property ID,
	retaining only claims that fall within 365 days after the policy effective
	date. Where multiple claims match a policy in the same year, the closest
	claim by date is kept. After merging, drops properties with only one
	policy observation and creates a binary indicator equal to one if a
	matched claim payment was made within the policy year.

	Parameters
	----------
	df_policies : pandas.DataFrame
		Filtered NFIP policies DataFrame, as returned by filter_policiesdata().
	df_claims : pandas.DataFrame
		Filtered NFIP claims DataFrame, as returned by filter_claimsdata().

	Returns
	-------
	df_policies : pandas.DataFrame
		The policies DataFrame with claim payment amounts and a 'claim_binary'
		indicator column merged in.
	"""

	### Print 
	print('\tMerging claims to policies data')

	### Create effective date column in policies data
	df_policies['eff_date'] = pd.to_datetime(df_policies[['year', 'month', 'day']])

	### Create date of loss column in claims data
	df_claims['loss_date'] = pd.to_datetime(df_claims[['year', 'month', 'day']])
	
	### Subset claims dataframe to columns of interest
	df_claims_subset = df_claims[['property_id', 'loss_date', 'payment_amount']]

	print(f'\t\t1: {len(df_policies):,}')

	### Drop duplicates
	df_policies = df_policies.drop_duplicates(subset=['property_id', 'year'])
	df_claims = df_claims.drop_duplicates(subset=['property_id', 'year'])

	print(f'\t\t2: {len(df_policies):,}')

	### Merge claims subset to policies on property_id
	df_policies = df_policies.merge(df_claims_subset, on='property_id', how='left')

	print(f'\t\t3: {len(df_policies):,}')

	### Calculate days between claim loss date and policy effective date
	df_policies['date_diff'] = (df_policies['loss_date'] - df_policies['eff_date']).dt.days

	### If date_diff is outside of one year, change payment amount and date_diff to NA
	df_policies['date_diff'] = np.where(
		(df_policies['date_diff'] < 0) | (df_policies['date_diff'] > 365), 
		np.nan, df_policies['date_diff'])

	df_policies['payment_amount'] = np.where(
		(df_policies['date_diff'].isna()) |
		(df_policies['date_diff'] < 0) | 
		(df_policies['date_diff'] > 365), 
		np.nan, df_policies['payment_amount'])

	### Sort by date_diff
	df_policies = df_policies.sort_values(by=['date_diff'])

	### Drop duplicates
	df_policies = df_policies.drop_duplicates(
		subset=['property_id', 'year'], keep='first')

	print(f'\t\t4: {len(df_policies):,}')

	### Remove properties with only one policy
	df_policies = df_policies[df_policies.duplicated(
		subset='property_id', keep=False)]

	print(f'\t\t5: {len(df_policies):,}')

	### Get claim binary variable
	df_policies['claim_binary'] = np.where(df_policies['payment_amount']>0, 1, 0)

	return df_policies


def prep_data(df, time_col, x_var_type, model_type, impervious, n_levels, precip_var, controls):

	"""
	Prepare the panel dataset and construct model variables for estimation.

	Constructs the time fixed-effects column by hashing the specified grouping
	fields (state-year, county-year, or HUC6-year) and sets the panel index
	using property ID as the entity dimension. Builds the set of independent
	variable columns according to the specified functional form: separate wetland
	loss and gain variables (asymmetric), with optional quadratic, square-root,
	or inverse hyperbolic sine transformations. Appends impervious surface change
	controls, upstream precipitation variables, and any additional control
	variables to the column list.

	Parameters
	----------
	df : pandas.DataFrame
		The filtered claims or policies DataFrame with upstream wetland,
		impervious, and precipitation columns.
	time_col : str
		The time fixed-effects grouping. Must be 'state-year', 'county-year',
		or 'huc6-year'.
	x_var_type : str
		The functional form for wetland change variables. Must be 'continuous',
		'asymmetric', 'quadratic', 'sqrt', or 'asinh'.
	model_type : str
		The model type. Must be 'intensive' or 'extensive'.
	impervious : bool
		If True, includes upstream impervious surface change variables as
		controls.
	n_levels : int
		The number of upstream HUC12 levels to include (0 through n_levels).
	precip_var : str
		Suffix identifying the precipitation variable to use (e.g. '', 'alt1',
		'5day', 'alt1_5day'). An empty string uses the primary specification.
	controls : list of str
		Additional control variable column names to include in the model.

	Returns
	-------
	df : pandas.DataFrame
		The prepared DataFrame with the panel index set and any derived
		variables added.
	X_cols : list of str
		The ordered list of independent variable column names for estimation.
	"""

	### Print 
	print('\tPrepping data for model')

	### Set time fixed effects column
	if time_col == 'state-year': cols = ['state', 'year'] 
	if time_col == 'county-year': cols = ['state', 'countyCode', 'year']
	if time_col == 'huc6-year': 
		cols = ['huc6', 'year']

		### Define HUC6 column
		df = df[df['huc12'] > 10000]
		df['huc6'] = df['huc12'].astype('Int64').astype(str).str[:-2]

	### Define time column
	df[time_col] = df[cols].astype(str).agg('|'.join, axis=1)
	df[time_col] = df[time_col].apply(
		lambda x: int(hashlib.md5(x.encode()).hexdigest(), 16))
	df[time_col] = pd.to_numeric(df[time_col], downcast='float')

	### Set dataframe index for entity and time fixed effects 
	entity_col = 'property_id'
	df = df.set_index([entity_col, time_col])

	### Set X columns
	X_cols = []
	for i in range(n_levels+1):
		net_col = f'upstream{i}_netchange_area_ha'

		if x_var_type == 'continuous':
			X_cols.append(net_col)

		if x_var_type == 'asymmetric':
			loss_col = f'upstream{i}_loss_area_ha'
			gain_col = f'upstream{i}_gain_area_ha'

			X_cols.append(loss_col)
			X_cols.append(gain_col)

			df[loss_col] = np.where(df[net_col]<0, df[net_col]*-1, 0)
			df[gain_col] = np.where(df[net_col]>0, df[net_col], 0)

		if x_var_type == 'quadratic':
			loss_col = f'upstream{i}_loss_area_ha'
			gain_col = f'upstream{i}_gain_area_ha'

			X_cols.append(loss_col)
			X_cols.append(gain_col)

			df[loss_col] = np.where(df[net_col]<0, df[net_col]*-1, 0)
			df[gain_col] = np.where(df[net_col]>0, df[net_col], 0)

			loss_col_squared = f'upstream{i}_loss_area_ha_squared'
			gain_col_squared = f'upstream{i}_gain_area_ha_squared'

			X_cols.append(loss_col_squared)
			X_cols.append(gain_col_squared)

			df[loss_col_squared] = np.where(df[net_col]<0, df[net_col]*-1, 0) ** 2
			df[gain_col_squared] = np.where(df[net_col]>0, df[net_col], 0) ** 2

		if x_var_type == 'sqrt':
			loss_col = f'upstream{i}_loss_area_ha'
			gain_col = f'upstream{i}_gain_area_ha'

			X_cols.append(loss_col)
			X_cols.append(gain_col)

			df[loss_col] = np.where(df[net_col]<0, df[net_col]*-1, 0)
			df[gain_col] = np.where(df[net_col]>0, df[net_col], 0)

			loss_col_sqrt = f'upstream{i}_loss_area_ha_sqrt'
			gain_col_sqrt = f'upstream{i}_gain_area_ha_sqrt'

			X_cols.append(loss_col_sqrt)
			X_cols.append(gain_col_sqrt)

			df[loss_col_sqrt] = np.where(df[net_col]<0, df[net_col]*-1, 0) ** 0.5
			df[gain_col_sqrt] = np.where(df[net_col]>0, df[net_col], 0) ** 0.5

		if x_var_type == 'asinh':
			loss_col = f'upstream{i}_loss_area_ha'
			gain_col = f'upstream{i}_gain_area_ha'

			X_cols.append(loss_col)
			X_cols.append(gain_col)

			df[loss_col] = np.where(df[net_col]<0, df[net_col]*-1, 0)
			df[gain_col] = np.where(df[net_col]>0, df[net_col], 0)

			loss_col_asinh = f'upstream{i}_loss_area_ha_asinh'
			gain_col_asinh = f'upstream{i}_gain_area_ha_asinh'

			X_cols.append(loss_col_asinh)
			X_cols.append(gain_col_asinh)

			df[loss_col_asinh] = np.arcsinh(np.where(df[net_col]<0, df[net_col]*-1, 0))
			df[gain_col_asinh] = np.arcsinh(np.where(df[net_col]>0, df[net_col], 0))


	### Append impervious variables to X columns
	if impervious == True:
		for l in range(n_levels+1):
			X_cols.append(f'upstream{l}_netchange_impervious_area_ha')

	### Append rainfall variable(s) to X columns
	if model_type == 'intensive':

		### Iterate through N levels
		for l in range(n_levels+1):
			if precip_var == '':
				X_cols.append(f'upstream{l}_precip_dailymax')
			else:
				X_cols.append(f'upstream{l}_precip_dailymax_{precip_var}')

	if model_type == 'extensive':
		X_cols += [
			'upstream0_precip_yearmax', 
			'upstream1_precip_yearmax', 
			'upstream2_precip_yearmax',
			'upstream3_precip_yearmax', 
			'upstream4_precip_yearmax'
			]

	### Add other controls to model
	if len(controls) > 0:
		X_cols += controls 


	return df, X_cols


def ols(df, y_col, X_cols, model_name, model_type, cov_type, transform_precip):

	"""
	Fit a two-way fixed effects PanelOLS model and export results.

	Fits a PanelOLS model with both entity and time fixed effects,
	and exports the coefficient table to CSV and the full fitted model object
	to a pickle file.

	Parameters
	----------
	df : pandas.DataFrame
		Panel-indexed DataFrame prepared by prep_data(), with the outcome and
		all independent variables as columns.
	y_col : str
		Name of the dependent variable column. Must be one of 'payment_amount',
		'damage_amount', or 'claims_per_coverage'. Overridden to 'claim_binary'
		for extensive-margin models.
	X_cols : list of str
		Ordered list of independent variable column names, as returned by
		prep_data().
	model_name : int
		Numeric model identifier (1–22) used to name the output CSV and
		pickle files.
	model_type : str
		The model type. Must be 'intensive' or 'extensive'. Determines the
		outcome variable transformation applied.
	cov_type : str
		Covariance estimator passed to PanelOLS.fit(). Must be 'robust',
		'clustered', or 'clustered-entity-time'. The last option clusters
		standard errors by both entity and time simultaneously.
	transform_precip : bool
		If True, squares all precipitation variables before estimation.

	Returns
	-------
	None
	"""
	
	### Print
	print('\tFitting model\n')

	### Set model specifications
	if model_type == 'extensive':
		y_col = 'claim_binary'

	if y_col == 'damage_amount':
		df = df[df['damage_amount']>1000]

	if y_col == 'claims_per_coverage':
		df = df[df['coverage_amount']>=10000]
		df[y_col] = df['payment_amount'] / df['coverage_amount']

	### Subset dataframe to dependent and independent variable columns
	df = df[[y_col] + X_cols]
	
	### Change precip variable names
	for c in df.columns:
		if 'alt' in c or 'day' in c:
			df = df.rename(columns={c: c[:25]})

	### Fill NaN values with zeros
	df = df.fillna(0)

	### Set dependent variable
	y = df[y_col]

	### Log transform damage variable to ensure normal distribution
	if model_type == 'intensive':	
		y = np.log(y)

	### If transform precip is True, ... 
	if transform_precip == True:
		for c in df.columns:
			if 'precip' in c:
				df[c] = df[c]**2

	### Set independent variables
	X_cols = list(df.columns)
	X_cols.remove(y_col)
	X = df[X_cols]

	### Add constant to independent variables
	X = sm.add_constant(X)

	### Fit model
	model = PanelOLS(y, X, entity_effects=True, time_effects=True)
	
	if cov_type != 'clustered-entity-time':
		fit = model.fit(low_memory=True, cov_type=cov_type)
	else:
		fit = model.fit(low_memory=True, cov_type='clustered', 
			cluster_entity=True, cluster_time=True)

	### Print model
	print(fit)

	### Store model summary in Pandas dataframe
	df_summary = pd.DataFrame({
	    'var': fit.params.index,
	    'coef': fit.params,
	    'std_err': fit.std_errors,
	    'ci_l': fit.conf_int().lower,
	    'ci_u': fit.conf_int().upper,
	    'p_value': fit.pvalues
		}).reset_index(drop=True)

	### Export model summary to CSV
	csv_uri = os.path.join(paths.outputs_dir, f'Stats/{model_name}.csv')
	df_summary.to_csv(csv_uri, index=False)

	### Export model to pickle
	pickle_uri = os.path.join(paths.outputs_dir, f'Stats/{model_name}.pickle')
	with open(pickle_uri, "wb") as f:
	    pickle.dump(fit, f)


	return None

