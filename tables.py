### Project name: The economic value of wetlands in reducing riverine flood losses in the US
### Script name: tables.py
### Created by: Jesse D. Gourevitch
### Language: Python v3.9

### Import packages
import os
import pickle
import subprocess
import numpy as np
import pandas as pd
import statsmodels.api as sm

from stargazer.stargazer import Stargazer, LineLocation, Label

import paths

def table_1a():

	"""
	Generate Table 1a: regression results for alternative 7-day precipitation 
	specifications.

	Loads fitted model objects from pickle files for model specifications 2–5
	(intensive-margin, 7-day precipitation window, four spatial aggregation variants:
	mean-max, sum-max, and sum-sum compared to the primary mean-sum specification)
	and renders a side-by-side HTML regression table using the Stargazer package.
	The table shows wetland loss and gain coefficients at HUC12 levels 0–4, with
	impervious surface and precipitation controls. Property and state-year fixed
	effects, N observations, N units, and R² are reported in the footer. 

	Saved as table_1a.html.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	def read_pickle(pickle_uri):
		with open(pickle_uri, 'rb') as file:
		    model = pickle.load(file)

		return model

	### Read model pickles
	model2_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/2.pickle')
	model2 = read_pickle(model2_pickle_uri)
	
	model3_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/3.pickle')
	model3 = read_pickle(model3_pickle_uri)	
	
	model4_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/4.pickle')
	model4 = read_pickle(model4_pickle_uri)
	
	model5_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/5.pickle')
	model5 = read_pickle(model5_pickle_uri)

	### Create Stargazer table
	stargazer = Stargazer([model2, model3, model4, model5])

	stargazer.custom_columns([
		'Main spec: <br> mean-sum', 
		'Alt spec (a): <br> mean-max',
		'Alt spec (b): <br> sum-max',
		'Alt spec (c): <br> sum-sum'])
	stargazer.dependent_variable = 'Claim payment amount'

	### Set significant digits
	stargazer.significant_digits(6)

	### Set order of covariates
	stargazer.covariate_order([
		'upstream0_loss_area_ha', 
		'upstream1_loss_area_ha', 
		'upstream2_loss_area_ha', 
		'upstream3_loss_area_ha',
		'upstream4_loss_area_ha',

		'upstream0_gain_area_ha', 
		'upstream1_gain_area_ha', 
		'upstream2_gain_area_ha', 
		'upstream3_gain_area_ha',
		'upstream4_gain_area_ha',

		'upstream0_netchange_impervious_area_ha', 
		'upstream1_netchange_impervious_area_ha',
		'upstream2_netchange_impervious_area_ha', 
		'upstream3_netchange_impervious_area_ha',
		'upstream4_netchange_impervious_area_ha',

		'upstream0_precip_dailymax', 
		'upstream1_precip_dailymax', 
		'upstream2_precip_dailymax', 
		'upstream3_precip_dailymax',
		'upstream4_precip_dailymax',
		])

	### Add line with N observations
	stargazer.add_line('N observations', [
		f'{model2.nobs:,}',
		f'{model3.nobs:,}',
		f'{model4.nobs:,}',
		f'{model5.nobs:,}',
		], LineLocation.FOOTER_TOP)

	### Add line with N units
	stargazer.add_line('N units', [
		f'{int(model2.entity_info["total"]):,}',
		f'{int(model3.entity_info["total"]):,}',
		f'{int(model4.entity_info["total"]):,}',
		f'{int(model5.entity_info["total"]):,}',
		], LineLocation.FOOTER_TOP)

	### Add line with property FE
	stargazer.add_line(
		'Property FE', ['Yes', 'Yes', 'Yes', 'Yes'], 
		LineLocation.FOOTER_TOP)
	
	### Add line with state-year FE
	stargazer.add_line(
		'State-Year FE', ['Yes', 'Yes', 'Yes', 'Yes'], 
		LineLocation.FOOTER_TOP)

	### Add line with R-squared values
	stargazer.add_line(Label({'html': 'R<sup>2</sup>'}), [
		round(model2.rsquared_inclusive, 3),
		round(model3.rsquared_inclusive, 3),
		round(model4.rsquared_inclusive, 3),
		round(model5.rsquared_inclusive, 3)],
			LineLocation.FOOTER_TOP)

	### Hide 
	stargazer.show_r2 = False
	stargazer.show_degrees_of_freedom(False)
	stargazer.cov_spacing = 1 
	stargazer.show_residual_std_err = False
	stargazer.show_n = False
	stargazer.show_ngroups = False
	stargazer.show_model_numbers(False)

	### Rename covariates
	stargazer.rename_covariates({
		'upstream0_loss_area_ha': 'Wetland loss in level 0',
		'upstream1_loss_area_ha': 'Wetland loss in level 1', 
		'upstream2_loss_area_ha': 'Wetland loss in level 2', 
		'upstream3_loss_area_ha': 'Wetland loss in level 3', 
		'upstream4_loss_area_ha': 'Wetland loss in level 4', 
		'upstream0_gain_area_ha': 'Wetland gain in level 0', 
		'upstream1_gain_area_ha': 'Wetland gain in level 1', 
		'upstream2_gain_area_ha': 'Wetland gain in level 2', 
		'upstream3_gain_area_ha': 'Wetland gain in level 3', 
		'upstream4_gain_area_ha': 'Wetland gain in level 4',
		'upstream0_netchange_impervious_area_ha': 'Impervious change in level 0', 
		'upstream1_netchange_impervious_area_ha': 'Impervious change in level 1',  
		'upstream2_netchange_impervious_area_ha': 'Impervious change in level 2',  
		'upstream3_netchange_impervious_area_ha': 'Impervious change in level 3',  
		'upstream4_netchange_impervious_area_ha': 'Impervious change in level 4',  
		'upstream0_precip_dailymax': 'Precip in level 0',
		'upstream1_precip_dailymax': 'Precip in level 1',
		'upstream2_precip_dailymax': 'Precip in level 2',
		'upstream3_precip_dailymax': 'Precip in level 3',
		'upstream4_precip_dailymax': 'Precip in level 4',     
		})

	### Render table
	html_table = stargazer.render_html()

	### Write table
	table_uri = os.path.join(paths.tables_dir, 'table_1a.html')
	with open(table_uri, "w") as f:
	    f.write(html_table)

	### Open table

	subprocess.run(['open', table_uri])

	return None


def table_1b():

	"""
	Generate Table 1b: regression results for alternative 5-day precipitation 
	specifications.

	Loads fitted model objects from pickle files for model specifications 15–18
	(intensive-margin, 5-day precipitation window, four spatial aggregation variants:
	mean-sum, mean-max, sum-max, and sum-sum) and renders a side-by-side HTML
	regression table using the Stargazer package. The table structure mirrors
	Table 1a. Saved as table_1b.html.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	def read_pickle(pickle_uri):
		with open(pickle_uri, 'rb') as file:
		    model = pickle.load(file)

		return model

	### Read model pickles
	model2_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/15.pickle')
	model2 = read_pickle(model2_pickle_uri)
	
	model3_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/16.pickle')
	model3 = read_pickle(model3_pickle_uri)	
	
	model4_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/17.pickle')
	model4 = read_pickle(model4_pickle_uri)
	
	model5_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/18.pickle')
	model5 = read_pickle(model5_pickle_uri)

	### Create Stargazer table
	stargazer = Stargazer([model2, model3, model4, model5])

	stargazer.custom_columns([
		'Main spec: <br> mean-sum', 
		'Alt spec (a): <br> mean-max',
		'Alt spec (b): <br> sum-max',
		'Alt spec (c): <br> sum-sum'])
	stargazer.dependent_variable = 'Claim payment amount'

	### Set significant digits
	stargazer.significant_digits(6)

	### Set order of covariates
	stargazer.covariate_order([
		'upstream0_loss_area_ha', 
		'upstream1_loss_area_ha', 
		'upstream2_loss_area_ha', 
		'upstream3_loss_area_ha',
		'upstream4_loss_area_ha',

		'upstream0_gain_area_ha', 
		'upstream1_gain_area_ha', 
		'upstream2_gain_area_ha', 
		'upstream3_gain_area_ha',
		'upstream4_gain_area_ha',

		'upstream0_netchange_impervious_area_ha', 
		'upstream1_netchange_impervious_area_ha',
		'upstream2_netchange_impervious_area_ha', 
		'upstream3_netchange_impervious_area_ha',
		'upstream4_netchange_impervious_area_ha',

		'upstream0_precip_dailymax', 
		'upstream1_precip_dailymax', 
		'upstream2_precip_dailymax', 
		'upstream3_precip_dailymax',
		'upstream4_precip_dailymax',
		])

	### Add line with N observations
	stargazer.add_line('N observations', [
		f'{model2.nobs:,}',
		f'{model3.nobs:,}',
		f'{model4.nobs:,}',
		f'{model5.nobs:,}',
		], LineLocation.FOOTER_TOP)

	### Add line with N observations
	stargazer.add_line('N units', [
		f'{int(model2.entity_info["total"]):,}',
		f'{int(model3.entity_info["total"]):,}',
		f'{int(model4.entity_info["total"]):,}',
		f'{int(model5.entity_info["total"]):,}',
		], LineLocation.FOOTER_TOP)

	### Add line with property-level FE
	stargazer.add_line(
		'Property FE', ['Yes', 'Yes', 'Yes', 'Yes'], 
		LineLocation.FOOTER_TOP)

	### Add line with state-year FE
	stargazer.add_line(
		'State-Year FE', ['Yes', 'Yes', 'Yes', 'Yes'], 
		LineLocation.FOOTER_TOP)

	### Add line with R-squared values
	stargazer.add_line(Label({'html': 'R<sup>2</sup>'}), [
		round(model2.rsquared_inclusive, 3),
		round(model3.rsquared_inclusive, 3),
		round(model4.rsquared_inclusive, 3),
		round(model5.rsquared_inclusive, 3)],
			LineLocation.FOOTER_TOP)

	### Hide 
	stargazer.show_r2 = False
	stargazer.show_degrees_of_freedom(False)
	stargazer.cov_spacing = 1 
	stargazer.show_residual_std_err = False
	stargazer.show_n = False
	stargazer.show_ngroups = False
	stargazer.show_model_numbers(False)

	### Rename covariates
	stargazer.rename_covariates({
		'upstream0_loss_area_ha': 'Wetland loss in level 0',
		'upstream1_loss_area_ha': 'Wetland loss in level 1', 
		'upstream2_loss_area_ha': 'Wetland loss in level 2', 
		'upstream3_loss_area_ha': 'Wetland loss in level 3', 
		'upstream4_loss_area_ha': 'Wetland loss in level 4', 
		'upstream0_gain_area_ha': 'Wetland gain in level 0', 
		'upstream1_gain_area_ha': 'Wetland gain in level 1', 
		'upstream2_gain_area_ha': 'Wetland gain in level 2', 
		'upstream3_gain_area_ha': 'Wetland gain in level 3', 
		'upstream4_gain_area_ha': 'Wetland gain in level 4',
		'upstream0_netchange_impervious_area_ha': 'Impervious change in level 0', 
		'upstream1_netchange_impervious_area_ha': 'Impervious change in level 1',  
		'upstream2_netchange_impervious_area_ha': 'Impervious change in level 2',  
		'upstream3_netchange_impervious_area_ha': 'Impervious change in level 3',  
		'upstream4_netchange_impervious_area_ha': 'Impervious change in level 4',  
		'upstream0_precip_dailymax': 'Precip in level 0',
		'upstream1_precip_dailymax': 'Precip in level 1',
		'upstream2_precip_dailymax': 'Precip in level 2',
		'upstream3_precip_dailymax': 'Precip in level 3',
		'upstream4_precip_dailymax': 'Precip in level 4',     
		})

	### Render table
	html_table = stargazer.render_html()

	### Write table
	table_uri = os.path.join(paths.tables_dir, 'table_1b.html')
	with open(table_uri, "w") as f:
	    f.write(html_table)

	### Open table
	subprocess.run(['open', table_uri])

	return None


def table_1c():

	"""
	Generate Table 1c: regression results for alternative 30-day precipitation 
	specifications.

	Loads fitted model objects from pickle files for model specifications 18–22 and
	18 (intensive-margin, 30-day precipitation window, four spatial aggregation
	variants: mean-sum, mean-max, sum-max, and sum-sum) and renders a side-by-side
	HTML regression table using the Stargazer package. The table structure mirrors
	Table 1a. 

	Saved as table_1c.html.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	def read_pickle(pickle_uri):
		with open(pickle_uri, 'rb') as file:
		    model = pickle.load(file)

		return model

	### Read model pickles
	model2_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/19.pickle')
	model2 = read_pickle(model2_pickle_uri)
	
	model3_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/20.pickle')
	model3 = read_pickle(model3_pickle_uri)	
	
	model4_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/21.pickle')
	model4 = read_pickle(model4_pickle_uri)
	
	model5_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/22.pickle')
	model5 = read_pickle(model5_pickle_uri)

	### Create Stargazer table
	stargazer = Stargazer([model2, model3, model4, model5])

	stargazer.custom_columns([
		'Main spec: <br> mean-sum', 
		'Alt spec (a): <br> mean-max',
		'Alt spec (b): <br> sum-max',
		'Alt spec (c): <br> sum-sum'])
	stargazer.dependent_variable = 'Claim payment amount'

	### Set significant digits
	stargazer.significant_digits(6)

	### Set order of covariates
	stargazer.covariate_order([
		'upstream0_loss_area_ha', 
		'upstream1_loss_area_ha', 
		'upstream2_loss_area_ha', 
		'upstream3_loss_area_ha',
		'upstream4_loss_area_ha',

		'upstream0_gain_area_ha', 
		'upstream1_gain_area_ha', 
		'upstream2_gain_area_ha', 
		'upstream3_gain_area_ha',
		'upstream4_gain_area_ha',

		'upstream0_netchange_impervious_area_ha', 
		'upstream1_netchange_impervious_area_ha',
		'upstream2_netchange_impervious_area_ha', 
		'upstream3_netchange_impervious_area_ha',
		'upstream4_netchange_impervious_area_ha',

		'upstream0_precip_dailymax', 
		'upstream1_precip_dailymax', 
		'upstream2_precip_dailymax', 
		'upstream3_precip_dailymax',
		'upstream4_precip_dailymax',
		])

	### Add line with N observations
	stargazer.add_line('N observations', [
		f'{model2.nobs:,}',
		f'{model3.nobs:,}',
		f'{model4.nobs:,}',
		f'{model5.nobs:,}',
		], LineLocation.FOOTER_TOP)

	### Add line with N units
	stargazer.add_line('N units', [
		f'{int(model2.entity_info["total"]):,}',
		f'{int(model3.entity_info["total"]):,}',
		f'{int(model4.entity_info["total"]):,}',
		f'{int(model5.entity_info["total"]):,}',
		], LineLocation.FOOTER_TOP)

	### Add line with property-level FE
	stargazer.add_line('Property FE', ['Yes', 'Yes', 'Yes', 'Yes'], LineLocation.FOOTER_TOP)

	### Add line with state-year FE
	stargazer.add_line('State-Year FE', ['Yes', 'Yes', 'Yes', 'Yes'], LineLocation.FOOTER_TOP)

	### Add line with R-squared values
	stargazer.add_line(Label({'html': 'R<sup>2</sup>'}), [
		round(model2.rsquared_inclusive, 3),
		round(model3.rsquared_inclusive, 3),
		round(model4.rsquared_inclusive, 3),
		round(model5.rsquared_inclusive, 3)],
			LineLocation.FOOTER_TOP)

	### Hide 
	stargazer.show_r2 = False
	stargazer.show_degrees_of_freedom(False)
	stargazer.cov_spacing = 1 
	stargazer.show_residual_std_err = False
	stargazer.show_n = False
	stargazer.show_ngroups = False
	stargazer.show_model_numbers(False)

	### Rename covariates
	stargazer.rename_covariates({
		'upstream0_loss_area_ha': 'Wetland loss in level 0',
		'upstream1_loss_area_ha': 'Wetland loss in level 1', 
		'upstream2_loss_area_ha': 'Wetland loss in level 2', 
		'upstream3_loss_area_ha': 'Wetland loss in level 3', 
		'upstream4_loss_area_ha': 'Wetland loss in level 4', 
		'upstream0_gain_area_ha': 'Wetland gain in level 0', 
		'upstream1_gain_area_ha': 'Wetland gain in level 1', 
		'upstream2_gain_area_ha': 'Wetland gain in level 2', 
		'upstream3_gain_area_ha': 'Wetland gain in level 3', 
		'upstream4_gain_area_ha': 'Wetland gain in level 4',
		'upstream0_netchange_impervious_area_ha': 'Impervious change in level 0', 
		'upstream1_netchange_impervious_area_ha': 'Impervious change in level 1',  
		'upstream2_netchange_impervious_area_ha': 'Impervious change in level 2',  
		'upstream3_netchange_impervious_area_ha': 'Impervious change in level 3',  
		'upstream4_netchange_impervious_area_ha': 'Impervious change in level 4',  
		'upstream0_precip_dailymax': 'Precip in level 0',
		'upstream1_precip_dailymax': 'Precip in level 1',
		'upstream2_precip_dailymax': 'Precip in level 2',
		'upstream3_precip_dailymax': 'Precip in level 3',
		'upstream4_precip_dailymax': 'Precip in level 4',     
		})

	### Render table
	html_table = stargazer.render_html()

	### Write table
	table_uri = os.path.join(paths.tables_dir, 'table_1c.html')
	with open(table_uri, "w") as f:
	    f.write(html_table)

	### Open table
	subprocess.run(['open', table_uri])

	return None


def table_2():

	"""
	Generate Table 2: regression results for the extensive-margin 
	(claim probability) models.

	Loads fitted model objects from pickle files for model specifications 7 (balanced
	panel) and 8 (unbalanced panel) and renders a two-column HTML regression table
	using the Stargazer package. The dependent variable is a binary claim indicator.
	Covariates include wetland loss and gain, impervious surface change, and annual
	maximum precipitation at HUC12 levels 0–4. Property and state-year fixed effects,
	N observations, N units, and R² are reported in the footer. Saved as table_2.html.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	def read_pickle(pickle_uri):
		with open(pickle_uri, 'rb') as file:
		    model = pickle.load(file)

		return model

	### Read model pickles
	model7_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/7.pickle')
	model7 = read_pickle(model7_pickle_uri)
	
	model8_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/8.pickle')
	model8 = read_pickle(model8_pickle_uri)	

	### Create Stargazer table
	stargazer = Stargazer([model7, model8])

	### Create custom column labels
	stargazer.custom_columns(['Balanced panel', 'Unbalanced panel'])

	### Create custom dependent variable label
	stargazer.dependent_variable = 'Claim binary'

	### Set significant digits
	stargazer.significant_digits(6)

	### Set order of covariates
	stargazer.covariate_order([
		'upstream0_loss_area_ha', 
		'upstream1_loss_area_ha', 
		'upstream2_loss_area_ha', 
		'upstream3_loss_area_ha',
		'upstream4_loss_area_ha',

		'upstream0_gain_area_ha', 
		'upstream1_gain_area_ha', 
		'upstream2_gain_area_ha', 
		'upstream3_gain_area_ha',
		'upstream4_gain_area_ha',

		'upstream0_netchange_impervious_area_ha', 
		'upstream1_netchange_impervious_area_ha',
		'upstream2_netchange_impervious_area_ha', 
		'upstream3_netchange_impervious_area_ha',
		'upstream4_netchange_impervious_area_ha',

		'upstream0_precip_yearmax', 
		'upstream1_precip_yearmax', 
		'upstream2_precip_yearmax', 
		'upstream3_precip_yearmax',
		'upstream4_precip_yearmax',
		])

	### Hide 
	stargazer.show_r2 = False
	stargazer.show_degrees_of_freedom(False)
	stargazer.cov_spacing = 1 
	stargazer.show_residual_std_err = False
	stargazer.show_n = False
	stargazer.show_ngroups = False 
	stargazer.show_model_numbers(False)

	### Add line with N observations
	stargazer.add_line('N observations', [
		f'{model7.nobs:,}',
		f'{model8.nobs:,}',
		], LineLocation.FOOTER_TOP)

	### Add line with N units
	stargazer.add_line('N units', [
		f'{int(model7.entity_info["total"]):,}',
		f'{int(model8.entity_info["total"]):,}',
		], LineLocation.FOOTER_TOP)

	### Add line with property-level Fe
	stargazer.add_line('Property FE', ['Yes', 'Yes'], LineLocation.FOOTER_TOP)

	### Add line with state-year FE
	stargazer.add_line('State-Year FE', ['Yes', 'Yes'], LineLocation.FOOTER_TOP)

	### Add line with R-squared values
	stargazer.add_line(Label({'html': 'R<sup>2</sup>'}), [
		round(model7.rsquared_inclusive, 3),
		round(model8.rsquared_inclusive, 3)],
			LineLocation.FOOTER_TOP)

	### Rename covariates
	stargazer.rename_covariates({
		'upstream0_loss_area_ha': 'Wetland loss in level 0',
		'upstream1_loss_area_ha': 'Wetland loss in level 1', 
		'upstream2_loss_area_ha': 'Wetland loss in level 2', 
		'upstream3_loss_area_ha': 'Wetland loss in level 3', 
		'upstream4_loss_area_ha': 'Wetland loss in level 4', 
		'upstream0_gain_area_ha': 'Wetland gain in level 0', 
		'upstream1_gain_area_ha': 'Wetland gain in level 1', 
		'upstream2_gain_area_ha': 'Wetland gain in level 2', 
		'upstream3_gain_area_ha': 'Wetland gain in level 3', 
		'upstream4_gain_area_ha': 'Wetland gain in level 4',
		'upstream0_netchange_impervious_area_ha': 'Impervious change in level 0', 
		'upstream1_netchange_impervious_area_ha': 'Impervious change in level 1',  
		'upstream2_netchange_impervious_area_ha': 'Impervious change in level 2',  
		'upstream3_netchange_impervious_area_ha': 'Impervious change in level 3',  
		'upstream4_netchange_impervious_area_ha': 'Impervious change in level 4',  
		'upstream0_precip_yearmax': 'Precip in level 0',
		'upstream1_precip_yearmax': 'Precip in level 1',
		'upstream2_precip_yearmax': 'Precip in level 2',
		'upstream3_precip_yearmax': 'Precip in level 3',
		'upstream4_precip_yearmax': 'Precip in level 4',     
		})

	### Render table
	html_table = stargazer.render_html()

	### Write table
	table_uri = os.path.join(paths.tables_dir, 'table_2.html')
	with open(table_uri, "w") as f:
	    f.write(html_table)

	### Open table
	subprocess.run(['open', table_uri])

	return None


def table_3():

	"""
	Generate Table 3: regression results across alternative outcome variable 
	specifications.

	Loads fitted model objects from pickle files for model specifications 1, 9, and
	14 and renders a three-column HTML regression table using the Stargazer package.
	Each column uses a different dependent variable: claim payment amount (primary),
	property damage amount (model 9), and claim payment per dollar of coverage (model
	14). All three specifications use the same intensive-margin sample, wetland loss
	and gain covariates at HUC12 levels 0–4, and property and state-year fixed effects.
	
	Saved as table_3.html.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	def read_pickle(pickle_uri):
		with open(pickle_uri, 'rb') as file:
		    model = pickle.load(file)

		return model

	### Read model pickles
	model1_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/1.pickle')
	model1 = read_pickle(model1_pickle_uri)
	
	model9_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/9.pickle')
	model9 = read_pickle(model9_pickle_uri)	

	model14_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/14.pickle')
	model14 = read_pickle(model14_pickle_uri)	

	### Create Stargazer table
	stargazer = Stargazer([model1, model9, model14])

	### Create custom column labels
	stargazer.custom_columns([
		'Dependent variable: <br> Claim payment amount', 
		'Dependent variable: <br> Property damage amount',
		'Dependent variable: <br> Claims payment per dollar coverage'
		], [1,1,1])

	### Set significant digits
	stargazer.significant_digits(6)

	### Set order of covariates
	stargazer.covariate_order([
		'upstream0_loss_area_ha', 
		'upstream1_loss_area_ha', 
		'upstream2_loss_area_ha', 
		'upstream3_loss_area_ha',
		'upstream4_loss_area_ha',

		'upstream0_gain_area_ha', 
		'upstream1_gain_area_ha', 
		'upstream2_gain_area_ha', 
		'upstream3_gain_area_ha',
		'upstream4_gain_area_ha',

		'upstream0_netchange_impervious_area_ha', 
		'upstream1_netchange_impervious_area_ha',
		'upstream2_netchange_impervious_area_ha', 
		'upstream3_netchange_impervious_area_ha',
		'upstream4_netchange_impervious_area_ha',

		'upstream0_precip_dailymax', 
		'upstream1_precip_dailymax', 
		'upstream2_precip_dailymax', 
		'upstream3_precip_dailymax',
		'upstream4_precip_dailymax',
		])

	### Add line with N observations
	stargazer.add_line('N observations', [
		f'{model1.nobs:,}',
		f'{model9.nobs:,}',
		f'{model14.nobs:,}',
		], LineLocation.FOOTER_TOP)

	### Add line with N observations
	stargazer.add_line('N units', [
		f'{int(model1.entity_info["total"]):,}',
		f'{int(model9.entity_info["total"]):,}',
		f'{int(model14.entity_info["total"]):,}',
		], LineLocation.FOOTER_TOP)

	### Add line with property-level FE
	stargazer.add_line(
		'Property FE', ['Yes', 'Yes', 'Yes'], LineLocation.FOOTER_TOP)

	### Add line with state-year FE
	stargazer.add_line(
		'State-Year FE', ['Yes', 'Yes', 'Yes'], LineLocation.FOOTER_TOP)

	### Add line with R-squared values
	stargazer.add_line(Label({'html': 'R<sup>2</sup>'}), [
		round(model1.rsquared_inclusive, 3),
		round(model9.rsquared_inclusive, 3),
		round(model14.rsquared_inclusive, 3),
		], LineLocation.FOOTER_TOP)

	### Hide 
	stargazer.show_r2 = False
	stargazer.show_degrees_of_freedom(False)
	stargazer.cov_spacing = 1 
	stargazer.show_residual_std_err = False
	stargazer.show_n = False
	stargazer.show_ngroups = False 
	stargazer.show_model_numbers(False)

	### Rename covariates
	stargazer.rename_covariates({
		'upstream0_loss_area_ha': 'Wetland loss in level 0',
		'upstream1_loss_area_ha': 'Wetland loss in level 1', 
		'upstream2_loss_area_ha': 'Wetland loss in level 2', 
		'upstream3_loss_area_ha': 'Wetland loss in level 3', 
		'upstream4_loss_area_ha': 'Wetland loss in level 4', 
		'upstream0_gain_area_ha': 'Wetland gain in level 0', 
		'upstream1_gain_area_ha': 'Wetland gain in level 1', 
		'upstream2_gain_area_ha': 'Wetland gain in level 2', 
		'upstream3_gain_area_ha': 'Wetland gain in level 3', 
		'upstream4_gain_area_ha': 'Wetland gain in level 4',
		'upstream0_netchange_impervious_area_ha': 'Impervious change in level 0', 
		'upstream1_netchange_impervious_area_ha': 'Impervious change in level 1',  
		'upstream2_netchange_impervious_area_ha': 'Impervious change in level 2',  
		'upstream3_netchange_impervious_area_ha': 'Impervious change in level 3',  
		'upstream4_netchange_impervious_area_ha': 'Impervious change in level 4',  
		'upstream0_precip_dailymax': 'Precip in level 0',
		'upstream1_precip_dailymax': 'Precip in level 1',
		'upstream2_precip_dailymax': 'Precip in level 2',
		'upstream3_precip_dailymax': 'Precip in level 3',
		'upstream4_precip_dailymax': 'Precip in level 4',     
		})

	### Render table
	html_table = stargazer.render_html()

	### Write table
	table_uri = os.path.join(paths.tables_dir, 'table_3.html')
	with open(table_uri, "w") as f:
	    f.write(html_table)

	### Open table
	subprocess.run(['open', table_uri])

	return None


def table_4():

	"""
	Generate Table 4: regression results for non-linear functional form specifications.

	Loads fitted model objects from pickle files for model specifications 1, 11, 12,
	and 13 and renders a four-column HTML regression table using the Stargazer package.
	Each column uses a different functional form for the wetland change variable: linear
	(primary), quadratic (model 11), square root (model 12), and inverse hyperbolic sine
	(model 13). Coefficients for both the base term and the non-linear transformation
	term are shown for each upstream HUC12 level. R² and log likelihood are reported
	alongside standard footer statistics. 

	Saved as table_4.html.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	def read_pickle(pickle_uri):
		with open(pickle_uri, 'rb') as file:
		    model = pickle.load(file)

		return model

	### Read model pickles
	model1_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/1.pickle')
	model1 = read_pickle(model1_pickle_uri)
	
	model11_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/11.pickle')
	model11 = read_pickle(model11_pickle_uri)	
	
	model12_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/12.pickle')
	model12 = read_pickle(model12_pickle_uri)
	
	model13_pickle_uri = os.path.join(paths.outputs_dir, f'Stats/13.pickle')
	model13 = read_pickle(model13_pickle_uri)

	### Create Stargazer table
	stargazer = Stargazer([model1, model11, model12, model13])

	### create custom column labels
	stargazer.custom_columns([
		'Main spec', 
		'Alt spec (a): <br> (squared)',
		'Alt spec (b): <br> (sqrt)',
		'Alt spec (c): <br> (asinh)'])

	### Create custom dependent variable label
	stargazer.dependent_variable = 'Claim payment amount'

	### Set significant digits
	stargazer.significant_digits(7)

	### Set order of covariates
	stargazer.covariate_order([
		'upstream0_loss_area_ha', 
		'upstream1_loss_area_ha', 
		'upstream2_loss_area_ha', 
		'upstream3_loss_area_ha',
		'upstream4_loss_area_ha',

		'upstream0_loss_area_ha_squared', 
		'upstream1_loss_area_ha_squared', 
		'upstream2_loss_area_ha_squared', 
		'upstream3_loss_area_ha_squared',
		'upstream4_loss_area_ha_squared',

		'upstream0_loss_area_ha_sqrt', 
		'upstream1_loss_area_ha_sqrt', 
		'upstream2_loss_area_ha_sqrt', 
		'upstream3_loss_area_ha_sqrt',
		'upstream4_loss_area_ha_sqrt',

		'upstream0_loss_area_ha_asinh', 
		'upstream1_loss_area_ha_asinh', 
		'upstream2_loss_area_ha_asinh', 
		'upstream3_loss_area_ha_asinh',
		'upstream4_loss_area_ha_asinh',
		])

	### Add line with N observations
	stargazer.add_line('N observations', [
		f'{model1.nobs:,}',
		f'{model11.nobs:,}',
		f'{model12.nobs:,}',
		f'{model13.nobs:,}',
		], LineLocation.FOOTER_TOP)

	### Add line with N unites
	stargazer.add_line('N units', [
		f'{int(model1.entity_info["total"]):,}',
		f'{int(model11.entity_info["total"]):,}',
		f'{int(model12.entity_info["total"]):,}',
		f'{int(model13.entity_info["total"]):,}',
		], LineLocation.FOOTER_TOP)

	### Add line with property-level FE
	stargazer.add_line(
		'Property FE', ['Yes', 'Yes', 'Yes', 'Yes'], LineLocation.FOOTER_TOP)
	
	### Add line with state-year FE
	stargazer.add_line(
		'State-Year FE', ['Yes', 'Yes', 'Yes', 'Yes'], LineLocation.FOOTER_TOP)

	### Add line with R-squared values
	stargazer.add_line(Label({'html': 'R<sup>2</sup>'}), [
		round(model1.rsquared_inclusive, 5),
		round(model11.rsquared_inclusive, 5),
		round(model12.rsquared_inclusive, 5),
		round(model13.rsquared_inclusive, 5)],
			LineLocation.FOOTER_TOP)

	### Add line with log likelihood values
	stargazer.add_line(Label({'html': 'Log Likelihood'}), [
		round(model1.loglik, 0),
		round(model11.loglik, 0),
		round(model12.loglik, 0),
		round(model13.loglik, 0)],
			LineLocation.FOOTER_TOP)

	### Hide 
	stargazer.show_r2 = False
	stargazer.show_degrees_of_freedom(False)
	stargazer.cov_spacing = 1 
	stargazer.show_residual_std_err = False
	stargazer.show_n = False
	stargazer.show_ngroups = False
	stargazer.show_model_numbers(False)

	### Rename covariates
	stargazer.rename_covariates({
		'upstream0_loss_area_ha': 'Wetland loss in level 0',
		'upstream1_loss_area_ha': 'Wetland loss in level 1', 
		'upstream2_loss_area_ha': 'Wetland loss in level 2', 
		'upstream3_loss_area_ha': 'Wetland loss in level 3', 
		'upstream4_loss_area_ha': 'Wetland loss in level 4', 

		'upstream0_loss_area_ha_sqrt': 'Wetland loss in level 0 (sqrt)',
		'upstream1_loss_area_ha_sqrt': 'Wetland loss in level 1 (sqrt)',
		'upstream2_loss_area_ha_sqrt': 'Wetland loss in level 2 (sqrt)',
		'upstream3_loss_area_ha_sqrt': 'Wetland loss in level 3 (sqrt)',
		'upstream4_loss_area_ha_sqrt': 'Wetland loss in level 4 (sqrt)',

		'upstream0_loss_area_ha_squared': 'Wetland loss in level 0 (squared)',
		'upstream1_loss_area_ha_squared': 'Wetland loss in level 1 (squared)',
		'upstream2_loss_area_ha_squared': 'Wetland loss in level 2 (squared)',
		'upstream3_loss_area_ha_squared': 'Wetland loss in level 3 (squared)',
		'upstream4_loss_area_ha_squared': 'Wetland loss in level 4 (squared)',

		'upstream0_loss_area_ha_asinh': 'Wetland loss in level 0 (asinh)',
		'upstream1_loss_area_ha_asinh': 'Wetland loss in level 1 (asinh)',
		'upstream2_loss_area_ha_asinh': 'Wetland loss in level 2 (asinh)',
		'upstream3_loss_area_ha_asinh': 'Wetland loss in level 3 (asinh)',
		'upstream4_loss_area_ha_asinh': 'Wetland loss in level 4 (asinh)',
		})

	### Render table
	html_table = stargazer.render_html()

	### Write table
	table_uri = os.path.join(paths.tables_dir, 'table_4.html')
	with open(table_uri, "w") as f:
	    f.write(html_table)

	### Open table
	subprocess.run(['open', table_uri])

	return None


def table_5():

	"""
	Generate Table 5: summary of marginal flood mitigation values and 
	benefit-cost ratios.

	Reads huc_summary.csv and computes seven summary statistics across five 
	discount rates (1, 2, 3, 5, 7%), formatted with mean and 95% CI bounds:
	  a. Mean marginal NPV per ha across HUC12s
	  b. Median marginal NPV per ha across HUC12s
	  c. 90th percentile marginal NPV per ha
	  d. 99th percentile marginal NPV per ha
	  e. Total aggregate value of wetlands at risk under the Sackett v. EPA
	     semi-permanently flooded scenario (in $ billions)
	  f. Percentage of HUC12s where marginal NPV exceeds land acquisition cost (BCR > 1)
	  g. Percentage of HUC12s where marginal NPV exceeds land acquisition cost by 5× (BCR > 5)

	Saved as table_5.html.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Make dummy data
	X = pd.DataFrame({'const': [1, 1, 1], 'x': [1, 2, 3]})
	y = pd.Series([1, 2, 3])

	### Fit  dummy model
	dummy = sm.OLS(y, X).fit()

	### Create Stargazer table
	stargazer = Stargazer([dummy]*5)
	stargazer.covariate_order([])
	stargazer.custom_columns(['1%', '2%', '3%', '5%', '7%'], [1]*5)

	### Read outputs CSV to Pandas dataframe
	df = pd.read_csv(os.path.join(paths.outputs_dir, 'huc_summary.csv'))

	### Create empty value lists
	values_list_a = []
	values_list_b = []
	values_list_c = []
	values_list_d = []
	values_list_e = []
	values_list_f = []
	values_list_g = []

	### Get data
	for p in [1, 2, 3, 5, 7]:

		m = "${:,.0f}".format(df[f'marginal_npv_2020_dr{p}_m'].mean())
		l = "${:,.0f}".format(df[f'marginal_npv_2020_dr{p}_ci_l'].mean())
		u = "${:,.0f}".format(df[f'marginal_npv_2020_dr{p}_ci_u'].mean())
		s = f'{m}<br>({l} - {u})'
		values_list_a.append(s)

		m = "${:,.0f}".format(df[f'marginal_npv_2020_dr{p}_m'].median())
		l = "${:,.0f}".format(df[f'marginal_npv_2020_dr{p}_ci_l'].median())
		u = "${:,.0f}".format(df[f'marginal_npv_2020_dr{p}_ci_u'].median())
		s = f'{m}<br>({l} - {u})'
		values_list_b.append(s)

		m = "${:,.0f}".format(np.percentile(df[f'marginal_npv_2020_dr{p}_m'], 90))
		l = "${:,.0f}".format(np.percentile(df[f'marginal_npv_2020_dr{p}_ci_l'], 90))
		u = "${:,.0f}".format(np.percentile(df[f'marginal_npv_2020_dr{p}_ci_u'], 90))
		s = f'{m}<br>({l} - {u})'
		values_list_c.append(s)	

		m = "${:,.0f}".format(np.percentile(df[f'marginal_npv_2020_dr{p}_m'], 99))
		l = "${:,.0f}".format(np.percentile(df[f'marginal_npv_2020_dr{p}_ci_l'], 99))
		u = "${:,.0f}".format(np.percentile(df[f'marginal_npv_2020_dr{p}_ci_u'], 99))
		s = f'{m}<br>({l} - {u})'
		values_list_d.append(s)	

		m = "${:,.0f}".format(df[f'cost_sackett_loss_wr_cut_5_dr{p}_m'].sum() / 10**9)
		l = "${:,.0f}".format(df[f'cost_sackett_loss_wr_cut_5_dr{p}_ci_l'].sum() / 10**9)
		u = "${:,.0f}".format(df[f'cost_sackett_loss_wr_cut_5_dr{p}_ci_u'].sum() / 10**9)
		s = f'{m} billion <br>({l} billion - {u} billion)'
		values_list_e.append(s)

		m = "{:.1%}".format(len(df[df[f'bcr_2020_dr{p}_m']>1]) / len(df))
		l = "{:.1%}".format(len(df[df[f'bcr_2020_dr{p}_ci_l']>1]) / len(df))
		u = "{:.1%}".format(len(df[df[f'bcr_2020_dr{p}_ci_u']>1]) / len(df))
		s = f'{m} <br>({l} - {u})'
		values_list_f.append(s)

		m = "{:.1%}".format(len(df[df[f'bcr_2020_dr{p}_m']>5]) / len(df))
		l = "{:.1%}".format(len(df[df[f'bcr_2020_dr{p}_ci_l']>5]) / len(df))
		u = "{:.1%}".format(len(df[df[f'bcr_2020_dr{p}_ci_u']>5]) / len(df))
		s = f'{m} <br>({l} - {u})'
		values_list_g.append(s)


	### Add lines
	stargazer.add_line(Label('(a)'), values_list_a)
	stargazer.add_line(Label('(b)'), values_list_b)
	stargazer.add_line(Label('(c)'), values_list_c)
	stargazer.add_line(Label('(d)'), values_list_d)
	stargazer.add_line(Label('(e)'), values_list_e)
	stargazer.add_line(Label('(f)'), values_list_f)
	stargazer.add_line(Label('(g)'), values_list_g)

	### Add custom notes
	stargazer.add_custom_notes([
		'a)	The average marginal net present value across HUC12 sub-watersheds',
		'b) The median marginal net present value across HUC12 sub-watersheds',
		'c)	The 90th percentile of marginal net present values across HUC12 sub-watersheds',
		'd)	The 99th percentile of marginal net presents values across HUC12 sub-watersheds',
		'e)	The total value of flood mitigation benefits provided by non-WOTUS wetlands (assuming that wetlands must be at least semi-permanently flooded to be considered WOTUS)',
		'f)	The percentage of HUC12 sub-watersheds where the marginal net present value of flood mitigation benefits outweighs the costs of land acquisition',
		'g)	The percentage of HUC12 sub-watersheds where the marginal net present value of flood mitigation benefits outweighs the costs of land acquisition by more than 5-to-1'
		])

	### Format table
	stargazer.show_r2 = False
	stargazer.show_f_statistic = False
	stargazer.show_adj_r2 = False
	stargazer.show_degrees_of_freedom(False)
	stargazer.cov_spacing = 2 
	stargazer.show_residual_std_err = False
	stargazer.show_n = False
	stargazer.show_ngroups = False
	stargazer.append_notes(False)
	stargazer.show_model_numbers(False)
	stargazer.dependent_variable = ''
	stargazer.dep_var_name = 'Discount rate'

	### Render table
	html_table = stargazer.render_html()

	### Write table
	table_uri = os.path.join(paths.tables_dir, 'table_5.html')
	with open(table_uri, "w") as f:
	    f.write(html_table)

	### Open table
	subprocess.run(['open', table_uri])

	return None

