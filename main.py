### Project name: The economic value of wetlands in reducing riverine flood losses in the US
### Script name: main.py
### Created by: Jesse D. Gourevitch
### Language: Python v3.9

### Import packages
import preprocessing, stats, postprocessing, figures, tables

def main():

	"""
	Run the full pipeline: preprocessing, statistical analysis, postprocessing,
	figures, and tables for the wetlands flood loss valuation project.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	########################## Preprocessing functions #########################

	print('Executing preprocessing functions...')

	### Watershed boundaries preprocessing functions
	preprocessing.extract_huc12_shps()

	### NLCD preprocessing functions
	preprocessing.summarize_nlcd_byhuc()
	preprocessing.summarize_nlcd_change_byhuc()
	preprocessing.summarize_nlcd_wetlandchange_byhuc()
	preprocessing.summarize_impervious_change_byhuc()

	### PRISM preprocessing functions
	preprocessing.download_prism()
	preprocessing.reproject_prism()
	preprocessing.summarize_prism_byhuc()

	### Join preprocessing functions for NFIP claims
	preprocessing.join_hucs2data(data='claims')
	preprocessing.join_nlcd2data(data='claims', variable='wetlands')
	preprocessing.join_prism2data(data='claims')
	preprocessing.join_nlcd2data(data='claims', variable='impervious')
	
	### Join preprocessing functions for NFIP policies
	preprocessing.join_hucs2data(data='policies')
	preprocessing.join_nlcd2data(data='policies', variable='wetlands')
	preprocessing.join_prism2data(data='policies')
	preprocessing.join_nlcd2data(data='policies',  variable='impervious')

	### Cleaning preprocessing functions
	preprocessing.clean_data(data='claims')
	preprocessing.clean_data(data='policies')

	########################### Statistical functions ##########################

	print('Executing statistical functions...')

	stats.execute()

	########################## Postprocessing functions ########################

	print('Executing postprocessing functions...')

	### Get ACS data
	postprocessing.get_acs_data()

	### Summarize data by HUC12
	postprocessing.get_hucs()
	postprocessing.summarize_lulc()
	postprocessing.summarize_wetlandchange()
	postprocessing.summarize_imperviouschange()
	postprocessing.summarize_claims()
	postprocessing.summarize_policies()
	postprocessing.summarize_landvalues()
	postprocessing.summarize_aal()
	postprocessing.estimate_cost_historical_losses()
	postprocessing.get_sackett_loss_scenarios()
	postprocessing.get_protected_hucs()

	### Merge summary data
	postprocessing.merge_summary_data()

	### Postprocessing analysis functions
	postprocessing.estimate_marginal_values()
	postprocessing.estimate_cost_sackett_loss_scenarios()

	### Distributional analysis
	postprocessing.distributional_analysis()

	### Prepare data to share
	postprocessing.prep_data_supplement()

	############################# Figures functions ############################

	print('Executing figure functions...')

	### Main text figures
	figures.figure_1()
	figures.figure_2()
	figures.figure_3()
	figures.figure_4()

	### Supplemental plots
	figures.figure_s1() # Extensive margin estimates
	figures.figure_s13() # Compare repeat and single claims samples
	figures.figure_s17() # Intensive margin estimates with 20 levels upstream watersheds
	figures.figure_s18() # Intensive margin estimates with alt precip aggregation schemes	
	figures.figure_s19() # Estimated effects of wetland change based on non-linear models

	### Supplemental maps
	figures.supplemental_maps('aal_2020') # Figure S2
	figures.supplemental_maps('average_annual_pif') # Figure S3
	figures.supplemental_maps('land_value') # Figure S4
	figures.supplemental_maps('baseline_fc_0_mid_perc_est') # Figure S5, Left
	figures.supplemental_maps('cost_sackett_loss_wr_cut_0_dr2_m') # Figure S5, Right
	figures.supplemental_maps('baseline_fc_1_mid_perc_est') # Figure S6, Left
	figures.supplemental_maps('cost_sackett_loss_wr_cut_1_dr2_m') # Figure S6, Right
	figures.supplemental_maps('baseline_fc_2_mid_perc_est') # Figure S7, Left
	figures.supplemental_maps('cost_sackett_loss_wr_cut_2_dr2_m') # Figure S7, Right
	figures.supplemental_maps('baseline_fc_3_mid_perc_est') # Figure S8, Left
	figures.supplemental_maps('cost_sackett_loss_wr_cut_3_dr2_m') # Figure S8, Right
	figures.supplemental_maps('baseline_fc_4_mid_perc_est') # Figure S9, Left
	figures.supplemental_maps('cost_sackett_loss_wr_cut_4_dr2_m') # Figure S9, Right
	figures.supplemental_maps('baseline_fc_5_mid_perc_est') # Figure S10, Left
	figures.supplemental_maps('cost_sackett_loss_wr_cut_5_dr2_m') # Figure S10, Right
	figures.supplemental_maps('baseline_fc_6_mid_perc_est') # Figure S11, Left
	figures.supplemental_maps('cost_sackett_loss_wr_cut_6_dr2_m') # Figure S11, Right
	figures.supplemental_maps('baseline_fc_7_mid_perc_est') # Figure S12, Left
	figures.supplemental_maps('cost_sackett_loss_wr_cut_7_dr2_m') # Figure S12, Right
	figures.supplemental_maps('wetland_area_ha_1985') # Figure S14
	figures.supplemental_maps('impv_area_ha_1985') # Figure S15
	figures.supplemental_maps('impvchange_area_ha_1985-2023') # Figure S16
	
	############################## Table functions #############################

	### Supplementary tables
	tables.table_1a()
	tables.table_1b()
	tables.table_1c()
	tables.table_2()
	tables.table_3()
	tables.table_4()
	tables.table_5()

	return None


if __name__ == '__main__':
	main()