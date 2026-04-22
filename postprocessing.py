### Project name: The economic value of wetlands in reducing riverine flood losses in the US
### Script name: postprocessing.py
### Created by: Jesse D. Gourevitch
### Language: Python v3.9

### Import packages
import os
import us
import cpi
import numpy as np
import pandas as pd
import geopandas as gpd

from census import Census
from scipy.stats import norm

import paths, stats, utils


def get_acs_data():

	"""
	Download ACS 5-year demographic data by Census tract from the Census API.

	Retrieves total population, non-Hispanic white population, and median
	household income at the Census tract level for all CONUS states for the
	2019 and 2022 ACS 5-year estimates. Calculates the share of the population
	that is non-Hispanic white and exports one CSV file per ACS year.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tJoining ACS data to data')

	### Initialize Census API key
	api_key = os.environ.get('Census_API_Key')

	### Initialize access to Census API using key
	c = Census(api_key)

	### Initialize list of ACS variable names
	acs_vars = [
		'B01001_001E', # Total number of households
		'B03002_003E', # Total number of white non-Hispanic households
		'B19013_001E', # Median household income
		]	

	### Iterate through ACS years
	for yr in [2019, 2022]:

		### Initialize empty list to store dataframe
		df_list = []

		### Iterate through US states
		for state in us.states.STATES:
			print(f'\t\tPulling {state} ACS data')

			### Get ACS data 
			acs_data = c.acs5.state_county_tract(
				acs_vars, state.fips, Census.ALL, Census.ALL, year=yr)

			### Store data in Pandas dataframe
			df = pd.DataFrame(acs_data)	

			### Append dataframe to list
			df_list.append(df)


		### Concatenate dataframes in list
		df_acs = pd.concat(df_list, ignore_index=True)

		### Create censusTract column in ACS dataframe
		df_acs['censusTract'] = df_acs['state'] + df_acs['county'] + df_acs['tract']

		### Change column names
		df_acs = df_acs.rename(columns={
			'B01001_001E': 'tract_pop',
			'B03002_003E': 'tract_pop_white',
			'B19013_001E': 'tract_income',
			})

		### Calculate percent population white
		df_acs['tract_perc_pop_white'] = df_acs['tract_pop_white'] / df_acs['tract_pop']

		### Subset columns
		df_acs = df_acs[['censusTract', 'tract_perc_pop_white', 'tract_income']]

		### Initialize path to export CSV file
		export_csv_uri = os.path.join(
			paths.outputs_dir, f'Intermediate/Postprocessing/acs_{yr}.csv')

		### Export dataframe to CSV file
		df_acs.to_csv(export_csv_uri, index=False)

	return None


def get_hucs():

	"""
	Extract HUC12 identifiers and downstream HUC12 pointers from the WBD shapefile.

	Reads the national HUC12 shapefile and extracts the 'huc12' and 'tohuc'
	fields, which encode the downstream-flow relationship between watersheds.
	Exports a two-column CSV.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tGetting list of HUC12 watersheds')

	### Initialize path to HUC12 shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Read HUC12 shapefile to GeoPandas dataframe
	df = gpd.read_file(huc_shp_uri, columns=['huc12', 'tohuc'])

	### Convert 'tohuc' column to type int
	df['tohuc'] = pd.to_numeric(df['tohuc'], errors='coerce')
	df['tohuc'] = df['tohuc'].astype('Int64')

	### Subset columns
	df = df[['huc12', 'tohuc']]

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/huc.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def summarize_lulc():

	"""
	Summarize wetland area by HUC12 watershed for 1985 and 2023.

	Reads the long-format NLCD land cover summary CSV produced by
	preprocessing.summarize_nlcd_byhuc12(), subsets to NLCD wetland classes
	(90 = woody wetlands, 95 = emergent herbaceous wetlands), and pivots to a
	wide format with one row per HUC12 containing wetland area in hectares for
	1985 and 2023. Exports the result to a CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tGetting LULC summary data')

	### Initialize path to NLCD LULC summary CSV file
	lulc_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/NLCD/lulc_summary.csv')

	### Read CSV file
	df = pd.read_csv(lulc_csv_uri)

	### Rename HUC column
	df = df.rename(columns={'huc': 'huc12'})

	### Subset data to wetlands only
	df = df[(df['lc']==90) | (df['lc']==95)]

	### Subset data to 1985 and 2023
	df_1985 = df[df['year']==1985]
	df_2023 = df[df['year']==2023]

	### Rename columns
	df_1985 = df_1985.rename(columns={'area_ha': 'wetland_area_ha_1985'})
	df_2023 = df_2023.rename(columns={'area_ha': 'wetland_area_ha_2023'})

	### Drop columns
	df_1985 = df_1985.drop(['year', 'lc', 'px_count'], axis=1)
	df_2023 = df_2023.drop(['year', 'lc', 'px_count'], axis=1)

	### Groupby by HUC
	df_1985 = df_1985.groupby('huc12', as_index=False).sum()
	df_2023 = df_2023.groupby('huc12', as_index=False).sum()

	### Join to final dataframe
	df = df_1985.merge(df_2023, on='huc12', how='outer')

	### Fill NAs with zero
	df = df.fillna(0)

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/lulc.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def summarize_wetlandchange():

	"""
	Extract net wetland area change from 1985 to 2023 by HUC12 watershed.

	Reads the full wetland change summary CSV in chunks and subsets to the
	1985–2023 period. Retains HUC12 identifiers, total watershed area, and net
	wetland change in hectares, and exports the result to a CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tGetting wetland change data')

	### Initialize path to wetland change summary CSV file
	wetlands_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/NLCD/wetland_change_summary.csv')

	### Create empty list to store dataframe chunks
	chunk_list = []

	### Set chunksize to read policies data
	chunksize = 10 ** 6

	### Read CSV file in chunks
	read_csv_args = {'chunksize':chunksize, 'low_memory':False}
	for chunk in pd.read_csv(wetlands_csv_uri, **read_csv_args):
	      
		### Subset chunk
		chunk = chunk[(chunk['t0']==1985) & (chunk['t1']==2023)] 

		### Append subset chunk to chunk list
		chunk_list.append(chunk)

	### Concatenate list of chunks
	df = pd.concat(chunk_list, ignore_index=True, sort=False)

	### Rename columns
	df = df.rename(columns={
		'netchange_area_ha': 'wetlandchange_area_ha_1985-2023'})

	### Drop columns
	df = df[['huc12', 'total_area_ha', 'wetlandchange_area_ha_1985-2023']]

	### Fill NAs with zero
	df = df.fillna(0)

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/wetland_change.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def summarize_imperviouschange():

	"""
	Extract net impervious surface area change from 1985 to 2023 by HUC12 watershed.

	Reads the impervious surface change CSV produced by
	preprocessing.summarize_impervious_change_byhuc(), subsets to the 2023
	endpoint, and retains the baseline impervious area in 1985 and the net
	change through 2023 (restricted to pixels that were not classified as
	wetlands at baseline). Exports the result to a CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tGetting impervious change data')

	### Initialize path to wetland change summary CSV file
	impervious_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/NLCD/Impervious_Change_ByYear.csv')

	### Read CSV
	df = pd.read_csv(impervious_csv_uri, low_memory=False)

	### Subset to 2023
	df = df[df['t1']==2023]

	### Drop columns
	df = df[['huc12', 'impv_area_ha_t0_notwetlands', 
		'change_impv_area_ha_to_t1_notwetlands']]

	### Rename columns
	df = df.rename(columns={
		'impv_area_ha_t0_notwetlands': 'impv_area_ha_1985',
		'change_impv_area_ha_to_t1_notwetlands': 'impvchange_area_ha_1985-2023'})

	### Replace NaN string with 0
	df = df.replace('--', 0)

	### Change data types
	df['impv_area_ha_1985'] = df['impv_area_ha_1985'].astype(float)
	df['impvchange_area_ha_1985-2023'] = df['impvchange_area_ha_1985-2023'].astype(float)

	### Fill NAs with zero
	df = df.fillna(0)

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/impervious_change.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def summarize_claims():

	"""
	Summarize NFIP flood insurance claims by HUC12 watershed.

	Reads the final claims dataset, applies the same sample restrictions used
	in the statistical models (via stats.filter_claimsdata()), and aggregates
	to the HUC12 level. Computes the number of unique insured properties with
	at least one claim and the average annual total claim payment (summed over
	the 1985–2023 study period and divided by 38 years). Exports the result
	to a CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tGetting NFIP claims data')

	### Initialize path to wetland change summary CSV file
	claims_csv_uri = os.path.join(paths.outputs_dir, 'claims_final.csv')

	### Read claims CSV file to Pandas dataframe
	df = pd.read_csv(claims_csv_uri, low_memory=False)

	### Filter claims data using function in stats.py
	df = stats.filter_claimsdata(df, 'extensive')

	### Get number of properties with claims in each HUC12
	df_g1 = df.groupby('huc12')['property_id'].nunique().reset_index()
	df_g1 = df_g1.rename(columns={'property_id': 'property_count'})
	df_g1['property_count'] = df_g1['property_count'].fillna(0)

	### Get average annual claim amount per HUC12 
	df_g2 = df.groupby('huc12')['payment_amount'].sum().reset_index()
	df_g2['payment_amount'] /= ((2023-1985)+1)
	df_g2 = df_g2.rename(
		columns={'payment_amount': 'avg_ann_payment_amount'})
	df_g2['avg_ann_payment_amount'] = df_g2['avg_ann_payment_amount'].fillna(0)

	### Merge df_g1 and df_g2 on HUC12
	df = df_g1.merge(df_g2, how='outer', on='huc12')
	
	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/claims.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def summarize_policies():

	"""
	Summarize average annual NFIP policies-in-force by HUC12 watershed.

	Reads the final policies dataset, removes V-zone and records outside the
	2009–2023 study period, counts policies per HUC12 per year, and then
	averages across years to produce a single average annual policies-in-force
	value per HUC12. Exports the result to a CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tGetting NFIP policies data')

	### Initialize path to wetland change summary CSV file
	policies_csv_uri = os.path.join(paths.outputs_dir, 'policies_final.csv')

	### Read claims CSV file to Pandas dataframe
	df = pd.read_csv(policies_csv_uri, low_memory=False)

	### Remove V zone policies
	df = df[df['flood_zone'].str.contains('V')!=True]

	### Subset policies to be within 2009 and 2023
	df = df[(df['year'] >= 2009) & (df['year'] <= 2023)]

	### Remove policies that have missing HUC12 identifier
	df = df[~df['huc12'].isna()]

	### Subset to columns to HUC12 and year
	df = df[['huc12', 'year']]

	### Group policies by HUC12 and year
	df_g1 = df.groupby(['huc12', 'year'], as_index=False).size()

	### Group policies by HUC12
	df_g2 = df_g1.groupby('huc12', as_index=False).mean()

	### Drop year column
	df_g2 = df_g2.drop('year', axis=1)

	### Rename size columne
	df_g2 = df_g2.rename(columns={'size': 'average_annual_pif'})

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/policies.csv')

	### Export dataframe to CSV file
	df_g2.to_csv(export_csv_uri, index=False)

	return None


def summarize_landvalues():

	"""
	Compile fair market land value estimates by HUC12 watershed.

	Reads land value rasters and tabular data from two sources: Nolte (2020)
	vacant land fair market values (log-scale raster, inflated from 2017$ to
	2024$, summarized to HUC12 medians via utils.summarize_raster_byhuc12())
	and Gold et al. (2023) area-weighted HUC12 fair market values (inflated
	from 2020$ to 2024$). Merges both sources and uses Gold et al. values as
	the primary estimate, falling back to Nolte values where Gold et al. data
	are missing. Exports the merged result to a CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tGetting land value data')

	### Initialize path to Nolte 2020 land value raster
	nolte_landvalue_raster_uri = os.path.join(
		paths.data_dir, 'Land_Value/Nolte/estimates/places_fmv_vacant.tif')

	### Summarize land values by HUC12
	df_nolte = utils.summarize_raster_byhuc12(nolte_landvalue_raster_uri)

	### Subset land values dataframe to columns of interest
	df_nolte = df_nolte[['huc12', 'median']]

	### Rename columns
	df_nolte = df_nolte.rename(columns={'median': 'nolte_land_value'})

	### Exponentiate and inflate values
	df_nolte['nolte_land_value'] = np.where(df_nolte['nolte_land_value']>0, 
		np.exp(df_nolte['nolte_land_value']), df_nolte['nolte_land_value'])

	### Inflate 2017 to 2024
	df_nolte['nolte_land_value'] *= cpi.inflate(1, 2017, to=2024)

	### Initialize path to Gold et al. 2023 land value CSV file
	gold_landvalue_csv_uri = os.path.join(
		paths.data_dir, 'Land_Value/Gold/FMVxHUC12.csv')

	### Read Gold et al. 2023 land value CSV file to Pandas dataframe
	df_gold = pd.read_csv(gold_landvalue_csv_uri)

	### Rename land value column
	df_gold = df_gold.rename(columns={'wavg_fmv': 'gold_land_value'})

	### Inflate 2020$ to 2024$
	df_gold['gold_land_value'] *= cpi.inflate(1, 2020, to=2024)

	### Merge Gold et al. 2023 and Nolte 2020 dataframes
	df = df_gold.merge(df_nolte, how='outer', on='huc12')

	### Drop rows with all NAs
	df = df.dropna(how='all')

	### Use Gold et al. values, except where NA, then use Nolte values
	df['land_value'] = np.where(~df['gold_land_value'].isna(), 
		df['gold_land_value'], df['nolte_land_value'])

	### Subset columns
	df = df[['huc12', 'land_value']]

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/land_values.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def summarize_aal():

	"""
	Compile and summarize First Street average annual flood losses by HUC12.

	Reads state-level CSVs of property-level average annual losses (AALs) for
	single-family residential properties, filters to fluvial flood sources only
	(excluding pluvial and coastal), spatially joins properties to HUC12
	watersheds and Census tracts, merges ACS 2022 median household income data,
	and computes equity-weighted AALs using income-weighting elasticities of 1.0,
	1.4, and 2.0. Exports a property-level CSV and a HUC12-level CSV.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tGetting average annual loss data')

	### Initialize path to First Street AAL directory
	fs_dir = os.path.join(paths.data_dir, 'First_Street/AALs/Original_fromJeremy') 

	### Get list of AAL CSV filenames in First Street directory
	aal_csv_fn_list = os.listdir(os.path.join(fs_dir, 'AAL_SFResi_FloodSource'))

	### Remove any filenames in list that do not end with .csv
	aal_csv_fn_list = [fn for fn in aal_csv_fn_list if fn.endswith('.csv')]
	
	### Initialize emptry list to store dataframes
	df_list = []

	### Iterate through state-level AAL CSV files
	for aal_csv_fn in aal_csv_fn_list:

		### Initialize full path to CSV file
		aal_csv_uri = os.path.join(fs_dir, 'AAL_SFResi_FloodSource', aal_csv_fn)

		### Read CSV file to Pandas dataframe
		df = pd.read_csv(aal_csv_uri)

		### Subset columns in dataframe
		df = df[['property_id', 'fema_zone', 'fl_aal_y0_p50_s245']]

		### Rename columns
		df = df.rename(columns={'fl_aal_y0_p50_s245':  'aal_2020'})

		### Remove any properties where AAL in 2020 is zero
		df = df[df['aal_2020'] > 0]

		### Append dataframe to list of dataframes
		df_list.append(df)

	### Concatenate dataframes in dataframe list
	df = pd.concat(df_list, ignore_index=True)

	### Initialize path to CSV file with source of flood information
	floodsource_csv_uri = os.path.join(fs_dir, 'flood_source.csv')

	### Read flood source CSV file to Pandas dataframe
	df_floodsource = pd.read_csv(floodsource_csv_uri)

	### Merge flood source dataframe with AAL dataframe
	df = df.merge(df_floodsource, how='left', on='property_id')

	### Remove property in coastal flood zone
	df = df[df['fema_zone']!='VE']
	df = df[df['fema_zone']!='V']
	df = df.drop('fema_zone', axis=1)

	### Remove any properties source of flooding is not fluvial
	df = df[df['name']!='pluvial']
	df = df[df['name']!='coastal']
	df = df[df['name']!='coastal and pluvial']

	df = df.drop(['name', 'source_id'], axis=1)

	### Initialize path to CSV file with property lat / lon coordinates
	property_csv_uri = os.path.join(fs_dir, 'property_lat_long.csv')

	### Read property lat / lon coordinates CSV file to Pandas dataframe
	df_coord = pd.read_csv(property_csv_uri)

	### Merge coordinates dataframe with AAL dataframe
	df = df.merge(df_coord, how='left', on='property_id')

	### Get points geometry from lat / lon coordinates
	points = gpd.points_from_xy(df['long'], df['lat'])
	df = gpd.GeoDataFrame(df, geometry=points)
	df = df.set_crs(epsg=4269)

	### Initialize path to HUC12 shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Read HUC12 shapefile to GeoPandas dataframe
	df_huc = gpd.read_file(huc_shp_uri, columns=['huc12'])

	### Spatial join HUC12s to properties
	df = df.to_crs(df_huc.crs)
	df = gpd.sjoin(df, df_huc, predicate='within', how='left')
	df = df.drop('index_right', axis=1)

	### Initialize path to Census tracts shapefile
	tract_shp_uri = os.path.join(
		paths.data_dir, 'Boundaries/Tracts/cb_2023_us_tract_500k.shp')

	### Read tracts shapefile to GeoPandas dataframe
	df_tract = gpd.read_file(tract_shp_uri)

	### Subset columns in tract dataframe 
	df_tract = df_tract[['GEOID', 'geometry']]

	### Spatial join tracts to properties
	df_tract = df_tract.to_crs(df_huc.crs)
	df = gpd.sjoin(df, df_tract, predicate='within', how='left')
	df = df.drop('index_right', axis=1)

	### Change 'GEOID' column to type int
	df['GEOID'] = df['GEOID'].astype(float)

	### Read ACS data to Pandas dataframe
	acs_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/acs_2022.csv')
	df_acs = pd.read_csv(acs_csv_uri)

	### Subset ACS data to income column & rename tract column
	df_acs = df_acs[['censusTract', 'tract_income']]
	df_acs = df_acs.rename(columns={'censusTract': 'GEOID'})

	### Get median income
	med_income = df_acs['tract_income'].median()

	### Merge ACS data to dataframe
	df = df.merge(df_acs, how='left', on='GEOID')

	### Get equity-weighted AALs
	df['aal_2020_ew1-0'] = df['aal_2020'] * ((df['tract_income'] / med_income) ** (-1 * 1.0))
	df['aal_2020_ew1-4'] = df['aal_2020'] * ((df['tract_income'] / med_income) ** (-1 * 1.4))
	df['aal_2020_ew2-0'] = df['aal_2020'] * ((df['tract_income'] / med_income) ** (-1 * 2.0))

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/aal_byproperty.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	### Create binary variables equal to one if AAL is greater than $100
	df['aal_2020_propertycount'] = np.where(df['aal_2020']>100, 1, 0)

	### Groupby HUC12
	drop_cols = ['property_id', 'long', 'lat', 'tract_income', 'geometry', 'GEOID']
	df = df.drop(drop_cols, axis=1)
	df = df.groupby('huc12', as_index=False).sum()

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/aal.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def estimate_cost_historical_losses():

	"""
	Estimate the total cost of historical wetland loss on NFIP flood claims.

	Loads regression coefficients and standard errors for upstream wetland loss
	at HUC12 levels 0–4 from model specification 1, constructs normal
	distributions for each, and runs 1,000 Monte Carlo iterations. In each
	iteration, for every claim record the additional payment attributable to
	observed wetland loss is calculated as the product of the claim payment,
	the upstream wetland net change area, and the sampled coefficient. Across
	iterations, identifies the draws whose aggregate total is closest to the
	2.5th, 50th, and 97.5th percentiles of the distribution. Exports a
	claim-level CSV and a HUC12-aggregated CSV with median, lower, and upper
	95% CI cost estimates.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Initialize path to NFIP claims CSV file
	claims_csv_uri = os.path.join(paths.outputs_dir, 'claims_final.csv')

	### Read NFIP claims CSV file to Pandas dataframe
	df = pd.read_csv(claims_csv_uri, low_memory=False)

	### Filter claims data using function in stats.py
	df = stats.filter_claimsdata(df, 'extensive')
	
	### Get paths to model summary CSV files based on model specifications
	csv_uri = os.path.join(paths.outputs_dir, 'Stats/1.csv')

	### Read model outputs CSV files to Pandas dataframe
	df_stats = pd.read_csv(csv_uri)

	### Get estimated effects by HUC12 level
	level0_coeff = df_stats['coef'][df_stats['var']=='upstream0_loss_area_ha'].iloc[0]
	level1_coeff = df_stats['coef'][df_stats['var']=='upstream1_loss_area_ha'].iloc[0]
	level2_coeff = df_stats['coef'][df_stats['var']=='upstream2_loss_area_ha'].iloc[0]
	level3_coeff = df_stats['coef'][df_stats['var']=='upstream3_loss_area_ha'].iloc[0]
	level4_coeff = df_stats['coef'][df_stats['var']=='upstream4_loss_area_ha'].iloc[0]

	level0_se = df_stats['std_err'][df_stats['var']=='upstream0_loss_area_ha'].iloc[0]
	level1_se = df_stats['std_err'][df_stats['var']=='upstream1_loss_area_ha'].iloc[0]
	level2_se = df_stats['std_err'][df_stats['var']=='upstream2_loss_area_ha'].iloc[0]
	level3_se = df_stats['std_err'][df_stats['var']=='upstream3_loss_area_ha'].iloc[0]
	level4_se = df_stats['std_err'][df_stats['var']=='upstream4_loss_area_ha'].iloc[0]

	level0_dist = norm(loc=level0_coeff, scale=level0_se)
	level1_dist = norm(loc=level1_coeff, scale=level1_se)
	level2_dist = norm(loc=level2_coeff, scale=level2_se)
	level3_dist = norm(loc=level3_coeff, scale=level3_se)
	level4_dist = norm(loc=level4_coeff, scale=level4_se)

	n = 1000

	level0_rvs = level0_dist.rvs(size=n, random_state=0)
	level1_rvs = level1_dist.rvs(size=n, random_state=0)
	level2_rvs = level2_dist.rvs(size=n, random_state=0)
	level3_rvs = level3_dist.rvs(size=n, random_state=0)
	level4_rvs = level4_dist.rvs(size=n, random_state=0)

	### Calculate effect of historical wetland loss on claim amount
	cost_hist_loss_list = []
	for i in range(n):
		
		### Print iteration
		print(i)

		### Sample normal distributions by iteration index
		level0_effect = level0_rvs[i]
		level1_effect = level1_rvs[i]
		level2_effect = level2_rvs[i]
		level3_effect = level3_rvs[i]
		level4_effect = level4_rvs[i]

		level0_loss_cost = np.where(
			df['upstream0_netchange_area_ha']<0, 
			df['payment_amount'] * df['upstream0_netchange_area_ha'] * level0_effect * -1, 0)
		level1_loss_cost = np.where(
			df['upstream1_netchange_area_ha']<0, 
			df['payment_amount'] * df['upstream1_netchange_area_ha'] * level1_effect * -1, 0)
		level2_loss_cost = np.where(
			df['upstream2_netchange_area_ha']<0, 
			df['payment_amount'] * df['upstream2_netchange_area_ha'] * level2_effect * -1, 0)
		level3_loss_cost = np.where(
			df['upstream3_netchange_area_ha']<0, 
			df['payment_amount'] * df['upstream3_netchange_area_ha'] * level3_effect * -1, 0)
		level4_loss_cost = np.where(
			df['upstream4_netchange_area_ha']<0, 
			df['payment_amount'] * df['upstream4_netchange_area_ha'] * level4_effect * -1, 0)

		cost_hist_loss = (level0_loss_cost + level1_loss_cost + 
						  level2_loss_cost + level3_loss_cost + level4_loss_cost)
		cost_hist_loss_list.append(cost_hist_loss)


	cost_hist_loss_array = np.column_stack(cost_hist_loss_list)


	col_sums = cost_hist_loss_array.sum(axis=0)
	sum_m = np.percentile(col_sums, 50)
	sum_l = np.percentile(col_sums, 2.5)
	sum_u = np.percentile(col_sums, 97.5)

	col_idx_m = np.argmin(np.abs(col_sums - sum_m))
	col_idx_l = np.argmin(np.abs(col_sums - sum_l))
	col_idx_u = np.argmin(np.abs(col_sums - sum_u))

	df['cost_hist_loss'] = cost_hist_loss_array[:, col_idx_m]
	df['cost_hist_loss_ci_l'] = cost_hist_loss_array[:, col_idx_l]
	df['cost_hist_loss_ci_u'] = cost_hist_loss_array[:, col_idx_u]

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/costhist_byclaim.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	### Group dataframe by HUC12
	df = df[['huc12', 'cost_hist_loss', 'cost_hist_loss_ci_l', 'cost_hist_loss_ci_u']]
	df_grouped = df.groupby('huc12', as_index=False).sum()

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/costhist.csv')

	### Export dataframe to CSV file
	df_grouped.to_csv(export_csv_uri, index=False)

	return None


def get_sackett_loss_scenarios():

	"""
	Process Gold (2024) WOTUS wetland loss scenario data.

	Reads the Gold (2024) HUC12-level dataset of estimated wetland areas
	that would lose federal jurisdictional protection under Sackett v. EPA across
	eight water-regime cut-off scenarios. Drops low- and high-bound columns,
	retaining only mid-point percentage estimates, and converts integer
	percentages to proportions. Exports the cleaned data to a CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	print('\tGetting Sackett wetland loss scenarios')

	### Initialize path to CSV file with Gold 2024 HUC12 loss scenarios
	csv_uri = os.path.join(paths.data_dir, 'Gold_WOTUS/huc12_wotus_attributes.csv')

	### Read CSV file to Pandas dataframe
	df = pd.read_csv(csv_uri)

	### Iterate through columns
	for c in df.columns:

		### Drop unnecessary columns
		if 'low' in c or 'high' in c:
			df = df.drop(c, axis=1)
		if 'mid_est' in c:
			df = df.drop(c, axis=1)
		if 'total_nt' in c or 'name' in c:
			df = df.drop(c, axis=1)
		
		### Divide integer percentages by 100
		if c != 'huc12' and c in df.columns:
			df[c] /= 100

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/gold_sackett_scenarios.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def get_protected_hucs():
	
	"""
	Identify HUC12 watersheds with state or federal protections or tribal land 
	designations.

	Reads the HUC12 shapefile, PAD-US 4.0 protected areas (GAP Status 1–3),
	Census TIGER tribal lands, and a CONUS states shapefile. Clips and dissolves
	the protected area and tribal land layers to CONUS, then spatially joins
	each to the HUC12 layer to identify watersheds that fall within (1) states
	with broad or limited state-level wetland protections, (2) federally or
	state-protected natural areas, or (3) tribal lands. Creates a binary
	'protected' indicator equal to 1 if a HUC12 meets any of these criteria,
	and exports the result to a CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""
	
	### Print purpose of function
	print('\tGetting list of protected HUC12s')

	### Initialize path to HUC12 shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Initialize path to states shapefile
	states_shp_uri = os.path.join(
		paths.data_dir, 'Boundaries/States/cb_2018_us_state_20m_lower48_proj.shp')

	### Initialize path to protected areas shapefile
	protectedareas_shp_uri = os.path.join(paths.data_dir, 
		'Protected_Areas/padus4_gap123.shp')

	### Initialize path to tribal lands shapefile
	triballands_shp_uri = os.path.join(paths.data_dir, 
		'Tribal_Lands/tl_2020_us_aitsn/tl_2020_us_aitsn.shp')

	### Read shapefiles to Geopandas dataframes
	print('\t\tReading shapefiles to geodataframes')
	df_huc = gpd.read_file(huc_shp_uri)
	df_states = gpd.read_file(states_shp_uri)
	df_pa = gpd.read_file(protectedareas_shp_uri)
	df_tl = gpd.read_file(triballands_shp_uri)

	### Subset fields in HUC dataframe
	df_huc = df_huc[['huc12', 'geometry']]

	### Reproject to HUC CRS
	print('\t\tReprojecting shapefiles to match HUC shapefile CRS')
	df_states = df_states.to_crs(df_huc.crs)
	df_pa = df_pa.to_crs(df_huc.crs)
	df_tl = df_tl.to_crs(df_huc.crs)

	### Clip protected areas and tribal lands to CONUS states
	print('\t\tClipping protected areas and tribal lands to CONUS states')
	df_pa = gpd.clip(df_pa, df_states.dissolve())
	df_tl = gpd.clip(df_tl, df_states.dissolve())

	### Dissolve protected areas and tribal lands
	print('\t\tDissolving features in tribal and protected areas')
	df_pa = df_pa.dissolve()
	df_tl = df_tl.dissolve()
	
	### Initialize list of states with wetlands protections
	print('\t\tSubsetting states to states with wetlands protections')
	protected_states = [
		'CA', 'OR', 'WA', 'CO', 'MN', 'WI', 'MI', 'FL', 'PA', 'TN',
		'VA', 'NY', 'VT', 'NH', 'ME', 'MA', 'CT', 'MD', 'NJ', 'RI',
		'AZ', 'DC', 'WY', 'IL', 'IN', 'OH', 'WV', 'NM']

	### Subset states dataframe to states with broad or limited wetlands protections
	df_states = df_states[(df_states['STUSPS'].isin(protected_states))]

	### Spatial join within
	print('\t\tJoining HUCs to protected states')
	hucs_in_states = gpd.sjoin(df_huc, df_states, predicate='within', how='inner')

	print('\t\tJoining HUCs to protected areas')
	hucs_in_fl = gpd.sjoin(df_huc, df_pa, predicate='within', how='inner')
	
	print('\t\tJoining HUCs to tribal lands')
	hucs_in_tl = gpd.sjoin(df_huc, df_tl, predicate='within', how='inner')
	
	### Extract unique 'huc12' values
	hucs_in_states = hucs_in_states['huc12'].unique()
	hucs_in_fl = hucs_in_fl['huc12'].unique()
	hucs_in_tl = hucs_in_tl['huc12'].unique()
	
	### Drop 'geometry' from df_huc
	df_huc = df_huc.drop('geometry', axis=1)

	### Create binary 'protected' column in df_huc
	df_huc['protected'] = 0

	### Set protected column to 1 if HUC is protected
	df_huc['protected'] = np.where(df_huc['huc12'].isin(hucs_in_states), 1, df_huc['protected'])
	df_huc['protected'] = np.where(df_huc['huc12'].isin(hucs_in_fl), 1, df_huc['protected'])
	df_huc['protected'] = np.where(df_huc['huc12'].isin(hucs_in_tl), 1, df_huc['protected'])

	### Initialize path to export CSV
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/protected.csv') 

	### Export HUC dataframe to CSV
	df_huc.to_csv(export_csv_uri, index=False)

	return None


def merge_summary_data():

	"""
	Merge all intermediate HUC12-level summary datasets into a single CSV.

	Reads the intermediate CSV files produced by get_hucs(), summarize_lulc(),
	summarize_wetlandchange(), summarize_imperviouschange(), summarize_claims(),
	summarize_policies(), summarize_landvalues(), summarize_aal(),
	estimate_cost_historical_losses(), get_sackett_loss_scenarios(), and
	get_protected_hucs(). Performs a series of left joins on the HUC12
	identifier, fills NaN values with zeros (except for total watershed area and
	land value), and exports the combined dataset to huc_summary.csv.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""
	
	### Print purpose of function
	print('\tMerging summary data')

	### Initializes paths to CSV files
	huc_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/huc.csv')
	lulc_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/lulc.csv')
	wetlands_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/wetland_change.csv')
	impervious_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/impervious_change.csv')
	claims_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/claims.csv')
	policies_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/policies.csv')
	landvalues_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/land_values.csv')
	aal_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/aal.csv')
	costhist_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/costhist.csv')
	gold_sackett_scenarios_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/gold_sackett_scenarios.csv')
	protected_hucs_csv_uri = os.path.join(paths.outputs_dir, 'Intermediate/Postprocessing/protected.csv')

	### Read CSV files to Pandas dataframes
	df_final = pd.read_csv(huc_csv_uri)
	df_lulc = pd.read_csv(lulc_csv_uri)
	df_w = pd.read_csv(wetlands_csv_uri)
	df_i = pd.read_csv(impervious_csv_uri)
	df_claims = pd.read_csv(claims_csv_uri)
	df_policies = pd.read_csv(policies_csv_uri)
	df_lv = pd.read_csv(landvalues_csv_uri)
	df_aal = pd.read_csv(aal_csv_uri)
	df_costhist = pd.read_csv(costhist_csv_uri)
	df_gold_sackett_scenarios = pd.read_csv(gold_sackett_scenarios_csv_uri)
	df_protected = pd.read_csv(protected_hucs_csv_uri)

	### Merge dataframes to final dataframe
	df_final = df_final.merge(df_lulc, on='huc12', how='left')
	df_final = df_final.merge(df_w, on='huc12', how='left')
	df_final = df_final.merge(df_i, on='huc12', how='left')
	df_final = df_final.merge(df_claims, on='huc12', how='left')
	df_final = df_final.merge(df_policies, on='huc12', how='left')
	df_final = df_final.merge(df_lv, on='huc12', how='left')
	df_final = df_final.merge(df_aal, on='huc12', how='left')
	df_final = df_final.merge(df_costhist, on='huc12', how='left')
	df_final = df_final.merge(df_gold_sackett_scenarios, on='huc12', how='left')
	df_final = df_final.merge(df_protected, on='huc12', how='left')

	### Fill NAs with zeros
	for c in df_final.columns:
		if c != 'total_area_ha' and c != 'land_value':
			df_final[c] = df_final[c].fillna(0)

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(paths.outputs_dir, 'huc_summary.csv')

	### Export dataframe to CSV file
	df_final.to_csv(export_csv_uri, index=False)

	return None


def estimate_marginal_values():

	"""
	Estimate marginal flood mitigation values and NPVs per hectare of wetland in
	each HUC12 sub-watershed.

	Loads regression coefficients and standard errors for upstream wetland loss
	at HUC12 levels 0–4 from model specification 1 and runs a 10,000-iteration
	Monte Carlo simulation. For each HUC12, the downstream AAL at up to four
	consecutive HUC12 levels is retrieved using the 'tohuc' network pointer,
	and the marginal annual value of one additional hectare of wetland is
	computed as the sum of level-specific AALs multiplied by sampled
	coefficients. Marginal annual values and their 95% CIs are computed for
	standard and equity-weighted (elasticity = 1.4) AAL variants. Net present
	values (NPVs) and benefit-cost ratios (BCRs) are then calculated for
	discount rates of 1, 2, 3, 5, and 7 percent. All results are written back
	to huc_summary.csv.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tGetting marginal value data')

	### Initialize path to HUC summary CSV file
	csv_uri = os.path.join(paths.outputs_dir, 'huc_summary.csv')

	### Read HUC summary CSV file to Pandas dataframe
	df_final = pd.read_csv(csv_uri)

	### Get paths to model summary CSV files based on model specifications
	stats_csv_uri = os.path.join(paths.outputs_dir, 'Stats/1.csv')

	### Read model outputs CSV files to Pandas dataframe
	df_stats = pd.read_csv(stats_csv_uri)

	### Get estimated effects by HUC12 level
	level0_coeff = df_stats['coef'][df_stats['var']=='upstream0_loss_area_ha'].iloc[0]
	level1_coeff = df_stats['coef'][df_stats['var']=='upstream1_loss_area_ha'].iloc[0]
	level2_coeff = df_stats['coef'][df_stats['var']=='upstream2_loss_area_ha'].iloc[0]
	level3_coeff = df_stats['coef'][df_stats['var']=='upstream3_loss_area_ha'].iloc[0]
	level4_coeff = df_stats['coef'][df_stats['var']=='upstream4_loss_area_ha'].iloc[0]

	level0_se = df_stats['std_err'][df_stats['var']=='upstream0_loss_area_ha'].iloc[0]
	level1_se = df_stats['std_err'][df_stats['var']=='upstream1_loss_area_ha'].iloc[0]
	level2_se = df_stats['std_err'][df_stats['var']=='upstream2_loss_area_ha'].iloc[0]
	level3_se = df_stats['std_err'][df_stats['var']=='upstream3_loss_area_ha'].iloc[0]
	level4_se = df_stats['std_err'][df_stats['var']=='upstream4_loss_area_ha'].iloc[0]

	level0_dist = norm(loc=level0_coeff, scale=level0_se)
	level1_dist = norm(loc=level1_coeff, scale=level1_se)
	level2_dist = norm(loc=level2_coeff, scale=level2_se)
	level3_dist = norm(loc=level3_coeff, scale=level3_se)
	level4_dist = norm(loc=level4_coeff, scale=level4_se)

	n = 10000

	level0_rvs = level0_dist.rvs(size=n, random_state=0)
	level1_rvs = level1_dist.rvs(size=n, random_state=0)
	level2_rvs = level2_dist.rvs(size=n, random_state=0)
	level3_rvs = level3_dist.rvs(size=n, random_state=0)
	level4_rvs = level4_dist.rvs(size=n, random_state=0)

	### Iterate through loss columns
	for aal_col in ['aal_2020', 'aal_2020_ew1-4']:

		aal_label = aal_col[4:]

		aal_level0_dict = {}
		aal_level1_dict = {}
		aal_level2_dict = {}
		aal_level3_dict = {}
		aal_level4_dict = {}

		nprops_level0_dict = {}
		nprops_level1_dict = {}
		nprops_level2_dict = {}
		nprops_level3_dict = {}
		nprops_level4_dict = {}

		### Iterate through HUC12s in HUC12 dataframe
		for j, huc0 in enumerate(df_final['huc12'].unique()):

			### Get average annual loss in HUC level 0
			aal_level0 = df_final[aal_col][df_final['huc12']==huc0].iloc[0]
			aal_level0_dict[huc0] = aal_level0

			### Get N properties exposed to flood risk in HUC level 0
			nprops_level0 = df_final['aal_2020_propertycount'][df_final['huc12']==huc0].iloc[0]
			nprops_level0_dict[huc0] = nprops_level0

			### Get HUC12 ID for HUC that is 1 level downstream
			huc1 = df_final['tohuc'][df_final['huc12']==huc0].iloc[0]

			### Get marginal annual value for downstream HUC level 1
			if pd.isna(huc1) == False and huc1 in df_final['huc12'].values: 

				### Get average annual loss in downstream HUC level 1
				aal_level1 = df_final[aal_col][df_final['huc12']==huc1].iloc[0]

				### Get N properties exposed to flood risk in HUC level 1
				nprops_level1 = df_final['aal_2020_propertycount'][df_final['huc12']==huc1].iloc[0]

				### Get HUC12 ID for HUC that is 2 levels downstream
				huc2 = df_final['tohuc'][df_final['huc12']==huc1].iloc[0]

			else:
				aal_level1 = 0
				nprops_level1 = 0
				huc2 = np.nan

			aal_level1_dict[huc0] = aal_level1
			nprops_level1_dict[huc0] = nprops_level1

			### Get marginal annual value for downstream HUC level 2
			if pd.isna(huc2) == False and huc2 in df_final['huc12'].values: 

				### Get average annual loss in HUC level 2
				aal_level2 = df_final[aal_col][df_final['huc12']==huc2].iloc[0]

				### Get N properties exposed to flood risk in HUC level 0
				nprops_level2 = df_final['aal_2020_propertycount'][df_final['huc12']==huc2].iloc[0]

				### Get HUC12 ID for HUC that is 3 level downstream
				huc3 = df_final['tohuc'][df_final['huc12']==huc2].iloc[0]

			else:
				aal_level2 = 0
				nprops_level2 = 0
				huc3 = np.nan

			aal_level2_dict[huc0] = aal_level2
			nprops_level2_dict[huc0] = nprops_level2

			### Get marginal annual value for HUC level 3
			if pd.isna(huc3) == False and huc3 in df_final['huc12'].values: 

				### Get average annual loss in HUC level 3
				aal_level3 = df_final[aal_col][df_final['huc12']==huc3].iloc[0]

				### Get N properties exposed to flood risk in HUC level 0
				nprops_level3 = df_final['aal_2020_propertycount'][df_final['huc12']==huc3].iloc[0]
				
				### Get HUC12 ID for HUC that is 3 level downstream
				huc4 = df_final['tohuc'][df_final['huc12']==huc3].iloc[0]

			else:
				aal_level3 = 0
				nprops_level3 = 0
				huc4 = np.nan

			aal_level3_dict[huc0] = aal_level3
			nprops_level3_dict[huc0] = nprops_level3

			### Get marginal annual value for HUC level 4
			if pd.isna(huc4) == False and huc4 in df_final['huc12'].values: 

				### Get average annual loss in HUC level 3
				aal_level4 = df_final[aal_col][df_final['huc12']==huc4].iloc[0]

				### Get N properties exposed to flood risk in HUC level 0
				nprops_level4 = df_final['aal_2020_propertycount'][df_final['huc12']==huc4].iloc[0]

			else:
				aal_level4 = 0
				nprops_level4 = 0

			aal_level4_dict[huc0] = aal_level4
			nprops_level4_dict[huc0] = nprops_level4


		### Convert dictionaries to Pandas Series
		aal_level0 = pd.Series(aal_level0_dict) 
		aal_level1 = pd.Series(aal_level1_dict) 
		aal_level2 = pd.Series(aal_level2_dict) 
		aal_level3 = pd.Series(aal_level3_dict) 
		aal_level4 = pd.Series(aal_level4_dict) 

		nprops_level0 = pd.Series(nprops_level0_dict)
		nprops_level1 = pd.Series(nprops_level1_dict)
		nprops_level2 = pd.Series(nprops_level2_dict)
		nprops_level3 = pd.Series(nprops_level3_dict)
		nprops_level4 = pd.Series(nprops_level4_dict)

		### Get total nprops across levels
		total_nprops = (nprops_level0 + nprops_level1 + nprops_level2 + 
						nprops_level3 + nprops_level4)

		### Append total nprpos to df_final
		df_final['nprops_atrisk_protected'] = total_nprops

		### Run Monte Carlo simulation
		montecarlo_value_list = []
		for i in range(n):
			print(i)

			### Sample normal distributions by iteration index
			level0_effect = level0_rvs[i]
			level1_effect = level1_rvs[i]
			level2_effect = level2_rvs[i]
			level3_effect = level3_rvs[i]
			level4_effect = level4_rvs[i]

			### Get marginal value in each level
			level0_value = level0_effect * aal_level0
			level1_value = level1_effect * aal_level1
			level2_value = level2_effect * aal_level2
			level3_value = level3_effect * aal_level3
			level4_value = level4_effect * aal_level4

			### Get total marginal value across levels
			total_value = (level0_value + level1_value + 
						   level2_value + level3_value + level4_value)
		
			### Total value Series to Monte Carlo value list
			montecarlo_value_list.append(total_value)

		### Convert Monte Carlo value list to Pandas DataFrame
		df_montecarlo = pd.DataFrame(montecarlo_value_list).transpose()

		### Get median and upper and lower confidence intervals 
		df_final[f'marginal_annualvalue_{aal_label}_m'] = np.nanmean(df_montecarlo, axis=1)
		df_final[f'marginal_annualvalue_{aal_label}_ci_l'] = np.percentile(df_montecarlo, 2.5, axis=1)
		df_final[f'marginal_annualvalue_{aal_label}_ci_u'] = np.percentile(df_montecarlo, 97.5, axis=1)

		### Calculate NPV and BCR based on a range of discount rates
		for dr in [1, 2, 3, 5, 7]:

			### Calculate net present value
			df_final[f'marginal_npv_{aal_label}_dr{dr}_m'] = (
				df_final[f'marginal_annualvalue_{aal_label}_m'] + 
				(df_final[f'marginal_annualvalue_{aal_label}_m'] / (dr/100)))	

			df_final[f'marginal_npv_{aal_label}_dr{dr}_ci_l'] = (
				df_final[f'marginal_annualvalue_{aal_label}_ci_l'] + 
				(df_final[f'marginal_annualvalue_{aal_label}_ci_l'] / (dr/100)))		

			df_final[f'marginal_npv_{aal_label}_dr{dr}_ci_u'] = (
				df_final[f'marginal_annualvalue_{aal_label}_ci_u'] + 
				(df_final[f'marginal_annualvalue_{aal_label}_ci_u'] / (dr/100)))		

			### Calculate benefit-cost ratio
			df_final[f'bcr_{aal_label}_dr{dr}_m'] = (
				df_final[f'marginal_npv_{aal_label}_dr{dr}_m'] / 
				df_final['land_value'])

			df_final[f'bcr_{aal_label}_dr{dr}_ci_l'] = (
				df_final[f'marginal_npv_{aal_label}_dr{dr}_ci_l'] / 
				df_final['land_value'])

			df_final[f'bcr_{aal_label}_dr{dr}_ci_u'] = (
				df_final[f'marginal_npv_{aal_label}_dr{dr}_ci_u'] / 
				df_final['land_value'])


	### Export dataframe to CSV file
	df_final.to_csv(csv_uri, index=False)

	return None


def estimate_cost_sackett_loss_scenarios():

	"""
	Estimate the total flood mitigation value at risk following the Sackett v. 
	EPA wetland loss scenarios.

	For each of the eight Gold (2024) water-regime cut-off scenarios and
	five discount rates (1, 2, 3, 5, 7%), computes the aggregate net present
	value of wetland flood mitigation services that would be lost if the
	estimated non-jurisdictional wetland area in each HUC12 were converted. The
	calculation multiplies the HUC12's current wetland area (ha) by the scenario-
	specific proportion estimated non-jurisdictional and by the marginal NPV per
	hectare from estimate_marginal_values(). Mean and 95% CI bounds are computed
	for each scenario. Results are appended to huc_summary.csv.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tEstimating cost of potential future loss scenarios in each HUC')

	### Initialize path to HUC summary CSV file
	csv_uri = os.path.join(paths.outputs_dir, 'huc_summary.csv')

	### Read HUC summary CSV file to Pandas dataframe
	df = pd.read_csv(csv_uri)

	### Iterate through water regime cut-off scenarios
	for i in range(8):

		### Iterate through discount rates
		for dr in [1, 2, 3, 5, 7]:

			### Estimate loss
			df[f'cost_sackett_loss_wr_cut_{i}_dr{dr}_m'] = (
				df[f'both_fc_{i}_mid_perc_est'] * 
				df[f'marginal_npv_2020_dr{dr}_m'] * 
				df['wetland_area_ha_2023'])
				

			df[f'cost_sackett_loss_wr_cut_{i}_dr{dr}_ci_l'] = (
				df[f'both_fc_{i}_mid_perc_est'] * 
				df[f'marginal_npv_2020_dr{dr}_ci_l'] * 
				df['wetland_area_ha_2023'])
				
		
			df[f'cost_sackett_loss_wr_cut_{i}_dr{dr}_ci_u'] = (
				df[f'both_fc_{i}_mid_perc_est'] * 
				df[f'marginal_npv_2020_dr{dr}_ci_u'] * 
				df['wetland_area_ha_2023'])
				

	### Export dataframe to CSV file
	df.to_csv(csv_uri, index=False)

	return None


def distributional_analysis():

	"""
	Estimate property-level costs of potential wetland loss under the Sackett v. 
	EPA wetland loss scenarios.

	Loads property-level First Street AALs and aggregates upstream
	wetland area that would be lost under the Gold (2024) "semi-
	permanently flooded" water-regime cut-off scenario (wr_cut_5) at HUC12
	levels 0–4 for each property's watershed, excluding protected watersheds.
	Applies the point estimates from the primary regression model to compute
	the annual increase in expected flood losses at each property attributable
	to potential wetland loss, and discounts those flows to a net present value
	using a 2% discount rate. Exports a property-level CSV with annual and NPV
	cost estimates.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tEstimating cost of potential future loss scenarios for each property')

	### Initialize path to AAL CSV file
	aal_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/aal_byproperty.csv')

	### Read NFIP claims CSV file to Pandas dataframe
	df = pd.read_csv(aal_csv_uri, low_memory=False)
	
	### Initialize patht to HUC summary CSV file
	huc_csv_uri = os.path.join(paths.outputs_dir, 'huc_summary.csv')

	### Read HUC summary CSV file to Pandas dataframe
	df_huc = pd.read_csv(huc_csv_uri)

	### Subset columns in HUC dataframe
	df_huc = df_huc[[
		'huc12', 'tohuc', 'protected', 'wetland_area_ha_2023', 'perc_wr_cut_5']]

	### Calculate ha wetland area lost under each wr_cut scenario 5
	df_huc['wetland_area_ha_lost_wr_cut_5'] =(
		df_huc['wetland_area_ha_2023'] * df_huc['perc_wr_cut_5'])

	### Drop any HUCs that are protected
	df_huc = df_huc[df_huc['protected']==0]

	### Initialize empty list to store row dictionaries
	row_list = []

	### Iterate through HUC12
	for i, huc in enumerate(df_huc['huc12'].unique()):

		### Get upstream1 HUC12s
		upstream1_hucs = df_huc['huc12'][df_huc['tohuc']==huc].tolist()

		### Iterate through upstream1 HUC12s
		upstream2_hucs = []
		for huc1 in upstream1_hucs:

			### Get upstream2 HUC12s
			upstream_hucs = df_huc['huc12'][df_huc['tohuc']==huc1].tolist()
			upstream2_hucs = upstream2_hucs + upstream_hucs

		### Iterate through upstream2 HUC12s
		upstream3_hucs = []
		for huc2 in upstream2_hucs:
			
			### Get upstream3 HUC12s
			upstream_hucs = df_huc['huc12'][df_huc['tohuc']==huc2].tolist()
			upstream3_hucs = upstream3_hucs + upstream_hucs

		### Iterate through upstream3 HUC12s
		upstream4_hucs = []
		for huc3 in upstream3_hucs:
			
			### Get upstream3 HUC12s
			upstream_hucs = df_huc['huc12'][df_huc['tohuc']==huc3].tolist()
			upstream4_hucs = upstream4_hucs + upstream_hucs

		### Subset HUC dataframe by upstream HUCs
		df_huc_upstream0 = df_huc[df_huc['huc12'].isin([huc])]
		df_huc_upstream1 = df_huc[df_huc['huc12'].isin(upstream1_hucs)]
		df_huc_upstream2 = df_huc[df_huc['huc12'].isin(upstream2_hucs)]
		df_huc_upstream3 = df_huc[df_huc['huc12'].isin(upstream3_hucs)]
		df_huc_upstream4 = df_huc[df_huc['huc12'].isin(upstream4_hucs)]

		### Get total upstream wetland area in 2023
		upstream0_wetland_area_ha_lost_wr_cut_5 = df_huc_upstream0[
			'wetland_area_ha_lost_wr_cut_5'].sum()
		upstream1_wetland_area_ha_lost_wr_cut_5 = df_huc_upstream1[
			'wetland_area_ha_lost_wr_cut_5'].sum()
		upstream2_wetland_area_ha_lost_wr_cut_5 = df_huc_upstream2[
			'wetland_area_ha_lost_wr_cut_5'].sum()
		upstream3_wetland_area_ha_lost_wr_cut_5 = df_huc_upstream3[
			'wetland_area_ha_lost_wr_cut_5'].sum()
		upstream4_wetland_area_ha_lost_wr_cut_5 = df_huc_upstream4[
			'wetland_area_ha_lost_wr_cut_5'].sum()

		### Store total upstream wetland areas in dictionary
		row_dict = {
			'huc12': huc,
			'upstream0_wetland_area_ha_lost_wr_cut_5': upstream0_wetland_area_ha_lost_wr_cut_5,
			'upstream1_wetland_area_ha_lost_wr_cut_5': upstream1_wetland_area_ha_lost_wr_cut_5,
			'upstream2_wetland_area_ha_lost_wr_cut_5': upstream2_wetland_area_ha_lost_wr_cut_5,
			'upstream3_wetland_area_ha_lost_wr_cut_5': upstream3_wetland_area_ha_lost_wr_cut_5,
			'upstream4_wetland_area_ha_lost_wr_cut_5': upstream4_wetland_area_ha_lost_wr_cut_5,
			}

		### Append row dictionary to row list
		row_list.append(row_dict)

	### Convert row list to Pandas dataframe
	df_upstream_wetland_area_lost = pd.DataFrame(row_list)

	### Merge upstream wetlands area dataframe to AAL dataframe
	df = df.merge(df_upstream_wetland_area_lost, on='huc12', how='left')

	### Get paths to model summary CSV files based on model specifications
	csv_uri = os.path.join(paths.outputs_dir, 'Stats/1.csv')

	### Read model outputs CSV files to Pandas dataframe
	df_stats = pd.read_csv(csv_uri)

	### Get estimated effects by HUC12 level
	level0_effect = df_stats['coef'][df_stats['var']=='upstream0_loss_area_ha'].iloc[0]
	level1_effect = df_stats['coef'][df_stats['var']=='upstream1_loss_area_ha'].iloc[0]
	level2_effect = df_stats['coef'][df_stats['var']=='upstream2_loss_area_ha'].iloc[0]
	level3_effect = df_stats['coef'][df_stats['var']=='upstream3_loss_area_ha'].iloc[0]
	level4_effect = df_stats['coef'][df_stats['var']=='upstream4_loss_area_ha'].iloc[0]

	### Calculate effect of historical wetland loss on claim amount
	level0_loss_cost = (df['aal_2020'] * df['upstream0_wetland_area_ha_lost_wr_cut_5'] * level0_effect)
	level1_loss_cost = (df['aal_2020'] * df['upstream1_wetland_area_ha_lost_wr_cut_5'] * level1_effect)
	level2_loss_cost = (df['aal_2020'] * df['upstream2_wetland_area_ha_lost_wr_cut_5'] * level2_effect)
	level3_loss_cost = (df['aal_2020'] * df['upstream3_wetland_area_ha_lost_wr_cut_5'] * level3_effect)
	level4_loss_cost = (df['aal_2020'] * df['upstream4_wetland_area_ha_lost_wr_cut_5'] * level4_effect)

	df['annual_cost_potential_wetland_loss'] = (
		level0_loss_cost + level1_loss_cost + level2_loss_cost + level3_loss_cost + level4_loss_cost)


	df['npv_cost_potential_wetland_loss'] = (
		df['annual_cost_potential_wetland_loss'] + 
		(df['annual_cost_potential_wetland_loss'] / 0.02))

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/costpot_byaal.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def compare_claims_samples():

	"""
	Split the filtered NFIP claims dataset into repeat and single-claim samples.

	Reads the final claims dataset, applies the same sample restrictions used
	in the statistical models, and partitions the data into two subsets:
	properties with more than one claim (repeat claims, used in the
	intensive-margin model) and properties with exactly one claim. Returns
	both subsets for use in descriptive comparisons reported in the supplement.

	Parameters
	----------
	None

	Returns
	-------
	df_repeat : pandas.DataFrame
		Claims records for properties that appear more than once in the dataset.
	df_single : pandas.DataFrame
		Claims records for properties that appear exactly once in the dataset.
	"""

	### Initialize path to NFIP policies CSV file
	claims_csv_uri = os.path.join(paths.outputs_dir, 'claims_final.csv')

	### Read data CSV file to Pandas dataframe	
	df = pd.read_csv(claims_csv_uri, low_memory=False)

	### Filter claims dataframe using stats function
	df = stats.filter_claimsdata(df, 'extensive')

	### Subset dataframe to properties with multiple claims
	df_repeat = df[df.duplicated(subset='property_id', keep=False)]

	### Subset dataframe to properties with single claim
	df_single = df[~df.duplicated(subset='property_id', keep=False)]

	return df_repeat, df_single

	
def prep_data_supplement():

	"""
	Prepare and export the Supplemental Data file and its data dictionary.

	Reads the master huc_summary.csv, drops internal-use columns not intended
	for public release and standardizes column names. Builds a data dictionary 
	mapping every output column name to a plain-language description and the 
	corresponding main-text or supplemental figure. Exports the data dictionary 
	as an Excel file (Supplemental_DataDictionary.xlsx) and the cleaned 
	HUC12-level data as a CSV (Supplemental_Data.csv).

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Initialize path to HUC summary CSV file
	huc_summary_csv_uri = os.path.join(paths.outputs_dir, 'huc_summary.csv')

	### Read HUC summary CSV file to Pandas dataframe
	df = pd.read_csv(huc_summary_csv_uri)

	### Initialize list of columns to drop
	cols = [
		'tohuc', 
		'total_area_ha', 
		'property_count',
		'avg_ann_payment_amount',
		'aal_2020_ew1-0', 
		'aal_2020_ew2-0', 
		'aal_2020_propertycount',
		'protected', 
		'marginal_annualvalue_2050', 
		'marginal_npv_2050_dr2-0',
		'bcr_2050',
		'marginal_annualvalue_2020_ew1-0',
		'marginal_npv_2020_ew1-0_dr2-0',
		'bcr_2020_ew1-0_dr2-0',
		'bcr_2020_ew1-4_dr2-0',
		'marginal_annualvalue_2020_ew2-0',
		'marginal_npv_2020_ew2-0_dr2-0',
		'bcr_2020_ew2-0_dr2-0',
		'nprops_atrisk_protected',
		]

	### Drop columns
	for c in cols:
		if c in df.columns:
			df = df.drop(c, axis=1)

	### Drop '2020' from column names
	for c in df.columns:
		if '2020' in c:
			df = df.rename(columns={c: c.replace('_2020', '')})
	for c in df.columns:	
		if 'ew' in c:
			df = df.rename(columns={c: c.replace('1-4', '')})
	for c in df.columns:	
		if c == 'cost_hist_loss':
			df = df.rename(columns={c: c.replace('cost_hist_loss', 'cost_hist_loss_m')})
	for c in df.columns:	
		if 'bcr_ew' in c:
			df = df.drop(c, axis=1)

	### Create new columns
	df['marginal_npv_ew_dr2_percdiff'] = (
		(df['marginal_npv_ew_dr2_m'] - df['marginal_npv_dr2_m']) / 
		df['marginal_npv_dr2_m']) * 100

	df['impv_area_ha_2023'] = df['impv_area_ha_1985'] + df['impvchange_area_ha_1985-2023']

	### Create data dictionary
	data_dict = {
		'huc12': [
			'HUC12 sub-watershed identifier', 
			''],
		
		'wetland_area_ha_1985': [
			'Wetland area in 1985 (in hectares)', 
			'Figure S14'],
		
		'wetland_area_ha_2023': [
			'Wetland area in 2023 (in hectares)', 
			''],
		
		'wetlandchange_area_ha_1985-2023': [
			'Change in wetland area between 1985 and 2023 (in hectares); This change in wetland area is limited to pixel-level transitions between woody wetlands (NLCD code 90) & emergent herbaceous wetlands (NLCD code 95) and developed areas (NLCD codes 21-24), barren land (NLCD code 31), pasture (NLCD code 81), and cultivated crops (NLCD code 82).', 
			'Figure 3A'], 
		
		'impv_area_ha_1985': [
			'Impervious surface area in 1985 (in hectares)', 
			'Figure S15'],

		'impv_area_ha_2023': [
			'Impervious surface area in 2023 (in hectares)', 
			''],

		'impvchange_area_ha_1985-2023': [
			'Change in impervious surface area between 1985 and 2023 (in hectares)', 
			'Figure S16'], 
		
		'average_annual_pif': [
			'Average annual number of NFIP policies-in-force (not including V-Zone properties)', 
			'Figure S3'], 
		
		'land_value': [
			'Average land value (in 2024$ per hectare)', 
			'Figure S4'], 
		
		'aal': [
			'Average annual flood losses to 1-4 unit residential properties (does not include properties solely exposed to pluvial or coastal flood risk)', 
			'Figure S2'], 
		
		'aal_ew': [ 
			'Income weighted average annual flood losses to 1-4 unit residential properties (does not include properties solely exposed to pluvial or coastal flood risk) based on an elasticity of marginal utility of income of 1.4',
			''], 
			
		'cost_hist_loss_m': [
			'Total cost of additional claims payments caused by wetland loss since 1985 (in 2024$) - mean', 
			'Figure 3B'], 
		
		'cost_hist_loss_ci_l': [
			'Total cost of additional claims payments caused by wetland loss since 1985 (in 2024$) - lower bound of 95% confidence interval', 
			''], 
		
		'cost_hist_loss_ci_u': [
			'Total cost of additional claims payments caused by wetland loss since 1985 (in 2024$) - upper bound of 95% confidence interval', 
			''], 

		'marginal_annualvalue_m': [
			'Annual value of flood mitigation benefits associated with a marginal loss in wetland area (2024$ per hectare) - mean', 
			''], 

		'marginal_annualvalue_ci_l': [
			'Annual value of flood mitigation benefits associated with a marginal loss in wetland area (2024$ per hectare) - lower bound of 95% confidence interval', 
			''], 

		'marginal_annualvalue_ci_u': [
			'Annual value of flood mitigation benefits associated with a marginal loss in wetland area (2024$ per hectare) - upper bound of 95% confidence interval', 
			''], 

		'marginal_npv_dr{discount_rate}_m': [
			'Net present value of flood mitigation benefits associated with a marginal loss in wetland area (2024$ per hectare) under a given {discount rate} - mean', 
			'Figure 3C (using 2% discount rate)'], 

		'marginal_npv_dr{discount_rate}_ci_l': [
			'Net present value of flood mitigation benefits associated with a marginal loss in wetland area (2024$ per hectare) under a given {discount rate} - lower bound of 95% confidence interval', 
			''], 

		'marginal_npv_dr{discount_rate}_ci_u': [
			'Net present value of flood mitigation benefits associated with a marginal loss in wetland area (2024$ per hectare) under a given {discount rate} - upper bound of 95% confidence interval', 
			''], 

		'bcr_dr{discount_rate}_m': [
			'Ratio of net present value of flood mitigation benefits under a given {discount rate} ("marginal_npv_dr{discount_rate}_m") and the cost of land conservation per ha of wetlands ("land_value") - mean', 
			'Figure 3F (using 2% discount rate)'], 

		'bcr_dr{discount_rate}_ci_l': [
			'Ratio of net present value of flood mitigation benefits under a given {discount rate} ("marginal_npv_dr{discount_rate}_l") and the cost of land conservation per ha of wetlands ("land_value") - lower bound of 95% confidence interval', 
			''], 

		'bcr_dr{discount_rate}_ci_u': [
			'Ratio of net present value of flood mitigation benefits under a given {discount rate} ("marginal_npv_dr{discount_rate}_u") and the cost of land conservation per ha of wetlands ("land_value") - upper bound of 95% confidence interval', 
			''], 

		'marginal_annualvalue_ew_m': [
			'Annual value of income weighted marginal values based on an elasticity of marginal utility of income of 1.4 - mean',
			''],
		
		'marginal_annualvalue_ew_ci_l': [
			'Annual value of income weighted marginal values based on an elasticity of marginal utility of income of 1.4 - lower bound of 95% confidence interval',
			''],

		'marginal_annualvalue_ew_ci_u': [
			'Annual value of income weighted marginal values based on an elasticity of marginal utility of income of 1.4 - upper bound of 95% confidence interval',
			''],

		'marginal_npv_ew_dr{discount_rate}_m': [
			'Net present value of income weighted marginal values based on an elasticity of marginal utility of income of 1.4 and a given {discount rate} - mean',
			''],

		'marginal_npv_ew_dr{discount_rate}_ci_l': [
			'Net present value of income weighted marginal values based on an elasticity of marginal utility of income of 1.4 and a given {discount rate} - lower bound of 95% confidence interval',
			''],

		'marginal_npv_ew_dr{discount_rate}_ci_u': [
			'Net present value of income weighted marginal values based on an elasticity of marginal utility of income of 1.4 and a given {discount rate} - upper bound of 95% confidence interval',
			''],

		'marginal_npv_ew_dr2_percdiff': [
			'Percent difference between "unweighted" marginal values and income weighted marginal values based on an elasticity of marginal utility of income of 1.4 and a 2% discount rate. Positive values indicate HUC12 sub-watersheds where the weighted values are greater than the unweighted values',
			'Figure 3D'],	

		'baseline_fc_0_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "no minimum" wetland water regime (see Gold 2024)', 
			'Figure S5 - Left Panel'], 

		'state_fc_0_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "no minimum" wetland water regime (see Gold 2024); does not include wetlands with state-level protections', 
			''], 

		'padus_fc_0_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "no minimum" wetland water regime (see Gold 2024); does not include wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 		

		'both_fc_0_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "no minimum" wetland water regime (see Gold 2024); does not include wetlands with state-level protections or wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 

		'baseline_fc_1_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally saturated" wetland water regime requirement (see Gold 2024)', 
			'Figure S6 - Left Panel'], 

		'state_fc_1_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally saturated" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections', 
			''], 

		'padus_fc_1_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally saturated" wetland water regime requirement (see Gold 2024); does not include wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 		

		'both_fc_1_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally saturated" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections or wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 
		
		'baseline_fc_2_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "continuously saturated" wetland water regime requirement (see Gold 2024)', 
			'Figure S7 - Left Panel'], 

		'state_fc_2_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "continuously saturated" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections', 
			''], 

		'padus_fc_2_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "continuously saturated" wetland water regime requirement (see Gold 2024); does not include wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 		

		'both_fc_2_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "continuously saturated" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections or wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 

		'baseline_fc_3_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally flooded" wetland water regime requirement (see Gold 2024)', 
			'Figure S8 - Left Panel'], 

		'state_fc_3_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally flooded" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections', 
			''], 

		'padus_fc_3_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally flooded" wetland water regime requirement (see Gold 2024); does not include wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 		

		'both_fc_3_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally flooded" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections or wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 
		
		'baseline_fc_4_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally flooded/saturated" wetland water regime requirement (see Gold 2024)', 
			'Figure S9 - Left Panel'], 

		'state_fc_4_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally flooded/saturated" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections', 
			''], 

		'padus_fc_4_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally flooded/saturated" wetland water regime requirement (see Gold 2024); does not include wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 		

		'both_fc_4_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "seasonally flooded/saturated" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections or wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 
		
		'baseline_fc_5_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "semi-permanently flooded" wetland water regime requirement (see Gold 2024)', 
			'Figure S10 - Left Panel'], 

		'state_fc_5_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "semi-permanently flooded" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections', 
			''], 

		'padus_fc_5_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "semi-permanently flooded" wetland water regime requirement (see Gold 2024); does not include wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 		

		'both_fc_5_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "semi-permanently flooded" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections or wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 
		
		'baseline_fc_6_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "intermittently exposed" wetland water regime requirement (see Gold 2024)', 
			'Figure S11 - Left Panel'], 
		
		'state_fc_6_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "intermittently exposed" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections', 
			''], 

		'padus_fc_6_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "intermittently exposed" wetland water regime requirement (see Gold 2024); does not include wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 		

		'both_fc_6_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "intermittently exposed" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections or wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 
		
		'baseline_fc_7_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "permanently flooded" wetland water regime requirement (see Gold 2024)', 
			'Figure S12 - Left Panel'], 

		'state_fc_7_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "permanently flooded" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections', 
			''], 

		'padus_fc_7_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "permanently flooded" wetland water regime requirement (see Gold 2024); does not include wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 		

		'both_fc_7_mid_perc_est': [
			'Percentage non-tidal wetland area estimated non-jurisdictional under the "permanently flooded" wetland water regime requirement (see Gold 2024); does not include wetlands with state-level protections or wetlands located in protected areas (GAP Status 1, 2, or 3)', 
			''], 

		'cost_sackett_loss_wr_cut_0_dr{discount_rate}_m': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "no minimum" wetland water regime - mean', 
			'Figure S5 - Right Panel'], 
		
		'cost_sackett_loss_wr_cut_0_dr{discount_rate}_ci_l': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "no minimum" wetland water regime - lower bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_0_dr{discount_rate}_ci_u': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "no minimum" wetland water regime - upper bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_1_dr{discount_rate}_m': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "seasonally saturated" wetland water regime - mean', 
			'Figure S6 - Right Panel'], 
		
		'cost_sackett_loss_wr_cut_1_dr{discount_rate}_ci_l': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "seasonally saturated" wetland water regime - lower bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_1_dr{discount_rate}_ci_u': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "seasonally saturated" wetland water regime - upper bound of 95% confidence interval', 
			''], 
		
		'cost_sackett_loss_wr_cut_2_dr{discount_rate}_m': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "continuously saturated" wetland water regime - mean', 
			'Figure S7 - Right Panel'], 

		'cost_sackett_loss_wr_cut_2_dr{discount_rate}_ci_l': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "continuously saturated" wetland water regime - lower bound of 95% confidence interval', 
			''], 
		
		'cost_sackett_loss_wr_cut_2_dr{discount_rate}_ci_u': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "continuously saturated" wetland water regime - upper bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_3_dr{discount_rate}_m': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "seasonally flooded" wetland water regime - mean', 
			'Figure S8 - Right Panel'], 

		'cost_sackett_loss_wr_cut_3_dr{discount_rate}_ci_l': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "seasonally flooded" wetland water regime - lower bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_3_dr{discount_rate}_ci_u': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "seasonally flooded" wetland water regime - upper bound of 95% confidence interval', 
			''], 
		
		'cost_sackett_loss_wr_cut_4_dr{discount_rate}_m': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "seasonally flooded/saturated" wetland water regime - mean', 
			'Figure S9 - Right Panel'], 

		'cost_sackett_loss_wr_cut_4_dr{discount_rate}_ci_l': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "seasonally flooded/saturated" wetland water regime - lower bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_4_dr{discount_rate}_ci_u': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "seasonally flooded/saturated" wetland water regime - mean', 
			''], 
		
		'cost_sackett_loss_wr_cut_5_dr{discount_rate}_m': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "semi-permanently flooded" wetland water regime - mean', 
			'Figure 3E & Figure S10 - Right Panel'], 
		
		'cost_sackett_loss_wr_cut_5_dr{discount_rate}_ci_l': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "semi-permanently flooded" wetland water regime - lower bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_5_dr{discount_rate}_ci_u': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "semi-permanently flooded" wetland water regime - upper bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_6_dr{discount_rate}_m': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "intermittently exposed" wetland water regime - mean', 
			'Figure S11 - Right Panel'], 

		'cost_sackett_loss_wr_cut_6_dr{discount_rate}_ci_l': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "intermittently exposed" wetland water regime - lower bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_6_dr{discount_rate}_ci_u': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "intermittently exposed" wetland water regime - upper bound of 95% confidence interval', 
			''], 		

		'cost_sackett_loss_wr_cut_7_dr{discount_rate}_m': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "permanently flooded" wetland water regime - mean', 
			'Figure S12 - Right Panel'], 

		'cost_sackett_loss_wr_cut_7_dr{discount_rate}_ci_l': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "permanently flooded" wetland water regime - lower bound of 95% confidence interval', 
			''], 

		'cost_sackett_loss_wr_cut_7_dr{discount_rate}_ci_u': [
			'Total net present value of wetlands under a given {discount rate} that are that are not protected by state or federal regulations under the Gold (2024) "permanently flooded" wetland water regime - upper bound of 95% confidence interval', 
			''], 

		}

	### Convert dictionary to Pandas DataFrame
	df_datadict = pd.DataFrame.from_dict(
		data_dict, orient='index', 
		columns=['Description', 'Corresponding Figure'])

	### Reset index
	df_datadict = df_datadict.reset_index()
	
	### Rename columns
	df_datadict = df_datadict.rename(columns={'index': 'Column Name'})

	### Export to Excel Spreadsheet
	uri = os.path.join(paths.outputs_dir, 'Supplemental_Data/Supplemental_DataDictionary.xlsx')

	with pd.ExcelWriter(uri, engine='openpyxl') as writer:
		df_datadict.to_excel(writer, sheet_name='Dictionary', index=False)


	### Rename columns in data dataframe
	df_cols = []
	for c in data_dict.keys():
		if '{discount_rate}' in c:
			for dr in [1,2,3,5,7]:
				df_cols.append(c.replace('{discount_rate}', f'{dr}'))
		else: 
			df_cols.append(c)
	df = df[df_cols]

	### Export to CSV
	df.to_csv(os.path.join(paths.outputs_dir, 'Supplemental_Data/Supplemental_Data.csv'), index=False)
		
	return None
















