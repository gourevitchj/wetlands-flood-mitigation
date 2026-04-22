### Project name: The economic value of wetlands in reducing riverine flood losses in the US
### Script name: preprocessing.py
### Created by: Jesse D. Gourevitch
### Language: Python v3.9

### Import packages
import os
import cpi
import hashlib
import zipfile
import rasterio
import numpy as np
import pandas as pd
import geopandas as gpd

from tqdm import tqdm
from osgeo import gdal
from ftplib import FTP
from scipy import ndimage
from rasterio import features
from shapely.geometry import shape
from datetime import timedelta
from rasterstats.io import Raster, read_features

import paths, utils

pd.options.mode.chained_assignment = None


def extract_huc12_shps():

	"""
	Extract and clean CONUS HUC12 watershed boundaries from the national WBD geodatabase.

	Reads the WBDHU12 layer from the national Watershed Boundary Dataset geodatabase,
	drops watersheds outside the contiguous US, reprojects to EPSG:5070 to match
	NLCD rasters, and exports the result as a shapefile.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tExtracting HUC12 shapefile from WBD geodatabase')

	### Initialize path to national WBD directory
	wbd_dir = os.path.join(paths.data_dir, 'NHD/WBD')

	### Initialize path to national WBD geodatabase
	wbd_gdb_uri = os.path.join(wbd_dir, 'Original/WBD_National_GDB/WBD_National_GDB.gdb')

	### Read national HUC shapefile from geodatabase to Geopandas DataFrame
	df_huc = gpd.read_file(wbd_gdb_uri, layer='WBDHU12')

	### Change 'loaddate' field from datetime to string
	df_huc['loaddate'] = df_huc['loaddate'].astype(str)

	### Change HUC ID field to integer
	df_huc['huc12'] = df_huc['huc'].astype(int)

	### Drop watersheds outside of CONUS
	df_huc = df_huc[~df_huc['states'].isin(
		['HI', 'AK', 'PR', 'AS', 'VI', 'GU', 'CN', 'AK,CN', 'CN', 'MX'])]

	### Drop watersheds where states is NaN
	df_huc = df_huc[~df_huc['states'].isna()]

	### Drop watersheds in Midway Islands
	df_huc = df_huc[df_huc['name']!='Midway Islands']

	### Create HUC index to reduce raster datatype size
	df_huc['huc_id'] = df_huc.index.copy()

	### Reproject HUC shapefile to match NLCD rasters
	df_huc = df_huc.to_crs(epsg=5070)

	### Initialize path to HUC shapefile 
	huc_shp_uri = os.path.join(wbd_dir, 'National/WBDHU12.shp')

	### Export dataframe to shapefile
	df_huc.to_file(huc_shp_uri)

	return None


def summarize_nlcd_byhuc():

	"""
	Summarize annual NLCD land cover pixel counts and areas by HUC12 watershed.

	For each year from 1985 to 2023, rasterizes each CONUS HUC12 polygon against
	the corresponding NLCD land cover raster and counts pixels per land cover class.
	Pixel counts are converted to area in hectares (1 pixel = 0.09 ha). Results
	are exported to a single long-format CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tSummarizing NLCD by HUC12 polygons')

	### Initialize path to NLCD directory
	nlcd_dir = os.path.join(paths.data_dir, 'NLCD/National/Land_Cover')

	### Initialize path to watersheds shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	############## Create dictionary with rasterized HUC features ##############
	
	### Initialize path to template NLCD raster
	template_raster_uri = os.path.join(nlcd_dir, '2023.tif')

	### Create empty list to store HUC IDs
	huc_id_list = []

	### Create empty dictionary to store HUC feature geometries
	huc_geom_dict = {}

	### Create empty dictionary to store HUC feature arrays
	huc_array_dict = {}
   
	### Open template NLCD file as raster
	raster = Raster(template_raster_uri, None, None, 1)
	    
	### Read HUC12 shapefile to list of features
	huc_features_list = read_features(huc_shp_uri, 0)

	### Iterate through list of features
	for _, huc_feature in enumerate(huc_features_list):
        
		### Get HUC feature ID
		huc_id = huc_feature['properties']['huc12']

		### Get HUC feature geometry
		huc_geom = shape(huc_feature["geometry"])

		### Get HUC feature geometry bounds
		huc_bounds = tuple(huc_geom.bounds)

		### Read raster based on HUC feature geometry bounds
		fsrc = raster.read(bounds=huc_bounds, boundless=True)

		### Rasterize feature geometry based on raster
		huc_array = features.rasterize(
		    [(huc_geom, 1)],
		    out_shape=fsrc.shape,
		    transform=fsrc.affine,
		    fill=0,
		    dtype="uint8",
		    all_touched=True,
			).astype(bool)

		### Append HUC ID to HUC ID list
		huc_id_list.append(huc_id)

		### Store feature geometry in dictionary
		huc_geom_dict[huc_id] = huc_geom

		### Store feature geometry array in dictionary
		huc_array_dict[huc_id] = huc_array


	### Create empty list to store zonal stats dictionaries
	stats_list = []

	### Iterate through NLCD rasters
	for yr in range(1985, 2024):

		### Print year
		print('\t\t%d' %yr)

		### Initialize path to NLCD raster
		nlcd_raster_uri = os.path.join(nlcd_dir, '%d.tif' %yr)
		
		### Open template NLCD file as raster
		raster = Raster(nlcd_raster_uri, None, None, 1)

		### Iterate through HUC IDs in HUC ID list
		for huc_id in huc_id_list:

			### Get HUC feature geometry bounds
			huc_bounds = tuple(huc_geom_dict[huc_id].bounds)

			### Read raster based on feature geometry bounds
			fsrc = raster.read(bounds=huc_bounds, boundless=True)

			### Get HUC feature array
			huc_array = huc_array_dict[huc_id]

			### Create nodata mask
			isnodata = fsrc.array == fsrc.nodata

			### Add nan mask (if necessary)
			has_nan = np.issubdtype(fsrc.array.dtype, np.floating) and np.isnan(
			    fsrc.array.min())
			
			if has_nan:
			    isnodata = isnodata | np.isnan(fsrc.array)

			### Mask everything that is not a valid value or not within geom
			masked = np.ma.MaskedArray(fsrc.array, mask=(isnodata | ~huc_array))

			### Get pixel counts for each land cover class
			keys, counts = np.unique(masked.compressed(), return_counts=True)

			### Store keys and counts in dictionary
			pixel_count = dict(
				zip([k.item() for k in keys], [c.item() for c in counts]))
			
			### Add year and HUC ID to pixel count dictionary
			for lc in pixel_count.keys():
				stats_dict = {}
				stats_dict['huc'] = huc_id
				stats_dict['year'] = yr
				stats_dict['lc'] = lc
				stats_dict['px_count'] = pixel_count[lc]
				stats_dict['area_ha'] = pixel_count[lc] * 0.09

				### Append stats to list
				stats_list.append(stats_dict)
			

	### Convert stats list to pandas DataFrame
	df = pd.DataFrame(stats_list)
	
	### Fill NAs with zeros
	df = df.fillna(0)

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/NLCD/lulc_summary.csv')
	
	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def summarize_nlcd_change_byhuc():

	"""
	Summarize pairwise NLCD land cover transitions by HUC12 watershed.

	For all pairs of years (t0, t1) between 1985 and 2023 where t1 > t0,
	computes the number of pixels and area (ha) that transitioned from each
	land cover class at t0 to each land cover class at t1, within each HUC12
	watershed. One CSV file is exported per year pair.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tSummarizing NLCD change over time by HUC shapefiles')

	### Initialize path to NLCD directory
	nlcd_dir = os.path.join(paths.data_dir, 'NLCD/National/Land_Cover')

	### Initialize path to watersheds shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	############## Create dictionary with rasterized HUC features ##############
	
	### Initialize path to template NLCD raster
	template_raster_uri = os.path.join(nlcd_dir, '2023.tif')

	### Create empty list to store HUC IDs
	huc_id_list = []

	### Create empty dictionary to store HUC feature geometries
	huc_geom_dict = {}

	### Create empty dictionary to store HUC feature arrays
	huc_array_dict = {}
	 
	### Open template NLCD file as raster  
	raster = Raster(template_raster_uri, None, None, 1)

	### Read HUC12 shapefile to list of features
	huc_features_list = read_features(huc_shp_uri, 0)

	### Iterate through list of features
	for _, huc_feature in enumerate(huc_features_list):
        
		### Get HUC feature ID
		huc_id = huc_feature['properties']['huc12']

		### Get HUC feature geometry
		huc_geom = shape(huc_feature["geometry"])

		### Get HUC feature geometry bounds
		huc_bounds = tuple(huc_geom.bounds)

		### Read raster based on HUC feature geometry bounds
		fsrc = raster.read(bounds=huc_bounds, boundless=True)

		### Rasterize feature geometry based on raster
		huc_array = features.rasterize(
		    [(huc_geom, 1)],
		    out_shape=fsrc.shape,
		    transform=fsrc.affine,
		    fill=0,
		    dtype="uint8",
		    all_touched=True,
			).astype(bool)

		### Append HUC ID to HUC ID list
		huc_id_list.append(huc_id)

		### Store feature geometry in dictionary
		huc_geom_dict[huc_id] = huc_geom

		### Store feature geometry array in dictionary
		huc_array_dict[huc_id] = huc_array


	### Iterate through NLCD rasters
	for t0 in range(1985, 2024):

		### Initialize path to t0 NLCD raster
		nlcd_t0_raster_uri = os.path.join(nlcd_dir, '%d.tif' %t0)

		### Open t0 NLCD file as raster  
		raster0 = Raster(nlcd_t0_raster_uri, None, None, 1)

		### Iterate through NCLD rasters
		for t1 in range(1985, 2024):

			if t1 > t0:	

				### Initialize row list to store summary values
				row_list = []

				### Initialize path to t0 NLCD raster
				nlcd_t1_raster_uri = os.path.join(nlcd_dir, '%d.tif' %t1)

				### Open t0 NLCD file as raster  
				raster1 = Raster(nlcd_t1_raster_uri, None, None, 1)

				### Iterate through HUC IDs in HUC ID list
				for i, huc_id in enumerate(huc_id_list):

					print('\t\t %d-%d %d of %d' %(t0, t1, i+1, len(huc_id_list)))

					### Get HUC feature geometry bounds
					huc_bounds = tuple(huc_geom_dict[huc_id].bounds)

					### Read rasters based on feature geometry bounds
					fsrc0 = raster0.read(bounds=huc_bounds, boundless=True)
					fsrc1 = raster1.read(bounds=huc_bounds, boundless=True)

					### Get HUC feature array
					huc_array = huc_array_dict[huc_id]

					### Creat nodata mask
					isnodata0 = fsrc0.array == fsrc0.nodata
					isnodata1 = fsrc1.array == fsrc1.nodata

					### Add nan mask (if necessary)
					has_nan0 = np.issubdtype(fsrc0.array.dtype, np.floating) and np.isnan(
					    fsrc0.array.min())
					
					if has_nan0:
					    isnodata0 = isnodata0 | np.isnan(fsrc0.array)

					has_nan1 = np.issubdtype(fsrc1.array.dtype, np.floating) and np.isnan(
					    fsrc1.array.min())
					
					if has_nan1:
					    isnodata1 = isnodata1 | np.isnan(fsrc1.array)

					### Mask everything that is not a valid value or not within geom
					masked0 = np.ma.MaskedArray(fsrc0.array, mask=(isnodata0 | ~huc_array))
					masked1 = np.ma.MaskedArray(fsrc1.array, mask=(isnodata1 | ~huc_array))	

					### Iterate through unique values in t0 array
					for lc0 in np.unique(masked0[masked0.mask == False]):	
						masked0_lc0 = masked0[masked0==lc0]
						masked1_lc0 = masked1[masked0==lc0]

						### Iterate through unique values in t1 array
						for lc1 in np.unique(masked1_lc0[masked1_lc0.mask == False]):	

							count = len(masked1_lc0[masked1_lc0==lc1])

							### Initialize row dictionary
							row_dict = {
								't0': t0,
								't1': t1,
								'huc12': int(huc_id),
								'lc0': lc0,
								'lc1': lc1,
								'px_count': count,
								'area_ha': count * 0.09,
								}

							if len(masked0_lc0) > 0:
								row_dict['perc_t0'] = (count / len(masked0_lc0))
							else:
								row_dict['perc_t0'] = 0

							### Append row dictionary to row list
							row_list.append(row_dict)

				### Convert row dictionary to Pandas DataFrame
				df = pd.DataFrame(row_list)

				### Initialize path to export CSV file
				csv_uri = os.path.join(
					paths.outputs_dir, 
					'Intermediate/NLCD/LULC_Change_ByYear/%d_%d.csv' %(t0, t1))

				### Export dataframe to CSV file
				df.to_csv(csv_uri, index=False)
	
	return None


def summarize_impervious_change_byhuc():

	"""
	Summarize impervious surface area change by HUC12 watershed over time.

	For each pair of years (t0, t1) between 1985 and 2023, computes total
	impervious surface area (ha) at t0 and t1, the net change, and the
	equivalent values restricted to pixels that were not classified as wetlands
	at t0. Impervious surface percentages are converted to hectares using a
	30m cell size (0.09 ha per pixel). Results are exported to a single CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tSummarizing impervious change over time by HUC shapefiles')

	### Initialize path to NLCD directory
	nlcd_dir = os.path.join(paths.data_dir, 'NLCD/National/Land_Cover')

	### Initialize path to Impervious directory
	impervious_dir = os.path.join(paths.data_dir, 'NLCD/National/Impervious')

	### Initialize path to watersheds shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	############## Create dictionary with rasterized HUC features ##############
	
	### Initialize path to template NLCD raster
	template_raster_uri = os.path.join(nlcd_dir, '2023.tif')

	### Create empty list to store HUC IDs
	huc_id_list = []

	### Create empty dictionary to store HUC feature geometries
	huc_geom_dict = {}

	### Create empty dictionary to store HUC feature arrays
	huc_array_dict = {}
	 
	### Open template NLCD file as raster  
	raster = Raster(template_raster_uri, None, None, 1)

	### Read HUC12 shapefile to list of features
	huc_features_list = read_features(huc_shp_uri, 0)

	### Iterate through list of features
	for huc_feature in tqdm(huc_features_list, total=83358):
        
		### Get HUC feature ID
		huc_id = huc_feature['properties']['huc12']

		### Get HUC feature geometry
		huc_geom = shape(huc_feature["geometry"])

		### Get HUC feature geometry bounds
		huc_bounds = tuple(huc_geom.bounds)

		### Read raster based on HUC feature geometry bounds
		fsrc = raster.read(bounds=huc_bounds, boundless=True)

		### Rasterize feature geometry based on raster
		huc_array = features.rasterize(
		    [(huc_geom, 1)],
		    out_shape=fsrc.shape,
		    transform=fsrc.affine,
		    fill=0,
		    dtype="uint8",
		    all_touched=True,
			).astype(bool)

		### Append HUC ID to HUC ID list
		huc_id_list.append(huc_id)

		### Store feature geometry in dictionary
		huc_geom_dict[huc_id] = huc_geom

		### Store feature geometry array in dictionary
		huc_array_dict[huc_id] = huc_array


	### Initialize row list to store summary values
	row_list = []

	### Iterate through NLCD rasters
	for t0 in range(1985, 2024):

		### Initialize path to t0 NLCD raster
		nlcd_t0_raster_uri = os.path.join(nlcd_dir, '%d.tif' %t0)

		### Initialize path to t0 impervious raster
		impervious_t0_raster_uri = os.path.join(impervious_dir, '%d.tif' %t0)

		### Open t0 NLCD file as raster  
		nlcd_raster_t0 = Raster(nlcd_t0_raster_uri, None, None, 1)

		### Open t0 impervious file as raster
		impervious_raster_t0 = Raster(impervious_t0_raster_uri, None, None, 1)

		### Iterate through NCLD rasters
		for t1 in range(1986, 2024):

			if t1 > t0:	

				### Print t1
				print(t1)

				### Initialize path to t0 NLCD raster
				nlcd_t1_raster_uri = os.path.join(nlcd_dir, '%d.tif' %t1)

				### Initialize path to t0 impervious raster
				impervious_t1_raster_uri = os.path.join(impervious_dir, '%d.tif' %t1)

				### Open t0 NLCD file as raster  
				nlcd_raster_t1 = Raster(nlcd_t1_raster_uri, None, None, 1)

				### Open t0 impervious file as raster
				impervious_raster_t1 = Raster(impervious_t1_raster_uri, None, None, 1)

				### Iterate through HUC IDs in HUC ID list
				for huc_id in tqdm(huc_id_list, total=len(huc_id_list)):

					### Get HUC feature geometry bounds
					huc_bounds = tuple(huc_geom_dict[huc_id].bounds)

					### Read rasters based on feature geometry bounds
					fsrc_nlcd_0 = nlcd_raster_t0.read(bounds=huc_bounds, boundless=True)
					fsrc_nlcd_1 = nlcd_raster_t1.read(bounds=huc_bounds, boundless=True)

					fsrc_impv_0 = impervious_raster_t0.read(bounds=huc_bounds, boundless=True)
					fsrc_impv_1 = impervious_raster_t1.read(bounds=huc_bounds, boundless=True)

					### Get HUC feature array
					huc_array = huc_array_dict[huc_id]

					### Create nodata masks
					isnodata_nlcd_0 = fsrc_nlcd_0.array == fsrc_nlcd_0.nodata
					isnodata_nlcd_1 = fsrc_nlcd_1.array == fsrc_nlcd_1.nodata

					isnodata_impv_0 = fsrc_impv_0.array == fsrc_impv_0.nodata
					isnodata_impv_1 = fsrc_impv_1.array == fsrc_impv_1.nodata

					### Add nan mask (if necessary)
					nlcd_has_nan0 = np.issubdtype(fsrc_nlcd_0.array.dtype, np.floating) and np.isnan(
					    fsrc_nlcd_0.array.min())
					
					if nlcd_has_nan0:
					    isnodata_nlcd_0 = isnodata_nlcd_0 | np.isnan(fsrc_nlcd_0.array)


					nlcd_has_nan1 = np.issubdtype(fsrc_nlcd_1.array.dtype, np.floating) and np.isnan(
					    fsrc_nlcd_1.array.min())
					
					if nlcd_has_nan1:
					    isnodata_nlcd_1 = isnodata_nlcd_1 | np.isnan(fsrc_nlcd_1.array)


					impv_has_nan0 = np.issubdtype(fsrc_impv_0.array.dtype, np.floating) and np.isnan(
					    fsrc_impv_0.array.min())

					if impv_has_nan0:
					    isnodata_impv_0 = isnodata_impv_0 | np.isnan(fsrc_impv_0.array)


					impv_has_nan1 = np.issubdtype(fsrc_impv_1.array.dtype, np.floating) and np.isnan(
					    fsrc_impv_1.array.min())

					if impv_has_nan1:
					    isnodata_impv_1 = isnodata_impv_1 | np.isnan(fsrc_impv_1.array)

					### Mask everything that is not a valid value or not within geom
					nlcd_masked0 = np.ma.MaskedArray(fsrc_nlcd_0.array, mask=(isnodata_nlcd_0 | ~huc_array))
					nlcd_masked1 = np.ma.MaskedArray(fsrc_nlcd_1.array, mask=(isnodata_nlcd_1 | ~huc_array))	

					impv_masked0 = np.ma.MaskedArray(fsrc_impv_0.array, mask=(isnodata_impv_0 | ~huc_array))
					impv_masked1 = np.ma.MaskedArray(fsrc_impv_1.array, mask=(isnodata_impv_1 | ~huc_array))

					### Convert impervious units from integer percentages to hectares
					impv_masked0 = (impv_masked0 / 100) * 0.09
					impv_masked1 = (impv_masked1 / 100) * 0.09

					### Get total hectares impervious surface in t0
					impv_area_ha_t0 = np.nansum(impv_masked0)
					if not impv_area_ha_t0 > 0: impv_area_ha_t0 = 0

					### Get total hectares impervious surface in t1
					impv_area_ha_t1 = np.nansum(impv_masked1)
					if not impv_area_ha_t1 > 0: impv_area_ha_t1 = 0

					### Get change in total impervious surface between t0 and t1
					change_total_impv_area_ha_t0_t1 = impv_area_ha_t1 - impv_area_ha_t0

					### Get hectares impervious surface in t0 where not wetlands in t0
					impv_area_ha_t0_notwetlands = np.nansum(impv_masked0[~np.isin(nlcd_masked0, [90,95])])
					if not impv_area_ha_t0_notwetlands > 0: impv_area_ha_t0_notwetlands = 0

					### Get hectares impervious surface in t1 where not wetlands in t0
					impv_area_ha_t1_notwetlands = np.nansum(impv_masked1[~np.isin(nlcd_masked0, [90,95])])
					if not impv_area_ha_t1_notwetlands > 0: impv_area_ha_t1_notwetlands = 0

					### Get change in impervious surface between t0 and t1 not associated with wetlands
					change_impv_area_ha_to_t1_notwetlands = impv_area_ha_t1_notwetlands - impv_area_ha_t0_notwetlands

					### Initialize row dictionary
					row_dict = {
						't0': t0,
						't1': t1,
						'huc12': int(huc_id),
						'total_impv_area_ha_t0': impv_area_ha_t0,
						'total_impv_area_ha_t1': impv_area_ha_t1,
						'change_total_impv_area_ha_t0_t1': change_total_impv_area_ha_t0_t1,
						'impv_area_ha_t0_notwetlands': impv_area_ha_t0_notwetlands,
						'impv_area_ha_t1_notwetlands': impv_area_ha_t1_notwetlands,
						'change_impv_area_ha_to_t1_notwetlands': change_impv_area_ha_to_t1_notwetlands
						}

					### Append row dictionary to row list
					row_list.append(row_dict)

	
	### Convert row list to Pandas DataFrame
	df = pd.DataFrame(row_list)

	### Initialize path to export CSV file
	csv_uri = os.path.join(
		paths.outputs_dir, 
		'Intermediate/NLCD/Impervious_Change_ByYear.csv')

	### Export dataframe to CSV file
	df.to_csv(csv_uri, index=False)

	return None


def summarize_nlcd_wetlandchange_byhuc():

	"""
	Summarize wetland gain and loss by HUC12 watershed from pairwise NLCD 
	transitions.

	Reads the per-year-pair land cover transition CSV files produced by
	summarize_nlcd_change_byhuc() and, for each (t0, t1) pair, computes the
	area (ha) of wetland loss (wetland at t0 converted to developed land at t1)
	and wetland gain (developed land at t0 converted to wetland at t1) per HUC12.
	Results are concatenated and exported to a single CSV file.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tSummarizing wetland change over time by HUC12')

	### Initialize path to directory with NLCD LULC change summary CSV files
	csv_dir = os.path.join(
		paths.outputs_dir, 'Intermediate/NLCD/LULC_Change_ByYear')

	### Initialize empty list to store dataframes
	df_list = []

	### Iterate through years
	for t0 in range(1985, 2024):

		### Iterate through years
		for t1 in range(1985, 2024):

			### If t1 is greater than t0
			if t1 > t0:	

				print('\t\t%d %d' %(t0, t1))

				### Initialize path to CSV file
				csv_uri = os.path.join(csv_dir, '%d_%d.csv' %(t0, t1))

				### Read CSV to Pandas dataframe
				df = pd.read_csv(csv_uri)

				### Group dataframe by HUCs
				df_grouped = df[['huc12', 'px_count', 'area_ha']].groupby(
					'huc12', as_index=False).sum()

				### Rename columns
				df_grouped = df_grouped.rename(columns={
					'px_count': 'total_px_count',
					'area_ha': 'total_area_ha'
					})

				### Subset dataframe to rows where lc0 is wetlands
				df_t0 = df[(df['lc0']==90) | (df['lc0']==95)]

				### Subset t0 dataframe to rows where lc1 is developed
				df_t0 = df_t0[df_t0['lc1'].isin(
					[21, 22, 23, 24, 31, 81, 82])]

				### Group by HUC12
				df_t0_grouped = df_t0[['huc12', 'px_count', 'area_ha']].groupby(
					'huc12', as_index=False).sum()

				### Rename columns
				df_t0_grouped = df_t0_grouped.rename(columns={
					'px_count': 'wetlandloss_px_count',
					'area_ha': 'wetlandloss_area_ha'
					})

				### Subset dataframe to rows where lc0 is wetlands
				df_t1 = df[(df['lc1']==90) | (df['lc1']==95)]

				### Subset t0 dataframe to rows where lc1 is developed
				df_t1 = df_t1[df_t1['lc0'].isin(
					[21, 22, 23, 24, 31, 81, 82])]

				### Group by HUC12
				df_t1_grouped = df_t1[['huc12', 'px_count', 'area_ha']].groupby(
					'huc12', as_index=False).sum()

				### Rename columns
				df_t1_grouped = df_t1_grouped.rename(columns={
					'px_count': 'wetlandgain_px_count',
					'area_ha': 'wetlandgain_area_ha'
					})

				### Merge grouped dataframes
				df_grouped = df_grouped.merge(df_t0_grouped, on='huc12', how='left')
				df_grouped = df_grouped.merge(df_t1_grouped, on='huc12', how='left')

				### Fill NAs with zeros
				df_grouped = df_grouped.fillna(0)

				### Get net change
				df_grouped['netchange_px_count'] = (
					df_grouped['wetlandgain_px_count'] - 
					df_grouped['wetlandloss_px_count'])

				df_grouped['netchange_area_ha'] = (
					df_grouped['wetlandgain_area_ha'] - 
					df_grouped['wetlandloss_area_ha'])

				### Add t0 and t1 columns
				df_grouped['t0'] = t0
				df_grouped['t1'] = t1

				### Append grouped dataframe to dataframe list
				df_list.append(df_grouped)


	### Concatenate dataframe list
	df_final = pd.concat(df_list, ignore_index=True)

	### Initialize path to export CSV file
	export_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/NLCD/wetland_change_summary.csv')
	
	### Export final dataframe to CSV file
	df_final.to_csv(export_csv_uri, index=False)

	return None


def download_prism():

	"""
	Download daily PRISM gridded precipitation data from the Oregon State FTP 
	server.

	Connects to the PRISM FTP site and downloads all daily precipitation files
	for years 1982 through 2023. Each file is saved locally, extracted from its
	zip archive, and the zip file is then removed.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tDownloading PRISM gridded daily precip data')

	### Initialize access to PRISM FTP site
	ftp = FTP('prism.oregonstate.edu')
	ftp.login()

	### Iterate through years
	for t in range(1982, 2024):

		### Print year
		print('\t\t%d' %t)

		### Change working directory to daily precip for year t
		ftp.cwd('/daily/ppt/%d' %t)

		### Get list of filenames in directory
		filenames = ftp.nlst()

		### Iterate through filenames in directory
		for filename in sorted(filenames):

			### Initialize path to export file
			local_filename = os.path.join(paths.data_dir, 'PRISM/Original', filename)

			### Open file
			with open(local_filename, 'wb') as file:

				### Download file from FTP to local drive
				ftp.retrbinary('RETR '+ filename, file.write)

				### Close file
				file.close()

			### Unzip file
			with zipfile.ZipFile(local_filename, 'r') as zip_ref:
				zip_ref.extractall(os.path.join(paths.data_dir, 'PRISM/Original'))

			### Remove zip file
			os.remove(local_filename)

	### Quit FTP	
	ftp.quit()

	return None


def reproject_prism():

	"""
	Reproject all PRISM daily precipitation rasters to match the NLCD coordinate 
	system.

	Reads the CRS from the 2023 NLCD land cover raster and reprojects each PRISM
	.bil file in the source directory to that CRS using utils.reproject_raster().
	Reprojected files are saved as GeoTIFFs named by date (YYYYMMDD.tif) in the
	clean PRISM output directory.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tReprojecting PRISM rasters to match NCLD rasters')

	### Set raster template as 2001 NLCD 
	raster_template_uri = os.path.join(
		paths.data_dir, 'NLCD/National/Land_Cover/2023.tif')

	### Get NLCD projection 
	nlcd_raster = rasterio.open(raster_template_uri)
	nlcd_crs = nlcd_raster.crs

	### Initialize path to PRISM directories
	prism_src_dir = os.path.join(paths.data_dir, 'PRISM/Original')
	prism_dst_dir = os.path.join(paths.data_dir, 'PRISM/Clean')

	### Get list of filenames in PRISM source directory
	prism_fn_list = os.listdir(prism_src_dir)

	### Subset PRISM filename list to those with '.bil' suffix
	prism_fn_list = [fn for fn in prism_fn_list if fn[-4:] == '.bil']

	### Iterate through files in PRISM directory
	for fn in sorted(prism_fn_list):

		### Print file name
		print(fn)

		### Initialize path to source file
		prism_src_raster_uri = os.path.join(prism_src_dir, fn)

		### Get date string from filename
		date = fn.split('_')[4]

		### Initialize path to destination file
		prism_dst_raster_uri = os.path.join(prism_dst_dir, date+'.tif')

		### Reproject raster
		utils.reproject_raster(
			prism_src_raster_uri, prism_dst_raster_uri, nlcd_crs)


	return None


def summarize_prism_byhuc():

	"""
	Summarize daily PRISM precipitation statistics by HUC12 watershed.

	Converts the HUC12 shapefile to a raster using the PRISM grid as a template,
	then for each daily PRISM raster computes count, mean, min, and max
	precipitation values within each HUC12. Results exported to one CSV file per. 

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Print purpose of function
	print('\tSummarizing PRISM data by HUC watersheds')

	### Initialize path to PRISM directory
	prism_dir = os.path.join(paths.data_dir, 'PRISM/Clean')

	### Initialize path to watersheds shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Initialize path to template PRISM raster
	template_raster_uri = os.path.join(prism_dir, '20231231.tif')

	### Convert HUC shapefile to raster
	print('\t\tConverting HUC shapefile to raster')
	huc_raster_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.tif')
	if not os.path.exists(huc_raster_uri):
		utils.shp2raster(huc_shp_uri, template_raster_uri, huc_raster_uri, 
			gdal.GDT_Int64, burn_field='huc12', all_touched=False)

	### Read HUC raster to array
	huc_array, _, _, _ = utils.raster2array(huc_raster_uri)
	
	### Convert HUC array to integers
	huc_array = huc_array.astype('int64')

	### Get HUC labels
	huc_labels = np.unique(huc_array[~np.isnan(huc_array)])

	### Initialize empty list to store outputs
	dict_list = []

	### Get list of PRISM raster filenames
	prism_fn_list = sorted(os.listdir(prism_dir))
	prism_fn_list = [fn for fn in prism_fn_list if fn[-4:] == '.tif']

	### Iterate through PRISM rasters
	for fn in prism_fn_list:

		### Get date of raster
		date = fn.split('.')[0]
		year = int(date[:4])
		month = int(date[4:6])
		day = int(date[6:8])

		### Print date
		print('\t\t%s %s %s' %(year, month, day))

		### Initialize full path to PRISM raster
		prism_raster_uri = os.path.join(prism_dir, fn)
	
		### Open template PRISM file as raster
		prism_array, _, _, _ = utils.raster2array(prism_raster_uri)

		### Comput Count for Each Category
		count_values = ndimage.labeled_comprehension(
			prism_array, huc_array, huc_labels, np.size, float, np.nan)

		### Compute Mean for Each Category
		mean_values = ndimage.labeled_comprehension(
			prism_array, huc_array, huc_labels, np.nanmean, float, np.nan)

		### Compute Min for Each Category
		min_values = ndimage.labeled_comprehension(
			prism_array, huc_array, huc_labels, np.nanmin, float, np.nan)

		### Compute Max for Each Category
		max_values = ndimage.labeled_comprehension(
			prism_array, huc_array, huc_labels, np.nanmax, float, np.nan)

		### Format Results
		summary_stats = [{
			'huc_code': huc, 
			'year': year,
			'month': month,
			'day': day,
			'px_count': px_count,
			'mean': mean_val, 
			'min': min_val, 
			'max': max_val}
	            for huc, px_count, mean_val, min_val, max_val in 
		            zip(huc_labels, count_values, mean_values, min_values, max_values)]

		### Add summary stats to dictionary list
		dict_list += summary_stats

		### If month is December and day is 31, then export dataframe to CSV
		if month == 12 and day == 31:

			### Convert dictionary list to Pandas dataframe
			df_final = pd.DataFrame(dict_list)

			### Initialize path to export CSV file
			output_csv_uri = os.path.join(
				paths.outputs_dir, 'Intermediate/PRISM/%d.csv' %year)

			### Export dataframe to CSV file
			df_final.to_csv(output_csv_uri, index=False)

			### Create new empty dictionary list
			dict_list = []


	return None


def join_hucs2data(data=None):

	"""
	Spatially join HUC12 watershed identifiers to NFIP claims or policies.

	For each record, first attempts to assign a HUC12 ID by intersecting Census
	block groups with HUC12 polygons and selecting the HUC with the greatest
	overlap. Records that cannot be matched via block group are then joined using
	point-in-polygon matching on latitude/longitude coordinates. The result is
	exported to an intermediate CSV file.

	Parameters
	----------
	data : str
		The dataset to process. Must be 'claims' or 'policies'.

	Returns
	-------
	None
	"""

	### If data is claims, ...
	if data == 'claims':

		### Print purpose of function
		print('\tJoining HUC12 watersheds to claims')

		### Initialize path to NFIP claims CSV file
		csv_uri = os.path.join(
			paths.data_dir, 'NFIP_Claims/From_OpenFEMA/FimaNfipClaims.csv')

		### Read data CSV file to Pandas dataframe
		df = pd.read_csv(csv_uri, low_memory=False)	

	### If data is policies, ...
	if data == 'policies':

		### Print purpose of function
		print('\tJoining HUC12 watersheds to policies')

		### Initialize path to NFIP policies CSV file
		csv_uri = os.path.join(
			paths.data_dir, 'NFIP_Policies/Original/FimaNfipPolicies.csv')

		### Create empty list to store dataframe chunks
		chunk_list = []

		### Set chunksize to read policies data
		chunksize = 10 ** 6

		### Initialize list of columns to read
		cols = [
			'policyCount', 'policyEffectiveDate', 'originalNBDate', 
			'originalConstructionDate', 'propertyState', 
			'floodZoneCurrent', 'ratedFloodZone', 'policyTerminationDate', 
			'cancellationDateOfFloodPolicy', 'latitude', 'longitude',
			'occupancyType', 'baseFloodElevation', 'censusTract',
			'censusBlockGroupFips', 'lowestAdjacentGrade', 
			'lowestFloorElevation', 'numberOfFloorsInInsuredBuilding']

		### Read NFIP policies data in chunks
		print('\t\tReading CSV file to Pandas dataframe')
		read_csv_args = {'chunksize':chunksize, 'usecols':cols, 'low_memory':False}
		for chunk in pd.read_csv(csv_uri, **read_csv_args):
		       
			### Append subset chunk to chunk list
			chunk_list.append(chunk)

		### Concatenate dataframes in df_list
		df = pd.concat(chunk_list, ignore_index=True, sort=False)


	### Rename block group ID field
	df = df.rename(columns={'censusBlockGroupFips': 'blockgroup'})

	### Initialize path to HUC12 shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Read HUC12 shapefile to Geopandas Dataframe
	print('\t\tReading HUC shapefile to Geopandas dataframe')
	df_huc = gpd.read_file(huc_shp_uri)

	### Initialize path to Census block groups shapefile
	bg_shp_uri = os.path.join(
		paths.data_dir, 'Boundaries/Block_Groups/cb_2023_us_bg_500k.shp')

	### Read Census block groups shapefile to Geopandas dataframe
	print('\t\tReading block group shapefile to Geopandas dataframe')
	df_bg = gpd.read_file(bg_shp_uri)

	### Rename block group ID field
	df_bg = df_bg.rename(columns={'GEOID': 'blockgroup'})

	### Check that block groups CRS matches HUC12 CRS
	if df_huc.crs != df_bg.crs:
	    df_bg = df_bg.to_crs(df_huc.crs)

	### Spatial intersection to get overlapping areas between HUCs and block groups
	print('\t\tIntersecting HUCs and block groups')
	bg_huc_intersection = gpd.overlay(df_bg, df_huc, how='intersection')

	### Calculate intersection area between HUCs and block groups
	bg_huc_intersection['intersection_area'] = bg_huc_intersection.geometry.area

	### Select the HUC with the largest area in each block group
	df_join = bg_huc_intersection.loc[
	    bg_huc_intersection.groupby('blockgroup')['intersection_area'].idxmax()]

	### Subset columns
	df_join = df_join[['blockgroup', 'huc12']]
	df_join = df_join[~df_join['huc12'].isna()]

	### Change 'blockgroup' dtype
	df_join['blockgroup'] = df_join['blockgroup'].astype('int64')

	### Merge spatial join dataframe to claims
	df = df.merge(df_join, how='left', on='blockgroup')

	### Split dataframe into claims with HUC join and claims without HUC join
	df_withjoin = df[~df['huc12'].isna()]
	df_withoutjoin = df[df['huc12'].isna()]

	### For claims without HUC join, use lat/lon coordinates to join HUCs
	geometry = gpd.points_from_xy(
			x=df_withoutjoin['longitude'], y=df_withoutjoin['latitude'])

	df_withoutjoin = gpd.GeoDataFrame(
		df_withoutjoin, geometry=geometry, crs='EPSG:4326')

	df_withoutjoin = df_withoutjoin.to_crs(df_huc.crs)

	df_withoutjoin = df_withoutjoin.drop('huc12', axis=1)

	df_withoutjoin = df_withoutjoin.sjoin(
		df_huc[['huc12', 'geometry']], how='left', predicate='within')

	df_withoutjoin = df_withoutjoin.drop('index_right', axis=1)

	### Concatenate dataframes
	df = pd.concat([df_withjoin, df_withoutjoin], ignore_index=True)
	df = df.drop('geometry', axis=1)	

	### Initialize path to export CSV file
	if data == 'claims':
		export_csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/Claims/claims_data1.csv')
	if data == 'policies':
		export_csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/Policies/policies_data1.csv')

	### Export dataframe to export CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def join_nlcd2data(data=None, variable='wetlands'):

	"""
	Join cumulative upstream wetland or impervious surface change to NFIP records.

	For each HUC12 and year in the claims or policies data, aggregates wetland
	net change or impervious surface change across up to 21 levels of upstream
	HUC12 watersheds (level 0 = the property's own HUC12, level 1 = immediately
	upstream HUCs, etc.). The upstream hierarchy is derived from the 'tohuc'
	field in the WBD shapefile. Results are merged back to the input data and
	exported to an intermediate CSV file.

	Parameters
	----------
	data : str
		The dataset to process. Must be 'claims' or 'policies'.
	variable : str, optional
		The land cover variable to join. Must be 'wetlands' or 'impervious'
		(default is 'wetlands').

	Returns
	-------
	None
	"""

	### If data is claims, ...
	if data == 'claims':

		### Print purpose of function
		print('\tJoining NLCD data to claims')

		if variable == 'wetlands':

			### Initialize path to NFIP claims CSV file
			csv_uri = os.path.join(
				paths.outputs_dir, 'Intermediate/Claims/claims_data1.csv')
	
		if variable == 'impervious':

			### Initialize path to NFIP claims CSV file
			csv_uri = os.path.join(
				paths.outputs_dir, 'Intermediate/Claims/claims_data3.csv')			

	### If data is policies, ...
	if data == 'policies':

		### Print purpose of function
		print('\tJoining NLCD data to policies')

		if variable == 'wetlands':

			### Initialize path to NFIP policies CSV file
			csv_uri = os.path.join(
				paths.outputs_dir, 'Intermediate/Policies/policies_data1.csv')

		if variable == 'impervious':

			### Initialize path to NFIP policies CSV file
			csv_uri = os.path.join(
				paths.outputs_dir, 'Intermediate/Policies/policies_data3.csv')
			

	### Read data CSV file to Pandas dataframe
	df = pd.read_csv(csv_uri, low_memory=False)

	### Initialize path to CSV file with wetlands change summaries
	if variable == 'wetlands':
		nlcd_csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/NLCD/wetland_change_summary.csv')
	if variable == 'impervious':
		nlcd_csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/NLCD/Impervious_Change_ByYear.csv')

	### Read CSV file with wetlands change summaries to Pandas dataframes
	df_nlcd = pd.read_csv(nlcd_csv_uri, low_memory=False)

	### Subset wetlands dataframe such that t0 equals 1985
	df_nlcd = df_nlcd[df_nlcd['t0']==1985]

	###
	if variable == 'impervious':
		### Replace NaN string with 0
		df_nlcd = df_nlcd.replace('--', 0)

		### Change data types
		df_nlcd['change_impv_area_ha_to_t1_notwetlands'] = (
			df_nlcd['change_impv_area_ha_to_t1_notwetlands'].astype(float))

		df_nlcd = df_nlcd[['huc12', 't1', 'change_impv_area_ha_to_t1_notwetlands']]

	### Initialize path to HUC12 shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Read HUC12 shapefile to geopandas dataframe
	df_huc = gpd.read_file(huc_shp_uri)

	### Convert 'tohuc' field to type int
	df_huc['tohuc'] = pd.to_numeric(df_huc['tohuc'], errors='coerce')
	df_huc['tohuc'] = df_huc['tohuc'].astype('Int64')

	### Initialize empty list to store row dictionaries
	df_nlcd_upstream_list = []

	### Iterate through HUC12
	for huc in tqdm(df_huc['huc12'].unique(), total=83358):

		### Set HUC in dataframe
		df_nlcd['huc'] = huc

		### Copy HUC to create HUCs of interest list
		hucs_ofinterest = [huc].copy()

		for n in range(21):

			### Group by HUC and year
			df_nlcd_upstream_n = df_nlcd[df_nlcd['huc12'].isin(hucs_ofinterest)]
			df_nlcd_upstream_n = df_nlcd_upstream_n.groupby(['huc', 't1'], 
				as_index=False).sum()
			
			if variable == 'wetlands':
				df_nlcd_upstream_n = df_nlcd_upstream_n[
					['huc', 't1', 'netchange_area_ha']]

			if variable == 'impervious':
				df_nlcd_upstream_n = df_nlcd_upstream_n[
					['huc', 't1', 'change_impv_area_ha_to_t1_notwetlands']]

			### Rename netchange area column to specify upstream level
			if variable == 'wetlands':	
				df_nlcd_upstream_n = df_nlcd_upstream_n.rename(
					columns={'netchange_area_ha': f'upstream{n}_netchange_area_ha'})
			if variable == 'impervious':
				df_nlcd_upstream_n = df_nlcd_upstream_n.rename(
					columns={'change_impv_area_ha_to_t1_notwetlands': 
						f'upstream{n}_netchange_impervious_area_ha'})				

			if n == 0:
				df_nlcd_upstream = df_nlcd_upstream_n.copy()
			else:
				df_nlcd_upstream = df_nlcd_upstream.merge(
					df_nlcd_upstream_n, how='left', on=['huc', 't1'])

			### Get HUC12s upstream of hucs_ofinterest
			upstream_hucs = df_huc['huc12'][df_huc['tohuc'].isin(hucs_ofinterest)]

			### Convert series to list
			upstream_hucs = upstream_hucs.to_list()

			### Set HUCs of interest from upstream HUC
			hucs_ofinterest = upstream_hucs.copy() 

		### Append dataframe to lists
		df_nlcd_upstream_list.append(df_nlcd_upstream)


	### Create select year variable based on claims or policies
	if data == 'claims':
		year_col = 'yearOfLoss'
	if data == 'policies':
		df['year'] = df['policyEffectiveDate'].str.slice(start=0, stop=4).astype(int)
		year_col = 'year'

	### Concatenate lists of dataframes
	df_nlcd_upstream_concat = pd.concat(df_nlcd_upstream_list, ignore_index=True)

	### Merge upstream wetland change dataframes back to primary dataframe
	df = df.merge(df_nlcd_upstream_concat, how='left',
		left_on=['huc12', year_col], right_on=['huc', 't1'])
	df = df.drop(['huc', 't1'], axis=1)		

	### Initialize path to export CSV file
	if data == 'claims':
		if variable == 'wetlands':
			export_csv_uri = os.path.join(
				paths.outputs_dir, 'Intermediate/Claims/claims_data2.csv')
		if variable == 'impervious':
			export_csv_uri = os.path.join(
				paths.outputs_dir, 'Intermediate/Claims/claims_data4.csv')

	if data == 'policies':
		if variable == 'wetlands':
			export_csv_uri = os.path.join(
				paths.outputs_dir, 'Intermediate/Policies/policies_data2.csv')
		if variable == 'impervious':
			export_csv_uri = os.path.join(
				paths.outputs_dir, 'Intermediate/Policies/policies_data4.csv')			

	## Export dataframe to export CSV file
	df.to_csv(export_csv_uri, index=False)

	return None


def join_prism2data(data=None):

	"""
	Join upstream PRISM precipitation summaries to NFIP claims or policies.

	For each unique HUC12 and event date in the claims or policies data, subsets
	the PRISM data to the relevant time window (claims: 7 days before; policies: 
	the 365 days following the effective date) and computes precipitation 
	summaries across up to 21 upstream HUC12 levels. For claims, multiple 
	aggregation windows (5-day, 30-day) and spatial weighting schemes 
	(mean, area-weighted) are also computed for robustness checks. Results are 
	merged to the input data and exported to an intermediate CSV file.

	Parameters
	----------
	data : str
		The dataset to process. Must be 'claims' or 'policies'.

	Returns
	-------
	None
	"""

	### If data is claims, ...
	if data == 'claims':

		### Print purpose of function
		print('\tJoining PRISM data to claims')

		### Initialize path to NFIP claims CSV file
		csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/Claims/claims_data2.csv')
	
	### If data is policies, ...
	if data == 'policies':

		### Print purpose of function
		print('\tJoining PRISM data to policies')

		### Initialize path to NFIP policies CSV file
		csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/Policies/policies_data2.csv')

	### Read  data CSV file to Pandas DataFrame
	print('\t\tReading %s data to Pandas dataframe' %data)
	df = pd.read_csv(csv_uri, low_memory=False)

	### Create datetime variable in data
	if data == 'claims': date_col = 'dateOfLoss'
	if data == 'policies': date_col = 'policyEffectiveDate'

	df['year'] = df[date_col].str.slice(start=0, stop=4).astype(int)
	df['month'] = df[date_col].str.slice(start=5, stop=7).astype(int)
	df['day'] = df[date_col].str.slice(start=8, stop=10).astype(int)
	df['dt'] = pd.to_datetime(df[['year', 'month', 'day']])

	### Initialize path to HUC12 shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Read HUC12 shapefile to geopandas dataframe
	print('\t\tReading HUC12 shapefile to GeoPandas dataframe')
	df_huc = gpd.read_file(huc_shp_uri)

	### Convert 'tohuc' field to type int
	df_huc['tohuc'] = pd.to_numeric(df_huc['tohuc'], errors='coerce')
	df_huc['tohuc'] = df_huc['tohuc'].astype('Int64')

	### Create upstream HUC dictionary
	upstream_huc_dict = {}

	### Iterate through HUC12s in HUC dataframe
	for i, huc in enumerate(df_huc['huc12'].unique()):

		print(f'\t\tGetting upstream HUCs for {i}')

		### Create dictionary within upstream HUC dictionary
		upstream_huc_dict[huc] = {}

		### Copy HUC to create HUCs of interest list
		hucs_ofinterest = [huc].copy()

		### Insert level 0 HUC12 into upstream HUC dictionary
		upstream_huc_dict[huc][0] = [huc]

		### Iterate through upstream levels
		for n in range(1, 21):

			### Get upstream HUC12s
			upstream_hucs = df_huc['huc12'][df_huc['tohuc'].isin(hucs_ofinterest)]
			upstream_hucs = upstream_hucs.tolist()

			### Store upstream HUC lists in dictionaries
			upstream_huc_dict[huc][n] = upstream_hucs

			### Set HUCs of interest from upstream HUC
			hucs_ofinterest = upstream_hucs.copy() 


	### Initialize path to PRISM summaries directory
	prism_dir = os.path.join(paths.outputs_dir, 'Intermediate/PRISM')

	### Initialize empty list to store PRISM data
	row_list = []

	### Set range of years for PRISM data
	if data == 'claims':   year_range = range(1982, 2024)
	if data == 'policies': year_range = range(2009, 2024)

	### Iterate through years of PRISM data
	for y in year_range:

		print('\t\tReading %d PRISM data' %y)

		### If year is 1982, ...
		if y == 1982:

			### Read 1982 CSV file to Pandas dataframe
			df_prism_1982 = pd.read_csv(os.path.join(prism_dir, '1982.csv'))

			### Read 1983 CSV file to Pandas dataframe
			df_prism_1983 = pd.read_csv(os.path.join(prism_dir, '1983.csv'))

			### Concatenate 1982 and 1983 dataframes
			df_prism = pd.concat([df_prism_1982, df_prism_1983], ignore_index=True)

		if y == 1983:
			
			### Read 1984 CSV file to Pandas dataframe
			df_prism_1984 = pd.read_csv(os.path.join(prism_dir, '1984.csv'))	

			### Concatenate 1984 dataframe to PRISM dataframe
			df_prism = pd.concat([df_prism, df_prism_1984], ignore_index=True)

		### If year is greater than or equal to 1984, ...
		if data == 'claims' and y >= 1984 and y < 2023:

			### Drop y-2 data from PRISM dataframe
			df_prism = df_prism[df_prism['year'] != (y-2)]

			### Read y+1 CSV file to Pandas dataframe
			df_prism_yplus1 = pd.read_csv(os.path.join(prism_dir, '%d.csv' %(y+1)))

			### Concatenate y+1 dataframe to PRISM dataframe
			df_prism = pd.concat([df_prism, df_prism_yplus1], ignore_index=True)

		if data == 'policies':
			
			### Read PRISM CSV file to Pandas dataframe
			df_prism = pd.read_csv(os.path.join(prism_dir, '%d.csv' %y))

			if y < 2023:
				### Read y+1 PRISM CSV file to Pandas dataframe
				df_prism_yplus1 = pd.read_csv(os.path.join(prism_dir, '%d.csv' %(y+1)))

				### Concatenate y+1 dataframe to PRISM dataframe
				df_prism = pd.concat([df_prism, df_prism_yplus1], ignore_index=True)

		### Create datetime column in PRISM dataframe
		df_prism['dt'] = pd.to_datetime(df_prism[['year', 'month', 'day']])

		### Subset claims dataframe to PRISM year
		df_y = df[df['year']==y]

		### Iterate through HUC12 watersheds in claims in year of loss
		for i, huc in enumerate(df_y['huc12'].dropna().unique()):

			print('\t\t%d - HUC %d of %d' %(y, i, len(df_y['huc12'].unique())))

			### Subset claims dataframe to HUC of interest
			df_y_huc = df_y[df_y['huc12']==huc]

			### Iterate through unique claims dates for HUC12 of interest
			for dt in df_y_huc['dt'].unique():

				### If data is claims, ...
				if data == 'claims':

					### Subset PRISM data to claim date (-7 days to +2 days)
					df_prism_dt = df_prism[
						(df_prism['dt']<=(dt + timedelta(days=2))) & 
						(df_prism['dt']>=(dt - timedelta(days=7)))]

					df_prism_dt_5day = df_prism[
						(df_prism['dt']<=(dt + timedelta(days=0))) & 
						(df_prism['dt']>=(dt - timedelta(days=5)))]					

					df_prism_dt_30day = df_prism[
						(df_prism['dt']<=(dt + timedelta(days=0))) & 
						(df_prism['dt']>=(dt - timedelta(days=30)))]		

				### If data is policies, ...
				if data == 'policies':

					### Subset PRISM data to policy effective date plus one year
					df_prism_dt = df_prism[
						(df_prism['dt']>=(dt + timedelta(days=0))) &
						(df_prism['dt']<=(dt + timedelta(days=365)))]

				### Create dictionary to store PRISM data for data and year
				prism_data = {
					'huc12': huc,
					'dt': dt,
					}

				### Iterate through upstream HUC levels
				for n in range(21):

					### Get list of HUC12s that are upstream n level of HUC of interest
					upstream_hucs = upstream_huc_dict[huc][n]

					### Subset PRISM dataframe by upstream HUCs
					df_prism_upstream_dt = df_prism_dt[df_prism_dt['huc_code'].isin(upstream_hucs)]

					### Summarize PRISM data
					if data == 'claims':
						prism_data[f'upstream{n}_precip_dailymax'] = (
							df_prism_upstream_dt['mean'].max())

						### For alternative specifications
						prism_data[f'upstream{n}_precip_dailymax_alt1'] = (
							df_prism_upstream_dt['mean'].sum())

						prism_data[f'upstream{n}_precip_dailymax_alt2'] = (
							df_prism_upstream_dt['px_count'] * df_prism_upstream_dt['mean']).max()
						
						prism_data[f'upstream{n}_precip_dailymax_alt3'] = (
							df_prism_upstream_dt['px_count'] * df_prism_upstream_dt['mean']).sum()


						### For alternative specifications (5-day aggregation)
						df_prism_upstream_dt_5day = df_prism_dt_5day[df_prism_dt_5day['huc_code'].isin(upstream_hucs)] 
						
						prism_data[f'upstream{n}_precip_dailymax_5day'] = (
							df_prism_upstream_dt_5day['mean'].max())

						prism_data[f'upstream{n}_precip_dailymax_alt1_5day'] = (
							df_prism_upstream_dt_5day['mean'].sum())

						prism_data[f'upstream{n}_precip_dailymax_alt2_5day'] = (
							df_prism_upstream_dt_5day['px_count'] * df_prism_upstream_dt_5day['mean']).max()
						
						prism_data[f'upstream{n}_precip_dailymax_alt3_5day'] = (
							df_prism_upstream_dt_5day['px_count'] * df_prism_upstream_dt_5day['mean']).sum()

						### For alternative specifications (30-day aggregation)
						df_prism_upstream_dt_30day = df_prism_dt_30day[df_prism_dt_30day['huc_code'].isin(upstream_hucs)] 
						
						prism_data[f'upstream{n}_precip_dailymax_30day'] = (
							df_prism_upstream_dt_30day['mean'].max())

						prism_data[f'upstream{n}_precip_dailymax_alt1_30day'] = (
							df_prism_upstream_dt_30day['mean'].sum())

						prism_data[f'upstream{n}_precip_dailymax_alt2_30day'] = (
							df_prism_upstream_dt_30day['px_count'] * df_prism_upstream_dt_30day['mean']).max()
						
						prism_data[f'upstream{n}_precip_dailymax_alt3_30day'] = (
							df_prism_upstream_dt_30day['px_count'] * df_prism_upstream_dt_30day['mean']).sum()

					### If data is policies, ...
					if data == 'policies':

						### Get max daily precip
						prism_data[f'upstream{n}_precip_yearmax'] = df_prism_upstream_dt['mean'].max()


				### PRISM data summary to row list
				row_list.append(prism_data)


	### Convert row list to Pandas dataframe
	df_prism = pd.DataFrame(row_list)

	### Merge PRISM data summary to claims dataframe
	df = df.merge(df_prism, on=['huc12', 'dt'], how='left')

	### Initialize path to export CSV file
	if data == 'claims':
		export_csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/Claims/claims_data3.csv')
	
	if data == 'policies':
		export_csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/Policies/policies_data3.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None
	

def clean_data(data=None):

	"""
	Clean and finalize NFIP claims or policies data for statistical analysis.

	Parameters
	----------
	data : str
		The dataset to process. Must be 'claims' or 'policies'.

	Returns
	-------
	None
	"""

	### If data is claims, ...
	if data == 'claims':

		### Print purpose of function
		print('\tCleaning claims data')

		### Initialize path to NFIP claims CSV file
		csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/Claims/claims_data4.csv')
	
	### If data is policies, ...
	if data == 'policies':

		### Print purpose of function
		print('\tCleaning policies data')

		### Initialize path to NFIP policies CSV file
		csv_uri = os.path.join(
			paths.outputs_dir, 'Intermediate/Policies/policies_data4.csv')

	### Read data CSV to Pandas dataframe
	print('\t\tReading data to Pandas dataframe')
	df = pd.read_csv(csv_uri, low_memory=False)

	if data == 'claims':

		### Calculate total damage amount and payments amounts
		df['damage_amount'] = (df['buildingDamageAmount'].fillna(0) + 
							   df['contentsDamageAmount'].fillna(0))

		df['payment_amount'] = (df['netBuildingPaymentAmount'].fillna(0) + 
								df['netContentsPaymentAmount'].fillna(0))

		df['coverage_amount'] = (df['totalBuildingInsuranceCoverage'].fillna(0) + 
								 df['totalContentsInsuranceCoverage'].fillna(0))

		df['property_value'] = (df['buildingPropertyValue'].fillna(0)+
								df['contentsPropertyValue'].fillna(0))

		### Adjust values for inflation
		cpi_dict = {}
		for y in df['year'].unique():
			cpi_dict[y] = cpi.inflate(1, y, to=2024)

		df['damage_amount'] = df['year'].map(cpi_dict) * df['damage_amount']
		df['payment_amount'] = df['year'].map(cpi_dict) * df['payment_amount']
		df['coverage_amount'] = df['year'].map(cpi_dict) * df['coverage_amount']
		df['property_value'] = df['year'].map(cpi_dict) * df['property_value']

	### Create 'flood_zone' column by combining 'ratedFloodZone' and 'floodZoneCurrent'
	df['flood_zone'] = np.where(
		df['ratedFloodZone'].isna(), df['floodZoneCurrent'], df['ratedFloodZone'])

	### Rename columns
	if 'propertyState' in df.columns:
		df = df.rename(columns={'propertyState': 'state'})
	if 'numberOfFloorsInTheInsuredBuilding' in df.columns:
		df = df.rename(columns={
			'numberOfFloorsInTheInsuredBuilding': 'numberOfFloorsInInsuredBuilding'})

	### Initialize list of property ID columns
	id_cols = [
		'flood_zone',
		'originalConstructionDate',
		'originalNBDate', 
		'policyCount',
		'state', 
		'blockgroup', 
		'latitude', 
		'longitude',
		'numberOfFloorsInInsuredBuilding',
		]

	### Make property ID columns consistant
	df['state'] = df['state'].str.upper()
	df['baseFloodElevation'] = df['baseFloodElevation'].round()
	df['lowestAdjacentGrade'] = df['lowestAdjacentGrade'].round()

	### Concatenate list of property ID columns
	df['property_id'] = df[id_cols].astype(str).agg('|'.join, axis=1)
	df['property_id'] = df['property_id'].apply(
		lambda x: hashlib.md5(x.encode()).hexdigest())

	### Define columns of interest
	if data == 'claims':
		cols = [
			'property_id', 'flood_zone', 'damage_amount', 'payment_amount', 
			'year', 'month', 'day', 'state', 'huc12', 'causeOfDamage', 
			'censusTract', 'countyCode', 'coverage_amount', 'property_value',
			'lowestFloorElevation', 'crsClassificationCode', 
			'elevatedBuildingIndicator', 'waterDepth']
	
	if data == 'policies':
		cols = [
			'property_id', 'huc12', 'censusTract', 'flood_zone', 
			'year', 'month', 'day', 'state', 
			]

	### Add any id columns that are not already present in columns of interest
	for c in id_cols:
		if c not in cols:
			cols.append(c)

	### Iterate through column names
	for c in df.columns:

		### If 'upstream' in column name, append it to columns of interest list
		if 'upstream' in c:
			cols.append(c)

	### Drop unneeded columns					
	df = df[cols]

	### Initialize path to export CSV file
	if data == 'claims':
		export_csv_uri = os.path.join(paths.outputs_dir, 'claims_final.csv')
	if data == 'policies':
		export_csv_uri = os.path.join(paths.outputs_dir, 'policies_final.csv')

	### Export dataframe to CSV file
	df.to_csv(export_csv_uri, index=False)

	return None
	
