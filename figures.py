### Project name: The economic value of wetlands in reducing riverine flood losses in the US
### Script name: figures.py
### Created by: Jesse D. Gourevitch
### Language: Python v3.9

### Import packages
import os
import re
import pickle
import matplotlib
import subprocess
import numpy as np
import pandas as pd
import seaborn as sb
import geopandas as gpd
import statsmodels.api as sm
import matplotlib.pyplot as plt

from collections import OrderedDict
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import StrMethodFormatter

from scipy.stats import mannwhitneyu
from scipy.stats import ks_2samp
from scipy.stats import anderson_ksamp
from cliffs_delta import cliffs_delta

import paths, postprocessing, utils, stats


def figure_1():

	"""
	Generate Figure 1: watershed schematic illustrating the upstream HUC12 
	network structure.

	Produces a two-panel figure for a selected HUC12 in the study area. The left
	panel shows the focal watershed's upstream HUC12 network (levels 0–4) shaded
	by upstream distance, with 1985 and 2023 NLCD wetland extents overlaid in
	contrasting colors and NHD river/stream lines clipped to the watershed extent.
	The right panel shows the same focal watershed and its four downstream HUC12s,
	using the same NLCD wetland and river overlays. PNG file is
	saved to the Figure_1/huc_figures subdirectory.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	print('\tMaking watershed schematic figure')

	import rasterio
	from rasterio.plot import show
	from rasterio.mask import mask
	from shapely.geometry import mapping
	import matplotlib.colors as mcolors
	from matplotlib.colors import ListedColormap, BoundaryNorm

	### Initialize path to HUC12 shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Read HUC12 shapefile to Geopandas dataframe
	df_huc = gpd.read_file(huc_shp_uri)

	### Convert 'tohuc' field to type int
	df_huc['tohuc'] = pd.to_numeric(df_huc['tohuc'], errors='coerce')
	df_huc['tohuc'] = df_huc['tohuc'].astype('Int64')

	### Initialize path to river and streams shapefile
	rivers_shp_uri = os.path.join(paths.data_dir, 'Rivers/NHDFlowline2.shp')

	### Read river shapefile to Geopandas dataframe
	df_rivers = gpd.read_file(rivers_shp_uri)
	df_rivers = df_rivers.to_crs(df_huc.crs)
	df_rivers = df_rivers[df_rivers['StreamOrde']>2] 

	### Initialize path to template NLCD raster
	nlcd_1985_uri = os.path.join(paths.data_dir, 'NLCD/National/Land_Cover/1985.tif')
	nlcd_2023_uri = os.path.join(paths.data_dir, 'NLCD/National/Land_Cover/2023.tif')

	### Read NLCD rasters
	nlcd_1985_src = rasterio.open(nlcd_1985_uri)
	nlcd_2023_src = rasterio.open(nlcd_2023_uri)

	### Set colors
	color_1985 = 'gold'
	color_2023 = 'forestgreen'

	huc0_color = 'whitesmoke'; huc0_alpha = 0.5
	huc1_color = 'lightgrey'; huc1_alpha = 1
	huc2_color = 'darkgrey'; huc2_alpha = 1
	huc3_color = 'dimgray'; huc3_alpha = 1
	huc4_color = 'k'; huc4_alpha = 0.78

	river_color = 'cornflowerblue'
	river_alpha = 0.7
	river_lw_5 = 1.3
	river_lw_4 = 0.9
	river_lw_3 = 0.5

	cmap_1985 = ListedColormap([color_1985, color_1985])
	cmap_2023 = ListedColormap([color_2023, color_2023])	

	### Initialize HUC list
	huc_dict = {31700050902: 31700050408}

	### Iterate through HUC list
	for huc in huc_dict.keys():

		### Set plot parameters and style
		sb.set(style='ticks')
		fig, axes = plt.subplots(figsize=(12, 8), ncols=2)
		plt.subplots_adjust(wspace=0.2)
		fn = f'{huc}.png'
		
		### Iterate through axes
		for i in range(2):

			### Set axis
			ax = axes[i]

			### Left panel
			if i == 0:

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

					### Get upstream4 HUC12s
					upstream_hucs = df_huc['huc12'][df_huc['tohuc']==huc3].tolist()
					upstream4_hucs = upstream4_hucs + upstream_hucs

				### Subset HUC dataframe to upstream HUCs
				df_huc_all = df_huc[df_huc['huc12'].isin(
					[huc] + upstream1_hucs + upstream2_hucs + upstream3_hucs + upstream4_hucs)]
				
				df_huc_0 = df_huc[df_huc['huc12'].isin([huc])]
				df_huc_1 = df_huc[df_huc['huc12'].isin(upstream1_hucs)]
				df_huc_2 = df_huc[df_huc['huc12'].isin(upstream2_hucs)]
				df_huc_3 = df_huc[df_huc['huc12'].isin(upstream3_hucs)]
				df_huc_4 = df_huc[df_huc['huc12'].isin(upstream4_hucs)]

				### Mask the raster with the shapefile boundaries
				shapes = [mapping(geom) for geom in df_huc_all.geometry]

				out_image_1985, out_transform_1985 = mask(nlcd_1985_src, shapes, crop=True)
				out_image_2023, out_transform_2023 = mask(nlcd_2023_src, shapes, crop=True)
				    
				### Extract the first band
				nlcd_1985_data = out_image_1985[0]
				nlcd_2023_data = out_image_2023[0]

				### Mask rasters with only wetlands values
				nlcd_1985_data = np.where((nlcd_1985_data == 90) | (nlcd_1985_data == 95), nlcd_1985_data, np.nan)
				nlcd_2023_data = np.where((nlcd_2023_data == 90) | (nlcd_2023_data == 95), nlcd_2023_data, np.nan)

				### Show the masked raster
				img = ax.imshow(nlcd_1985_data, zorder=10, cmap=cmap_1985, extent=[
				    out_transform_1985.c,  # left
				    out_transform_1985.c + out_transform_1985.a * nlcd_1985_data.shape[1],  # right
				    out_transform_1985.f + out_transform_1985.e * nlcd_1985_data.shape[0],  # bottom
				    out_transform_1985.f,  # top
					])

				img = ax.imshow(nlcd_2023_data, zorder=11, cmap=cmap_2023, extent=[
				    out_transform_2023.c,  # left
				    out_transform_2023.c + out_transform_2023.a * nlcd_2023_data.shape[1],  # right
				    out_transform_2023.f + out_transform_2023.e * nlcd_2023_data.shape[0],  # bottom
				    out_transform_2023.f,  # top
					])

				### Plot the shapefile on top
				df_huc_0.plot(ax=ax, ec='w', fc=huc0_color, linewidth=0.6, zorder=1, alpha=huc0_alpha)
				df_huc_1.plot(ax=ax, ec='w', fc=huc1_color, linewidth=0.6, zorder=1, alpha=huc1_alpha)
				df_huc_2.plot(ax=ax, ec='w', fc=huc2_color, linewidth=0.6, zorder=1, alpha=huc2_alpha)
				df_huc_3.plot(ax=ax, ec='w', fc=huc3_color, linewidth=0.7, zorder=3, alpha=huc3_alpha)
				df_huc_4.plot(ax=ax, ec='w', fc=huc4_color, linewidth=0.7, zorder=3, alpha=huc4_alpha)


				### Plot rivers by stream order
				df_rivers_clip = gpd.clip(df_rivers, df_huc_all.dissolve())
			
				df_rivers_clip[df_rivers_clip['StreamOrde']>=5].plot(
					ax=ax, ec=river_color, fc='none', alpha=river_alpha, lw=river_lw_5, zorder=15)
				
				df_rivers_clip[df_rivers_clip['StreamOrde']>=4].plot(
					ax=ax, ec=river_color, fc='none', alpha=river_alpha, lw=river_lw_4, zorder=15)
				
				df_rivers_clip[df_rivers_clip['StreamOrde']>=3].plot(
					ax=ax, ec=river_color, fc='none', alpha=river_alpha, lw=river_lw_3, zorder=15)


			### Right panel
			if i == 1:

				### Get upstream HUC
				huc = huc_dict[huc]

				### Get downstream1_huc HUC12s
				downstream1_huc = df_huc['tohuc'][df_huc['huc12']==huc].iloc[0]

				### Get downstream2_huc HUC12s
				downstream2_huc = df_huc['tohuc'][df_huc['huc12']==downstream1_huc].iloc[0]

				### Get downstream3_huc HUC12s
				downstream3_huc = df_huc['tohuc'][df_huc['huc12']==downstream2_huc].iloc[0]

				### Get downstream4_huc HUC12s
				downstream4_huc = df_huc['tohuc'][df_huc['huc12']==downstream3_huc].iloc[0]

				### Get data for downstream HUCs
				df_huc_0 = df_huc[df_huc['huc12']==huc]
				df_huc_1 = df_huc[df_huc['huc12']==downstream1_huc]
				df_huc_2 = df_huc[df_huc['huc12']==downstream2_huc]
				df_huc_3 = df_huc[df_huc['huc12']==downstream3_huc]
				df_huc_4 = df_huc[df_huc['huc12']==downstream4_huc]

				### Mask the raster with the shapefile boundaries
				shapes = [mapping(geom) for geom in df_huc_0.geometry]

				out_image_1985, out_transform_1985 = mask(nlcd_1985_src, shapes, crop=True)
				out_image_2023, out_transform_2023 = mask(nlcd_2023_src, shapes, crop=True)
				    
				### Extract the first band
				nlcd_1985_data = out_image_1985[0]
				nlcd_2023_data = out_image_2023[0]

				### Mask rasters with only wetlands values
				nlcd_1985_data = np.where((nlcd_1985_data == 90) | (nlcd_1985_data == 95), nlcd_1985_data, np.nan)
				nlcd_2023_data = np.where((nlcd_2023_data == 90) | (nlcd_2023_data == 95), nlcd_2023_data, np.nan)

				### Show the masked raster
				img = ax.imshow(nlcd_1985_data, zorder=10, cmap=cmap_1985, extent=[
				    out_transform_1985.c,  # left
				    out_transform_1985.c + out_transform_1985.a * nlcd_1985_data.shape[1],  # right
				    out_transform_1985.f + out_transform_1985.e * nlcd_1985_data.shape[0],  # bottom
				    out_transform_1985.f,  # top
					])

				img = ax.imshow(nlcd_2023_data, zorder=11, cmap=cmap_2023, extent=[
				    out_transform_2023.c,  # left
				    out_transform_2023.c + out_transform_2023.a * nlcd_2023_data.shape[1],  # right
				    out_transform_2023.f + out_transform_2023.e * nlcd_2023_data.shape[0],  # bottom
				    out_transform_2023.f,  # top
					])

				### Plot HUC shapefiles
				df_huc_0.plot(ax=ax, ec='w', fc=huc0_color, linewidth=0.6, zorder=1, alpha=huc0_alpha)
				df_huc_1.plot(ax=ax, ec='w', fc=huc1_color, linewidth=0.6, zorder=1, alpha=huc1_alpha)
				df_huc_2.plot(ax=ax, ec='w', fc=huc2_color, linewidth=0.6, zorder=1, alpha=huc2_alpha)
				df_huc_3.plot(ax=ax, ec='w', fc=huc3_color, linewidth=0.7, zorder=3, alpha=huc3_alpha)
				df_huc_4.plot(ax=ax, ec='w', fc=huc4_color, linewidth=0.7, zorder=3, alpha=huc4_alpha)

				### Plot dissolved shapefile boundary
				df_huc_all.dissolve().plot(ax=ax, ec='k', fc='none', linewidth=1, zorder=10)
				df_huc_all.dissolve().plot(ax=ax, ec='k', fc='none', linewidth=1, zorder=1)

				### Plot rivers by stream order
				df_rivers_clip = gpd.clip(df_rivers, df_huc_all.dissolve())

				df_rivers_clip[df_rivers_clip['StreamOrde']>=5].plot(
					ax=ax, ec='grey', fc='none', alpha=0.3, lw=river_lw_5, zorder=15)
				
				df_rivers_clip[df_rivers_clip['StreamOrde']>=4].plot(
					ax=ax, ec='grey', fc='none', alpha=0.3, lw=river_lw_4, zorder=15)
				
				df_rivers_clip[df_rivers_clip['StreamOrde']>=3].plot(
					ax=ax, ec='grey', fc='none', alpha=0.3, lw=river_lw_3, zorder=15)		

				### Subset HUC dataframe to upstream HUCs
				df_huc_all = df_huc[df_huc['huc12'].isin(
					[huc, downstream1_huc, downstream2_huc, downstream3_huc, downstream4_huc])]
				
				df_rivers_clip = gpd.clip(df_rivers, df_huc_all.dissolve())
				
				df_rivers_clip[df_rivers_clip['StreamOrde']>=5].plot(
					ax=ax, ec=river_color, fc='none', alpha=river_alpha, lw=river_lw_5, zorder=15)
				
				df_rivers_clip[df_rivers_clip['StreamOrde']>=4].plot(
					ax=ax, ec=river_color, fc='none', alpha=river_alpha, lw=river_lw_4, zorder=15)
				
				df_rivers_clip[df_rivers_clip['StreamOrde']>=3].plot(
					ax=ax, ec=river_color, fc='none', alpha=river_alpha, lw=river_lw_3, zorder=15)	
				
			### Hide spines
			for j in ['left', 'right', 'top', 'bottom']:
				ax.spines[j].set_visible(False)
			
			### Hide ticks
			ax.set_xticks([])
			ax.set_yticks([])

		### Save figure
		uri = os.path.join(paths.figures_dir, 'Figure_1/huc_figures', fn)
		plt.savefig(uri, bbox_inches='tight', dpi=900)

		### Open figure
		subprocess.run(['open', uri])

	return None


def figure_2():

	"""
	Generate Figure 2: coefficient plot of wetland loss and gain effects from 
	the primary model specification.

	Produces a two-panel figure showing the estimated effect of upstream wetland
	loss (panel A) and gain (panel B) on NFIP claim payment amounts, by upstream
	HUC12 level (0–4). Saved as Figure_2.png.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Set plot parameters and style
	sb.set(style='ticks')
	fig, axes = plt.subplots(figsize=(12/1.2, 5/1.2), ncols=2)
	plt.subplots_adjust(wspace=0.4)		

	### Set axes
	ax0 = axes[0]
	ax1 = axes[1]

	### Get paths to model summary CSV files based on model specifications
	csv_fn = '1.csv' 
	csv_uri = os.path.join(paths.outputs_dir, 'Stats', csv_fn)

	### Read model outputs CSV files to Pandas dataframe
	df = pd.read_csv(csv_uri)

	### Drop constant, impervious, and precip rows
	df = df[~df['var'].str.contains('const')]
	df = df[~df['var'].str.contains('impervious')]
	df = df[~df['var'].str.contains('precip')]

	### Plot data
	s = 0.05

	### Plot loss estimates
	df_loss = df[df['var'].str.contains('loss')].reset_index(drop=True)
	yerr = [df_loss['coef'] - df_loss['ci_l'], df_loss['ci_u'] - df_loss['coef']]
	df_loss['x'] = df_loss.index - s
	ax0.errorbar(df_loss.x, df_loss.coef, yerr=yerr, fmt='o', color='r')

	### Plot gain estimates
	df_gain = df[df['var'].str.contains('gain')].reset_index(drop=True)
	yerr = [df_gain['coef'] - df_gain['ci_l'], df_gain['ci_u'] - df_gain['coef']]
	df_gain['x'] = df_gain.index + s
	ax1.errorbar(df_gain.x, df_gain.coef, yerr=yerr, fmt='o', color='b')

	### Format both sub-plots
	for i in range(2):
		axes[i].set_xlim(-0.5, 4.5)
		axes[i].set_xticks(range(5))
		axes[i].set_xlabel('Level of HUC12 sub-watershed')
		axes[i].axhline(y=0, ls='--', color='k', alpha=0.5)

	### Format loss sub-plot
	ax0.set_ylabel('Effect of wetland loss on claim amount')
	ax0.set_ylim(-0.0001, 0.0005)
	ax0.set_yticks(ax0.get_yticks())
	ax0.set_yticklabels([f'{x * 100:.2f}%' for x in ax0.get_yticks()])

	### Format gain sub-plot
	ax1.set_ylabel('Effect of wetland gain on claim amount')
	ax1.set_yticks(ax1.get_yticks())
	ax1.set_yticklabels([f'{x * 100:.2f}%' for x in ax1.get_yticks()])

	### Label sub-plots
	ax0.text(-0.02, 1.05, 'A', transform=ax0.transAxes, fontweight='bold')
	ax1.text(-0.02, 1.05, 'B', transform=ax1.transAxes, fontweight='bold')

	### Save figure
	fn = 'Figure_2.png'
	uri = os.path.join(paths.figures_dir, fn)
	plt.savefig(uri, bbox_inches='tight', dpi=900)

	### Open figure
	subprocess.run(['open', uri])

	return None


def figure_3():

	"""
	Generate Figure 3: six-panel CONUS choropleth maps with paired histograms.

	Produces a 6-row × 2-column figure (maps in odd columns, histograms in even
	columns) showing, by HUC12 sub-watershed:
	A) Change in wetland area (ha) between 1985 and 2023 summarized by HUC12 
		sub-watershed. 
	B) Total cost of additional claims payments caused by wetland loss since 1985. 
	C) Net present value of flood mitigation benefits associated with a marginal 
		loss in wetland area (ha).
	D) Percent difference between “unweighted” marginal values (C) and income 
		weighted marginal values based on an elasticity of marginal utility of 
		income of 1.4. Positive values indicate HUC12 sub-watersheds where the 
		weighted values are greater than the unweighted values. 
	E) Net present value of flood mitigation benefits provided by non-WOTUS 
		wetlands, assuming wetlands must be semi-permanently flooded to be 
		considered WOTUS. 
	F) Ratio of net present value of flood mitigation benefits (C) and the cost 
		of land conservation per ha of wetlands (see Figure S4). 

	The gray areas in sub-plot E indicate protected areas, tribal lands, or 
	states with wetlands protections that extend beyond the Clean Water Act. 
	The gray areas in sub-plot F indicate just protected areas or tribal lands. 
	All dollar amounts are reported in 2024 US dollars. 

	Each map panel uses a discrete colorbar and is paired with a log-scale 
	histogram of the mapped variable. Saved as Figure_3.png.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	print('\tMaking results maps')

	### Set plot parameters and style
	sb.set(style='ticks')
	fig, axes = plt.subplots(figsize=(13.2, 18*1.5), ncols=2, nrows=6)
	plt.subplots_adjust(wspace=0.16)

	### Initialize path to states shapefile
	states_shp_uri =os.path.join(
		paths.data_dir, 'Boundaries/States/cb_2018_us_state_20m_lower48_proj.shp')

	### Read states shapefile to GeoPandas dataframe
	df_states = gpd.read_file(states_shp_uri)

	### Initialize path to HUC12 shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Read HUC12 shapefile to Geopandas dataframe
	df_huc = gpd.read_file(huc_shp_uri)

	### Initialize path to HUC summary CSV file
	csv_uri = os.path.join(paths.outputs_dir, 'huc_summary.csv')

	### Read HUC summary CSV file to Pandas dataframe
	df = pd.read_csv(csv_uri)

	### Merge wetland change dataframe and HUC12 dataframe
	df = df_huc.merge(df, on='huc12', how='left')

	### Clip HUC12 polygons to dissolved states
	df_states = df_states.to_crs(df_huc.crs)
	df = gpd.clip(df, df_states.dissolve())

	### Initialize list of states with broad wetlands protections
	protected_states_broad = [
		'CA', 'OR', 'WA', 'CO', 'MN', 'WI', 'MI', 'FL', 'PA', 'TN',
		'VA', 'NY', 'VT', 'NH', 'ME', 'MA', 'CT', 'MD', 'NJ', 'RI', 'NM']

	### Initialize list of states with limited wetlands protections
	protected_states_limited = ['AZ', 'DC', 'WY', 'IL', 'IN', 'OH', 'WV']

	### Subset states dataframe to states with broad or limited wetlands protections
	df_states_protected = df_states[
		(df_states['STUSPS'].isin(protected_states_broad)) | 
		(df_states['STUSPS'].isin(protected_states_limited))]

	### Protected areas
	protectedareas_shp_uri = os.path.join(paths.data_dir, 
		'Protected_Areas/padus4_gap123.shp')
	df_pa = gpd.read_file(protectedareas_shp_uri)
	df_pa = df_pa.to_crs(df_huc.crs)
	df_pa = gpd.clip(df_pa, df_states.dissolve())
	df_pa = df_pa.dissolve()

	### Tribal lands
	triballands_shp_uri = os.path.join(paths.data_dir, 
		'Tribal_Lands/tl_2020_us_aitsn/tl_2020_us_aitsn.shp')
	df_tl = gpd.read_file(triballands_shp_uri)
	df_tl = df_tl.to_crs(df_huc.crs)
	df_tl = gpd.clip(df_tl, df_states.dissolve())
	df_tl = df_tl.dissolve()

	### Populate legend properties
	def create_legend(axes, bins, cmap, extend):
		
		### Initialize dictionary to store legend elements
		legend_dict = {}

		### Set legend boolean key to True
		legend_dict['legend'] = True

		### Create colorbar axis
		divider = make_axes_locatable(axes)
		cax = divider.append_axes('right', size='5%', pad=0)	
		
		### Set label position on colorbar axis
		cax.yaxis.set_label_position('right')

		### Set N colors
		if extend=='max': ncolors = len(bins)
		if extend=='both': ncolors = len(bins)+1

		### Set boundary norm based on bins
		norm = 	matplotlib.colors.BoundaryNorm(
			boundaries=bins, 
			ncolors=ncolors, 
			extend=extend
			)

		### Store legend objects in dictionary
		legend_dict['cax'] = cax
		legend_dict['cmap'] = cmap
		legend_dict['norm'] = norm

		return legend_dict


	### Iterate through sub-plots
	for i in range(6):

		### Get parameters for sub-plot A
		if i == 0:
			ax = axes[0,0]
			ax_hist = axes[1,0]
			t = '     A'
			col = 'wetlandchange_area_ha_1985-2023'
			bins = [-500, -250, -100, -50, -25, -10, -1, 1, 10, 25, 50, 100, 250, 500]
			ytick_labels = [f'{b:,.0f} ha' for b in bins]
			extend = 'both'
			plot_protected_areas = False
			plot_protected_states = False

			base_cmap = plt.get_cmap('PiYG', len(bins) - 1)
			new_colors = [base_cmap(0)] + [base_cmap(i) for i in range(base_cmap.N)]
			cmap = ListedColormap(new_colors)

			hist_range = (-350, 250)

		### Get parameters for sub-plot B
		if i == 1:
			ax = axes[0,1]
			ax_hist = axes[1,1]
			t = '     B'
			col = 'cost_hist_loss'	
			bins = [0, 10**3, 10**4, 10**5, 10**6, 10**7, 10**8]
			ytick_labels = [f'${b:,.0f}' for b in bins]
			extend = 'max'
			plot_protected_areas = False
			plot_protected_states = False
			
			base_cmap = plt.get_cmap('OrRd', len(bins) - 2)
			new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
			cmap = ListedColormap(new_colors)
			
			hist_range = (0, 10**6)

		### Get parameters for sub-plot C
		if i == 2:
			ax = axes[2,0]
			ax_hist = axes[3,0]
			t = '     C'
			col = 'marginal_npv_2020_dr2_m'	
			bins = [0, 1, 10, 50, 100, 500, 1000, 5000, 10000, 50000, 100000]
			ytick_labels = [f'${b:,.0f}' for b in bins]
			extend = 'max'
			plot_protected_areas = False
			plot_protected_states = False

			base_cmap = plt.get_cmap('BuPu', len(bins) - 2)
			new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
			cmap = ListedColormap(new_colors)
			
			hist_range = (0, 100000)

		### Get parameters for sub-plot D
		if i == 3:
			ax = axes[2,1]
			ax_hist = axes[3,1]
			t = '     D'
			col = 'marginal_npv_2020_ew1-4_percdiff'
			df[col] = ((df['marginal_npv_2020_ew1-4_dr2_m'] - df['marginal_npv_2020_dr2_m']) / 
							df['marginal_npv_2020_dr2_m']) * 100
			bins = [-250, -100, -50, -25, -10, -1, 1, 10, 25, 50, 100, 250]
			ytick_labels = [f'{b:,.0f}%' for b in bins]
			extend = 'both'
			plot_protected_areas = False
			plot_protected_states = False

			base_cmap = plt.get_cmap('PRGn', len(bins) - 1)
			new_colors = [base_cmap(0)] + [base_cmap(i) for i in range(base_cmap.N)]
			cmap = ListedColormap(new_colors)

			hist_range = (-100, 250)

		### Get parameters for sub-plot E
		if i == 4:
			ax = axes[4,0]
			ax_hist = axes[5,0]
			t = '     E'
			col = 'cost_sackett_loss_wr_cut_5_dr2_m'
			bins = [0, 10**3, 10**4, 10**5, 10**6, 10**7, 10**8, 10**9]
			ytick_labels = [f'${b:,.0f}' for b in bins]
			extend = 'max'
			plot_protected_areas = True
			plot_protected_states = True

			base_cmap = plt.get_cmap('RdPu', len(bins) - 2)
			new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
			cmap = ListedColormap(new_colors)

			hist_range = (0, 10**8)
		
		### Get parameters for sub-plot F
		if i == 5:
			ax = axes[4,1]
			ax_hist = axes[5,1]
			t = '     F'
			col = 'bcr_2020_dr2_m'	
			bins = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 1.5, 2, 5, 10, 50]
			ytick_labels = [("%.6f" % b).rstrip('0').rstrip('.') for b in bins]
			extend = 'both'
			plot_protected_areas = True
			plot_protected_states = False

			base_cmap = plt.get_cmap('BrBG', len(bins) - 1)
			new_colors = [base_cmap(0)] + [base_cmap(i) for i in range(base_cmap.N)]
			cmap = ListedColormap(new_colors)

			hist_range = (0, 10)


		### Creat legend dictionary
		legend_dict = create_legend(ax, bins, cmap, extend)

		### Plot data
		if i == 3:
			df['col_fillna'] = df[col].fillna(0)
			df.plot(column='col_fillna', antialiased=False, lw=0.0, ec='none', 
					ax=ax, zorder=2, **legend_dict)
		else:
			df.plot(column=col, antialiased=False, lw=0.0, ec='none', 
					ax=ax, zorder=2, **legend_dict)

		### Format legend
		legend_dict['cax'].set_yticks(bins)
		legend_dict['cax'].set_yticklabels(ytick_labels)

		### Plot states
		df_states.plot(ec='none', fc='lightgrey', lw=0.4, ax=ax, zorder=1)
		df_states.plot(ec='k', fc='none', lw=0.4, ax=ax, zorder=5)

		### Plot protected areas
		if plot_protected_areas == True:	
			df_pa.plot(ec='none', fc='silver', ax=ax, zorder=4)
			df_tl.plot(ec='none', fc='silver', ax=ax, zorder=4)

		### Plot protected states
		if plot_protected_states == True:
			df_states_protected.plot(ec='none', fc='silver', ax=ax, zorder=4)

		### Plot formatting
		ax.set_title(t, loc='left', fontweight='bold', y=0.95)
		ax.set_xticks([])
		ax.set_yticks([])

		### Hide spines
		for j in ['left', 'right', 'top', 'bottom']:
			ax.spines[j].set_visible(False)

		### Plot histogram in subplot 2
		n, bins, patches =  ax_hist.hist(
			df[col], bins=80, range=hist_range, color='darkgrey')
		
		### Format histogram
		ax_hist.set_xlim(hist_range)
		ax_hist.patch.set_alpha(0)
		if i==0:
			ax_hist.set_ylim(5, 7*10**4)
		else:	
			ax_hist.set_ylim(5, 5*10**4)
		ax_hist.set_yscale('log')
		ax_hist.minorticks_off()
		ax_hist.set_yticks([10, 100, 1000, 10000])
		ax_hist.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
		ax_hist.set_xticks(ax_hist.get_xticks())
		ax_hist.set_xticklabels([f'{l:,.0f}' for l in ax_hist.get_xticks()])
		ax_hist.spines['right'].set_visible(False)
		ax_hist.spines['top'].set_visible(False)

		if hist_range[1] == 10**8: 
			ax_hist.set_xticklabels([
				'0', '20 million', '40 million', '60 million', '80 million', 
				'100 million'])

		ax_hist.set_xlim(hist_range)

		### Set histogram positions
		pos = ax_hist.get_position()
		ax_hist.set_position([
			pos.x0 + 0.03, 
			pos.y0 + 0.17, 
			pos.width - 0.08, 
			pos.height * 0.3
			])

		if i == 0 or i == 1:
			pos = ax_hist.get_position()
			ax_hist.set_position([
				pos.x0, 
				pos.y0 + -0.05, 
				pos.width, 
				pos.height
				])

		if i == 2 or i == 3:
			pos = ax.get_position()
			ax.set_position([
				pos.x0, 
				pos.y0 + 0.12, 
				pos.width, 
				pos.height
				])

			pos = ax_hist.get_position()
			ax_hist.set_position([
				pos.x0, 
				pos.y0 + 0.065, 
				pos.width, 
				pos.height
				])

		if i == 4 or i == 5:
			pos = ax.get_position()
			ax.set_position([
				pos.x0, 
				pos.y0 + 0.235, 
				pos.width, 
				pos.height
				])

			pos = ax_hist.get_position()
			ax_hist.set_position([
				pos.x0, 
				pos.y0 + 0.18, 
				pos.width, 
				pos.height
				])

		if i == 0 or i == 2 or i == 4:
			pos = ax.get_position()
			ax.set_position([
				pos.x0 - 0.02, 
				pos.y0, 
				pos.width, 
				pos.height
				])

			pos = ax_hist.get_position()
			ax_hist.set_position([
				pos.x0 - 0.02, 
				pos.y0, 
				pos.width, 
				pos.height
				])


	### Save figure
	fn = 'Figure_3.png'
	uri = os.path.join(paths.figures_dir, fn)
	plt.savefig(uri, bbox_inches='tight', dpi=900)

	### Open figure
	subprocess.run(['open', uri])

	return None


def figure_4():
	
	"""
	Generate Figure 4: Plots of distributional outcomes by income and race.

	Produces a 2×2 figure showing the relationship between flood-related costs 
	and Census tract demographics:
	A) Median cost of historical wetland loss per claim vs. median household income
	B) Median cost of historical wetland loss per claim vs. percent non-Hispanic white
	C) NPV cost of potential future wetland loss per property vs. median household income
	D) NPV cost of potential future wetland loss per property vs. percent non-Hispanic white

	Each panel divides observations into 20 quantile bins and plots bin-median x against
	bin-mean (log) y, with an OLS regression line and 95% CI. Saved as Figure_4.png.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	print('\tMaking distributional analysis binscatter plots')

	### Initialize path to claims CSV file
	claims_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/costhist_byclaim.csv')

	### Read claims CSV file to Pandas dataframe
	df_claims = pd.read_csv(claims_csv_uri, low_memory=False)

	### Initialize path to AAL CSV file
	aal_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/costpot_byaal.csv')

	### Read claims CSV file to Pandas dataframe
	df_aal = pd.read_csv(aal_csv_uri, low_memory=False)

	### Rename GEOID column in AAL dataframe
	df_aal = df_aal.rename(columns={'GEOID': 'censusTract'})

	### If 'tract_income' is a column in AAL dataframe, then drop it
	if 'tract_income' in df_aal.columns:
		df_aal = df_aal.drop('tract_income', axis=1)

	### Initialize path to ACS 2019 CSV file
	acs2019_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/acs_2019.csv')

	### Read ACS 2019 CSV file to Pandas dataframe
	df_acs_2019 = pd.read_csv(acs2019_csv_uri)

	### Replace negative income values with NA
	df_acs_2019['tract_income'] = np.where(
		df_acs_2019['tract_income']<100, np.nan, df_acs_2019['tract_income'])

	### Merge ACS data to NFIP claims on censusTract
	df_claims = df_claims.merge(df_acs_2019, how='inner', on='censusTract')
	
	### Initialize path to ACS 2019 CSV file
	acs2022_csv_uri = os.path.join(
		paths.outputs_dir, 'Intermediate/Postprocessing/acs_2022.csv')

	### Read ACS 2019 CSV file to Pandas dataframe
	df_acs_2022 = pd.read_csv(acs2022_csv_uri)

	### Replace negative income values with NA
	df_acs_2022['tract_income'] = np.where(
		df_acs_2022['tract_income']<100, np.nan, df_acs_2022['tract_income'])

	### Merge ACS data to NFIP claims on censusTract
	df_aal = df_aal.merge(df_acs_2022, how='inner', on='censusTract')

	### Set plot parameters and style
	sb.set(style='ticks')
	fig, axes = plt.subplots(figsize=(15/1.5, 10/1.5), nrows=2, ncols=2)
	plt.subplots_adjust(wspace=0.35, hspace=0.35)

	### Iterate through subplots
	for i in range(4):

		### If i is 0, ...
		if i == 0:
			ax = axes[0,0]
			df = df_claims.copy()
			l = 'A'
			x_col = 'tract_income'
			y_col = 'cost_hist_loss'
			x_label = 'Household median income ($)'
			y_label = 'Median cost of historical\nwetland loss per claim ($)'
			df = df[df[x_col]<300000]
			x_ticks = [0, 50000, 100000, 150000, 200000]
			xlim = (0, 200000)
			ylim = (0, 600)

		### If i is 1, ...
		if i == 1:
			ax = axes[0,1]
			df = df_claims.copy()
			l = 'B'
			x_col = 'tract_perc_pop_white'
			y_col = 'cost_hist_loss'
			x_label = 'Percent population non-Hispanic white (%)'
			xlim = (0, 1)
			ylim = (0, 600)

		### If i is 2, ...
		if i == 2:
			ax = axes[1,0]
			df = df_aal.copy()
			l = 'C'
			x_col = 'tract_income'
			y_col = 'npv_cost_potential_wetland_loss'
			x_label = 'Household median income ($)'
			y_label = 'Median cost of potential future\nwetland loss per property ($)'
			df = df[df[x_col]<300000]
			xlim = (0, 200000)
			ylim = (0, 70)

		### If i is 3, ...
		if i == 3:
			ax = axes[1,1]
			df = df_aal.copy()
			l = 'D'
			x_col = 'tract_perc_pop_white'
			y_col = 'npv_cost_potential_wetland_loss'
			x_label = 'Percent population non-Hispanic white (%)'
			xlim = (0, 1)
			ylim = (0, 70)


		### Set number of quantiles and interval
		n = 20
		i = 1 / n

		### Drop observations where X column is NA
		df = df[~df[x_col].isna()]

		### Fill NAs in Y column with zeros
		df[y_col] = df[y_col].fillna(0)

		### Create x-bins for bin scatter
		x = df[x_col].quantile(np.arange((i/2), 1 + (i/2), i))

		### Assign quantiles based on x column
		df['quantile'] = pd.qcut(df[x_col], q=n, labels=np.arange(1, n+1))
		
		### Log transform y column
		df[y_col] = np.log(df[y_col] + 1)
		
		### Group y-variable by quantiles
		y = df.groupby('quantile', observed=False)[y_col].mean()
		yerr = df.groupby('quantile', observed=False)[y_col].sem()

		### Plot x and y points
		ax.plot(x, np.exp(y), 'o', color='k', ms=5)

		### Add constant to x column
		X = sm.add_constant(df[x_col])

		### Fit quantile regression model with 50th percentile
		model = sm.OLS(df[y_col], X).fit(cov_type='HC2')

		### Get predictions from fitted model
		x_pred = np.linspace(0, xlim[1], 100)

		predictions = model.get_prediction(sm.add_constant(x_pred))
		mean_pred = np.exp(predictions.predicted_mean)
		std_err = np.exp(predictions.se_mean)

		### Plot regression line
		ax.plot(x_pred, mean_pred, color='firebrick')
		
		### Plot 95% confidence interval with fill between
		ax.fill_between(
			x_pred, (mean_pred - 1.96*std_err), (mean_pred + 1.96*std_err),
			 color='r', alpha=0.3)

		### Format plot
		ax.set_xlabel(x_label)
		ax.set_ylabel(y_label)
		ax.set_xlim(xlim)
		if ylim != None:
			ax.set_ylim(ylim)
		
		ax.set_yticks(ax.get_yticks())
		ax.set_yticklabels([f'{t:,.0f}' for t in ax.get_yticks()])

		if ax.get_xticks()[-1] >= 1000:
			ax.set_xticks(x_ticks)
			ax.set_xticklabels([f'{t:,.0f}' for t in ax.get_xticks()])


		ax.text(-0.02, 1.04, l, transform=ax.transAxes, fontweight='bold')


	### Save figure
	fn = 'Figure_4.png'
	uri = os.path.join(paths.figures_dir, fn)
	plt.savefig(uri, bbox_inches='tight', dpi=900)

	## Open figure
	subprocess.run(['open', uri])

	return None


def figure_s1():

	"""
	Generate Figure S1: Coefficient plots for the extensive-margin (balanced 
	and unbalanced) models.

	Produces a 2×2 figure showing the estimated effect of upstream wetland loss 
	and gain on the annual probability of an NFIP claim, by upstream HUC12 level 
	(0–4), for two extensive-margin model specifications:
	A & B) Balanced panel (model specification 7): loss and gain coefficients
	C & D) Unbalanced panel (model specification 8): loss and gain coefficients

	Saved as Supplemental_Figures/estimated_effects_extensive.png.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Set plot parameters and style
	sb.set(style='ticks')
	fig, axes = plt.subplots(figsize=(12/1.2, 10/1.2), ncols=2, nrows=2)
	plt.subplots_adjust(wspace=0.4)		

	### Set axes
	ax0 = axes[0,0]
	ax1 = axes[0,1]
	ax2 = axes[1,0]
	ax3 = axes[1,1]

	### Plot data
	s = 0.05

	### Get paths to model summary CSV files based on model specifications
	csv_uri = os.path.join(paths.outputs_dir, 'Stats/7.csv')

	### Read model outputs CSV files to Pandas dataframe
	df = pd.read_csv(csv_uri)

	### Subset dataframe to variables of interest
	df = df[~df['var'].str.contains('const')]
	df = df[~df['var'].str.contains('impervious')]
	df = df[~df['var'].str.contains('precip')]

	### Plot balenced loss estimates
	df_loss = df[df['var'].str.contains('loss')].reset_index(drop=True)
	yerr = [df_loss['coef'] - df_loss['ci_l'], df_loss['ci_u'] - df_loss['coef']]
	df_loss['x'] = df_loss.index - s
	ax0.errorbar(df_loss.x, df_loss.coef, yerr=yerr, fmt='o', color='r')

	### Plot balenced gain estimates
	df_gain = df[df['var'].str.contains('gain')].reset_index(drop=True)
	yerr = [df_gain['coef'] - df_gain['ci_l'], df_gain['ci_u'] - df_gain['coef']]
	df_gain['x'] = df_gain.index + s
	ax1.errorbar(df_gain.x, df_gain.coef, yerr=yerr, fmt='o', color='b')

	### Get paths to model summary CSV files based on model specifications
	csv_uri = os.path.join(paths.outputs_dir, 'Stats/8.csv')

	### Read model outputs CSV files to Pandas dataframe
	df = pd.read_csv(csv_uri)

	### Subset dataframe to variables of interest
	df = df[df['var'].str.contains('area_ha')].reset_index(drop=True)

	### Plot unbalenced loss estimates
	df_loss = df[df['var'].str.contains('loss')].reset_index(drop=True)
	yerr = [df_loss['coef'] - df_loss['ci_l'], df_loss['ci_u'] - df_loss['coef']]
	df_loss['x'] = df_loss.index - s
	ax2.errorbar(df_loss.x, df_loss.coef, yerr=yerr, fmt='o', color='r')

	### Plot unbalenced gain estimates
	df_gain = df[df['var'].str.contains('gain')].reset_index(drop=True)
	yerr = [df_gain['coef'] - df_gain['ci_l'], df_gain['ci_u'] - df_gain['coef']]
	df_gain['x'] = df_gain.index + s
	ax3.errorbar(df_gain.x, df_gain.coef, yerr=yerr, fmt='o', color='b')

	### Format both sub-plots
	for ax in [ax0, ax1, ax2, ax3]:
		ax.set_xlim(-0.5, 4.5)
		ax.set_xticks(range(5))
		ax.axhline(y=0, ls='--', color='k', alpha=0.5)
		ax.set_ylim(-0.00007, 0.00017)
		ax.set_yticks([-0.00005, 0, 0.00005, 0.0001, 0.00015])
		ax.set_yticks(ax.get_yticks())
		ax.set_yticklabels([f'{x * 100:.3f}%' for x in ax.get_yticks()])

	### Label axes
	ax0.set_ylabel('Effect of wetland loss on\nannual probability of claim')
	ax2.set_ylabel('Effect of wetland loss on\nannual probability of claim')
	
	ax1.set_ylabel('Effect of wetland gain on\nannual probability of claim')
	ax3.set_ylabel('Effect of wetland gain on\nannual probability of claim')

	ax2.set_xlabel('Level of HUC12 sub-watershed')
	ax3.set_xlabel('Level of HUC12 sub-watershed')

	### Label sub-plots
	ax0.text(-0.02, 1.05, 'A', transform=ax0.transAxes, fontweight='bold')
	ax1.text(-0.02, 1.05, 'B', transform=ax1.transAxes, fontweight='bold')
	ax2.text(-0.02, 1.05, 'C', transform=ax2.transAxes, fontweight='bold')
	ax3.text(-0.02, 1.05, 'D', transform=ax3.transAxes, fontweight='bold')

	### Save figure
	fn = 'Supplemental_Figures/estimated_effects_extensive.png'
	uri = os.path.join(paths.figures_dir, fn)
	plt.savefig(uri, bbox_inches='tight', dpi=900)

	### Open figure
	subprocess.run(['open', uri])

	return None


def supplemental_maps(col):

	"""
	Generate a supplemental CONUS choropleth map with a paired histogram for a 
	given variable.

	Reads huc_summary.csv and the HUC12 shapefile, merges them, and produces a
	two-panel figure: a choropleth map (top) of the specified column colored with
	a discrete colormap, and a log-scale histogram (bottom) of the variable's
	distribution across HUC12s. Colormaps, bin breakpoints, and axis labels are
	configured based on the column name. Protected areas and states are optionally
	greyed out for Sackett v. EPA scenario columns.

	Supported column values include: 'wetland_area_ha_1985', 'impv_area_ha_1985',
	'impvchange_area_ha_1985-2023', 'land_value', 'aal_2020',
	'average_annual_pif', any column matching 'baseline_fc_*_mid_perc_est', and
	any column matching 'cost_sackett_loss_wr_cut_*'. 

	Saved as Supplemental_Figures/summary_map_{col}.png.

	Parameters
	----------
	col : str
		Name of the huc_summary.csv column to map.

	Returns
	-------
	None
	"""
	
	print(f'\tMaking summary maps: {col}')

	### Set plot parameters and style
	sb.set(style='ticks')
	fig, axes = plt.subplots(figsize=(12, 12), nrows=2)

	### Initialize path to states shapefile
	states_shp_uri = os.path.join(
		paths.data_dir, 'Boundaries/States/cb_2018_us_state_20m_lower48_proj.shp')

	### Read states shapefile to GeoPandas dataframe
	df_states = gpd.read_file(states_shp_uri)

	### Initialize path to HUC12 shapefile
	huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

	### Read HUC12 shapefile to Geopandas dataframe
	df_huc = gpd.read_file(huc_shp_uri)

	### Initialize path to HUC summary CSV file
	csv_uri = os.path.join(paths.outputs_dir, 'huc_summary.csv')

	### Read HUC summary CSV file to Pandas dataframe
	df = pd.read_csv(csv_uri)

	### Merge wetland change dataframe and HUC12 dataframe
	df = df_huc.merge(df, on='huc12', how='left')

	### Clip HUC12 polygons to dissolved states
	df_states = df_states.to_crs(df_huc.crs)
	df = gpd.clip(df, df_states.dissolve())

	### Populate legend properties
	def create_legend(axes, bins, cmap, extend):
		
		### Initialize dictionary to store legend elements
		legend_dict = {}

		### Set legend boolean key to True
		legend_dict['legend'] = True

		### Create colorbar axis
		divider = make_axes_locatable(axes)
		cax = divider.append_axes('right', size='5%', pad=0)	
		
		### Set label position on colorbar axis
		cax.yaxis.set_label_position('right')

		### Set N colors
		if extend=='max': ncolors = len(bins)
		if extend=='both': ncolors = len(bins)+1
		if extend=='neither': ncolors = len(bins)

		### Set boundary norm based on bins
		norm = 	matplotlib.colors.BoundaryNorm(
			boundaries=bins, 
			ncolors=ncolors, 
			extend=extend
			)

		### Store legend objects in dictionary
		legend_dict['cax'] = cax
		legend_dict['cmap'] = cmap
		legend_dict['norm'] = norm

		return legend_dict

	### Get map parameters depending on column name
	if col == 'wetland_area_ha_1985':
		bins = [0, 10, 25, 50, 100, 500, 1000, 2500, 5000, 10000]
		ytick_labels = [f'{b:,.0f} ha' for b in bins]
		extend = 'max'
		plot_protected_areas = False
		plot_protected_states = False
		
		base_cmap = plt.get_cmap('YlGnBu', len(bins) - 2)
		new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
		cmap = ListedColormap(new_colors)
		
		hist_range = (0, 10000)
		hist_ylim = (0, 10000)

	if col == 'impv_area_ha_1985':
		bins = [0, 5, 10, 25, 50, 100, 500, 1000, 2500, 5000, 10000]
		ytick_labels = [f'{b:,.0f} ha' for b in bins]
		extend = 'max'
		plot_protected_areas = False
		plot_protected_states = False
		
		base_cmap = plt.get_cmap('bone_r', len(bins) - 2)
		new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
		cmap = ListedColormap(new_colors)
		
		hist_range = (0, 5000)
		hist_ylim = (0, 10000)

	if col == 'impvchange_area_ha_1985-2023':
		bins = [0, 1, 10, 25, 50, 100, 250, 500, 1000]
		ytick_labels = [f'{b:,.0f} ha' for b in bins]
		extend = 'both'
		plot_protected_areas = False
		plot_protected_states = False

		base_cmap = plt.get_cmap('pink_r', len(bins) - 1)
		new_colors = [base_cmap(0)] + [base_cmap(i) for i in range(base_cmap.N)]
		cmap = ListedColormap(new_colors)

		hist_range = (-50, 500)
		hist_ylim = (0, 10000)		

	if col == 'land_value':
		bins = [0, 1000, 2500, 5000, 10000, 15000, 25000, 50000, 100000]
		ytick_labels = [f'${b:,.0f}' for b in bins]
		extend = 'max'
		plot_protected_areas = False
		plot_protected_states = False

		base_cmap = plt.get_cmap('magma_r', len(bins) - 2)
		new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
		cmap = ListedColormap(new_colors)

		hist_range = (0, 100000)
		hist_ylim = (0, 10000)

	if col == 'aal_2020':
		bins = [0, 1000, 5000, 10000, 50000, 100000, 500000, 1000000, 5000000, 10000000]
		ytick_labels = [f'${b:,.0f}' for b in bins]
		extend = 'max'
		plot_protected_areas = False
		plot_protected_states = False

		base_cmap = plt.get_cmap('viridis_r', len(bins) - 2)
		new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
		cmap = ListedColormap(new_colors)

		hist_range = (0, 10000000)
		hist_ylim = (0, 10000)

	if 'baseline_fc' in col and 'mid_perc_est' in col:
		bins = [0, 0.1, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 1]
		ytick_labels = [f'{b*100:,.0f}%' for b in bins]
		extend = 'neither'
		plot_protected_areas = False
		plot_protected_states = False

		base_cmap = plt.get_cmap('cividis_r', len(bins) - 2)
		new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
		cmap = ListedColormap(new_colors)

		hist_range = (0, 1)
		hist_ylim = (0, 10000)

	if col == 'average_annual_pif':
		bins = [0, 1, 5, 10, 50, 100, 500, 1000, 5000, 10000]
		ytick_labels = [f'{b:,.0f}' for b in bins]
		extend = 'max'
		plot_protected_areas = False
		plot_protected_states = False

		base_cmap = plt.get_cmap('plasma_r', len(bins) - 2)
		new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
		cmap = ListedColormap(new_colors)

		hist_range = (0, bins[-1])
		hist_ylim = (0, 10000)

	if 'cost_sackett_loss_wr_cut' in col:
		bins = [0, 10**3, 10**4, 10**5, 10**6, 10**7, 10**8, 10**9]
		ytick_labels = [f'${b:,.0f}' for b in bins]
		extend = 'max'
		plot_protected_areas = True
		plot_protected_states = True

		base_cmap = plt.get_cmap('RdPu', len(bins) - 2)
		new_colors = ['white'] + [base_cmap(i) for i in range(base_cmap.N)]
		cmap = ListedColormap(new_colors)

		hist_range = (0, 10**8)

	### Set axes
	ax = axes[0]
	ax_hist = axes[1]

	### Creat legend dictionary
	legend_dict = create_legend(ax, bins, cmap, extend)

	### Plot data
	df.plot(column=col, antialiased=False, lw=0.0, ec='none', 
			ax=ax, zorder=2, **legend_dict)

	### Format legend
	legend_dict['cax'].set_yticks(bins)
	legend_dict['cax'].set_yticklabels(ytick_labels)

	### Plot states
	df_states.plot(ec='none', fc='lightgrey', lw=0.4, ax=ax, zorder=1)
	df_states.plot(ec='k', fc='none', lw=0.4, ax=ax, zorder=5)

	### Plot protected areas
	if plot_protected_areas == True:

		protectedareas_shp_uri = os.path.join(paths.data_dir, 
			'Protected_Areas/padus4_gap123.shp')
		df_pa = gpd.read_file(protectedareas_shp_uri)
		df_pa = df_pa.to_crs(df_huc.crs)
		df_pa = gpd.clip(df_pa, df_states.dissolve())
		df_pa = df_pa.dissolve()

		### Tribal lands
		triballands_shp_uri = os.path.join(paths.data_dir, 
			'Tribal_Lands/tl_2020_us_aitsn/tl_2020_us_aitsn.shp')
		df_tl = gpd.read_file(triballands_shp_uri)
		df_tl = df_tl.to_crs(df_huc.crs)
		df_tl = gpd.clip(df_tl, df_states.dissolve())
		df_tl = df_tl.dissolve()
		
		df_pa.plot(ec='none', fc='silver', ax=ax, zorder=4)
		df_tl.plot(ec='none', fc='silver', ax=ax, zorder=4)

	### Plot protected states
	if plot_protected_states == True:

		### Initialize list of states with broad wetlands protections
		protected_states = [
			'CA', 'OR', 'WA', 'CO', 'MN', 'WI', 'MI', 'FL', 'PA', 'TN',
			'VA', 'NY', 'VT', 'NH', 'ME', 'MA', 'CT', 'MD', 'NJ', 'RI',
			'AZ', 'DC', 'WY', 'IL', 'IN', 'OH', 'WV', 'NM']

		### Subset states dataframe to states with broad or limited wetlands protections
		df_states_protected = df_states[(df_states['STUSPS'].isin(protected_states))]

		### Plot protected states with 'silver' facecolor
		df_states_protected.plot(ec='none', fc='silver', ax=ax, zorder=4)

	### Plot formatting
	ax.set_xticks([])
	ax.set_yticks([])

	### Hide spines
	for j in ['left', 'right', 'top', 'bottom']:
		ax.spines[j].set_visible(False)
	
	### Plot histogram in subplot 2
	n, bins, patches =  ax_hist.hist(
		df[col], bins=80, range=hist_range, color='darkgrey')
	
	### Format histogram
	ax_hist.set_xlim(hist_range)
	ax_hist.patch.set_alpha(0)
	ax_hist.set_ylim(5, 5*10**4)
	ax_hist.set_yscale('log')
	ax_hist.minorticks_off()
	ax_hist.set_yticks([10, 100, 1000, 10000])
	ax_hist.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
	ax_hist.set_xticks(ax_hist.get_xticks())
	
	if hist_range[1] > 1:
		ax_hist.set_xticklabels([f'{l:,.0f}' for l in ax_hist.get_xticks()])
	else:
		ax_hist.set_xticklabels(
			[("%.6f" %l).rstrip('0').rstrip('.') for l in ax_hist.get_xticks()])

	ax_hist.spines['right'].set_visible(False)
	ax_hist.spines['top'].set_visible(False)

	ax_hist.set_xlim(hist_range)

	### Set histogram axis position
	pos = ax_hist.get_position()
	ax_hist.set_position([
		pos.x0 + 0.12, 
		pos.y0 + 0.32, 
		pos.width - 0.27, 
		pos.height * 0.35 
		])

	### Save figure
	fn = 'Supplemental_Figures/summary_map_%s.png' %col

	uri = os.path.join(paths.figures_dir, fn)
	plt.savefig(uri, bbox_inches='tight', dpi=900)
	plt.close()

	### Open figure
	subprocess.run(['open', uri])

	return None


def figure_s13():

	"""
	Generate Figure S13: Boxplot comparison of repeat and single-claim NFIP properties.

	Calls postprocessing.compare_claims_samples() to split the filtered NFIP
	dataset into repeat-claim and single-claim subsets, then produces a
	2×3 figure of side-by-side box plots (5th–95th percentile whiskers) comparing
	the two groups across six variables: claim payment amount, damage amount,
	coverage amount, property value, upstream level-0 wetland net change, and
	upstream level-0 impervious surface change. Kolmogorov–Smirnov, Mann–Whitney,
	Anderson–Darling, and Cliff's delta effect size statistics are printed to the
	console. 

	Saved as Supplemental_Figures/single_repeat_claims_comparison.png.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Get single and repeate claims data
	df_repeat, df_single = postprocessing.compare_claims_samples()

	### Get loss and gain of wetlands
	net_col = 'upstream0_netchange_area_ha'
	df_repeat['upstream0_loss_area_ha'] = np.where(df_repeat[net_col]<0, df_repeat[net_col]*-1, 0)
	df_repeat['upstream0_gain_area_ha'] = np.where(df_repeat[net_col]>0, df_repeat[net_col], 0)

	df_single['upstream0_loss_area_ha'] = np.where(df_single[net_col]<0, df_single[net_col]*-1, 0)
	df_single['upstream0_gain_area_ha'] = np.where(df_single[net_col]>0, df_single[net_col], 0)

	### Set plot parameters and style
	sb.set(style='ticks')
	fig, axes = plt.subplots(figsize=(12/1.2, 10/1.2), ncols=3, nrows=2)
	plt.subplots_adjust(wspace=0.6)		

	### Set axes
	ax0 = axes[0,0]
	ax1 = axes[0,1]
	ax2 = axes[0,2]
	ax3 = axes[1,0]
	ax4 = axes[1,1]
	ax5 = axes[1,2]

	### Initialize plot arguments
	args = {'showfliers': False, 'whis': (5, 95), 'medianprops': dict(color='k')}

	### Initialize variable labels
	var_dict = {
		'payment_amount': 'Payment amount ($)', 
		'damage_amount': 'Damage amount ($)', 
		'coverage_amount': 'Coverage amount ($)', 
		'property_value': 'Property value ($)', 
		'upstream0_netchange_area_ha': 'Wetland change in level 0 (ha)', 
		'upstream0_netchange_impervious_area_ha': 'Impervious surface change in level 0 (ha)'}
	
	### Initialize list of axes
	ax_list = [ax0, ax1, ax2, ax3, ax4, ax5]

	### Iterate through variables and axes
	for var, ax in zip(var_dict.keys(), ax_list):
		
		### Drop NaN
		x = df_repeat[var].dropna()
		y = df_single[var].dropna()

		### Plot boxplots
		ax.boxplot([x, y], **args)
		
		### Run two-sample Kolmogorov-Smirnov test
		ks_stat, ks_p = ks_2samp(x, y)
		print(f"KS p-value: {ks_p}")
	
		### Run Mann-Whitney test
		u_stat, mw_p = mannwhitneyu(x, y, method='asymptotic')
		print(f"Mann–Whitney p-value: {mw_p}")
		
		### Run Anderson-Kemp test
		result = anderson_ksamp([x, y])
		print(f"Anderson-Kemp p-value: {result.significance_level}")

		### Run Cliff's Delta test
		d, res = cliffs_delta(x, y)
		print(d,res)

		### Format plot
		ax.set_xticklabels(['Repeat\nclaims', 'Single\nclaims'])
		ax.set_ylabel(var_dict[var])
		ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))

	### Save figure
	fn = 'Supplemental_Figures/single_repeat_claims_comparison.png'
	uri = os.path.join(paths.figures_dir, fn)
	plt.savefig(uri, bbox_inches='tight', dpi=900)

	### Open figure
	subprocess.run(['open', uri])

	return None


def figure_s17():

	"""
	Generate Figure S17: coefficient plot for the extended 20-level upstream model.

	Produces a two-panel figure showing the estimated effect of upstream wetland
	loss (panel A) and gain (panel B) on NFIP claim payment amounts across all 21
	upstream HUC12 levels (0–20), from model specification 6. 

	Supplemental_Figures/estimated_effects_intensive_n20.png.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Set plot parameters and style
	sb.set(style='ticks')
	fig, axes = plt.subplots(figsize=(12/1.2, 10/1.2), nrows=2)
	plt.subplots_adjust(wspace=0.4)		

	### Set axes
	ax0 = axes[0]
	ax1 = axes[1]

	### Plot data
	s = 0.05

	### Get paths to model summary CSV files based on model specifications
	csv_uri = os.path.join(paths.outputs_dir, 'Stats/6.csv')

	### Read model outputs CSV files to Pandas dataframe
	df = pd.read_csv(csv_uri)

	### Subset dataframe to variables of interest
	df = df[~df['var'].str.contains('const')]
	df = df[~df['var'].str.contains('impervious')]
	df = df[~df['var'].str.contains('precip')]

	### Plot balenced loss estimates
	df_loss = df[df['var'].str.contains('loss')].reset_index(drop=True)
	yerr = [df_loss['coef'] - df_loss['ci_l'], df_loss['ci_u'] - df_loss['coef']]
	df_loss['x'] = df_loss.index - s
	ax0.errorbar(df_loss.x, df_loss.coef, yerr=yerr, fmt='o', color='r')

	### Plot balenced gain estimates
	df_gain = df[df['var'].str.contains('gain')].reset_index(drop=True)
	yerr = [df_gain['coef'] - df_gain['ci_l'], df_gain['ci_u'] - df_gain['coef']]
	df_gain['x'] = df_gain.index + s
	ax1.errorbar(df_gain.x, df_gain.coef, yerr=yerr, fmt='o', color='b')

	### Format both sub-plots
	for ax in [ax0, ax1]:
		ax.set_xlim(-0.5, 20.5)
		ax.set_xticks(range(21))
		ax.axhline(y=0, ls='--', color='k', alpha=0.5)
		ax.set_ylim(-0.002, 0.002)
		ax.set_yticks(ax.get_yticks())
		ax.set_yticklabels([f'{x * 100:.2f}%' for x in ax.get_yticks()])


	ax0.set_ylabel('Effect of wetland loss on\nannual probability of claim')
	ax1.set_ylabel('Effect of wetland gain on\nannual probability of claim')

	ax0.set_xlabel('Level of HUC12 sub-watershed')
	ax1.set_xlabel('Level of HUC12 sub-watershed')

	ax0.text(-0.02, 1.05, 'A', transform=ax0.transAxes, fontweight='bold')
	ax1.text(-0.02, 1.05, 'B', transform=ax1.transAxes, fontweight='bold')

	### Save figure
	fn = 'Supplemental_Figures/estimated_effects_intensive_n20.png'
	uri = os.path.join(paths.figures_dir, fn)
	plt.savefig(uri, bbox_inches='tight', dpi=900)

	### Open figure
	subprocess.run(['open', uri])

	return None


def figure_s18():

	"""
	Generate Figure S18: coefficient plots for alternative precipitation 
	specification robustness checks.

	Produces a 5×2 figure (rows = upstream HUC12 levels 0–4, columns = wetland
	loss and gain) showing coefficients and 95% CIs from twelve alternative model
	specifications grouped into three precipitation aggregation windows.

	Supplemental_Figures/estimated_effects_altprecip.png.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""

	### Set plot parameters and style
	sb.set(style='ticks')
	fig, axes = plt.subplots(figsize=(12/1.2, 15/1.2), ncols=2, nrows=5)
	plt.subplots_adjust(wspace=0.4, hspace=0.3)		

	### Read model outputs to Pandas dataframes
	df1 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/2.csv'))
	df2 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/3.csv'))
	df3 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/4.csv'))
	df4 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/5.csv'))

	df5 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/15.csv'))
	df6 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/16.csv'))
	df7 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/17.csv'))
	df8 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/18.csv'))

	df9 =  pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/19.csv'))
	df10 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/20.csv'))
	df11 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/21.csv'))
	df12 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/19.csv'))

	### Get coefficient
	def y(df, i, c):
		return df['coef'][df['var']==f'upstream{i}_{c}_area_ha']


	### Get stander error 
	def yerr(df, i, c):
		return df['std_err'][df['var']==f'upstream{i}_{c}_area_ha'] * 1.96

	### Iterate through rows of subplots
	for i in range(5):

		### Plot estimated effects for wetland loss with errorbars
		axes[i,0].errorbar(0, y(df1, i, 'loss'), yerr=yerr(df1, i, 'loss'), 
			fmt='o', color='lightcoral', label='Main spec: mean-sum')
		
		axes[i,0].errorbar(1, y(df2, i, 'loss'), yerr=yerr(df2, i, 'loss'), 
			fmt='o', color='r', label='Alt spec (a): mean-max')
		
		axes[i,0].errorbar(2, y(df3, i, 'loss'), yerr=yerr(df3, i, 'loss'), 
			fmt='o', color='firebrick', label='Alt spec (b): sum-max')
		
		axes[i,0].errorbar(3, y(df4, i, 'loss'), yerr=yerr(df4, i, 'loss'), 
			fmt='o', color='darkred', label='Alt spec (c): sum-sum')

		axes[i,0].errorbar(4, y(df5, i, 'loss'), yerr=yerr(df5, i, 'loss'), 
			fmt='o', color='lightcoral')

		axes[i,0].errorbar(5, y(df6, i, 'loss'), yerr=yerr(df6, i, 'loss'), 
			fmt='o', color='r')

		axes[i,0].errorbar(6, y(df7, i, 'loss'), yerr=yerr(df7, i, 'loss'), 
			fmt='o', color='firebrick')

		axes[i,0].errorbar(7, y(df8, i, 'loss'), yerr=yerr(df8, i, 'loss'), 
			fmt='o', color='darkred')

		axes[i,0].errorbar(8, y(df9, i, 'loss'), yerr=yerr(df9, i, 'loss'), 
			fmt='o', color='lightcoral')

		axes[i,0].errorbar(9, y(df10, i, 'loss'), yerr=yerr(df10, i, 'loss'), 
			fmt='o', color='r')

		axes[i,0].errorbar(10, y(df11, i, 'loss'), yerr=yerr(df11, i, 'loss'), 
			fmt='o', color='firebrick')

		axes[i,0].errorbar(11, y(df12, i, 'loss'), yerr=yerr(df12, i, 'loss'), 
			fmt='o', color='darkred')

		### Plot estimated effects for wetland gain with errorbars
		axes[i,1].errorbar(0, y(df1, i, 'gain'), yerr=yerr(df1, i, 'gain'), 
			fmt='o', color='lightskyblue', label='Main spec: mean-sum')
		
		axes[i,1].errorbar(1, y(df2, i, 'gain'), yerr=yerr(df2, i, 'gain'), 
			fmt='o', color='dodgerblue', label='Alt spec (a): mean-max')
		
		axes[i,1].errorbar(2, y(df3, i, 'gain'), yerr=yerr(df3, i, 'gain'), 
			fmt='o', color='mediumblue', label='Alt spec (b): sum-max')
		
		axes[i,1].errorbar(3, y(df4, i, 'gain'), yerr=yerr(df4, i, 'gain'), 
			fmt='o', color='navy', label='Alt spec (c): sum-sum')

		axes[i,1].errorbar(4, y(df5, i, 'gain'), yerr=yerr(df5, i, 'gain'), 
			fmt='o', color='lightskyblue')

		axes[i,1].errorbar(5, y(df6, i, 'gain'), yerr=yerr(df6, i, 'gain'), 
			fmt='o', color='dodgerblue')

		axes[i,1].errorbar(6, y(df7, i, 'gain'), yerr=yerr(df7, i, 'gain'), 
			fmt='o', color='mediumblue')

		axes[i,1].errorbar(7, y(df8, i, 'gain'), yerr=yerr(df8, i, 'gain'), 
			fmt='o', color='navy')

		axes[i,1].errorbar(8, y(df9, i, 'gain'), yerr=yerr(df9, i, 'gain'), 
			fmt='o', color='lightskyblue')

		axes[i,1].errorbar(9, y(df10, i, 'gain'), yerr=yerr(df10, i, 'gain'), 
			fmt='o', color='dodgerblue')

		axes[i,1].errorbar(10, y(df11, i, 'gain'), yerr=yerr(df11, i, 'gain'), 
			fmt='o', color='mediumblue')

		axes[i,1].errorbar(11, y(df12, i, 'gain'), yerr=yerr(df12, i, 'gain'), 
			fmt='o', color='navy')


	#### Format sub-plots
	for i in range(2):
		for j in range(5):
			if j == 4:
				axes[j,i].set_xticks([1.5, 5.5, 9.5])
				axes[j,i].set_xticklabels(['d = 7', 'd = 5', 'd = 30'])
			else:
				axes[j,i].set_xticks([])

			axes[j,i].axhline(y=0, ls='-', color='k', alpha=0.5)
			axes[j,i].axvline(x=3.5, ls='--', color='k', alpha=0.4)
			axes[j,i].axvline(x=7.5, ls='--', color='k', alpha=0.4)
			axes[j,0].set_ylim(-0.0001, 0.0005)
			axes[j,1].set_ylim(-0.002, 0.0025)
			axes[j,0].set_ylabel('Effect of wetland\nloss on claim amount')
			axes[j,1].set_ylabel('Effect of wetland\ngain on claim amount')
			axes[j,i].set_yticks(axes[j,i].get_yticks())
			axes[j,i].set_yticklabels([f'{x * 100:.2f}%' for x in axes[j,i].get_yticks()])
			axes[j,i].tick_params(axis='x', length=0)
			axes[j,0].set_title(f'Level {j} HUC12 sub-watershed', loc='left', fontweight='bold')


	### Add legends
	handles, labels = axes[0,0].get_legend_handles_labels()
	by_label = OrderedDict(zip(labels, handles))
	axes[0,0].legend(by_label.values(), by_label.keys(), loc='upper right', 
		fontsize=9, ncols=2, bbox_to_anchor=(1.08, -5.35))

	handles, labels = axes[0,1].get_legend_handles_labels()
	by_label = OrderedDict(zip(labels, handles))
	axes[0,1].legend(by_label.values(), by_label.keys(), loc='upper right', 
		fontsize=10, ncols=2, bbox_to_anchor=(1.08, -5.35))

	### Save figure
	fn = 'Supplemental_Figures/estimated_effects_altprecip.png'
	uri = os.path.join(paths.figures_dir, fn)
	plt.savefig(uri, bbox_inches='tight', dpi=900)

	### Open figure
	subprocess.run(['open', uri])

	return None


def figure_s19():

	"""
	Generate Figure S19: marginal effect curves comparing linear and non-linear 
	functional forms.

	Produces a 5×2 figure (rows = upstream HUC12 levels 0–4, columns = wetland loss
	and gain) showing predicted marginal effects as a function of wetland area change
	(0–100 ha) for four functional forms estimated across model specifications 1
	(linear), 11 (quadratic), 12 (square root), and 13 (inverse hyperbolic sine).
	For each functional form, 1,000 Monte Carlo draws from the coefficient sampling
	distributions are used to compute median predictions and shaded 95% confidence
	intervals. 

	Saved as Supplemental_Figures/estimated_effects_nonlinear.png.

	Parameters
	----------
	None

	Returns
	-------
	None
	"""


	### Set plot parameters and style
	sb.set(style='ticks')
	fig, axes = plt.subplots(figsize=(10, 16), ncols=2, nrows=5)
	plt.subplots_adjust(wspace=0.2, hspace=0.3)		

	### Read model outputs to Pandas dataframes
	df1 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/1.csv'))
	df2 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/11.csv'))
	df3 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/12.csv'))
	df4 = pd.read_csv(os.path.join(paths.outputs_dir, 'Stats/13.csv'))

	### Get coefficients
	def get_lin_coef(df, i, c):
		return df['coef'][df['var']==f'upstream{i}_{c}_area_ha'].iloc[0]

	def get_quad_coef(df, i, c):
		return df['coef'][df['var']==f'upstream{i}_{c}_area_ha_squared'].iloc[0]

	def get_sqrt_coef(df, i, c):
		return df['coef'][df['var']==f'upstream{i}_{c}_area_ha_sqrt'].iloc[0]

	def get_asinh_coef(df, i, c):
		return df['coef'][df['var']==f'upstream{i}_{c}_area_ha_asinh'].iloc[0]

	### Get standard errors
	def get_lin_coef_se(df, i, c):
		return df['std_err'][df['var']==f'upstream{i}_{c}_area_ha'].iloc[0]

	def get_quad_coef_se(df, i, c):
		return df['std_err'][df['var']==f'upstream{i}_{c}_area_ha_squared'].iloc[0]

	def get_sqrt_coef_se(df, i, c):
		return df['std_err'][df['var']==f'upstream{i}_{c}_area_ha_sqrt'].iloc[0]

	def get_asinh_coef_se(df, i, c):
		return df['std_err'][df['var']==f'upstream{i}_{c}_area_ha_asinh'].iloc[0]

	### Initialize N
	n_samples = 1000

	### Get X values
	x = np.arange(101)
	x_quad = x ** 2
	x_sqrt = x ** 0.5
	x_asinh = np.arcsinh(x)

	### Iterate through sub-plot columns 
	for j in range(2):	

		### Iterate through sub-plot rows
		for i in range(5):

			### Get axis
			ax = axes[i, j]

			### Get loss or gain
			if j == 0: c = 'loss'
			if j == 1: c = 'gain'

			### Plot linear loss predictions
			lin_coef = get_lin_coef(df1, i, c)
			lin_coef_se = get_lin_coef_se(df1, i, c)
			lin_samples = np.random.normal(
				loc=lin_coef, scale=lin_coef_se, size=n_samples)
			l, m, u = np.percentile(lin_samples, [2.5, 50, 97.5]) * 100

			ax.plot(x, x*m, 'k-', label='Linear')
			ax.fill_between(x, x*l, x*u, color='k', alpha=0.5)

			### Plot quadratic loss predictions
			lin_coef = get_lin_coef(df2, i, c)
			lin_coef_se = get_lin_coef_se(df2, i, c)
			lin_samples = np.random.normal(
				loc=lin_coef, scale=lin_coef_se, size=n_samples) * 100

			quad_coef = get_quad_coef(df2, i, c)
			quad_coef_se = get_quad_coef_se(df2, i, c)
			quad_samples = np.random.normal(
				loc=quad_coef, scale=quad_coef_se, size=n_samples) * 100

			l = []
			for n in range(n_samples):
				y = (x * lin_samples[n]) + (x_quad * quad_samples[n])
				l.append(y)

			a = np.array(l)

			l, m, u = np.percentile(a, [2.5, 50, 97.5], axis=0)	
			ax.plot(x, m, 'b-', label='Quadratic')
			ax.fill_between(x, l, u, color='b', alpha=0.5)

			### Plot sqrt loss predictions
			lin_coef = get_lin_coef(df3, i, c)
			lin_coef_se = get_lin_coef_se(df3, i, c)
			lin_samples = np.random.normal(
				loc=lin_coef, scale=lin_coef_se, size=n_samples) * 100

			sqrt_coef = get_sqrt_coef(df3, i, c)
			sqrt_coef_se = get_sqrt_coef_se(df3, i, c)
			sqrt_samples = np.random.normal(
				loc=sqrt_coef, scale=sqrt_coef_se, size=n_samples) * 100

			l = []
			for n in range(n_samples):

				y = (x * lin_samples[n]) + (x_sqrt * sqrt_samples[n])
				l.append(y)

			a = np.array(l)

			l, m, u = np.percentile(a, [2.5, 50, 97.5], axis=0)	
			ax.plot(x, m, color='darkorange', ls='-', label='Square Root')
			ax.fill_between(x, l, u, color='darkorange', alpha=0.5)

			### Plot asinh loss predictions
			lin_coef = get_lin_coef(df4, i, c)
			lin_coef_se = get_lin_coef_se(df4, i, c)
			lin_samples = np.random.normal(
				loc=lin_coef, scale=lin_coef_se, size=n_samples) * 100

			asinh_coef = get_asinh_coef(df4, i, c)
			asinh_coef_se = get_asinh_coef_se(df4, i, c)
			asinh_samples = np.random.normal(
				loc=asinh_coef, scale=asinh_coef_se, size=n_samples) * 100

			l = []
			for n in range(n_samples):

				y = (x * lin_samples[n]) + (x_asinh * asinh_samples[n])
				l.append(y)

			a = np.array(l)

			l, m, u = np.percentile(a, [2.5, 50, 97.5], axis=0)	
			ax.plot(x, m, 'g-', label='Inverse Hyperbolic Sine')
			ax.fill_between(x, l, u, color='g', alpha=0.5)

			ax.set_xlim(0, np.max(x))
			ax.set_yticks(ax.get_yticks())
			ax.set_yticklabels([f'{x:.0f}%' for x in ax.get_yticks()]) 

	### Add legend
	axes[0,1].legend(ncol=2, fontsize=10)

	### Format sub-plots
	axes[0,1].set_ylim(-20, 60)
	axes[0,1].set_yticks([-20, 0, 20, 40, 60])
	axes[0,1].set_yticklabels([f'{x:.0f}%' for x in axes[0,1].get_yticks()]) 

	axes[4,0].set_xlabel('Wetland loss (ha)')
	axes[4,1].set_xlabel('Wetland gain (ha)')
	for i in range(5):
		axes[i,0].set_ylabel('Effect on claim\npayment amount')

	axes[0,0].set_title('Level 0 sub-watersheds', loc='left')
	axes[1,0].set_title('Level 1 sub-watersheds', loc='left')
	axes[2,0].set_title('Level 2 sub-watersheds', loc='left')
	axes[3,0].set_title('Level 3 sub-watersheds', loc='left')
	axes[4,0].set_title('Level 4 sub-watersheds', loc='left')

	### Save figure
	fn = 'Supplemental_Figures/estimated_effects_nonlinear.png'
	uri = os.path.join(paths.figures_dir, fn)
	plt.savefig(uri, bbox_inches='tight', dpi=900)

	### Open figure
	subprocess.run(['open', uri])

	return None

