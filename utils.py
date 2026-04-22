### Project name: The economic value of wetlands in reducing riverine flood losses in the US
### Script name: utils.py
### Created by: Jesse D. Gourevitch
### Language: Python v3.9

### Import packages
import os
import rasterio
import numpy as np
import pandas as pd

from osgeo import gdal, ogr
from rasterstats.io import Raster, read_features
from shapely.geometry import shape
from rasterio import features
from rasterio.warp import calculate_default_transform, reproject, Resampling

import paths

gdal.DontUseExceptions()

def raster2array(raster_uri, band=1):
  
    """Convert a raster to a NumPy array.

    Parameters
    ----------
    raster_uri : str
        Path to the input GeoTIFF file.
    band : int, optional
        Raster band to read (default is 1).

    Returns
    -------
    array : numpy.ndarray
        Array of raster values with no-data cells set to NaN.
    gt : tuple
        Geotransform of the raster dataset.
    ndval : float
        No-data value of the raster band.
    cellsize : float
        Cell size derived from the geotransform.
    """
    
    ### Open raster
    ds = gdal.Open(raster_uri)

    ### Get geotransform
    gt = ds.GetGeoTransform()

    ### Get raster band
    band = ds.GetRasterBand(band)

    ### Get band no data value
    ndval = band.GetNoDataValue()

    ### Get cellsize from geotransform
    cellsize = gt[1]

    ### Read band to Numpy array
    array = band.ReadAsArray()

    ### Change no data values to NaN
    array = np.where(array == ndval, np.nan, array)
    
    return array, gt, ndval, cellsize


def shp2raster(shp_uri, raster_template_uri, output_uri, gdal_dtype,
    burn_field=None, all_touched=True):
 
    """Rasterize a shapefile using a template raster for spatial properties.

    Parameters
    ----------
    shp_uri : str
        Path to the input ESRI shapefile.
    raster_template_uri : str
        Path to a GeoTIFF whose extent, resolution, and projection are used
        as the output template.
    output_uri : str
        Path for the output GeoTIFF file.
    gdal_dtype : int
        GDAL data type for the output raster (e.g., gdal.GDT_Byte).
    burn_field : str, optional
        Shapefile attribute field to burn as pixel values. If None, burns 1
        for all features (default is None).
    all_touched : bool, optional
        If True, all pixels touched by geometries are burned (default is True).

    Returns
    -------
    None
    """

    ### Initialize shapefile driver
    driver = ogr.GetDriverByName('ESRI Shapefile')

    ### Open shapefile 
    ds = driver.Open(shp_uri)

    ### Get shapefile layer
    lyr = ds.GetLayer()

    ### Get raster properties from template file
    array, gt, ndval, cellsize = raster2array(raster_template_uri)
    rows, cols = array.shape
    proj = get_raster_projection(raster_template_uri)

    ### If raster no data value is None, change to -9999
    if ndval == None:
        ndval = -9999

    ### Change no data value to integer
    ndval = int(ndval)

    ### Initialize raster driver
    driver = gdal.GetDriverByName('GTiff')

    ### Create empty raster based on template properties
    raster = driver.Create(output_uri, cols, rows, 1, gdal_dtype, 
        options=['BIGTIFF=IF_SAFER'])
    raster.SetGeoTransform(gt)
    band = raster.GetRasterBand(1)
    band.SetNoDataValue(ndval)
    raster.SetProjection(proj)

    ### Rasterize shapefile
    if burn_field != None:
        gdal.RasterizeLayer(
            raster, [1], lyr, options=[
            'ALL_TOUCHED=%s' %all_touched, 'ATTRIBUTE=%s' %burn_field])
    else:
        gdal.RasterizeLayer(raster, [1], lyr, burn_values=[1])

    ### Close and clean up dataset
    band.FlushCache()
    gdal.Dataset.__swig_destroy__(raster)
    band = raster = None

    return None


def get_raster_projection(raster_template_uri):

    """Get the projection of a raster as a WKT string.

    Parameters
    ----------
    raster_template_uri : str
        Path to the input GeoTIFF file.

    Returns
    -------
    proj : str
        Projection of the raster dataset in Well-Known Text (WKT) format.
    """

    ### Open raster dataset
    ds = gdal.Open(raster_template_uri)

    ### Get projection in WKT format
    proj = ds.GetProjection()

    ### Close dataset
    ds = None

    return proj


def summarize_raster_byhuc12(raster_uri):

    """Compute zonal summary statistics for a raster by HUC12 watershed.

    Parameters
    ----------
    raster_uri : str
        Path to the input GeoTIFF file to summarize.

    Returns
    -------
    df : pandas.DataFrame
        DataFrame with columns 'huc12', 'min', 'max', 'mean', and 'median'
        for each HUC12 watershed.
    """

    ### Initialize path to watersheds shapefile
    huc_shp_uri = os.path.join(paths.data_dir, 'NHD/WBD/National/WBDHU12.shp')

    ############## Create dictionary with rasterized HUC features ##############
    
    ### Create empty list to store HUC IDs
    huc_id_list = []

    ### Create empty dictionary to store HUC feature geometries
    huc_geom_dict = {}

    ### Create empty dictionary to store HUC feature arrays
    huc_array_dict = {}
   
    ### Open template NLCD file as raster
    raster = Raster(raster_uri, None, None, 1)
        
    ### Read HUC12 shapefile to list of features
    huc_features_list = read_features(huc_shp_uri, 0)

    ### Iterate through list of features
    print('\t\tRasterizing HUC features')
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

    ### Open template NLCD file as raster
    raster = Raster(raster_uri, None, None, 1)

    ### Iterate through HUC IDs in HUC ID list
    for i, huc_id in enumerate(huc_id_list):

        ### Get HUC feature geometry bounds
        huc_bounds = tuple(huc_geom_dict[huc_id].bounds)

        ### Read raster based on feature geometry bounds
        fsrc = raster.read(bounds=huc_bounds, boundless=True)

        ### Get HUC feature array
        huc_array = huc_array_dict[huc_id]

        ### Creat nodata mask
        isnodata = fsrc.array == fsrc.nodata

        ### Add nan mask (if necessary)
        has_nan = np.issubdtype(fsrc.array.dtype, np.floating) and np.isnan(
            fsrc.array.min())
        
        if has_nan:
            isnodata = isnodata | np.isnan(fsrc.array)

        ### Mask everything that is not a valid value or not within geom
        masked = np.ma.MaskedArray(fsrc.array, mask=(isnodata | ~huc_array))

        ### Compress masked array
        masked = masked.compressed()

        ### Store summary statistics in dictionary
        if len(masked) > 0:
            stats_dict = {
                'huc12': huc_id,
                'min': np.nanmin(masked),
                'max': np.nanmax(masked),
                'mean': np.nanmean(masked),
                'median': np.nanmedian(masked),
                }

        else:
            stats_dict = {'huc12': huc_id}

        ### Append HUC12 dictionary to stats list
        stats_list.append(stats_dict)

    ### Convert stats list to pandas DataFrame
    df = pd.DataFrame(stats_list)

    return df


def reproject_raster(src_uri, dst_uri, dst_crs):
 
    """Reproject a raster to a new coordinate reference system.

    Parameters
    ----------
    src_uri : str
        Path to the source GeoTIFF file.
    dst_uri : str
        Path for the output reprojected GeoTIFF file.
    dst_crs : str or dict
        Target CRS in any format accepted by rasterio (e.g., 'EPSG:4326').

    Returns
    -------
    None
    """

    ### Open source raster
    with rasterio.open(src_uri) as src:
        
        ### Calculate default transform
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds)
        kwargs = src.meta.copy()
        kwargs.update({
            'crs': dst_crs,
            'transform': transform,
            'width': width,
            'height': height
        })

        ### Reproject source raster to destination raster
        with rasterio.open(dst_uri, 'w', **kwargs) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.nearest)

    return None



