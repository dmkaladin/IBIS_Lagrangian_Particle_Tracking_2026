"""
data_access_functions.py - Utility functions for accessing CESM LENS2 model data

This module provides functions to:
- Identify relevant model output files
- Construct proper file paths
- Load data into xarray Datasets
"""

import os
import xarray as xr

def get_var_paths(directory, var):
    """
    Retrieve unique file paths for CESM LENS2 model data, separating historical and future scenarios.

    This function scans a specified directory for NetCDF files matching CESM LENS2 naming conventions
    and returns sorted lists of unique file prefixes for historical and future scenario runs.

    Parameters
    ----------
    directory : str
        Path to the directory containing CESM LENS2 NetCDF files
    var : str
        Variable name (currently unused in function but maintained for interface consistency)

    Returns
    -------
    tuple
        A tuple containing two sorted lists:
        - path_intermed_hist : List of unique historical scenario file prefixes
        - path_intermed_fut : List of unique future scenario file prefixes

    Notes
    -----
    - Recognizes historical files with prefixes: 'b.e21.BHISTcmip6.', 'b.e21.BHISTsmbb.'
    - Recognizes future scenario files with prefixes: 'b.e21.BSSP370cmip6.', 'b.e21.BSSP370smbb.'
    - Files must have '.nc' extension to be considered
    - The function extracts unique prefixes by splitting filenames at the last three dots

    Examples
    --------
    >>> hist_paths, fut_paths = get_var_paths('/path/to/cesm/data', 'tas')
    >>> print(f"Found {len(hist_paths)} historical and {len(fut_paths)} future scenarios")
    """
    # Prefixes to match for future and historical datasets
    prefixes_to_match_fut = ['b.e21.BSSP370cmip6.', 'b.e21.BSSP370smbb.']
    prefixes_to_match_hist = ['b.e21.BHISTcmip6.', 'b.e21.BHISTsmbb.']
        
    # Sets to store unique prefixes for future and historical filenames
    prefixes_fut = list()
    prefixes_hist = list()
        
    # Iterate through files in the directory
    for filename in os.listdir(directory):
        # Check and add prefixes for future scenario files
        if any(filename.startswith(prefix) for prefix in prefixes_to_match_fut) and filename.endswith('.nc'):
            prefixes_fut.append(filename.rsplit('.', 3)[0])
            
        # Check and add prefixes for historical scenario files
        if any(filename.startswith(prefix) for prefix in prefixes_to_match_hist) and filename.endswith('.nc'):
            prefixes_hist.append(filename.rsplit('.', 3)[0])
        
    # Convert to sets to remove duplicates, then back to sorted lists
    prefixes_hist_set = set(prefixes_hist)
    sorted_unique_list_hist = sorted(prefixes_hist_set)
    
    prefixes_fut_set = set(prefixes_fut)
    sorted_unique_list_fut = sorted(prefixes_fut_set)
    
    path_intermed_fut = sorted_unique_list_fut
    path_intermed_hist = sorted_unique_list_hist

    return path_intermed_hist, path_intermed_fut

def get_ds_var(directory, var, comp, index_hist):
    """
    Load historical and future scenario datasets for a specified variable and component.

    This function coordinates the process of:
    1. Identifying matching historical and future scenario files
    2. Constructing complete file paths
    3. Loading the data into xarray Datasets

    Parameters
    ----------
    directory : str
        Path to the directory containing CESM LENS2 NetCDF files
    var : str
        Variable name to load (e.g., 'tas', 'pr')
    comp : str
        Model component (e.g., 'atm', 'ocn')
    index_hist : int
        Index of the historical scenario to load

    Returns
    -------
    tuple
        A tuple containing two xarray Datasets:
        - ds_var_hist : Dataset for historical period
        - ds_var_fut : Dataset for future scenario

    See Also
    --------
    get_var_paths : Used to identify available scenarios
    find_identifier_with_index : Matches historical and future runs
    """
    path_intermed_hist, path_intermed_fut = get_var_paths(directory, var)
    filename_identifier = '.'.join(path_intermed_hist[index_hist].rsplit('.', 5)[1:4])
    index_fut = find_identifier_with_index(path_intermed_hist, filename_identifier)[0][1]
    hist_file_paths = get_hist_file_paths(var, directory, path_intermed_hist, index_hist)
    fut_file_paths = get_fut_file_paths(var, directory, path_intermed_fut, index_fut)
    ds_var_fut = file_path_to_var_ds(fut_file_paths)
    ds_var_hist = file_path_to_var_ds(hist_file_paths)
    return ds_var_hist, ds_var_fut


def find_identifier_with_index(prefixes, identifier):
    """
    Find prefixes that contain a specific identifier and their indices.

    Parameters
    ----------
    prefixes : list
        A list of prefixes to search through
    identifier : str
        The identifier to search for in the prefixes

    Returns
    -------
    list
        A list of tuples containing (matching_prefix, index) pairs

    Examples
    --------
    >>> matches = find_identifier_with_index(['model.v1.r1', 'model.v1.r2'], 'v1')
    >>> print(matches)
    [('model.v1.r1', 0), ('model.v1.r2', 1)]
    """
    matching_prefixes_with_indices = []

    for index, prefix in enumerate(prefixes):
        if identifier in prefix:
            matching_prefixes_with_indices.append((prefix, index))

    return matching_prefixes_with_indices


def get_hist_file_paths(var, directory, path_intermed_hist, index):
    """
    Construct file paths for historical scenario data.

    Parameters
    ----------
    var : str
        Variable name
    directory : str
        Base directory path
    path_intermed_hist : list
        List of historical scenario prefixes
    index : int
        Index of the scenario to use

    Returns
    -------
    list
        Complete file paths for all historical time chunks:
        - 1850-1859 through 2000-2009 (10-year chunks)
        - 2010-2014 (5-year chunk)

    Notes
    -----
    Follows CESM LENS2 historical file naming convention:
    prefix.var.YYYY01-YYYY12.nc
    """
    attrib_title = path_intermed_hist[index]
    file_paths = []
    for start_year in range(1850, 2010, 10):
        end_year = start_year + 9
        file_path = f'{directory}{attrib_title}.{var}.{start_year}01-{end_year}12.nc'
        file_paths.append(file_path)
    last_file_path = f'{directory}{attrib_title}.{var}.201001-201412.nc'
    file_paths.append(last_file_path)
    return file_paths


def get_fut_file_paths(var, directory, path_intermed_fut, index):
    """
    Construct file paths for future scenario data.

    Parameters
    ----------
    var : str
        Variable name
    directory : str
        Base directory path
    path_intermed_fut : list
        List of future scenario prefixes
    index : int
        Index of the scenario to use

    Returns
    -------
    list
        Complete file paths for all future time chunks:
        - 2015-2024 through 2085-2094 (10-year chunks)
        - 2095-2100 (6-year chunk)

    Notes
    -----
    Follows CESM LENS2 SSP370 scenario file naming convention:
    prefix.var.YYYY01-YYYY12.nc
    """
    attrib_title = path_intermed_fut[index]
    file_paths = []
    for start_year in range(2015, 2095, 10):
        end_year = start_year + 9
        file_path = f'{directory}{attrib_title}.{var}.{start_year}01-{end_year}12.nc'
        file_paths.append(file_path)
    last_file_path = f'{directory}{attrib_title}.{var}.209501-210012.nc'
    file_paths.append(last_file_path)
    return file_paths


def file_path_to_var_ds(file_paths):
    """
    Load multiple NetCDF files into a single xarray Dataset.

    Parameters
    ----------
    file_paths : list
        List of file paths to load

    Returns
    -------
    xarray.Dataset
        Combined dataset concatenated along time dimension

    Notes
    -----
    Uses xarray's open_mfdataset with:
    - concat_dim='time' to concatenate along time
    - combine='nested' for efficient loading
    - parallel=True for faster performance
    """
    var_ds = xr.open_mfdataset(file_paths, 
                              concat_dim='time', 
                              combine='nested', 
                              parallel=True)
    return var_ds

# ======================================================================

def process_TAUX_SWCF_correlations(strong_ensmemb_ind_ls, window_size=10):
    """
    Process TAUX and SWCF data to calculate various correlations and regional averages.
    
    Parameters:
    -----------
    strong_ensmemb_ind_ls : list
        List of ensemble member indices to process
    comp : str
        Component name used in the directory path
    window_size : int, optional
        Window size in years for rolling means (default: 10)
    
    Returns:
    --------
    dict
        Dictionary containing all the calculated correlation and regional average lists
    """
    # Initialize all lists
    results = {
        # Correlation lists
        'all_correlate_TAUX_SWCF': [],  # For spatial correlations
        'all_correlate_TAUX_SWCF_SEP_40_30': [],  # For -40 to -30 lat band
        'all_correlate_TAUX_SWCF_SEP_30_20': [],  # For -30 to -20 lat band
        'all_correlate_TAUX_SWCF_SEP_30_20_rolling_mean': [],  # 10-year rolling mean
        'all_correlate_TAUX_SWCF_SEP_40_30_rolling_mean': [],  # 10-year rolling mean
        'all_correlate_TAUX_SEP_SWCF_anomalies': [],  # Correlation of anomalies
        'all_correlate_TAUX_SEP_SWCF_rm30': [],  # Correlation of 30-year rolling means
        
        # Regional average lists
        'all_SEP_TAUX_40_30': [],  # TAUX in -40 to -30° latitude band
        'all_SEP_TAUX_30_20': [],  # TAUX in -30 to -20° latitude band
        'all_SEP_TAUX': [],        # TAUX in combined -40 to -20° latitude band
        'all_SEP_SWCF_40_30': [],  # SWCF in -40 to -30° latitude band
        'all_SEP_SWCF_30_20': [],  # SWCF in -30 to -20° latitude band
        'all_SEP_SWCF': [],        # SWCF in combined -40 to -20° latitude band
        'all_smaller_region_TAUX_hist': [],
        'all_smaller_region_SWCF_hist': []
    }

    comp = 'atm'
    for ens_memb_index in strong_ensmemb_ind_ls:
        print(ens_memb_index)
        # ======================================================================
        # Load and process TAUX (zonal wind stress) data
        # ======================================================================
        var = 'TAUX'  # zonal wind stress in N/m²
        directory = f'/glade/campaign/cgd/cesm/CESM2-LE/{comp}/proc/tseries/month_1/{var}/'
        
        # Load historical and future datasets for TAUX
        ds_var_hist_TAUX, ds_var_fut_TAUX = get_ds_var(directory, var, comp, ens_memb_index)
        
        # Compute and select tropical Pacific region (40°S-40°N, 110°E-75°W)
        ds_TAUX_hist = ds_var_hist_TAUX.TAUX.compute()
        smaller_region_TAUX_hist = ds_TAUX_hist.sel(lat=slice(-40,40), lon=slice(110,285))
        results['all_smaller_region_TAUX_hist'].append(smaller_region_TAUX_hist)
        
        # ======================================================================
        # Load and process SWCF (shortwave cloud forcing) data
        # ======================================================================
        var = 'SWCF'  # shortwave cloud forcing
        directory = f'/glade/campaign/cgd/cesm/CESM2-LE/{comp}/proc/tseries/month_1/{var}/'
        
        # Load historical and future datasets for SWCF
        ds_var_hist_SWCF, ds_var_fut_SWCF = get_ds_var(directory, var, comp, ens_memb_index)
        
        # Compute and select tropical Pacific region (40°S-40°N, 110°E-75°W)
        ds_SWCF_hist = ds_var_hist_SWCF.SWCF.compute()
        smaller_region_SWCF_hist = ds_SWCF_hist.sel(lat=slice(-40,40), lon=slice(110,285))
        results['all_smaller_region_SWCF_hist'].append(smaller_region_SWCF_hist)
        
        # ======================================================================
        # Calculate Southeast Pacific (SEP) regional averages
        # ======================================================================
        # For TAUX in different latitude bands (260-280°E longitude)
        SEP_TAUX_40_30 = smaller_region_TAUX_hist.sel(lat=slice(-40,-30), lon=slice(260,280)).rolling(time=window_size*12, center=True).mean()
        SEP_TAUX_30_20 = smaller_region_TAUX_hist.sel(lat=slice(-30,-20), lon=slice(260,280)).rolling(time=window_size*12, center=True).mean()
        SEP_TAUX = smaller_region_TAUX_hist.sel(lat=slice(-40,-20), lon=slice(260,280)).rolling(time=window_size*12, center=True).mean()

        # For SWCF in different latitude bands (260-280°E longitude)
        SEP_SWCF_40_30 = smaller_region_SWCF_hist.sel(lat=slice(-40,-30), lon=slice(260,280)).rolling(time=window_size*12, center=True).mean()
        SEP_SWCF_30_20 = smaller_region_SWCF_hist.sel(lat=slice(-30,-20), lon=slice(260,280)).rolling(time=window_size*12, center=True).mean()
        SEP_SWCF = smaller_region_SWCF_hist.sel(lat=slice(-40,-20), lon=slice(260,280)).rolling(time=window_size*12, center=True).mean()

        # Append to lists
        results['all_SEP_TAUX_40_30'].append(SEP_TAUX_40_30)
        results['all_SEP_TAUX_30_20'].append(SEP_TAUX_30_20)
        results['all_SEP_TAUX'].append(SEP_TAUX)
        results['all_SEP_SWCF_40_30'].append(SEP_SWCF_40_30)
        results['all_SEP_SWCF_30_20'].append(SEP_SWCF_30_20)
        results['all_SEP_SWCF'].append(SEP_SWCF)
        
        # ======================================================================
        # Calculate spatial correlations between TAUX and SWCF
        # ======================================================================
        # Full spatial correlation over entire region and time
        correlate_TAUX_SWCF = xr.corr(smaller_region_TAUX_hist, 
                                     smaller_region_SWCF_hist, 
                                     dim='time')
        
        # Correlation in SEP region (-40 to -30° latitude)
        correlate_TAUX_SWCF_SEP_40_30 = xr.corr(
            smaller_region_TAUX_hist.sel(lat=slice(-40,-30), lon=slice(260,280)), 
            smaller_region_SWCF_hist.sel(lat=slice(-40,-30), lon=slice(260,280)), 
            dim=('lat','lon'))
        
        # Correlation in SEP region (-30 to -20° latitude)
        correlate_TAUX_SWCF_SEP_30_20 = xr.corr(
            smaller_region_TAUX_hist.sel(lat=slice(-30,-20), lon=slice(260,280)), 
            smaller_region_SWCF_hist.sel(lat=slice(-30,-20), lon=slice(260,280)), 
            dim=('lat','lon'))

        # ======================================================================
        # Calculate rolling mean correlations (10-year window)
        # ======================================================================
        correlate_TAUX_SWCF_SEP_30_20_rolling_mean = correlate_TAUX_SWCF_SEP_30_20.rolling(time=window_size*12, center=True).mean()
        correlate_TAUX_SWCF_SEP_40_30_rolling_mean = correlate_TAUX_SWCF_SEP_40_30.rolling(time=window_size*12, center=True).mean()

        # ======================================================================
        # Calculate deseasonalized anomalies and their correlations
        # ======================================================================
        rm_window_size = 30  # 30-year window for climatology
        
        # Calculate rolling mean and deseasonalize SWCF
        SEP_SWCF_rolling_mean = SEP_SWCF.rolling(time=rm_window_size*12, center=True).mean()
        swcf_climatology = SEP_SWCF_rolling_mean.groupby('time.month').mean(dim='time')
        swcf_deseasonalized = SEP_SWCF_rolling_mean.groupby('time.month') - swcf_climatology
        
        # Calculate rolling mean and deseasonalize TAUX
        smaller_region_TAUX_hist_rolling_mean = smaller_region_TAUX_hist.rolling(time=rm_window_size*12, center=True).mean()
        taux_climatology = smaller_region_TAUX_hist_rolling_mean.groupby('time.month').mean(dim='time')
        SEP_TAUX_deseasonalized = smaller_region_TAUX_hist_rolling_mean.groupby('time.month') - taux_climatology
        
        # Calculate anomalies (residual after removing rolling mean and seasonal cycle)
        sep_swcf_anomalies = SEP_SWCF - SEP_SWCF_rolling_mean - swcf_deseasonalized
        taux_anomalies = smaller_region_TAUX_hist - smaller_region_TAUX_hist_rolling_mean - SEP_TAUX_deseasonalized

        # Correlation of anomalies
        correlate_TAUX_SEP_SWCF_anomalies = xr.corr(
            taux_anomalies, 
            sep_swcf_anomalies.mean(dim=('lat','lon')), 
            dim='time')

        # Correlation of 30-year rolling means
        correlate_TAUX_SEP_SWCF_rm30 = xr.corr(
            smaller_region_TAUX_hist_rolling_mean, 
            SEP_SWCF_rolling_mean.mean(dim=('lat','lon')), 
            dim='time')
        
        # ======================================================================
        # Append results to lists
        # ======================================================================
        results['all_correlate_TAUX_SWCF'].append(correlate_TAUX_SWCF)
        results['all_correlate_TAUX_SWCF_SEP_40_30'].append(correlate_TAUX_SWCF_SEP_40_30)
        results['all_correlate_TAUX_SWCF_SEP_30_20'].append(correlate_TAUX_SWCF_SEP_30_20)
        results['all_correlate_TAUX_SWCF_SEP_30_20_rolling_mean'].append(correlate_TAUX_SWCF_SEP_30_20_rolling_mean)
        results['all_correlate_TAUX_SWCF_SEP_40_30_rolling_mean'].append(correlate_TAUX_SWCF_SEP_40_30_rolling_mean)
        results['all_correlate_TAUX_SEP_SWCF_anomalies'].append(correlate_TAUX_SEP_SWCF_anomalies)
        results['all_correlate_TAUX_SEP_SWCF_rm30'].append(correlate_TAUX_SEP_SWCF_rm30)

    return results

