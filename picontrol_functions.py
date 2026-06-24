import numpy as np
from scipy.stats import pearsonr, linregress
from scipy.signal import find_peaks, coherence
import matplotlib.pyplot as plt
import os
import xarray as xr
import glob

import numpy as np
from scipy import fft, signal
from scipy.stats import chi2, t

def spectra_coherence(x, y, scale=12, alpha95=0.05, alpha99=0.01):
    # segment the data with 50% overlap
    p = len(x) // 20
    xx = buffer_with_overlap(x, p)
    yy = buffer_with_overlap(y, p)
    
    # frequency
    freq = np.arange(0, p/2 + 1) / p * scale
    df = scale / p
    
    # FFT the data and apply a Hanning window
    window = np.hanning(p)[:, np.newaxis]
    fxx = fft.fft(signal.detrend(xx, axis=0) * window)
    fyy = fft.fft(signal.detrend(yy, axis=0) * window)
    
    n = p // 2 + 1
    
    # create power spectra without correct normalizations (will cancel for coherence)
    sxx = np.abs(fxx[:n, :]) ** 2
    syy = np.abs(fyy[:n, :]) ** 2
    
    # error bars will be same for both data sets on spectra
    nu = 36/19 * sxx.shape[1]
    err_high = nu / chi2.ppf(0.05/2, nu)
    err_low = nu / chi2.ppf(1 - 0.05/2, nu)
    
    # coherence and phase
    sxy = np.conj(fxx[:n, :]) * fyy[:n, :]  # cross-spectrum
    coher = (np.abs(np.mean(sxy, axis=1)) ** 2) / (np.mean(sxx, axis=1) * np.mean(syy, axis=1))
    phase = np.arctan2(-np.imag(np.mean(sxy, axis=1)), np.real(np.mean(sxy, axis=1))) * 180 / np.pi  # degrees
    
    # correctly normalize the spectra
    sxx = sxx * (8/3) / (p**2) / df
    sxx[1:, :] *= 2
    syy = syy * (8/3) / (p**2) / df
    syy[1:, :] *= 2
    
    # coherence threshold
    nd = 18/19 * sxx.shape[1]  # equivalent number of segments
    gamma_threshold95 = np.sqrt(1 - alpha95 ** (1/(nd - 1)))
    gamma_threshold99 = np.sqrt(1 - alpha99 ** (1/(nd - 1)))
    
    # find f above threshold
    pknum95 = np.sum(coher > gamma_threshold95)  # number of points above threshold
    pknum99 = np.sum(coher > gamma_threshold99)
    srt = np.sort(coher)[::-1]
    
    f_idx = np.full(pknum99, np.nan)
    sig_f = np.full(pknum99, np.nan)
    phi_f = np.full(pknum99, np.nan)
    
    for ii in range(pknum99):
        f_idx[ii] = np.where(coher == srt[ii])[0][0]  # index of peak
        sig_f[ii] = freq[int(f_idx[ii])]  # frequency of peak
        phi_f[ii] = phase[int(f_idx[ii])]  # phase of peak
    
    # phase uncertainty
    alph = 0.975
    delta_phi = np.arcsin(t.ppf(alph, 2*nd) * np.sqrt((1 - gamma_threshold99**2) / 
                     (2*nd*gamma_threshold99**2))) * 180 / np.pi
    dphivec = np.full(len(phase), delta_phi)
    
    return {
        'freq': freq,
        'sxx': sxx,
        'syy': syy,
        'coher': coher,
        'phase': phase,
        'gamma_threshold95': gamma_threshold95,
        'gamma_threshold99': gamma_threshold99,
        'sig_f': sig_f,
        'phi_f': phi_f,
        'dphivec': dphivec,
        'err_high': err_high,
        'err_low': err_low
    }

def buffer_with_overlap(data, segment_size):
    """Segment data with 50% overlap, similar to MATLAB's buffer function"""
    step = segment_size // 2
    n_segments = (len(data) - segment_size) // step + 1
    segments = np.zeros((segment_size, n_segments))
    
    for i in range(n_segments):
        start = i * step
        segments[:, i] = data[start:start + segment_size]
    
    return segments
    
def correlation_fft_coherence_analysis_plots(var1, var2):
    years_10, corr_vals_10 = rolling_correlation(
    x=var1.data, y=var2.data, window=12*10, step=step_size,)
    years_30, corr_vals_30 = rolling_correlation(
        x=var1.data, y=var2.data, window=12*30, step=step_size,)

    var2_rolling = var2.rolling(time=12).mean()
    var1_rolling = var1.rolling(time=12).mean()
    
    # Calculate correlation (dropping NaN values that might be in rolling mean)
    valid_idx = ~np.isnan(var1_rolling) & ~np.isnan(var2_rolling)
    corr_coef, p_value = pearsonr(var2[valid_idx], var1[valid_idx])
    print('********12***********')
    print(corr_coef)
    print(p_value)

    var2_rolling = var2.rolling(time=1).mean()
    var1_rolling = var1.rolling(time=1).mean()
 
    # Calculate correlation (dropping NaN values that might be in rolling mean)
    valid_idx = ~np.isnan(var2_rolling) & ~np.isnan(var1_rolling)
    corr_coef, p_value = pearsonr(var2[valid_idx], var1[valid_idx])
    print('********1***********')
    print(corr_coef)
    print(p_value)

    plt.figure(figsize=(16, 3))
    ax1 = plt.gca()
    line1, = ax1.plot(var2, color='green')
    ax1.set_xlim(-50, 2050)
    ax1.tick_params(axis='y', labelcolor='green')
    ax2 = ax1.twinx()
    line2, = ax2.plot(var1.rolling(time=12).mean(), color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    plt.show()
    
    plt.figure(figsize=(16, 3))
    plt.xlim(-50, 2050)
    plt.axhline(y=0, c='gray', linestyle='dashed')
    plt.plot(years_10, corr_vals_10, c='green', alpha=0.8, label='10 year')
    plt.plot(years_30, corr_vals_30, c='m', alpha=0.8, label='30 year')
    plt.legend()
    plt.show()
    ts_zero_mean, _, power, freqs, periods, positive_power = compute_fft(
        var1.values, 
        sampling_interval=1/12)
    plot_power_spectrum(periods, positive_power)
    peaks, _ = find_peaks(positive_power, prominence=np.std(positive_power)*25)  
    peaks_linear = periods[peaks]
    
    ts_zero_mean, _, power, freqs, periods, positive_power = compute_fft(
        var2.dropna(dim='time').values, 
        sampling_interval=1/12)
    plot_power_spectrum(periods, positive_power)
    peaks, _ = find_peaks(positive_power, prominence=np.std(positive_power)*25)  
    peaks_linear = periods[peaks]

    periods, coh, peaks, significant_periods = calculate_coherence(data1 = var1, data2 = var2)
    
    plt.figure(figsize=(10, 4))
    plt.plot(periods, coh, 'b-', label='Coherence', alpha=0.5)
    plt.scatter(periods[peaks], coh[peaks], color='red', label=f'Peaks: {significant_periods.round(1)} yrs')
    plt.xlabel('Period (years)')
    plt.ylabel('Coherence (0-1)')
    plt.title('Nino34 vs. SWCFa Coherence (Periods ≥1 Year)')
    plt.axhline(0.5, color='gray', ls='--', label='Threshold (0.5)')
    plt.xlim(0, 40) 
    plt.legend()
    plt.grid()
    plt.show()
    
    print("Significant periods ≥1 year (years):", significant_periods)
    
def calculate_coherence(data1, data2):
    data1_vals = data1.dropna('time').values
    data2_vals = data2.dropna('time').values
    min_len = min(len(data1_vals), len(data2_vals))
    data1_vals, data2_vals = data1[:min_len], data2_vals[:min_len]
    
    # Sampling frequency (monthly → 12/year)
    fs = 12  
    
    # Compute coherence
    freqs, coh = coherence(
        data1_vals,
        data2_vals,
        fs=fs,
        nperseg=min(1024*4, len(data1)),  # High resolution
        detrend='linear'
    )
    
    # Convert frequency to period (years)
    periods = 1 / freqs  
    
    # --- Remove periods < 1 year ---
    mask = periods >= 1  # Keep only periods ≥1 year
    periods = periods[mask]
    coh = coh[mask]

    # Find significant peaks (prominence ≥ 0.2)
    peaks, _ = find_peaks(coh, prominence=0.2)  
    significant_periods = periods[peaks]

    return periods, coh, peaks, significant_periods
    
def rolling_correlation(x, y, window=600, step=1, min_valid=100, fs=12):
    """
    Compute and plot rolling correlation between two time series.

    Parameters
    ----------
    x, y : array-like
        Input 1D arrays of equal length (or y can be longer and will be sliced).
    window : int
        Window size in time steps (e.g., 600 for 50 years if monthly).
    step : int
        Step size between windows.
    min_valid : int
        Minimum number of valid (non-NaN) values to compute correlation.
    fs : int
        Sampling frequency (e.g., 12 for monthly data).
    label : str
        Label for plot title.

    Returns
    -------
    years : np.ndarray
        Array of midpoints (in years) for each rolling window.
    rolling_corr : np.ndarray
        Array of rolling correlation values.
    """
    x = np.asarray(x)
    y = np.asarray(y[:len(x)])

    rolling_corr = []
    for i in range(0, len(x) - window + 1, step):
        x_window = x[i:i+window]
        y_window = y[i:i+window]
        mask = ~np.isnan(x_window) & ~np.isnan(y_window)
        if np.sum(mask) > min_valid:
            corr = np.corrcoef(x_window[mask], y_window[mask])[0, 1]
        else:
            corr = np.nan
        rolling_corr.append(corr)

    rolling_corr = np.array(rolling_corr)
    years = (np.arange(0, len(rolling_corr)) * step + window // 2) / fs  # midpoint in years

    return years, rolling_corr

def calculate_detrended(transport_latX):
    """Calculate properly centered detrended anomalies using:
    1) Linear detrending
    2) 100-year rolling mean detrending
    Returns anomalies centered around 0.
    """
    # Convert time to decimal years for linear regression
    time_vals = transport_latX.time.dt.year + transport_latX.time.dt.month/12
    
    # --- 1. Calculate Climatology ---
    climatology = transport_latX.groupby("time.month").mean("time")
    
    # --- 2. Remove Climatology ---
    anomalies = transport_latX.groupby("time.month") - climatology
    
    # --- 3a. Linear Detrending ---
    slope, intercept = linregress(time_vals, anomalies.values)[:2]
    trend_component = intercept + slope * time_vals
    detrended_linear = anomalies - trend_component
    
    # --- 3b. 100-year Rolling Mean Detrending ---
    rolling_mean = anomalies.rolling(time=12*100, center=True, min_periods=1).mean()
    detrended_100rm = anomalies - rolling_mean
    
    # Ensure mean is exactly 0 (numerical stability)
    detrended_linear = detrended_linear - detrended_linear.mean()
    detrended_100rm = detrended_100rm - detrended_100rm.mean()
    
    return detrended_linear, detrended_100rm

def transport_at_lat(var_name, wbc_bound_nlon_indx):
    file_pattern_0_9 = f"/glade/derecho/scratch/cassiacai/picontrol_transport_Sv_{var_name}_[0-9].nc"
    file_pattern_10_16 = f"/glade/derecho/scratch/cassiacai/picontrol_transport_Sv_{var_name}_1[0-9].nc"
    
    # Get all matching files (0-16)
    files_0_9 = glob.glob(file_pattern_0_9)
    files_10_16 = glob.glob(file_pattern_10_16)
    all_files = sorted(files_0_9 + files_10_16)  # Combine and sort
    
    # Open all files as a single dataset
    ds = xr.open_mfdataset(
        all_files,  # Use the combined list
        combine='by_coords',  # Concatenate along time if coords align
        parallel=True
    )

    transport_latX = ds[var_name].compute()
    
    total_transport_latX = transport_latX.dropna(dim='nlon').integrate('ULONG')
    int_transport_latX = transport_latX[:, wbc_bound_nlon_indx:].dropna(dim='nlon').integrate('ULONG')
    wbc_transport_latX = transport_latX[:, :wbc_bound_nlon_indx].dropna(dim='nlon').integrate('ULONG')

    transport_latX_climatology = transport_latX.groupby('time.month').mean(dim='time')
    transport_latX_anomalies = transport_latX.groupby("time.month") - transport_latX_climatology

    total_transport_anom = transport_latX_anomalies.dropna(dim='nlon').integrate('ULONG')
    int_transport_anom = transport_latX_anomalies[:, wbc_bound_nlon_indx:].dropna(dim='nlon').integrate('ULONG')
    wbc_transport_anom = transport_latX_anomalies[:, :wbc_bound_nlon_indx].dropna(dim='nlon').integrate('ULONG')

    total_transport_latX_anomalies_linear, total_transport_latX_anomalies_rm100 = calculate_detrended(total_transport_latX)
    int_transport_latX_anomalies_linear, int_transport_latX_anomalies_rm100 = calculate_detrended(int_transport_latX)
    wbc_transport_latX_anomalies_linear, wbc_transport_latX_anomalies_rm100 = calculate_detrended(wbc_transport_latX)
   
    return total_transport_latX, int_transport_latX, wbc_transport_latX, total_transport_anom, int_transport_anom, wbc_transport_anom, total_transport_latX_anomalies_linear, int_transport_latX_anomalies_linear, wbc_transport_latX_anomalies_linear

def compute_fft(time_series, sampling_interval=1/12):  # Default: monthly data (d=1/12)
    n = len(time_series)
    ts_zero_mean = time_series - np.mean(time_series)  # Remove mean
    fft_values = np.fft.fft(ts_zero_mean)
    power = np.abs(fft_values)**2 / n  # Variance-preserving normalization
    freqs = np.fft.fftfreq(n, d=sampling_interval)  # Units: cycles/year
    periods = 1 / freqs[1:n//2]  # Exclude DC component (freq=0)
    positive_power = power[1:n//2]
    return ts_zero_mean, fft_values, power, freqs, periods, positive_power

def plot_power_spectrum(periods, positive_power):
    plt.figure(figsize=(12, 3))
    plt.plot(periods, positive_power, 'b-', label='Power spectrum')
    plt.xlabel('Period (years)', fontsize=12)
    plt.ylabel('Normalized Power', fontsize=12)
    plt.xscale('log')
    plt.grid(True, which="both", alpha=0.3)
    
    # Dynamic prominence (adjust multiplier as needed)
    peaks, _ = find_peaks(positive_power, prominence=np.std(positive_power)*10)  # 
    
    # Annotate peaks
    for idx in peaks:
        period = periods[idx]
        power_val = positive_power[idx]
        plt.annotate(
            f'{period:.0f}', 
            xy=(period, power_val),
            xytext=(10, 15), 
            textcoords='offset points',
            arrowprops=dict(arrowstyle="->", color='k'),
            bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.3)
        )
    
    # Mark reference periods (optional)
    for p in [2, 5, 10, 20, 50, 100]:
        if p <= periods.max():
            plt.axvline(p, color='r', linestyle=':', alpha=0.3)
            plt.text(p, max(positive_power)*0.05, f'{p}y', ha='center', color='r')
    
    plt.tight_layout()
    plt.show()
    
def load_var_data(var, directory, index):
    all_files = os.listdir(directory)
    var_files = [file for file in all_files if f'.{var}.' in file]
    sorted_var_files = sorted(var_files, key=lambda x: int(x.split('.')[-2].split('-')[0]))
    sorted_var_files_with_dir = [os.path.join(directory, file) for file in sorted_var_files]
    return xr.open_dataset(sorted_var_files_with_dir[index])

def calculate_power_freq(data):
    fft_result = np.fft.fft(data, axis=0)
    power = np.abs(fft_result)**2  
    
    n_time = len(data.time)
    freqs = np.fft.fftfreq(n_time, d=1/12)  
    ds_power = xr.Dataset(
        {
            "power": (("freq", "nlat", "nlon"), power),
        },
        coords={
            "freq": freqs,
            "nlat": data.nlat,
            "nlon": data.nlon,
        },
    )
    positive_freqs = freqs >= 0
    ds_power = ds_power.isel(freq=positive_freqs)

    dominant_periods = xr.apply_ufunc(
        find_dominant_period,
        ds_power.power,
        ds_power.freq,
        input_core_dims=[["freq"], ["freq"]],
        vectorize=True
    )
    
    return freqs, ds_power, dominant_periods
    
def calc_chunked_covariances_correlations(data1_ls, data2_ls, chunk_size):
    pearson_r, pearson_p = pearsonr(data1_ls, data2_ls)
    print(f"Pearson's r = {pearson_r:.3f}, p-value = {pearson_p:.3g}")
    
    chunk_size = 50  # Adjust based on your needs
    n_chunks = len(data1_ls) // chunk_size
    ######### COVARIANCES
    covariances = []
    for i in range(n_chunks):
        start = i * chunk_size
        end = start + chunk_size
        chunk_data1 = data1_ls[start:end]
        chunk_data2 = data2_ls[start:end]
        
        # Remove NaNs if present
        mask = ~np.isnan(chunk_data1) & ~np.isnan(chunk_data2)
        if np.sum(mask) > 1:  # Need at least 2 samples
            cov = np.cov(chunk_data1[mask], chunk_data2[mask])[0, 1]
            covariances.append(cov)
        else:
            covariances.append(np.nan)
    
    ######### CORRELATIONS
    correlations = []
    p_values = []
    for i in range(n_chunks):
        start = i * chunk_size
        end = start + chunk_size
        chunk_data1 = data1_ls[start:end]
        chunk_data2 = data2_ls[start:end]
        
        # Remove NaNs
        mask = ~np.isnan(chunk_data1) & ~np.isnan(chunk_data2)
        if np.sum(mask) > 2:  # Pearson requires ≥3 samples
            r, p = pearsonr(chunk_data1[mask], chunk_data2[mask])
            correlations.append(r)
            p_values.append(p)
        else:
            correlations.append(np.nan)
            p_values.append(np.nan)
    return n_chunks, covariances, correlations, p_values

def calc_linear_trend(data):
    time_num = data.__xarray_dataarray_variable__.time.dt.year
    slope, intercept, _, _, _ = linregress(time_num, data.__xarray_dataarray_variable__)
    trend_line = slope * time_num + intercept
    return time_num, slope, trend_line

def calc_coherence(data1, data2):
    freq_coherence, coherence_val = coherence(
    data1.__xarray_dataarray_variable__.data, 
    data2.__xarray_dataarray_variable__.data,
    fs=1.0,
    nperseg=min(128, len(data1.__xarray_dataarray_variable__)))  # Adjust segment length

    # Filter out NaN/inf (if any)
    valid_mask = np.isfinite(coherence_val)
    freq_coherence = freq_coherence[valid_mask]
    coherence_val = coherence_val[valid_mask]
    return freq_coherence, coherence_val