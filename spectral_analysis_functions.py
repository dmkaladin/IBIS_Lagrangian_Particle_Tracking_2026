import numpy as np
from scipy import fft, signal
from scipy.stats import chi2, t
import xarray as xr

def buffer_with_overlap(data, segment_size):
    step = segment_size // 2
    n_segments = (len(data) - segment_size) // step + 1
    segments = np.zeros((segment_size, n_segments))
    for i in range(n_segments):
        start = i * step
        segments[:, i] = data[start:start + segment_size]
    return segments

def spectral_coherence_analysis(x, y, scale=12, alpha95=0.05, alpha99=0.01, segment_frac=1/32):
    """
    Computes magnitude-squared coherence and phase between two time series x and y.

    Parameters:
        x, y: 1D arrays of the same length
        scale: samples per year (e.g., 12 for monthly)
        alpha95, alpha99: significance levels
        segment_frac: fraction of data length used as segment length

    Returns:
        dict containing:
            freq: frequency in cycles/year
            period: 1/freq (years)
            coher: coherence values
            phase: phase spectrum (degrees)
            lag: phase lag (years)
            sig_f: significant frequencies (cycles/year)
            sig_p: significant periods (years)
            phi_f: phase at significant frequencies (degrees)
            lag_f: phase lag at significant frequencies (years)
            gamma_threshold95, gamma_threshold99: significance thresholds
            dphivec: phase uncertainty (degrees)
            sxx, syy: power spectra (normalized)
    """
    p = int(len(x) * segment_frac)
    xx = buffer_with_overlap(x, p)
    yy = buffer_with_overlap(y, p)

    freq = np.arange(0, p//2 + 1) / p * scale
    df = scale / p
    window = np.hanning(p)[:, np.newaxis]
    fxx = fft.fft(signal.detrend(xx, axis=0) * window, axis=0)
    fyy = fft.fft(signal.detrend(yy, axis=0) * window, axis=0)

    n = p // 2 + 1
    sxx = np.abs(fxx[:n, :]) ** 2
    syy = np.abs(fyy[:n, :]) ** 2
    sxy = np.conj(fxx[:n, :]) * fyy[:n, :]

    eps = 1e-10
    coher = (np.abs(np.mean(sxy, axis=1)) ** 2) / (np.mean(sxx, axis=1) * np.mean(syy, axis=1) + eps)
    phase = np.arctan2(-np.imag(np.mean(sxy, axis=1)), np.real(np.mean(sxy, axis=1))) * 180 / np.pi

    # normalize spectra
    sxx = sxx * (8/3) / (p**2) / df
    sxx[1:, :] *= 2
    syy = syy * (8/3) / (p**2) / df
    syy[1:, :] *= 2

    # significance thresholds
    nd = 18/19 * sxx.shape[1]
    gamma_threshold95 = np.sqrt(1 - alpha95 ** (1 / (nd - 1)))
    gamma_threshold99 = np.sqrt(1 - alpha99 ** (1 / (nd - 1)))

    pknum99 = np.sum(coher > gamma_threshold99)
    srt = np.sort(coher)[::-1]

    # use np.argsort for robust peak indexing
    sorted_idxs = np.argsort(coher)[::-1][:pknum99]
    sig_f = freq[sorted_idxs]
    phi_f = phase[sorted_idxs]
    lag_f = phi_f / 360 / sig_f

    # phase uncertainty
    alph = 0.975
    delta_phi = np.arcsin(
        t.ppf(alph, 2*nd) * np.sqrt((1 - gamma_threshold99**2) / (2*nd * gamma_threshold99**2))
    ) * 180 / np.pi
    dphivec = np.full(len(phase), delta_phi)

    return {
        'freq': freq,
        'period': 1 / freq,
        'coher': coher,
        'phase': phase,
        'lag': phase / 360 / freq,
        'sig_f': sig_f,
        'sig_p': 1 / sig_f,
        'phi_f': phi_f,
        'lag_f': lag_f,
        'gamma_threshold95': gamma_threshold95,
        'gamma_threshold99': gamma_threshold99,
        'dphivec': dphivec,
        'sxx': sxx,
        'syy': syy,
    }

def plot_spectral_coherence(results, label1='9S', label2='9N'):
    freq = results['freq']
    period = results['period']
    sxx = results['sxx']
    syy = results['syy']
    coher = results['coher']
    phase = results['phase']
    dphivec = results['dphivec']
    gamma_threshold95 = results['gamma_threshold95']
    gamma_threshold99 = results['gamma_threshold99']
    sig_f = results['sig_f']
    phi_f = results['phi_f']
    lag_f = results['lag_f']
    
    # # ---------------------
    # # Plot 1: Power Spectra
    # plt.figure(figsize=(8, 3))
    # plt.plot(freq, np.mean(sxx, axis=1), label=label1, color='tab:blue')
    # plt.plot(freq, np.mean(syy, axis=1), label=label2, color='tab:orange')
    # plt.xlabel('Frequency (cycles/year)')
    # plt.ylabel('Power Spectral Density')
    # plt.title('Power Spectra')
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()

    # ---------------------
    # Plot 2: Coherence with Thresholds
    plt.figure(figsize=(8, 3))
    plt.plot(freq, coher, label='Coherence', color='black')
    plt.axhline(gamma_threshold95, color='red', linestyle='--', label='95% Threshold')
    plt.axhline(gamma_threshold99, color='blue', linestyle='--', label='99% Threshold')
    plt.plot(sig_f, coher[np.searchsorted(freq, sig_f)], 'X', color='darkgreen', label='Sig. Peaks (99%)')
    plt.xlabel('Frequency (cycles/year)')
    plt.ylabel('Coherence')
    plt.title('Magnitude-Squared Coherence')
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ---------------------
    # Plot 3: Phase Spectrum with Uncertainty
    plt.figure(figsize=(8, 3))
    plt.plot(freq, phase, label='Phase (deg)', color='purple')
    plt.fill_between(freq, phase - dphivec, phase + dphivec, alpha=0.3, color='purple', label='±Δϕ')
    plt.axhline(0, color='gray', linestyle='--')
    plt.xlabel('Frequency (cycles/year)')
    plt.ylabel('Phase (degrees)')
    plt.title('Phase Spectrum')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ---------------------
    # Plot 4: Phase Lag vs. Period (Scatter)
    periods = 1 / sig_f
    lags = lag_f

    plt.figure(figsize=(8, 3))
    plt.scatter(periods, lags, c='blue', s=60, alpha=0.6, label=f'{label1} vs. {label2}')
    plt.axhline(0, color='black', linestyle=':', label='Zero Lag')
    plt.xlabel('Period (years)', fontsize=12)
    plt.ylabel('Lag (years)', fontsize=12)
    plt.title('Phase Lag at Significant Frequencies', fontsize=14)
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.show()

def detrend_gridpoint(da, time_coord='time'):
    time_decimal = da[time_coord].dt.year + da[time_coord].dt.month / 12
    
    def _linregress(y):
        mask = ~np.isnan(y)
        if np.sum(mask) > 1:
            slope, intercept = np.polyfit(time_decimal[mask], y[mask], 1)
            return intercept + slope * time_decimal
        else:
            return np.full_like(y, np.nan)
    
    # Apply to all grid points
    detrended = xr.apply_ufunc(
        _linregress,
        da,
        input_core_dims=[[time_coord]],
        output_core_dims=[[time_coord]],
        vectorize=True,
        dask='parallelized',
        output_dtypes=[float]
    )
    return da - detrended

def bandpass_filter_xr(da, lowcut, highcut, fs=1.0, order=4):
    """Apply a bandpass filter to an xarray DataArray along 'time' dimension."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')

    # Apply filter along time axis for each grid point
    def _filter_1d(x):
        return filtfilt(b, a, x)

    return xr.apply_ufunc(
        _filter_1d,
        da,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[da.dtype],
    )

def create_region_mask(lon, lat, vertices):
    lon_grid, lat_grid = np.meshgrid(lon, lat)
        
    triangle_path = Path(vertices)
    mask = triangle_path.contains_points(np.column_stack([lon_grid.ravel(), 
                                                          lat_grid.ravel()]))
    mask = mask.reshape(lat_grid.shape)
    
    mask_xr = xr.DataArray(
        mask,
        dims=('lat', 'lon'),
        coords={'lat': lat, 'lon': lon}
    )
    return mask_xr

def find_max_lag(lagcorr_da):
    # Get lag where correlation is max (could also do abs if you want max magnitude)
    max_corr = lagcorr_da.max()
    max_lag = lagcorr_da.where(lagcorr_da == max_corr, drop=True).lag.values
    return max_lag, max_corr.values