'''
Meridonal Volume Transport and Convergence
'''
import xarray as xr
import numpy as np

import xarray as xr
import numpy as np

class MeridionalVolumeTransport:
    CONVERSION_FACTOR = (0.01 ** 3) / 1e6  # m^3/s to Sv 
    INDO_PAC_MASK = 2
    SUBTROPICAL_CELL_UPPER_DEPTH = 5   # vertical depth: 55m
    SUBTROPICAL_CELL_LOWER_DEPTH = 27  # vertical depth: 305m
    
    def __init__(self, v_vel: xr.Dataset, upper_lat: int, lower_lat: int, right_lon: int, left_lon: int):
        self.v_vel = v_vel
        self.upper_lat = upper_lat
        self.lower_lat = lower_lat
        self.right_lon = right_lon
        self.left_lon = left_lon

    def get_region_mask(self, lower_lat_idx, upper_lat_idx, lon_idx_min, lon_idx_max, mask, depth_min, depth_max):
        v_vel_region_masked = xr.where(
            self.v_vel.REGION_MASK == mask,
            self.v_vel.VVEL, np.nan).isel(
                z_t=slice(int(depth_min), int(depth_max)),  # Ensure integer slicing
                nlat=slice(int(lower_lat_idx), int(upper_lat_idx)),
                nlon=slice(int(lon_idx_min), int(lon_idx_max)))
        return v_vel_region_masked

    def calc_meridonal_volume_transport(self, lower_lat_idx=80, upper_lat_idx=338, 
                                          lon_idx_min=122, lon_idx_max=295, mask=INDO_PAC_MASK,
                                          depth_min=SUBTROPICAL_CELL_UPPER_DEPTH, 
                                          depth_max=SUBTROPICAL_CELL_LOWER_DEPTH,
                                          should_mask: bool = True):
            # Convert depth bounds to integers explicitly
            depth_min = int(depth_min)
            depth_max = int(depth_max)
            
            v_vel = self.get_region_mask(
                upper_lat_idx=int(upper_lat_idx), 
                lower_lat_idx=int(lower_lat_idx),
                lon_idx_max=int(lon_idx_max),
                lon_idx_min=int(lon_idx_min),
                mask=int(mask),
                depth_min=depth_min,
                depth_max=depth_max) if should_mask else self.v_vel.VVEL
            
            dxu_in_cm = self.v_vel.DXU.isel(
                nlat=slice(int(lower_lat_idx), int(upper_lat_idx)),
                nlon=slice(int(lon_idx_min), int(lon_idx_max)))
            dz_in_cm = self.v_vel.dz.isel(z_t=slice(depth_min, depth_max))
            
            transport = v_vel * dxu_in_cm * dz_in_cm
            integrated_transport = transport.sum(dim='z_t')
            transport_Sv = integrated_transport * self.CONVERSION_FACTOR
            return xr.where(transport_Sv != 0, transport_Sv, np.nan)
    
    def get_transport_across_lat(meridional_transport_Sv_nan, left_lon_idx, lat_idx):
        interior = meridional_transport_Sv_nan[left_lon_idx:,lat_idx,:].dropna(dim='nlon').integrate('ULONG')
        wbc = meridional_transport_Sv_nan[:left_lon_idx,lat_idx,:].dropna(dim='nlon').integrate('ULONG')
        total = meridional_transport_Sv_nan[:,lat_idx,:].dropna(dim='nlon').integrate('ULONG')
        return interior, wbc, total
        
    def calc_meridional_volume_convergence(
            self,
            meridional_transport_Sv_nan,
            lower_lat_idx,
            lower_lat_left_lon_idx,
            upper_lat_idx,
            upper_lat_left_lon_idx,
        ):
        transport_across_upper_lat = self.get_transport_across_lat(
            meridional_transport_Sv_nan, upper_lat_left_lon_idx, 
            upper_lat_idx)
        transport_across_lower_lat = self.get_transport_across_lat(
            meridional_transport_Sv_nan, lower_lat_left_lon_idx, 
            lower_lat_idx)
        return transport_across_upper_lat - transport_across_lower_lat