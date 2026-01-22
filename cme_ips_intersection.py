"""
CME-IPS Intersection Analysis

This script analyzes intersections between Coronal Mass Ejections (CME) and
Interplanetary Scintillation (IPS) lines of sight. It processes data for all
available months and both East and West elongations, outputting results to
separate text files for each month and direction.
"""

# Standard library imports
import os
import warnings
from enum import IntEnum
from typing import Tuple, List, Optional

# Third-party imports
import numpy as np
import pandas as pd
import tqdm
import astropy.units as u
from scipy.integrate import solve_ivp
from astropy.coordinates import (
    SkyCoord, get_sun, GCRS, get_body_barycentric, 
    get_body_barycentric_posvel, Distance
)
from astropy.cosmology import Planck18 as cosmo
from astropy.time import Time, TimezoneInfo
from astroquery.simbad import Simbad
from astropy.table import Table

# Local imports
import config

warnings.filterwarnings("ignore")

# ==============================================================================
# Data Loading
# ==============================================================================

data_table = Table.read(config.IPS_CATALOG_FILE, format='fits')

# ==============================================================================
# Coordinate and Astronomical Utility Functions
# ==============================================================================

def get_coords_from_simbad(source_name, verbose=False):
    """
    Query SIMBAD for source coordinates AND redshift (mandatory).
    Returns a SkyCoord with distance computed from:
        Distance(z=redshift, cosmology=Planck18)

    Raises ValueError if coordinates or redshift cannot be determined.
    """

    sim = Simbad()
    # request RA/DEC + redshift
    try:
        sim.add_votable_fields('ra(d)', 'dec(d)', 'rvz_redshift')
    except Exception:
        pass

    result = sim.query_object(source_name)

    if verbose:
        print("SIMBAD query result:", result)
        if result is not None:
            print("Columns:", result.colnames)

    if result is None:
        raise ValueError(f"No SIMBAD entry for '{source_name}'.")

    # ===== Extract mandatory redshift =====
    redshift = None
    for col in result.colnames:
        if col.lower() == "rvz_redshift":
            try:
                redshift = float(result[col][0])
            except Exception:
                redshift = None
            break

    if redshift is None:
        raise ValueError(
            f"SIMBAD has no usable redshift for '{source_name}' "
            f"(expected rvz_redshift / RVZ_RED_SHIFT)."
        )

    # Distance from z, using Planck18 cosmology
    dist = Distance(z=redshift, cosmology=cosmo)

    # convenience wrapper
    def return_coord(ra, dec):
        return SkyCoord(ra=ra, dec=dec, frame="icrs", distance=dist)

    # ===== Extract coordinates =====

    # 1) numeric deg columns
    if "RA_d" in result.colnames and "DEC_d" in result.colnames:
        try:
            ra = float(result["RA_d"][0]) * u.deg
            dec = float(result["DEC_d"][0]) * u.deg
            return return_coord(ra, dec)
        except Exception as e:
            if verbose:
                print("Failed RA_d/DEC_d:", e)

    # 2) string RA, DEC
    if "RA" in result.colnames and "DEC" in result.colnames:
        ra_str = result["RA"][0]
        dec_str = result["DEC"][0]
        try:
            return return_coord(ra_str, dec_str)
        except Exception:
            try:
                return return_coord(f"{ra_str} {dec_str}", None)
            except Exception as e:
                if verbose:
                    print("Failed RA/DEC strings:", e)

    # 3) generic RA* / DEC*
    ra_col, dec_col = None, None
    for col in result.colnames:
        if col.lower().startswith("ra"):
            ra_col = col
        if col.lower().startswith("dec"):
            dec_col = col

    if ra_col and dec_col:
        ra_val = result[ra_col][0]
        dec_val = result[dec_col][0]
        try:
            return return_coord(float(ra_val) * u.deg, float(dec_val) * u.deg)
        except Exception:
            try:
                return return_coord(ra_val, dec_val)
            except Exception as e:
                if verbose:
                    print(f"Failed generic RA/DEC ({ra_col},{dec_col}):", e)

    # If all failed
    raise ValueError(
        f"Could not determine coordinates for '{source_name}'. "
        f"Columns returned: {result.colnames}"
    )

def get_solar_elongation(source_name, mjd, coords=None):
    t = Time(mjd, format='mjd', scale='utc')

    src_coords_J2000 = coords if coords else get_coords_from_simbad(source_name.replace("_L","").replace("_CAL",""))
    
    src_coords_current = src_coords_J2000.transform_to(GCRS(obstime=t)) # Observed time and in GCRS frame
    sun_coords = get_sun(t)

    elong = sun_coords.separation(src_coords_current).deg

    # Compute RA difference in degrees
    dra = (src_coords_current.ra.deg - sun_coords.ra.deg + 360) % 360

    if dra < 180:
        side = +1   # source east of Sun
    else:
        side = -1   # source west of Sun

    return elong * side

def distance(a, b):
    """
    Calculate the Euclidean distance between two points.
    
    Parameters
    ----------
    a, b : array-like
        3D coordinates [x, y, z]
    
    Returns
    -------
    float
        Distance in the same units as input
    """
    return np.linalg.norm(a - b)

def getEarthCoordsICRS(mjd):
    """
    Get Earth's Cartesian coordinates in ICRS frame at given MJD.
    
    Parameters
    ----------
    mjd : float
        Modified Julian Date
    
    Returns
    -------
    SkyCoord
        Earth's position in ICRS frame
    """
    time = Time(mjd, format='mjd', scale='utc')
    earth = get_body_barycentric('earth', time)
    return SkyCoord(earth, frame='icrs', obstime=time)

def getPPointCoordsICRS(mjd, source_name, data_table):
    """
    Get the point P coordinates in ICRS frame at given MJD for a source.
    
    Point P is the point on the line of sight closest to the Sun.
    
    Parameters
    ----------
    mjd : float
        Modified Julian Date
    source_name : str
        Name of the source
    data_table : astropy.table.Table
        Table containing source information
    
    Returns
    -------
    SkyCoord
        P-point position in ICRS frame
    """
    time = Time(mjd, format='mjd', scale='utc')

    source_row = data_table[data_table['source_name'] == source_name][0]
    source_coords_icrs = SkyCoord(ra=source_row['ra']*u.deg, dec=source_row['dec']*u.deg, frame='icrs')
    elong = get_solar_elongation(source_name, mjd, source_coords_icrs) 

    source_coords_gcrs = source_coords_icrs.transform_to(GCRS(obstime=time))
    earth = getEarthCoordsICRS(mjd)
    sun = get_body_barycentric('sun', time)
    R = distance(earth.cartesian.xyz, sun.xyz)  # in AU

    p_coords = SkyCoord(
        ra=source_coords_gcrs.ra,
        dec=source_coords_gcrs.dec,
        distance=R * np.cos(np.deg2rad(elong)),
        frame='gcrs',
        obstime=time
    ).transform_to('icrs')
    
    return p_coords

def position_angle_to_cme_direction(position_angle, obs_time):
    """
    Convert position angle to CME propagation direction vector.
    
    This function implements a local coordinate system aligned with the Sun-Earth line,
    then rotates a vector around that axis by the position angle.
    
    Parameters
    ----------
    position_angle : float
        Position angle in degrees (0-360). Rotation around the Sun-Earth axis,
        counter-clockwise when viewed from Earth.
    obs_time : astropy.time.Time
        Observation time for calculating Earth and Sun positions
    
    Returns
    -------
    numpy.ndarray
        Normalized 3D direction vector [dx, dy, dz] in ICRS frame.
        This vector defines the CME propagation direction.
    """
    # Get Earth and Sun barycentric positions (yellow=Sun, blue=Earth in the reference code)
    earth_pos, _ = get_body_barycentric_posvel('earth', obs_time)
    sun_pos, _ = get_body_barycentric_posvel('sun', obs_time)
    
    # Calculate Sun-to-Earth vector (this is the blue_to_yellow in reference code)
    sun_to_earth = (earth_pos - sun_pos).xyz.to(u.AU).value
    sun_to_earth_normalized = sun_to_earth / np.linalg.norm(sun_to_earth)
    
    # Define local coordinate system aligned to Sun-Earth vector
    # Local X-axis (u_axis) is aligned with Sun-to-Earth direction
    u_axis = sun_to_earth_normalized
    
    # Choose helper vector to construct perpendicular axes
    # Use Global Z-axis (solar north) unless sun_to_earth is parallel to it
    helper = np.array([0, 0, 1])
    if np.abs(np.dot(u_axis, helper)) > 0.99:
        helper = np.array([0, 1, 0])
    
    # Local Y-axis (v_axis) perpendicular to both u_axis and helper
    v_temp = np.cross(helper, u_axis)
    v_axis = v_temp / np.linalg.norm(v_temp)
    
    # Local Z-axis (w_axis) completes the right-handed system
    w_axis = np.cross(u_axis, v_axis)
    
    # Rotate vector in local frame by position angle
    # Start with vector pointing along local Z-axis (w_axis)
    # Rotate around local X-axis (u_axis) by position angle
    alpha_rad = np.radians(position_angle)
    
    # Rotation matrix around local X-axis
    # Negative angle for counter-clockwise rotation when viewed from Earth
    rotation_matrix_x = np.array([
        [1, 0, 0],
        [0, np.cos(alpha_rad), -np.sin(alpha_rad)],
        [0, np.sin(alpha_rad), np.cos(alpha_rad)]
    ])
    
    # Vector in local frame (initially along local Z)
    v_local = np.array([0, 0, 1])
    
    # Rotate in local frame
    v_rotated_local = rotation_matrix_x @ v_local
    
    # Transform to global frame using basis matrix
    M = np.column_stack((u_axis, v_axis, w_axis))
    v_rotated_global = M @ v_rotated_local
    
    # Return normalized direction vector (already normalized from construction)
    return v_rotated_global

# ==============================================================================
# 3D Geometry Classes and Intersection Detection
# ==============================================================================

class IntersectionType(IntEnum):
    NONE = 0
    POINT = 1
    SEGMENT = 2
    RAY_POSITIVE = 3
    RAY_NEGATIVE = 4

class Vector3:
    """3D Vector representation"""
    def __init__(self, x: float, y: float, z: float):
        self.data = np.array([x, y, z], dtype=float)
    
    def __add__(self, other):
        result = Vector3(0, 0, 0)
        result.data = self.data + other.data
        return result
    
    def __sub__(self, other):
        result = Vector3(0, 0, 0)
        result.data = self.data - other.data
        return result
    
    def __mul__(self, scalar):
        result = Vector3(0, 0, 0)
        result.data = self.data * scalar
        return result
    
    def __rmul__(self, scalar):
        return self.__mul__(scalar)
    
    def __neg__(self):
        result = Vector3(0, 0, 0)
        result.data = -self.data
        return result

def dot(v1: Vector3, v2: Vector3) -> float:
    """Compute dot product of two vectors"""
    return np.dot(v1.data, v2.data)

def array_to_vector3(arr):
    """Convert numpy array to Vector3 object."""
    if isinstance(arr, Vector3):
        return arr
    return Vector3(arr[0], arr[1], arr[2])

class Line3:
    """3D Line representation"""
    def __init__(self, origin: Vector3, direction: Vector3):
        self.P = origin  # origin
        self.U = direction  # direction (not required to be unit length)

class Ray3:
    """3D Ray representation"""
    def __init__(self, origin: Vector3, direction: Vector3):
        self.P = origin
        self.U = direction

class Segment3:
    """3D Segment representation"""
    def __init__(self, p0: Vector3, p1: Vector3):
        self.p = [p0, p1]

class Cone3:
    """3D Cone representation"""
    def __init__(self, vertex: Vector3, axis_direction: Vector3, 
                 cos_angle_sqr: float, hmin: float, hmax: float, is_finite: bool):
        self.V = vertex  # vertex
        self.D = axis_direction  # axis direction (unit length)
        self.cosThetaSqr = cos_angle_sqr  # square of cos(angle)
        self.hmin = hmin  # minimum height
        self.hmax = hmax  # maximum height
        self.isFinite = is_finite  # whether cone is finite
    
    def height_in_range(self, h: float) -> bool:
        """Check if height is in valid range"""
        if self.isFinite:
            return self.hmin <= h <= self.hmax
        else:
            return h >= self.hmin

# ==============================================================================
# Intersection Helper Functions
# ==============================================================================

def find_intersection_interval(u0: float, u1: float, v0: float, v1: float) -> Tuple[int, List[float]]:
    """Find intersection of two 1D intervals"""
    overlap = [0.0, 0.0]
    
    if u1 < v0 or v1 < u0:
        num_valid = 0
    elif v0 < u1:
        if u0 < v1:
            overlap[0] = v0 if u0 < v0 else u0
            overlap[1] = v1 if u1 > v1 else u1
            if overlap[0] < overlap[1]:
                num_valid = 2
            else:
                num_valid = 1
        else:  # u0 == v1
            overlap[0] = u0
            overlap[1] = u0
            num_valid = 1
    else:  # u1 == v0
        overlap[0] = v0
        overlap[1] = v0
        num_valid = 1
    
    return num_valid, overlap

def find_intersection_half_infinite(u0: float, v0: float) -> Tuple[int, List[float]]:
    """Find intersection with half-infinite interval [v0, infinity)"""
    overlap = [0.0, 0.0]
    if u0 >= v0:
        overlap[0] = u0
        num_valid = 1
    else:
        overlap[0] = v0
        num_valid = 1
    return num_valid, overlap

def set_empty(t: List[float]) -> int:
    """Set result to empty intersection"""
    t[0] = float('inf')
    t[1] = float('inf')
    return IntersectionType.NONE

def set_point(t0: float, t: List[float]) -> int:
    """Set result to single point"""
    t[0] = t0
    t[1] = float('inf')
    return IntersectionType.POINT

def set_segment(t0: float, t1: float, t: List[float]) -> int:
    """Set result to segment"""
    t[0] = t0
    t[1] = t1
    return IntersectionType.SEGMENT

def set_ray_positive(t0: float, t: List[float]) -> int:
    """Set result to positive ray"""
    t[0] = t0
    t[1] = float('inf')
    return IntersectionType.RAY_POSITIVE

def set_ray_negative(t1: float, t: List[float]) -> int:
    """Set result to negative ray"""
    t[0] = float('inf')
    t[1] = t1
    return IntersectionType.RAY_NEGATIVE

def set_point_clamp(t0: float, h0: float, cone: Cone3, t: List[float]) -> int:
    """Set point with height clamping"""
    if cone.height_in_range(h0):
        return set_point(t0, t)
    else:
        return set_empty(t)

def set_segment_clamp(t0: float, t1: float, h0: float, h1: float, 
                      DdU: float, DdPmV: float, cone: Cone3, t: List[float]) -> int:
    """Set segment with height clamping"""
    if h1 > h0:
        if cone.isFinite:
            num_valid, overlap = find_intersection_interval(h0, h1, cone.hmin, cone.hmax)
        else:
            num_valid, overlap = find_intersection_half_infinite(h0, cone.hmin)
        
        if num_valid == 2:
            t0_new = (overlap[0] - DdPmV) / DdU
            t1_new = (overlap[1] - DdPmV) / DdU
            return set_segment(t0_new, t1_new, t)
        elif num_valid == 1:
            t0_new = (overlap[0] - DdPmV) / DdU
            return set_point(t0_new, t)
        else:
            return set_empty(t)
    else:  # h1 == h0
        if cone.height_in_range(h0):
            return set_segment(t0, t1, t)
        else:
            return set_empty(t)

def set_ray_clamp(h: float, DdU: float, DdPmV: float, cone: Cone3, t: List[float]) -> int:
    """Set ray with height clamping"""
    if cone.isFinite:
        num_valid, overlap = find_intersection_interval(cone.hmin, cone.hmax, h, float('inf'))
        
        if num_valid == 2:
            return set_segment((overlap[0] - DdPmV) / DdU, (overlap[1] - DdPmV) / DdU, t)
        elif num_valid == 1:
            return set_point((overlap[0] - DdPmV) / DdU, t)
        else:
            return set_empty(t)
    else:
        return set_ray_positive((max(cone.hmin, h) - DdPmV) / DdU, t)

def case_c2_not_zero_discr_neg(t: List[float]) -> int:
    """Case: quadratic has no real roots"""
    return set_empty(t)

def case_c2_not_zero_discr_pos(c1: float, c2: float, discr: float, 
                                DdU: float, DdPmV: float, cone: Cone3, t: List[float]) -> int:
    """Case: quadratic has two distinct real roots"""
    x = -c1 / c2
    y = 1.0 / c2 if c2 > 0 else -1.0 / c2
    t0 = x - y * np.sqrt(discr)
    t1 = x + y * np.sqrt(discr)
    h0 = t0 * DdU + DdPmV
    h1 = t1 * DdU + DdPmV
    
    if h0 >= 0:
        return set_segment_clamp(t0, t1, h0, h1, DdU, DdPmV, cone, t)
    elif h1 <= 0:
        return set_empty(t)
    else:  # h0 < 0 < h1
        return set_ray_clamp(h1, DdU, DdPmV, cone, t)

def case_c2_not_zero_discr_zero(c1: float, c2: float, UdU: float, UdPmV: float,
                                 DdU: float, DdPmV: float, cone: Cone3, t: List[float]) -> int:
    """Case: quadratic has one repeated root"""
    t_val = -c1 / c2
    
    if t_val * UdU + UdPmV == 0:
        if c2 < 0:
            h = 0.0
            return set_point_clamp(t_val, h, cone, t)
        else:
            h = 0.0
            return set_ray_clamp(h, DdU, DdPmV, cone, t)
    else:
        h = t_val * DdU + DdPmV
        if h >= 0:
            return set_point_clamp(t_val, h, cone, t)
        else:
            return set_empty(t)

def case_c2_zero_c1_not_zero(c0: float, c1: float, DdU: float, 
                              DdPmV: float, cone: Cone3, t: List[float]) -> int:
    """Case: c2 = 0, c1 != 0"""
    t_val = -c0 / (2 * c1)
    h = t_val * DdU + DdPmV
    
    if h > 0:
        return set_ray_clamp(h, DdU, DdPmV, cone, t)
    else:
        return set_empty(t)

def case_c2_zero_c1_zero(c0: float, UdU: float, UdPmV: float, 
                          DdU: float, DdPmV: float, cone: Cone3, t: List[float]) -> int:
    """Case: c2 = 0, c1 = 0"""
    if c0 != 0:
        return set_empty(t)
    else:
        t_val = -UdPmV / UdU
        h = t_val * DdU + DdPmV
        return set_ray_clamp(h, DdU, DdPmV, cone, t)

# ==============================================================================
# Core Intersection Query Functions
# ==============================================================================

def do_query_special(P: Vector3, U: Vector3, cone: Cone3, t: List[float]) -> int:
    """Core query logic assuming acute angle"""
    PmV = P - cone.V
    DdU = dot(cone.D, U)
    UdU = dot(U, U)
    DdPmV = dot(cone.D, PmV)
    UdPmV = dot(U, PmV)
    PmVdPmV = dot(PmV, PmV)
    
    c2 = DdU * DdU - cone.cosThetaSqr * UdU
    c1 = DdU * DdPmV - cone.cosThetaSqr * UdPmV
    c0 = DdPmV * DdPmV - cone.cosThetaSqr * PmVdPmV
    
    if c2 != 0:
        discr = c1 * c1 - c0 * c2
        if discr < 0:
            return case_c2_not_zero_discr_neg(t)
        elif discr > 0:
            return case_c2_not_zero_discr_pos(c1, c2, discr, DdU, DdPmV, cone, t)
        else:
            return case_c2_not_zero_discr_zero(c1, c2, UdU, UdPmV, DdU, DdPmV, cone, t)
    elif c1 != 0:
        return case_c2_zero_c1_not_zero(c0, c1, DdU, DdPmV, cone, t)
    else:
        return case_c2_zero_c1_zero(c0, UdU, UdPmV, DdU, DdPmV, cone, t)

def do_query(P: Vector3, U: Vector3, cone: Cone3, t: List[float]) -> int:
    """Main query dispatcher"""
    DdU = dot(cone.D, U)
    
    if DdU >= 0:
        intersection_type = do_query_special(P, U, cone, t)
    else:
        intersection_type = do_query_special(P, -U, cone, t)
        t[0] = -t[0]
        t[1] = -t[1]
        t[0], t[1] = t[1], t[0]
        
        if intersection_type == IntersectionType.RAY_POSITIVE:
            intersection_type = IntersectionType.RAY_NEGATIVE
    
    return intersection_type

def compute_points(intersection_type: int, origin: Vector3, direction: Vector3,
                   t: List[float], P: List[Optional[Vector3]]) -> None:
    """Compute intersection points from parameter values"""
    if intersection_type == IntersectionType.NONE:
        P[0] = None
        P[1] = None
    elif intersection_type == IntersectionType.POINT:
        P[0] = origin + t[0] * direction
        P[1] = None
    elif intersection_type == IntersectionType.SEGMENT:
        P[0] = origin + t[0] * direction
        P[1] = origin + t[1] * direction
    elif intersection_type == IntersectionType.RAY_POSITIVE:
        P[0] = origin + t[0] * direction
        P[1] = None
    elif intersection_type == IntersectionType.RAY_NEGATIVE:
        P[0] = None
        P[1] = origin + t[1] * direction

def find_intersection_line(line: Line3, cone: Cone3) -> Tuple[int, List[float], List[Optional[Vector3]]]:
    """Find intersection between a line and a cone"""
    t = [0.0, 0.0]
    P = [None, None]
    
    intersection_type = do_query(line.P, line.U, cone, t)
    compute_points(intersection_type, line.P, line.U, t, P)
    
    return intersection_type, t, P

def find_intersection_ray(ray: Ray3, cone: Cone3) -> Tuple[int, List[float], List[Optional[Vector3]]]:
    """Find intersection between a ray and a cone"""
    t = [0.0, 0.0]
    P = [None, None]
    
    # Execute line-cone query
    intersection_type = do_query(ray.P, ray.U, cone, t)
    
    # Clamp to ray interval [0, +infinity)
    if intersection_type == IntersectionType.POINT:
        if t[0] < 0:
            intersection_type = set_empty(t)
    elif intersection_type == IntersectionType.SEGMENT:
        if t[1] > 0:
            intersection_type = set_segment(max(t[0], 0), t[1], t)
        elif t[1] < 0:
            intersection_type = set_empty(t)
        else:  # t[1] == 0
            intersection_type = set_point(0, t)
    elif intersection_type == IntersectionType.RAY_POSITIVE:
        intersection_type = set_ray_positive(max(t[0], 0), t)
    elif intersection_type == IntersectionType.RAY_NEGATIVE:
        if t[1] > 0:
            intersection_type = set_segment(0, t[1], t)
        elif t[1] < 0:
            intersection_type = set_empty(t)
        else:  # t[1] == 0
            intersection_type = set_point(0, t)
    
    compute_points(intersection_type, ray.P, ray.U, t, P)
    return intersection_type, t, P

def find_intersection_segment(segment: Segment3, cone: Cone3) -> Tuple[int, List[float], List[Optional[Vector3]]]:
    """Find intersection between a segment and a cone"""
    t = [0.0, 0.0]
    P = [None, None]
    
    U = segment.p[1] - segment.p[0]
    intersection_type = do_query(segment.p[0], U, cone, t)
    
    # Clamp to segment interval [0, 1]
    if intersection_type == IntersectionType.POINT:
        if t[0] < 0 or t[0] > 1:
            intersection_type = set_empty(t)
    elif intersection_type == IntersectionType.SEGMENT:
        if t[1] < 0 or t[0] > 1:
            intersection_type = set_empty(t)
        else:
            t0 = max(0, t[0])
            t1 = min(1, t[1])
            if t0 < t1:
                intersection_type = set_segment(t0, t1, t)
            else:
                intersection_type = set_point(t0, t)
    elif intersection_type == IntersectionType.RAY_POSITIVE:
        if 1 < t[0]:
            intersection_type = set_empty(t)
        elif 1 > t[0]:
            intersection_type = set_segment(max(0, t[0]), 1, t)
        else:
            intersection_type = set_point(1, t)
    elif intersection_type == IntersectionType.RAY_NEGATIVE:
        if 0 > t[1]:
            intersection_type = set_empty(t)
        elif 0 < t[1]:
            intersection_type = set_segment(0, min(1, t[1]), t)
        else:
            intersection_type = set_point(0, t)
    
    compute_points(intersection_type, segment.p[0], U, t, P)
    return intersection_type, t, P

# ==============================================================================
# CME-IPS Intersection Analysis
# ==============================================================================

def checkIntersectionCMEIPS(cme_pa: float, cme_time: float, cme_da: float, hmax: float, ips_mjd: float, ips_source_name: str):
    """
    Check if a CME intersects the line of sight to an IPS source.
    
    Parameters
    ----------
    cme_pa : float
        Position angle of the CME in degrees
    cme_time : float
        Time of the CME observation
    cme_da : float
        Half-width angle of the CME in degrees
    hmax : float
        Maximum height of the cone in AU
    ips_mjd : float
        MJD of the IPS observation
    ips_source_name : str
        Name of the IPS source
    """
    cme_time = Time(cme_time, format='datetime', scale='utc')
    cme_axis = position_angle_to_cme_direction(cme_pa, cme_time)
    cme_axis /= np.linalg.norm(cme_axis)
    cone_vertex = get_sun(cme_time).transform_to('icrs').cartesian.xyz.value
    
    cone_cos_angle_sqr = np.cos(np.radians(cme_da)) ** 2
    cone_hmin = 0.0  # Minimum height in AU
    cone_hmax = hmax  # Maximum height in AU
    cone_is_finite = True
    
    # Convert numpy arrays to Vector3
    cone = Cone3(
        array_to_vector3(cone_vertex),
        array_to_vector3(cme_axis),
        cone_cos_angle_sqr,
        cone_hmin,
        cone_hmax,
        cone_is_finite
    )
    
    ips_line_origin = getEarthCoordsICRS(ips_mjd).cartesian.xyz.value
    ips_line_direction = getPPointCoordsICRS(ips_mjd, ips_source_name, data_table).cartesian.xyz.value - ips_line_origin
    ips_line_direction /= np.linalg.norm(ips_line_direction)
    
    # Convert numpy arrays to Vector3
    line = Line3(
        array_to_vector3(ips_line_origin),
        array_to_vector3(ips_line_direction)
    )
    
    intersection_type, t_values, intersection_points = find_intersection_line(line, cone)
    
    return intersection_type, t_values, intersection_points

# ==============================================================================
# CME Propagation Model
# ==============================================================================

def system(t, y, gamma, omega):
    """
    CME propagation differential equation system.
    
    Parameters
    ----------
    t : float
        Time (not used directly, but required by solve_ivp)
    y : list
        State vector [R, s] where R is distance and s is velocity (dR/dt)
    gamma : float
        Drag coefficient
    omega : float
        Solar wind speed
    
    Returns
    -------
    list
        Derivatives [dR/dt, ds/dt]
    """
    R, s = y
    dRdt = s
    dsdt = -gamma * (s - omega) * np.abs(s - omega)
    return [dRdt, dsdt]

# ==============================================================================
# Data Processing and Main Execution
# ==============================================================================

def mjdToDateTime(mjd):
    """Converts MJD to a datetime object."""
    t = Time(mjd, format='mjd', scale='utc')
    return t.to_datetime(timezone=TimezoneInfo(utc_offset=config.TIMEZONE_OFFSET*u.hour))


def load_cme_data(month):
    """Load CME data for a specific month."""
    cat = config.CME_CATALOG_PATH.format(month=month)
    if not os.path.exists(cat):
        return None
    
    cme_data = pd.read_csv(cat, delim_whitespace=True, 
                           names=['date', 'time', 'nframe', 'pa', 'da', 'vel', 'acc'])
    cme_datetimes = np.array([
        Time(cme_data['date'][i].replace('/', '-')+' '+cme_data['time'][i]).to_datetime()
        for i in range(len(cme_data))
    ])
    
    return cme_data, cme_datetimes


def filter_by_elongation(data, datetimes, elongations, is_east):
    """Filter data by elongation direction (East or West)."""
    if is_east:
        mask = elongations > 0
    else:
        mask = elongations <= 0
    
    return data[mask] if hasattr(data, 'iloc') else data, datetimes[mask], mask


def filter_cme_by_pa(cme_data, cme_datetimes, is_east):
    """Filter CME data by position angle (East: PA < 180, West: PA >= 180)."""
    if is_east:
        mask = cme_data['pa'] < config.PA_THRESHOLD
    else:
        mask = cme_data['pa'] >= config.PA_THRESHOLD
    
    return cme_data[mask], cme_datetimes[mask], mask


def find_initial_intersections(cme_filtered_data, cme_filtered_datetimes, cme_mask,
                                ips_filtered_data, ips_filtered_datetimes, 
                                month_mask, ips_mask):
    """Find initial geometric intersections between CME cones and IPS lines of sight."""
    intersection_idxs = {}
    
    for i in tqdm.tqdm(range(len(cme_filtered_datetimes)), desc="Finding intersections"):
        cone_vertex = get_sun(
            Time(cme_filtered_datetimes[i])
        ).transform_to('icrs').cartesian.xyz.value

        cone_axis = position_angle_to_cme_direction(
            cme_filtered_data.iloc[i]['pa'],
            Time(cme_filtered_datetimes[i])
        )
        cone_axis /= np.linalg.norm(cone_axis)

        half_angle_deg = cme_filtered_data.iloc[i]['da']
        half_angle_radians = np.radians(half_angle_deg)
        cos_angle_sqr = np.cos(half_angle_radians) ** 2

        # Convert numpy arrays to Vector3
        cone = Cone3(
            vertex=array_to_vector3(cone_vertex),
            axis_direction=array_to_vector3(cone_axis),
            cos_angle_sqr=cos_angle_sqr,
            hmin=config.CONE_HEIGHT_MIN,
            hmax=config.CONE_HEIGHT_MAX,
            is_finite=True
        )

        intersection_idxs[i] = []
        
        for j in range(len(ips_filtered_datetimes)):
            source_name = ips_filtered_data[j]['source_name']
            mjd = ips_filtered_data[j]['mjd']

            line_origin = getEarthCoordsICRS(mjd).cartesian.xyz.value
            line_direction = getPPointCoordsICRS(mjd, source_name, data_table).cartesian.xyz.value - line_origin
            line_direction /= np.linalg.norm(line_direction)

            # Convert numpy arrays to Vector3
            line = Line3(array_to_vector3(line_origin), array_to_vector3(line_direction))
            intersection_type, t_values, points = find_intersection_line(line, cone)

            if intersection_type != IntersectionType.NONE:
                intersection_idxs[i].append(j)
    
    # Remove CMEs with no intersections
    intersection_idxs = {k: v for k, v in intersection_idxs.items() if len(v) > 0}
    
    return intersection_idxs


def validate_intersections(intersection_idxs, cme_filtered_data, cme_filtered_datetimes,
                           ips_filtered_data, month_mask, ips_mask):
    """Validate intersections by checking temporal consistency with CME propagation."""
    true_intersections = {}
    
    for k, v in tqdm.tqdm(intersection_idxs.items(), desc="Validating intersections"):
        y0 = [0.0, cme_filtered_data.iloc[k]['vel']]
        t_span = (0, config.MAX_PROPAGATION_TIME*3600)
        t_eval = np.linspace(0, t_span[1], config.NUM_EVAL_POINTS)
        sol = solve_ivp(system, t_span, y0, args=(config.DRAG_COEFFICIENT, config.SOLAR_WIND_SPEED), 
                       t_eval=t_eval, method=config.INTEGRATION_METHOD)
        R_au = sol.y[0] / 1.496e8  # Convert km to AU
        time = sol.t / 3600  # Convert seconds to hours

        true_intersections[k] = []
        
        for j in v:
            _, _, points = checkIntersectionCMEIPS(
                cme_pa=cme_filtered_data.iloc[k]['pa'],
                cme_time=cme_filtered_datetimes[k],
                cme_da=cme_filtered_data.iloc[k]['da'],
                hmax=config.CONE_HEIGHT_MAX,
                ips_mjd=ips_filtered_data[j]['mjd'],
                ips_source_name=ips_filtered_data[j]['source_name']
            )

            for p in points:
                if p is None:
                    continue
                    
                d = np.linalg.norm(p.data - get_sun(
                    Time(ips_filtered_data[j]['mjd'], format='mjd', scale='utc')
                ).transform_to('icrs').cartesian.xyz.value)

                mask = (d-np.mean(np.diff(R_au)) <= R_au) & (R_au <= d+np.mean(np.diff(R_au)))
                if not np.any(mask):
                    continue
                    
                duration = time[mask].mean()  # in hours

                time_diff = Time(ips_filtered_data[j]['mjd'], format='mjd', scale='utc').to_datetime() - cme_filtered_datetimes[k]
                time_diff_hours = time_diff.total_seconds() / 3600
                
                if np.abs(time_diff.total_seconds() - duration*3600) <= config.TIME_WINDOW*3600:
                    true_intersections[k].append((j, duration, time_diff_hours))
    
    return true_intersections


def process_month_elongation(month, is_east, data_table):
    """Process CME-IPS intersections for a specific month and elongation direction."""
    # Load CME data for the month
    cme_result = load_cme_data(month)
    if cme_result is None:
        print(f"No CME data for month {month}")
        return None
    
    cme_month_data, cme_month_datetimes = cme_result
    
    # Filter IPS data for the month
    mjds = data_table['mjd']
    ips_months = np.array([mjdToDateTime(mjd).month for mjd in mjds])
    month_mask = ips_months == month
    
    if not np.any(month_mask):
        print(f"No IPS data for month {month}")
        return None
    
    ips_month_datetimes = np.array([mjdToDateTime(mjd) for mjd in mjds[month_mask]])
    
    # Filter by elongation direction
    ips_filtered_data, ips_filtered_datetimes, ips_mask = filter_by_elongation(
        data_table[month_mask], ips_month_datetimes, 
        data_table['elongation'][month_mask], is_east
    )
    
    cme_filtered_data, cme_filtered_datetimes, cme_mask = filter_cme_by_pa(
        cme_month_data, cme_month_datetimes, is_east
    )
    
    if len(ips_filtered_data) == 0 or len(cme_filtered_data) == 0:
        direction = "East" if is_east else "West"
        print(f"No data for month {month}, {direction} elongation")
        return None
    
    # Find initial intersections
    intersection_idxs = find_initial_intersections(
        cme_filtered_data, cme_filtered_datetimes, cme_mask,
        ips_filtered_data, ips_filtered_datetimes,
        month_mask, ips_mask
    )
    
    if len(intersection_idxs) == 0:
        return None
    
    # Validate intersections
    true_intersections = validate_intersections(
        intersection_idxs, cme_filtered_data, cme_filtered_datetimes,
        ips_filtered_data, month_mask, ips_mask
    )
    
    # Convert to global indices and prepare output
    results = []
    for cme_local_idx, ips_list in true_intersections.items():
        # Get global CME index
        cme_global_idx = cme_filtered_data.iloc[cme_local_idx].name
        
        for ips_local_idx, duration, time_diff_hours in ips_list:
            # Get global IPS index
            ips_global_idx = np.where(month_mask)[0][np.where(ips_mask)[0][ips_local_idx]]
            
            results.append({
                'cme_index': cme_global_idx,
                'ips_index': ips_global_idx,
                'duration_hours': duration,
                'time_diff_hours': time_diff_hours
            })
    
    return results


def save_results(results, month, is_east, output_dir=None):
    """Save results to a text file."""
    if output_dir is None:
        output_dir = config.OUTPUT_DIR
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    direction = "east" if is_east else "west"
    filename = os.path.join(output_dir, f'cme_ips_intersections_month{month:02d}_{direction}.txt')
    
    with open(filename, 'w') as f:
        f.write("# CME-IPS Intersection Results\n")
        f.write(f"# Month: {month}, Elongation: {direction.upper()}\n")
        f.write("# Columns: CME_Index IPS_Index Duration_Hours Time_Diff_Hours\n")
        
        for result in results:
            f.write(f"{result['cme_index']} {result['ips_index']} "
                   f"{result['duration_hours']:.4f} {result['time_diff_hours']:.4f}\n")
    
    print(f"Saved {len(results)} intersections to {filename}")


def main():
    """Main execution function."""
    # Get unique months from IPS data
    mjds = data_table['mjd']
    ips_months = np.array([mjdToDateTime(mjd).month for mjd in mjds])
    unique_months = np.unique(ips_months)
    
    print(f"Found IPS data for months: {unique_months}")
    
    # Process each month and elongation direction
    for month in unique_months:
        print(f"\n{'='*60}")
        print(f"Processing Month {month}")
        print(f"{'='*60}")
        
        for is_east in [True, False]:
            direction = "East" if is_east else "West"
            print(f"\nProcessing {direction} elongation...")
            
            results = process_month_elongation(month, is_east, data_table)
            
            if results and len(results) > 0:
                save_results(results, month, is_east)
            else:
                print(f"No valid intersections found for month {month}, {direction}")


if __name__ == "__main__":
    main()