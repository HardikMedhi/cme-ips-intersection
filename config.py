"""
Configuration file for CME-IPS Intersection Analysis

This file contains all user-configurable parameters for the analysis.
Modify these values according to your data locations and analysis requirements.
"""

# ==============================================================================
# Input Data Files
# ==============================================================================

# IPS source catalog file (FITS format)
IPS_CATALOG_FILE = "../source_catalog.fits"

# CME catalog file path pattern
# Use {month:02d} as placeholder for month number (01-12)
CME_CATALOG_PATH = "../../data/CME/seeds/cmecat_{month:02d}.txt"

# ==============================================================================
# Output Configuration
# ==============================================================================

# Output directory for intersection results
OUTPUT_DIR = "cme_ips_intersect_results_6hrs"

# ==============================================================================
# CME Propagation Model Parameters
# ==============================================================================

# Drag coefficient (gamma) for CME propagation model
# Units: AU^-1
# Typical value: 0.2e-7 km^-1 = 0.2e-7 * 1.496e8 AU^-1
DRAG_COEFFICIENT = 0.2e-7  # km^-1

# Solar wind speed (omega)
# Units: km/s
SOLAR_WIND_SPEED = 400  # km/s

# Maximum propagation time for CME model
# Units: hours
MAX_PROPAGATION_TIME = 100  # hours

# ==============================================================================
# Intersection Detection Parameters
# ==============================================================================

# Minimum height of CME cone
# Units: AU
CONE_HEIGHT_MIN = 0.0  # AU

# Maximum height of CME cone
# Units: AU
CONE_HEIGHT_MAX = 2.0  # AU

# Time window for intersection validation
# CME-IPS intersection is considered valid if the time difference between
# the CME arrival time (from propagation model) and IPS observation time
# is within this window
# Units: hours
TIME_WINDOW = 6  # hours

# ==============================================================================
# Coordinate System Configuration
# ==============================================================================

# Timezone offset for datetime conversions (IST = UTC + 5.5)
# Units: hours
TIMEZONE_OFFSET = 5.5  # hours

# ==============================================================================
# Position Angle (PA) Filtering
# ==============================================================================

# Position angle threshold for East/West classification
# East: PA < PA_THRESHOLD
# West: PA >= PA_THRESHOLD
# Units: degrees
PA_THRESHOLD = 180  # degrees

# ==============================================================================
# Numerical Integration Settings
# ==============================================================================

# Number of evaluation points for CME propagation model
NUM_EVAL_POINTS = int(1e5)

# Integration method for solve_ivp
INTEGRATION_METHOD = 'RK45'

# ==============================================================================
# SIMBAD Query Settings
# ==============================================================================

# Enable verbose output for SIMBAD queries (for debugging)
SIMBAD_VERBOSE = False
