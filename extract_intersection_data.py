#!/usr/bin/env python3
"""
Extract CME and IPS Data from Intersection Results

This script reads the CME-IPS intersection result files and extracts the corresponding
CME data from the catalog files and IPS data from the source catalog. It creates
separate detailed output files with all relevant information.
"""

# Standard library imports
import os
import glob

# Third-party imports
import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.time import Time, TimezoneInfo
import astropy.units as u

# Local imports
import config

# Load IPS data table
data_table = Table.read(config.IPS_CATALOG_FILE, format='fits')


def mjdToDateTime(mjd):
    """Converts MJD to a datetime object."""
    t = Time(mjd, format='mjd', scale='utc')
    return t.to_datetime(timezone=TimezoneInfo(utc_offset=config.TIMEZONE_OFFSET*u.hour))


def load_cme_data(month):
    """Load CME data for a specific month."""
    cat = config.CME_CATALOG_PATH.format(month=month)
    if not os.path.exists(cat):
        return None
    
    cme_data = pd.read_csv(cat, sep=r'\s+', 
                           names=['date', 'time', 'nframe', 'pa', 'da', 'vel', 'acc'])
    cme_datetimes = np.array([
        Time(cme_data['date'][i].replace('/', '-')+' '+cme_data['time'][i]).to_datetime()
        for i in range(len(cme_data))
    ])
    
    return cme_data, cme_datetimes


def parse_intersection_file(filepath):
    """
    Parse an intersection result file.
    
    Returns
    -------
    month : int
        Month number
    direction : str
        'east' or 'west'
    intersections : list of dict
        List of intersection records
    """
    # Extract month and direction from filename
    # Format: cme_ips_intersections_month{MM}_{direction}.txt
    basename = os.path.basename(filepath)
    parts = basename.replace('.txt', '').split('_')
    month_str = parts[3].replace('month', '')
    month = int(month_str)
    direction = parts[4]
    
    # Read intersection data
    intersections = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue
            
            parts = line.split()
            if len(parts) == 4:
                intersections.append({
                    'cme_index': int(parts[0]),
                    'ips_index': int(parts[1]),
                    'duration_hours': float(parts[2]),
                    'time_diff_hours': float(parts[3])
                })
    
    return month, direction, intersections


def extract_cme_data(intersections, cme_data, cme_datetimes):
    """
    Extract CME data for the given intersection indices.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with CME data and additional columns
    """
    # Get unique CME indices
    cme_indices = sorted(set(i['cme_index'] for i in intersections))
    
    # Extract rows
    cme_rows = []
    for idx in cme_indices:
        if idx < len(cme_data):
            row = cme_data.iloc[idx].to_dict()
            row['cme_index'] = idx
            row['datetime'] = cme_datetimes[idx].strftime('%Y-%m-%d %H:%M:%S')
            
            # Convert numeric columns to floats (they may be strings)
            for col in ['pa', 'da', 'vel', 'acc', 'nframe']:
                if col in row:
                    try:
                        row[col] = float(row[col])
                    except (ValueError, TypeError):
                        row[col] = 0.0
            
            cme_rows.append(row)
    
    return pd.DataFrame(cme_rows)


def extract_ips_data(intersections, data_table):
    """
    Extract IPS data for the given intersection indices.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with IPS data
    """
    # Get unique IPS indices
    ips_indices = sorted(set(i['ips_index'] for i in intersections))
    
    # Extract rows
    ips_rows = []
    for idx in ips_indices:
        if idx < len(data_table):
            # Convert astropy table row to dict
            row = {}
            for col in data_table.colnames:
                value = data_table[col][idx]
                # Convert to native Python types
                if hasattr(value, 'item'):
                    value = value.item()
                row[col] = value
            
            row['ips_index'] = idx
            # Add datetime
            row['datetime'] = mjdToDateTime(row['mjd']).strftime('%Y-%m-%d %H:%M:%S')
            ips_rows.append(row)
    
    return pd.DataFrame(ips_rows)


def create_detailed_intersection_table(intersections, cme_df, ips_df):
    """
    Create a detailed intersection table combining CME and IPS data.
    
    Returns
    -------
    pd.DataFrame
        Combined DataFrame with all intersection details
    """
    detailed_rows = []
    
    for intersection in intersections:
        cme_idx = intersection['cme_index']
        ips_idx = intersection['ips_index']
        
        # Find corresponding rows
        cme_row = cme_df[cme_df['cme_index'] == cme_idx]
        ips_row = ips_df[ips_df['ips_index'] == ips_idx]
        
        if len(cme_row) > 0 and len(ips_row) > 0:
            cme_row = cme_row.iloc[0]
            ips_row = ips_row.iloc[0]
            
            detailed = {
                # Intersection info
                'cme_index': cme_idx,
                'ips_index': ips_idx,
                'duration_hours': intersection['duration_hours'],
                'time_diff_hours': intersection['time_diff_hours'],
                
                # CME info
                'cme_datetime': cme_row['datetime'],
                'cme_date': cme_row['date'],
                'cme_time': cme_row['time'],
                'cme_pa': cme_row['pa'],
                'cme_da': cme_row['da'],
                'cme_vel': cme_row['vel'],
                'cme_acc': cme_row['acc'],
                'cme_nframe': cme_row['nframe'],
                
                # IPS info
                'ips_datetime': ips_row['datetime'],
                'ips_source_name': ips_row['source_name'],
                'ips_mjd': ips_row['mjd'],
                'ips_elongation': ips_row['elongation'],
                'ips_ra': ips_row['ra'],
                'ips_dec': ips_row['dec'],
            }
            
            detailed_rows.append(detailed)
    
    return pd.DataFrame(detailed_rows)


def save_extracted_data(month, direction, cme_df, ips_df, detailed_df, output_dir):
    """Save extracted data to text files."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    prefix = f"month{month:02d}_{direction}"
    
    # Save CME data
    cme_file = os.path.join(output_dir, f'{prefix}_cme_data.txt')
    with open(cme_file, 'w') as f:
        f.write(f"# CME Data for Month {month}, Direction: {direction.upper()}\n")
        f.write(f"# Total CME events: {len(cme_df)}\n")
        f.write("# Columns: CME_Index Date Time DateTime NFrame PA DA Velocity Acceleration\n")
        f.write("#          (idx)     (str) (str) (datetime)   (int) (deg) (deg) (km/s)  (m/s^2)\n")
        f.write("#" + "="*100 + "\n")
        
        for _, row in cme_df.iterrows():
            f.write(f"{int(row['cme_index']):6d} {row['date']:12s} {row['time']:8s} "
                   f"{row['datetime']:20s} {int(row['nframe']):6d} "
                   f"{float(row['pa']):7.2f} {float(row['da']):7.2f} "
                   f"{float(row['vel']):8.2f} {float(row['acc']):10.2f}\n")
    
    print(f"Saved CME data to {cme_file}")
    
    # Save IPS data
    ips_file = os.path.join(output_dir, f'{prefix}_ips_data.txt')
    with open(ips_file, 'w') as f:
        f.write(f"# IPS Data for Month {month}, Direction: {direction.upper()}\n")
        f.write(f"# Total IPS observations: {len(ips_df)}\n")
        f.write("# Columns: IPS_Index Source_Name DateTime MJD Elongation RA DEC\n")
        f.write("#          (idx)     (str)       (datetime)           (days)  (deg)      (deg) (deg)\n")
        f.write("#" + "="*100 + "\n")
        
        for _, row in ips_df.iterrows():
            f.write(f"{int(row['ips_index']):6d} {str(row['source_name']):15s} "
                   f"{row['datetime']:20s} {float(row['mjd'])} "
                   f"{float(row['elongation']):8.2f} {float(row['ra']):9.4f} {float(row['dec']):9.4f}\n")
    
    print(f"Saved IPS data to {ips_file}")
    
    # Save detailed intersection table
    detailed_file = os.path.join(output_dir, f'{prefix}_detailed_intersections.txt')
    with open(detailed_file, 'w') as f:
        f.write(f"# Detailed CME-IPS Intersection Data for Month {month}, Direction: {direction.upper()}\n")
        f.write(f"# Total intersections: {len(detailed_df)}\n")
        f.write("#\n")
        f.write("# This file combines CME and IPS information for each intersection event.\n")
        f.write("#\n")
        f.write("# Columns:\n")
        f.write("#   CME_Index IPS_Index Duration_h TimeDiff_h CME_DateTime IPS_DateTime "
               "CME_PA CME_DA CME_Vel IPS_Source IPS_Elong IPS_RA IPS_DEC\n")
        f.write("#" + "="*150 + "\n")
        
        for _, row in detailed_df.iterrows():
            f.write(f"{int(row['cme_index']):6d} {int(row['ips_index']):6d} "
                   f"{float(row['duration_hours']):9.4f} {float(row['time_diff_hours']):9.4f} "
                   f"{row['cme_datetime']:20s} {row['ips_datetime']:20s} "
                   f"{float(row['cme_pa']):7.2f} {float(row['cme_da']):7.2f} {float(row['cme_vel']):8.2f} "
                   f"{str(row['ips_source_name']):15s} {float(row['ips_elongation']):8.2f} "
                   f"{float(row['ips_ra']):9.4f} {float(row['ips_dec']):9.4f}\n")
    
    print(f"Saved detailed intersection data to {detailed_file}")
    
    # Also save as CSV for easy import into other tools
    csv_file = os.path.join(output_dir, f'{prefix}_detailed_intersections.csv')
    detailed_df.to_csv(csv_file, index=False)
    print(f"Saved CSV version to {csv_file}")


def process_intersection_file(filepath, output_dir):
    """Process a single intersection result file."""
    print(f"\nProcessing: {os.path.basename(filepath)}")
    print("-" * 80)
    
    # Parse intersection file
    month, direction, intersections = parse_intersection_file(filepath)
    
    if len(intersections) == 0:
        print(f"No intersections found in {filepath}")
        return
    
    print(f"Found {len(intersections)} intersections for month {month}, direction {direction}")
    
    # Load CME data
    cme_result = load_cme_data(month)
    if cme_result is None:
        print(f"ERROR: Could not load CME data for month {month}")
        return
    
    cme_data, cme_datetimes = cme_result
    print(f"Loaded CME catalog with {len(cme_data)} events")
    
    # Extract data
    cme_df = extract_cme_data(intersections, cme_data, cme_datetimes)
    ips_df = extract_ips_data(intersections, data_table)
    detailed_df = create_detailed_intersection_table(intersections, cme_df, ips_df)
    
    print(f"Extracted {len(cme_df)} unique CME events")
    print(f"Extracted {len(ips_df)} unique IPS observations")
    print(f"Created {len(detailed_df)} detailed intersection records")
    
    # Save results
    save_extracted_data(month, direction, cme_df, ips_df, detailed_df, output_dir)


def main():
    """Main execution function."""
    print("="*80)
    print("CME-IPS Intersection Data Extraction")
    print("="*80)
    
    # Find all intersection result files
    results_dir = config.OUTPUT_DIR
    pattern = os.path.join(results_dir, 'cme_ips_intersections_month*.txt')
    result_files = sorted(glob.glob(pattern))
    
    if len(result_files) == 0:
        print(f"ERROR: No intersection result files found in {results_dir}")
        return
    
    print(f"\nFound {len(result_files)} result files to process")
    
    # Process each file
    for filepath in result_files:
        try:
            process_intersection_file(filepath, results_dir)
        except Exception as e:
            print(f"ERROR processing {filepath}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*80)
    print("Extraction complete!")
    print("="*80)


if __name__ == "__main__":
    main()
