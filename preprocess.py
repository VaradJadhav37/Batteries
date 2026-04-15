import numpy as np
import pandas as pd
import scipy.io as sio
import os
from pyts.image import GramianAngularField
from scipy.interpolate import interp1d
import warnings

# Suppress pyts warnings for cleaner console output
warnings.filterwarnings("ignore")

class LTSS_OxfordProcessor:
    def __init__(self, output_dir="Batteries", image_size=224, series_length=1024):
        """
        image_size: 224x224 (Optimized for MobileNetV3 on Jetson Nano)
        series_length: 1024 (Standardized sequence length for varying cycles)
        """
        self.output_dir = output_dir
        self.image_size = image_size
        self.series_length = series_length
        self.gaf = GramianAngularField(image_size=image_size, method='summation')
        self.metadata = []
        
        # Factory specification from documentation (740 mAh = 0.74 Ah)
        self.FACTORY_CAPACITY_AH = 0.740 

        os.makedirs(self.output_dir, exist_ok=True)

    def extract_array(self, phase_struct, var_name):
        """Safely extracts a 1D array from the deep MATLAB struct."""
        try:
            if var_name in phase_struct.dtype.names:
                return phase_struct[var_name].flatten()
            return None
        except Exception:
            return None

    def extract_all_phases(self, cyc_struct):
        """Recursively pulls t, v, q, T from C1ch, C1dc, OCVch, OCVdc."""
        cycle_data = {}
        phases = ['C1ch', 'C1dc', 'OCVch', 'OCVdc']
        variables = ['t', 'v', 'q', 'T']

        for phase in phases:
            if phase in cyc_struct.dtype.names:
                phase_struct = cyc_struct[phase][0, 0]
                phase_data = {}
                for var in variables:
                    arr = self.extract_array(phase_struct, var)
                    if arr is not None and len(arr) > 0:
                        phase_data[var] = arr
                
                if phase_data: 
                    cycle_data[phase] = phase_data
                    
        return cycle_data

    def resample_series(self, series):
        """Interpolates voltage sequences to exactly 1024 points for the CNN."""
        if len(series) < 2: 
            return np.zeros(self.series_length)
        x_old = np.linspace(0, 1, len(series))
        x_new = np.linspace(0, 1, self.series_length)
        f = interp1d(x_old, series, kind='linear', fill_value="extrapolate")
        return f(x_new)

    def generate_gaf(self, series):
        """Converts normalized voltage series to a 224x224 Spatial Image."""
        series_min, series_max = np.min(series), np.max(series)
        if series_max - series_min == 0: 
            return np.zeros((self.image_size, self.image_size))
        
        series_norm = 2 * (series - series_min) / (series_max - series_min) - 1
        return self.gaf.fit_transform(series_norm.reshape(1, -1))[0]

    def process_dataset(self, mat_filepath):
        print(f"🚀 Initializing Data Pipeline...\nLoading dataset: {mat_filepath}")
        mat = sio.loadmat(mat_filepath)
        
        # Find all Cell1 to Cell8
        cell_keys = sorted([k for k in mat.keys() if k.startswith('Cell')])
        
        for cell_name in cell_keys:
            print(f"\n🔋 Extracting {cell_name}...")
            cell_data = mat[cell_name][0, 0] 
            
            # Extract and chronologically sort cycles (cyc0000, cyc0100...)
            cycle_names = sorted([f for f in cell_data.dtype.names if f.startswith('cyc')])
            total_cycles = len(cycle_names)
            
            # Setup structured directories for this specific cell
            img_dir = os.path.join(self.output_dir, cell_name, "Images_Dual_GAF")
            raw_dir = os.path.join(self.output_dir, cell_name, "Raw_Arrays")
            os.makedirs(img_dir, exist_ok=True)
            os.makedirs(raw_dir, exist_ok=True)
            
            fresh_gaf = None
            cell_initial_capacity = None
            valid_cycle_count = 0

            for idx, cyc_name in enumerate(cycle_names):
                cyc_struct = cell_data[cyc_name][0, 0]
                
                # 1. Extract every piece of data available
                full_cycle_data = self.extract_all_phases(cyc_struct)
                
                # We strictly need Constant Current Charge (for GAF) and Discharge (for Capacity)
                if 'C1ch' not in full_cycle_data or 'C1dc' not in full_cycle_data:
                    continue
                    
                v_charge = full_cycle_data['C1ch'].get('v', None)
                q_discharge = full_cycle_data['C1dc'].get('q', None)
                
                if v_charge is None or q_discharge is None:
                    continue

                # 2. Physics & Health Metrics
                # Capacity is the maximum absolute value of discharge charge (q)
                current_capacity = np.max(np.abs(q_discharge))
                
                # Establish baseline SOH from the very first valid cycle
                if cell_initial_capacity is None:
                    cell_initial_capacity = current_capacity 
                
                soh = current_capacity / cell_initial_capacity
                
                # RUL: Because Oxford tests every 100 cycles, RUL is (Total Characterization Steps - Current Step)
                rul_steps = total_cycles - idx - 1

                # 3. Generate Dual-Channel GAF (Standard + Differential)
                v_resampled = self.resample_series(v_charge)
                current_gaf = self.generate_gaf(v_resampled)
                
                if fresh_gaf is None:
                    fresh_gaf = current_gaf # Save the very first cycle as the 'Fresh' reference
                
                delta_gaf = current_gaf - fresh_gaf
                
                # Shape: [2, 224, 224] - Ready for PyTorch
                dual_channel_img = np.stack([current_gaf, delta_gaf], axis=0).astype(np.float32)

                # 4. Save to Disk
                img_path = os.path.join(img_dir, f"{cyc_name}_gaf.npy")
                raw_path = os.path.join(raw_dir, f"{cyc_name}_raw.npy")
                
                np.save(img_path, dual_channel_img)
                np.save(raw_path, full_cycle_data, allow_pickle=True)

                # 5. Record Master Labels
                self.metadata.append({
                    'cell_id': cell_name,
                    'cycle_name': cyc_name,
                    'sequence_idx': valid_cycle_count, # Crucial for TCN ordering
                    'original_matlab_idx': idx,        # Multiplied by 100 = actual Artemis cycle
                    'capacity_Ah': current_capacity,
                    'SOH': soh,
                    'RUL_steps': rul_steps,
                    'has_OCV': 'OCVch' in full_cycle_data,
                    'img_path': os.path.relpath(img_path, self.output_dir),
                    'raw_path': os.path.relpath(raw_path, self.output_dir)
                })
                
                valid_cycle_count += 1

            print(f"  ✅ {cell_name} Complete. Processed {valid_cycle_count} characterization cycles.")

        # Save the master lookup table
        df = pd.DataFrame(self.metadata)
        df.to_csv(os.path.join(self.output_dir, "master_metadata.csv"), index=False)
        print(f"\n🎉 ALL DATA PROCESSED SUCCESSFULLY!")
        print(f"📂 Data saved to: {os.path.abspath(self.output_dir)}")

# ==========================================
# Run the Engine
# ==========================================
if __name__ == "__main__":
    processor = LTSS_OxfordProcessor(output_dir="Batteries")
    
    # Update this to the path where your .mat file is saved
    mat_file = "Oxford_Battery_Degradation_Dataset_1.mat" 
    
    if os.path.exists(mat_file):
        processor.process_dataset(mat_file)
    else:
        print(f"❌ Error: Could not find '{mat_file}'. Please check the file path.")