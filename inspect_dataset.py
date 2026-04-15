from oxford_extractor import extract_oxford_dataset
import os

def print_structure(data):
    """Prints a detailed summary of the extracted dataset structure."""
    print("Dataset Structure Summary:")
    print("=" * 30)
    
    cells = sorted(data.keys())
    print(f"Total Cells: {len(cells)}")
    
    for cell_id in cells:
        cycles = sorted(data[cell_id].keys())
        print(f"\n{cell_id}:")
        print(f"  Total Cycles: {len(cycles)}")
        
        if len(cycles) > 0:
            sample_cycle = cycles[0]
            print(f"  Sample Cycle: {sample_cycle}")
            
            phases = sorted(data[cell_id][sample_cycle].keys())
            print(f"  Phases in {sample_cycle}: {phases}")
            
            for phase in phases:
                variables = sorted(data[cell_id][sample_cycle][phase].keys())
                print(f"    - Phase '{phase}' variables: {variables}")
                
                # Check shapes for the first variable to show data size
                if variables:
                    sample_var = variables[0]
                    v_data = data[cell_id][sample_cycle][phase][sample_var]
                    print(f"      (Sample '{sample_var}' shape: {v_data.shape})")

if __name__ == "__main__":
    mat_file = "Oxford_Battery_Degradation_Dataset_1.mat"
    if os.path.exists(mat_file):
        print("Extracting dataset for inspection (this may take a few seconds)...")
        dataset = extract_oxford_dataset(mat_file)
        print_structure(dataset)
    else:
        print(f"File {mat_file} not found.")
