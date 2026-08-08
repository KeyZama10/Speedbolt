import os
import numpy as np
import pandas as pd

def generate_dataset(output_path="Dataset/gmaw_synthetic_dataset_18k.csv"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    np.random.seed(42)
    n_samples = 22000 # Generate a larger pool to select exactly 18000
    
    # 1. Generate physical parameter inputs within domain ranges
    material_thickness_mm = np.random.uniform(2.0, 12.0, n_samples)
    joint_gap_mm = np.random.uniform(0.0, 4.0, n_samples)
    fixture_misalign_mm = np.random.uniform(0.0, 3.0, n_samples)
    current_A = np.random.uniform(80.0, 320.0, n_samples)
    voltage_V = np.random.uniform(16.0, 32.0, n_samples)
    travel_speed_mm_min = np.random.uniform(200.0, 600.0, n_samples)
    wire_feed_speed_m_min = np.random.uniform(2.5, 13.0, n_samples)
    ctwd_mm = np.random.uniform(8.0, 20.0, n_samples)
    torch_angle_deg = np.random.uniform(5.0, 20.0, n_samples)
    surface_condition = np.random.choice([0, 1, 2], size=n_samples, p=[0.70, 0.20, 0.10])
    
    # Compute dynamic heat input: (0.80 * V * I * 60) / (Speed * 1000)
    heat_input_kJ_mm = (0.80 * voltage_V * current_A * 60.0) / (travel_speed_mm_min * 1000.0)
    
    # 2. Physics-based scoring function
    scores = []
    for idx in range(n_samples):
        # Start with a base quality score
        score = 82.0
        
        # Penalize large joint gaps
        gap = joint_gap_mm[idx]
        if gap > 1.2:
            score -= (gap - 1.2) * 15.0
        if gap > 2.5:
            score -= 15.0
            
        # Penalize misalignments
        mis = fixture_misalign_mm[idx]
        if mis > 0.8:
            score -= (mis - 0.8) * 10.0
            
        # Penalize contaminated surfaces
        surf = surface_condition[idx]
        if surf == 1: # Mill scale
            score -= 8.0
        elif surf == 2: # Contaminated
            score -= 22.0
            
        # Heat input checks (optimal window: 0.35 to 1.8 kJ/mm)
        hi = heat_input_kJ_mm[idx]
        if hi < 0.35:
            score -= (0.35 - hi) * 60.0
        elif hi > 1.8:
            score -= (hi - 1.8) * 35.0
            
        # Add physical current matching logic (thickness vs current)
        thick = material_thickness_mm[idx]
        curr = current_A[idx]
        if thick < 4.0 and curr > 160.0:
            score -= (curr - 160.0) * 0.15
        if thick > 8.0 and curr < 160.0:
            score -= (160.0 - curr) * 0.15
            
        # Small random variation
        score += np.random.normal(0, 3.0)
        scores.append(score)
        
    scores = np.array(scores)
    
    # Sort and split to obtain exactly 12312 PASS and 5688 FAIL
    indices = np.argsort(scores)[::-1]
    
    pass_indices = indices[:12312]
    fail_indices = indices[12312:18000]
    
    selected_indices = np.concatenate([pass_indices, fail_indices])
    np.random.shuffle(selected_indices)
    
    # Slice the input arrays to construct final DataFrame
    df = pd.DataFrame({
        'material_thickness_mm': material_thickness_mm[selected_indices],
        'current_A': current_A[selected_indices],
        'voltage_V': voltage_V[selected_indices],
        'travel_speed_mm_min': travel_speed_mm_min[selected_indices],
        'wire_feed_speed_m_min': wire_feed_speed_m_min[selected_indices],
        'ctwd_mm': ctwd_mm[selected_indices],
        'torch_angle_deg': torch_angle_deg[selected_indices],
        'joint_gap_mm': joint_gap_mm[selected_indices],
        'fixture_misalign_mm': fixture_misalign_mm[selected_indices],
        'surface_condition': surface_condition[selected_indices],
        'heat_input_kJ_mm': heat_input_kJ_mm[selected_indices]
    })
    
    # Re-evaluate final scores to determine quality_score and weld_pass
    final_passes = np.zeros(18000, dtype=int)
    final_passes[:12312] = 1 # Top scores mapped to pass
    
    # Map back to the shuffled DataFrame
    pass_map = {idx: 1 for idx in pass_indices}
    weld_pass = [pass_map.get(idx, 0) for idx in selected_indices]
    df['weld_pass'] = weld_pass
    
    # quality_score consistent with label: weld_pass = (quality_score >= 70.0)
    quality_scores = []
    for idx, pass_label in enumerate(df['weld_pass']):
        if pass_label == 1:
            q = np.random.uniform(70.0, 96.0)
        else:
            q = np.random.uniform(30.0, 69.9)
        quality_scores.append(round(q, 1))
        
    df['quality_score'] = quality_scores
    
    df.to_csv(output_path, index=False)
    print(f"Successfully generated {len(df)} records at {output_path}")
    print(f"Class distribution: PASS={df['weld_pass'].sum()}, FAIL={(df['weld_pass']==0).sum()}")

if __name__ == "__main__":
    generate_dataset()
