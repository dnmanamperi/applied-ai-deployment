"""Generate synthetic electrical transformer telemetry dataset based on IEEE C57 standards.

Features:
- voltage_kv: Nominal substation line voltage (kV)
- current_load_amps: Continuous load current (Amperes)
- thd_voltage_pct: Total Harmonic Distortion of voltage (%)
- neutral_current_amps: Neutral unbalanced current (Amperes)
- winding_temp_c: Internal winding temperature (°C)
- oil_temp_c: Top oil temperature (°C)
- h2_ppm: Dissolved Hydrogen gas concentration (ppm)
- ch4_ppm: Dissolved Methane gas concentration (ppm)
- c2h2_ppm: Dissolved Acetylene gas concentration (ppm - key indicator of arcing)
- vibration_mms: Core/tank vibration velocity (mm/s RMS)

Labels:
- NORMAL: Operating within normal parameters
- PARTIAL_DISCHARGE: High-frequency ionization / corona discharges (elevated H2)
- THERMAL_OVERHEATING: Winding/oil thermal degradation (elevated temp, CH4)
- ARCING_FAULT: High-energy electric arc breakdown (high C2H2, high neutral spike)
- CORE_SATURATION: Harmonic distortion and severe core excitation vibration
"""

import argparse
import os
import numpy as np
import pandas as pd

FAULT_CLASSES = [
    "NORMAL",
    "PARTIAL_DISCHARGE",
    "THERMAL_OVERHEATING",
    "ARCING_FAULT",
    "CORE_SATURATION",
]

def generate_telemetry_dataset(num_samples: int = 2500, random_seed: int = 42) -> pd.DataFrame:
    np.random.seed(random_seed)
    
    # Class distribution (mostly normal, with balanced realistic anomalies)
    class_probs = [0.45, 0.15, 0.15, 0.12, 0.13]
    labels = np.random.choice(FAULT_CLASSES, size=num_samples, p=class_probs)
    
    data = []
    for label in labels:
        if label == "NORMAL":
            v_kv = np.random.normal(132.0, 1.5)
            i_load = np.random.uniform(250.0, 650.0)
            thd = np.random.uniform(0.8, 2.5)
            i_neutral = np.random.uniform(0.2, 3.5)
            w_temp = np.random.normal(65.0, 5.0)
            o_temp = np.random.normal(55.0, 4.0)
            h2 = np.random.uniform(10.0, 45.0)
            ch4 = np.random.uniform(5.0, 25.0)
            c2h2 = np.random.uniform(0.0, 1.5)
            vib = np.random.uniform(0.5, 2.2)
            
        elif label == "PARTIAL_DISCHARGE":
            v_kv = np.random.normal(131.5, 2.0)
            i_load = np.random.uniform(300.0, 700.0)
            thd = np.random.uniform(2.5, 4.8)
            i_neutral = np.random.uniform(3.0, 8.0)
            w_temp = np.random.normal(72.0, 6.0)
            o_temp = np.random.normal(60.0, 5.0)
            h2 = np.random.uniform(150.0, 500.0)  # Elevated H2
            ch4 = np.random.uniform(30.0, 75.0)
            c2h2 = np.random.uniform(1.0, 4.0)
            vib = np.random.uniform(2.0, 4.5)
            
        elif label == "THERMAL_OVERHEATING":
            v_kv = np.random.normal(130.0, 2.5)
            i_load = np.random.uniform(650.0, 950.0) # High overload current
            thd = np.random.uniform(2.0, 5.0)
            i_neutral = np.random.uniform(2.0, 6.5)
            w_temp = np.random.normal(108.0, 8.0) # Extreme winding temp
            o_temp = np.random.normal(92.0, 6.0)  # High oil temp
            h2 = np.random.uniform(60.0, 180.0)
            ch4 = np.random.uniform(120.0, 450.0) # High Methane
            c2h2 = np.random.uniform(0.5, 3.0)
            vib = np.random.uniform(1.8, 3.8)
            
        elif label == "ARCING_FAULT":
            v_kv = np.random.normal(126.0, 4.5)
            i_load = np.random.uniform(400.0, 900.0)
            thd = np.random.uniform(4.5, 9.5)
            i_neutral = np.random.uniform(12.0, 35.0) # Severe neutral unbalance
            w_temp = np.random.normal(88.0, 9.0)
            o_temp = np.random.normal(75.0, 7.0)
            h2 = np.random.uniform(200.0, 600.0)
            ch4 = np.random.uniform(80.0, 220.0)
            c2h2 = np.random.uniform(25.0, 120.0) # Signature Acetylene spike
            vib = np.random.uniform(3.5, 7.5)
            
        elif label == "CORE_SATURATION":
            v_kv = np.random.normal(138.0, 3.0) # Overexcitation voltage
            i_load = np.random.uniform(350.0, 750.0)
            thd = np.random.uniform(7.5, 16.0) # Severe Harmonic Distortion
            i_neutral = np.random.uniform(8.0, 22.0)
            w_temp = np.random.normal(82.0, 7.0)
            o_temp = np.random.normal(68.0, 5.0)
            h2 = np.random.uniform(40.0, 110.0)
            ch4 = np.random.uniform(40.0, 100.0)
            c2h2 = np.random.uniform(0.5, 2.5)
            vib = np.random.uniform(5.5, 11.0) # High vibration amplitude
            
        data.append({
            "voltage_kv": round(v_kv, 2),
            "current_load_amps": round(i_load, 1),
            "thd_voltage_pct": round(thd, 2),
            "neutral_current_amps": round(i_neutral, 2),
            "winding_temp_c": round(w_temp, 1),
            "oil_temp_c": round(o_temp, 1),
            "h2_ppm": round(h2, 1),
            "ch4_ppm": round(ch4, 1),
            "c2h2_ppm": round(c2h2, 1),
            "vibration_mms": round(vib, 2),
            "fault_label": label,
        })
        
    df = pd.DataFrame(data)
    return df

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic electrical substation telemetry data")
    parser.add_argument("--samples", type=int, default=3000, help="Number of telemetry samples")
    parser.add_argument("--output", type=str, default="data/transformer_telemetry.csv", help="Output CSV path")
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df = generate_telemetry_dataset(num_samples=args.samples)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df)} synthetic telemetry records -> {args.output}")
    print("Class counts:\n", df["fault_label"].value_counts())

if __name__ == "__main__":
    main()
