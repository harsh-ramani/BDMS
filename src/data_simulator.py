import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

def generate_sensor_data(num_records=50000, output_path='data/sensor_data.csv'):
    np.random.seed(42)
    random.seed(42)
    
    # Boundary coordinates (simulated)
    BASE_LAT = 28.6139
    BASE_LON = 77.2090
    
    # Define sensors
    num_sensors = 50
    sensor_types = ['Thermal', 'Acoustic', 'Seismic', 'Radar']
    
    sensors = []
    for i in range(num_sensors):
        sensors.append({
            'sensor_id': f'S-{(i+1):03d}',
            'sensor_type': random.choice(sensor_types),
            'latitude': BASE_LAT + random.uniform(-0.5, 0.5),
            'longitude': BASE_LON + random.uniform(-0.5, 0.5)
        })
        
    sensor_df = pd.DataFrame(sensors)
    
    # Generate temporal data
    end_time = datetime.now()
    start_time = end_time - timedelta(days=30)
    
    timestamps = [start_time + timedelta(seconds=random.randint(0, int((end_time - start_time).total_seconds()))) for _ in range(num_records)]
    timestamps.sort()
    
    data = []
    
    for ts in timestamps:
        sensor = random.choice(sensors)
        
        # 5% chance of anomaly
        is_anomaly = 1 if random.random() < 0.05 else 0
        
        # Simulate reading based on sensor type and anomaly status
        if sensor['sensor_type'] == 'Thermal':
            # Ambient temp ~25, human/vehicle ~37+
            reading = np.random.normal(25, 2) if not is_anomaly else np.random.normal(38, 3)
        elif sensor['sensor_type'] == 'Acoustic':
            # Background noise ~40dB, intrusion ~70+dB
            reading = np.random.normal(40, 5) if not is_anomaly else np.random.normal(75, 10)
        elif sensor['sensor_type'] == 'Seismic':
            # Background vibration ~0.1, footsteps/vehicles > 0.5
            reading = abs(np.random.normal(0.1, 0.05)) if not is_anomaly else abs(np.random.normal(0.8, 0.3))
        else: # Radar
            # Distance/speed index
            reading = abs(np.random.normal(5, 1)) if not is_anomaly else abs(np.random.normal(20, 5))
            
        data.append({
            'timestamp': ts,
            'sensor_id': sensor['sensor_id'],
            'sensor_type': sensor['sensor_type'],
            'latitude': sensor['latitude'],
            'longitude': sensor['longitude'],
            'reading': reading,
            'is_anomaly': is_anomaly
        })
        
    df = pd.DataFrame(data)
    
    # Ensure data directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"Generated {num_records} sensor records at {output_path}")
    
    return df

if __name__ == '__main__':
    generate_sensor_data()
