from mpu6050 import mpu6050
import numpy as np
import time
import pickle
import os
import pygame

# Load the trained fall detection model
with open('rf_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Initialize MPU6050 sensor
mpu = mpu6050(0x68)  # Default I2C address for MPU6050

# Constants for scaling based on sensor specifications
ADXL345_RANGE = 16   # Range for ADXL345 in g
ADXL345_RES = 13     # Resolution for ADXL345 in bits

ITG3200_RANGE = 2000  # Range for ITG3200 in °/s
ITG3200_RES = 16      # Resolution for ITG3200 in bits

MMA8451Q_RANGE = 8    # Range for MMA8451Q in g
MMA8451Q_RES = 14     # Resolution for MMA8451Q in bits

def convert_to_bits(acceleration, range_val, res_val):
    """Convert acceleration data (in g) back to raw bits."""
    return int((acceleration * (2 ** res_val)) / (2 * range_val))

def convert_to_raw_gyro(angular_velocity, range_val, res_val):
    """Convert angular velocity data (in °/s) back to raw bits."""
    return int((angular_velocity * (2 ** res_val)) / (2 * range_val))

def get_sensor_data():
    """Fetch accelerometer and gyroscope data from MPU6050."""
    accel = mpu.get_accel_data()  # {'x', 'y', 'z'} in g
    gyro = mpu.get_gyro_data()    # {'x', 'y', 'z'} in °/s
    return [accel['x'], accel['y'], accel['z'], gyro['x'], gyro['y'], gyro['z']]

def preprocess_data():
    """Convert MPU6050 data back to raw bits format (ADXL345, ITG3200, MMA8451Q)."""
    raw_data = get_sensor_data()
    accel_x, accel_y, accel_z = raw_data[:3]
    gyro_x, gyro_y, gyro_z = raw_data[3:6]
    
    # Convert accelerometer data (in g) back to raw bits for ADXL345
    adxl_x = convert_to_bits(accel_x, ADXL345_RANGE, ADXL345_RES)
    adxl_y = convert_to_bits(accel_y, ADXL345_RANGE, ADXL345_RES)
    adxl_z = convert_to_bits(accel_z, ADXL345_RANGE, ADXL345_RES)
    
    # Convert accelerometer data (in g) back to raw bits for MMA8451Q
    mma_x = convert_to_bits(accel_x, MMA8451Q_RANGE, MMA8451Q_RES)
    mma_y = convert_to_bits(accel_y, MMA8451Q_RANGE, MMA8451Q_RES)
    mma_z = convert_to_bits(accel_z, MMA8451Q_RANGE, MMA8451Q_RES)
    
    # Convert gyroscope data (in °/s) back to raw bits for ITG3200
    gyro_x = convert_to_raw_gyro(gyro_x, ITG3200_RANGE, ITG3200_RES)
    gyro_y = convert_to_raw_gyro(gyro_y, ITG3200_RANGE, ITG3200_RES)
    gyro_z = convert_to_raw_gyro(gyro_z, ITG3200_RANGE, ITG3200_RES)
    
    # Combine all raw bits into a feature array for the model
    input_features = [
        adxl_x, adxl_y, adxl_z,  # ADXL345 equivalent (raw bits)
        gyro_x, gyro_y, gyro_z,  # ITG3200 equivalent (raw bits)
        mma_x, mma_y, mma_z      # MMA8451Q equivalent (raw bits)
    ]
    
    # Ensure correct shape for model input
    return np.array([input_features])
 

def play_beep():
    """Play a beep sound."""
    beep_sound.play()

def send_notification(message):
    """Send a real-time notification."""
    os.system(f'notify-send "Fall Detection" "{message}"')

try:
    while True:
        input_data = preprocess_data()

        # Check input shape (should be (1, 9))
        print("Input data:", input_data)
        print("Input shape:", input_data.shape)

        # Predict fall using the model
        prediction = model.predict(input_data)

        # Display prediction result
        if prediction[0] == 1:  # Fall detected
            print("Fall detected!")
            play_beep()  # Play beep sound
            send_notification("Fall detected!")  # Send notification
        else:
            print("Normal activity")

        # Maintain sampling rate (e.g., 200Hz → delay of ~5ms)
        time.sleep(0.005)

except KeyboardInterrupt:
    print("Monitoring stopped.")
