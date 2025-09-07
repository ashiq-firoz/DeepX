# models/bpm_estimator.py
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

def estimate_bpm(video_frames, fps=30):
    # Average RGB across face region
    avg_signal = np.mean(video_frames, axis=(1, 2, 3))  # [T]
    
    # Bandpass filter (0.7–2 Hz ≈ 42–120 BPM)
    b, a = butter(3, [0.7/fps*2, 2/fps*2], btype='bandpass')
    filtered = filtfilt(b, a, avg_signal)
    
    # Find peaks
    peaks, _ = find_peaks(filtered, distance=fps//2)
    bpm = len(peaks) * 60 / (len(filtered) / fps)
    
    return bpm