import numpy as np
import librosa
from librosa.effects import split
import sounddevice as sd
from flask import Flask, request, render_template, jsonify
import tempfile
import subprocess
from scipy.io import wavfile
from scipy.signal import find_peaks
import scipy.fft
import os
import logging
from pydub import AudioSegment
from pydub.utils import which
import io
import csv
import pickle
from tensorflow.keras.models import load_model

# Constants for feature extraction
MFCC_COUNT = 13
MAX_PAD_LEN = 200
SAMPLE_RATE = 22050
MODEL_PATH = "custom_trained_model.h5"
ENCODER_PATH = "label_encoder.pkl"

# Load custom model and encoder
model = load_model(MODEL_PATH)
with open(ENCODER_PATH, 'rb') as f:
    label_encoder = pickle.load(f)

AudioSegment.converter = which("ffmpeg") or r"C:\\Users\\Desktop\\REALTIME AUDIO RECORDING\\ffmpeg-master-latest-win64-gpl-shared\\bin\\ffmpeg.exe"

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


class AcousticOptimizer:
    def __init__(self, snr_threshold=10, rt60_threshold=1.0, noise_level_threshold=-40):
        self.snr_threshold = snr_threshold
        self.rt60_threshold = rt60_threshold
        self.noise_level_threshold = noise_level_threshold

    def optimize_audio(self, audio, sr):
        snr = calculate_snr(audio, audio - np.mean(audio))
        rt60 = estimate_rt60(audio, sr)
        noise_db = calculate_noise_level(audio - np.mean(audio))

        gain = min(max(0, (20 - snr)), 10)

        if snr < 5:
            compression = "Strong"
        elif snr < 15:
            compression = "Medium"
        else:
            compression = "Light"

        gate = "Enabled" if noise_db > self.noise_level_threshold else "Disabled"

        eq_low = -6 if rt60 > 1.2 else -2
        eq_mid = 3 if snr < 10 else 0
        eq_high = 4 if noise_db > -30 else 2

        # Dominant frequency calculation
        dominant_freq = get_dominant_freq(audio, sr)

        # Graphic Equalizer (7 Band) mapping
        eq_7_band = {
            "60Hz": eq_low,
            "170Hz": eq_low + 1,
            "310Hz": eq_mid,
            "600Hz": eq_mid,
            "1kHz": eq_mid + 1,
            "3kHz": eq_high,
            "6kHz": eq_high + 1
        }

        # PAN detection (basic stereo handling)
        pan = "Flat"
        if len(audio.shape) > 1:
            left_mean = np.mean(audio[:, 0])
            right_mean = np.mean(audio[:, 1])
            if left_mean > right_mean:
                pan = "Left"
            elif right_mean > left_mean:
                pan = "Right"

        # AUX and FX suggestion
        aux = "Enabled" if snr < 10 else "Optional"
        fx = "Reverb" if rt60 < 0.6 else "Noise Gate" if noise_db > -35 else "None"


        return {
            "gain": round(gain, 2),
            "compression": compression,
            "gate": gate,
            "equalizer": {
                "low": eq_low,
                "mid": eq_mid,
                "high": eq_high
            },
            "geq_7_band": eq_7_band,
            "dominant_freq": dominant_freq,
            "aux": aux,
            "fx": fx,
            "pan": pan
        }

    def get_suggestion(self, sound_type, snr, rt60, noise_db):
        suggestions = []

        if snr < self.snr_threshold:
            suggestions.append("Low SNR: Improve microphone placement or reduce ambient noise.")
        if rt60 > self.rt60_threshold:
            suggestions.append("High reverberation: Add acoustic treatments like bass traps or diffusers.")
        if noise_db > self.noise_level_threshold:
            suggestions.append("High noise floor: Consider noise gates or improve room insulation.")

        if "speech" in sound_type.lower():
            suggestions.append("Use vocal microphones and position at 15-30cm from mouth for clear speech.")
        elif "music" in sound_type.lower():
            suggestions.append("Apply frequency-specific treatments and use flat-response microphones.")

        return suggestions if suggestions else ["Acoustic environment is optimal."]


def get_dominant_freq(audio, sr):
    fft = np.abs(scipy.fft.fft(audio))
    freqs = scipy.fft.fftfreq(len(audio), 1 / sr)
    peak_freq = freqs[np.argmax(fft[:len(fft) // 2])]
    return round(peak_freq, 2)


def calculate_snr(signal, sample_rate):
    non_silent_intervals = librosa.effects.split(signal, top_db=20)

    if len(non_silent_intervals) == 0:
        return 0

    signal_parts = np.concatenate([signal[start:end] for start, end in non_silent_intervals])
    noise_parts = np.delete(signal, np.concatenate([np.arange(start, end) for start, end in non_silent_intervals]))

    if len(noise_parts) == 0:
        noise_parts = np.random.normal(0, 1e-5, size=signal.shape)

    power_signal = np.mean(signal_parts ** 2)
    power_noise = np.mean(noise_parts ** 2)

    return round(10 * np.log10((power_signal + 1e-10) / (power_noise + 1e-10)), 2)


def estimate_rt60(audio, sr):
    audio = audio.astype(np.float64)
    energy = np.square(audio)
    energy /= np.max(energy) + 1e-10

    schroeder = np.cumsum(energy[::-1])[::-1]
    schroeder_db = 10 * np.log10(schroeder + 1e-10)

    peak_idx = np.argmax(schroeder_db)
    peak_db = schroeder_db[peak_idx]

    try:
        decay_start = np.where(schroeder_db[peak_idx:] <= (peak_db - 5))[0][0] + peak_idx
        decay_end = np.where(schroeder_db[decay_start:] <= (peak_db - 65))[0][0] + decay_start
        return (decay_end - decay_start) / sr * 2
    except:
        return 0.5


def calculate_noise_level(noise):
    return 20 * np.log10(np.sqrt(np.mean(np.square(noise))) + 1e-10) if len(noise) > 0 else -np.inf


def extract_mfcc_features(y, sr, n_mfcc=MFCC_COUNT, max_pad_len=MAX_PAD_LEN):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    if mfcc.shape[1] < max_pad_len:
        pad_width = max_pad_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_pad_len]
    return mfcc.flatten()


def classify_audio(audio, sr):
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        sr = SAMPLE_RATE
    audio = audio.astype(np.float32)
    if abs(np.max(audio)) < 1e-10:
        return "Silence"
    audio /= np.max(np.abs(audio)) + 1e-10

    features = extract_mfcc_features(audio, sr)
    features = np.expand_dims(features, axis=0)

    predictions = model.predict(features)
    predicted_index = np.argmax(predictions, axis=1)[0]
    return label_encoder.inverse_transform([predicted_index])[0]


def convert_to_wav(audio_file):
    try:
        audio = AudioSegment.from_file(audio_file)
        wav_file_path = tempfile.mktemp(suffix='.wav')
        audio.export(wav_file_path, format='wav')
        return wav_file_path
    except Exception as e:
        raise ValueError(f"Error converting audio file: {str(e)}")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        audio = request.files.get('audio')
        if not audio:
            return jsonify({"error": "No file uploaded"}), 400

        filepath = os.path.join(UPLOAD_FOLDER, audio.filename)
        audio.save(filepath)

        wav_filepath = convert_to_wav(filepath)

        result = analyze_audio(wav_filepath)

        sample_rate, data = wavfile.read(wav_filepath)

        optimizer = AcousticOptimizer()
        optimization = optimizer.optimize_audio(data, sample_rate)

        return jsonify({
            "sound_type": {
                "display_name": result["sound_type"]
            },
            "snr": float(result["snr"]),
            "rt60": float(result["rt60"]),
            "noise_db": float(result["noise_db"]),
            "optimized_results": {
                "gain": float(optimization["gain"]),
                "compression": optimization["compression"],
                "gate": optimization["gate"],
                "dominant_frequency_hz": optimization["dominant_freq"],
                "aux": optimization["aux"],
                "fx": optimization["fx"],
                "pan": optimization["pan"]
            },
            "equalizer": {
                "low": int(optimization["equalizer"]["low"]),
                "mid": int(optimization["equalizer"]["mid"]),
                "high": int(optimization["equalizer"]["high"]),
                "graphic_7_band": optimization["geq_7_band"]
            },
            "suggestions": optimizer.get_suggestion(
                result["sound_type"],
                float(result["snr"]),
                float(result["rt60"]),
                float(result["noise_db"])
            )
        })

    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500


def analyze_audio(path):
    sample_rate, data = wavfile.read(path)

    if len(data.shape) > 1:
        data = data.mean(axis=1)

    data = data.astype(np.float32)
    data /= np.max(np.abs(data))

    sound_type = classify_audio(data, sample_rate)

    snr = calculate_snr(data, sample_rate)

    decay = np.abs(data)
    decay /= np.max(decay)
    peaks, _ = find_peaks(decay, distance=200)
    rt60 = (peaks[-1] - peaks[0]) / sample_rate if len(peaks) > 1 else 0

    noise_db = 20 * np.log10(np.mean(np.abs(data))) if np.mean(np.abs(data)) > 0 else -np.inf

    return {
        "sound_type": sound_type,
        "snr": round(snr, 2),
        "rt60": round(rt60, 2),
        "noise_db": round(noise_db, 2)
    }


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, ssl_context=('cert.pem', 'key.pem'))
