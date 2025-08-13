from typing import Union
import numpy as np
import librosa

def load_audio_mono_16k(path: Union[str, bytes]):
    # Load and resample to 16 kHz mono float32
    y, sr = librosa.load(path, sr=16000, mono=True)
    if y.dtype != np.float32:
        y = y.astype(np.float32)
    return y
